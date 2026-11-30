package rayTraceTypescript

import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Assumptions.assumeTrue
import org.junit.jupiter.api.Test
import rayTraceTypescript.gpu.GpuChoice
import rayTraceTypescript.gpu.GpuRenderer
import rayTraceTypescript.gpu.GpuSession
import rayTraceTypescript.gpu.SceneFlattener
import rayTraceTypescript.gpu.optix.OptixApi
import rayTraceTypescript.materials.DiffuseLight
import rayTraceTypescript.materials.Lambertian
import rayTraceTypescript.objects.ConstantMedium
import rayTraceTypescript.objects.Hittable
import rayTraceTypescript.objects.HittableList
import rayTraceTypescript.objects.Quad
import rayTraceTypescript.objects.Sphere
import rayTraceTypescript.objects.box
import kotlin.math.abs
import kotlin.math.sqrt

/**
 * Next event estimation (-Drt.nee, on by default) must change the noise and nothing else: a room
 * lit by a small lamp and a ceiling panel, with a block, a ball and a patch of fog, comes out as
 * bright with shadow rays as without them, region by region, and closer to a long render of itself
 * at the same samples. Both engines, at a depth low enough that a path cut short shows.
 */
class NextEventTest {

    @Test
    fun `the cuda kernel's shadow rays change the noise, not the light`() = check("cuda")

    @Test
    fun `optix's shadow rays change the noise, not the light`() {
        assumeTrue(OptixApi.unavailabilityReason() == null, "OptiX is not available")
        check("optix")
    }

    private fun check(backend: String) {
        val gpu = GpuRenderer.unavailabilityReason()
        assumeTrue(gpu == null, "No CUDA device available: $gpu")
        val setup = Camera().apply {
            aspectRatio = 1.0f
            imageWidth = 64
            maxReflectionDepth = 5
            vfov = 50.0f
            lookFrom = Point(0.0f, 2.0f, 6.0f)
            lookAt = Point(0.0f, 1.2f, 0.0f)
            vUp = Vector(0.0f, 1.0f, 0.0f)
            background = Color(0.02f, 0.03f, 0.05f)
            fireflyClamp = 0f
        }.initialize()
        val white = Lambertian(Color(0.7f, 0.7f, 0.7f))
        val red = Lambertian(Color(0.7f, 0.15f, 0.1f))
        val lamp = Sphere(Point(-1.2f, 3.2f, 0.8f), 0.15f, DiffuseLight(Color(120.0f, 110.0f, 95.0f)))
        val panel = Quad(Point(0.5f, 3.99f, -1.5f), Vector(1.0f, 0.0f, 0.0f), Vector(0.0f, 0.0f, 1.0f), DiffuseLight(Color(6.0f, 6.0f, 6.0f)))
        val world = HittableList(
            mutableListOf(
                Quad(Point(-4.0f, 0.0f, -4.0f), Vector(8.0f, 0.0f, 0.0f), Vector(0.0f, 0.0f, 8.0f), white),   // floor
                Quad(Point(-4.0f, 0.0f, -2.5f), Vector(8.0f, 0.0f, 0.0f), Vector(0.0f, 4.0f, 0.0f), red),     // back wall
                Quad(Point(-4.0f, 4.0f, -4.0f), Vector(0.0f, 0.0f, 8.0f), Vector(8.0f, 0.0f, 0.0f), white),   // ceiling
                box(Point(0.4f, 0.0f, -1.2f), Point(1.4f, 1.6f, -0.2f), white),
                Sphere(Point(-0.8f, 0.6f, 0.0f), 0.6f, white),
                ConstantMedium(box(Point(-2.6f, 0.0f, -2.0f), Point(-1.6f, 2.0f, -1.0f), white), 1.2f, Color(0.8f, 0.8f, 0.8f)),
                lamp,
                panel
            )
        )
        val lights: Hittable = HittableList(mutableListOf(lamp, panel))
        fun render(nee: Boolean, samples: Int, seed: Long): FloatArray {
            if (!nee) System.setProperty("rt.nee", "off") else System.clearProperty("rt.nee")
            try {
                GpuSession.open(SceneFlattener.scene(world, lights), setup.totalPixels, GpuChoice(gpu = "0", backend = backend)).use { session ->
                    session.seed = seed
                    session.setCamera(setup)
                    session.traceSliced(GpuSession.MODE_IMAGE, setup, samples, GpuSession.IMAGE, 50.0)
                    return FloatArray(setup.totalPixels * 3).also { session.read(GpuSession.IMAGE, it) }
                }
            } finally {
                System.clearProperty("rt.nee")
            }
        }
        val w = setup.imageWidth
        fun mean(image: FloatArray, x0: Int, y0: Int, size: Int): Double {
            var sum = 0.0
            for (y in y0 until y0 + size) for (x in x0 until x0 + size) for (c in 0..2) sum += image[(y * w + x) * 3 + c]
            return sum / (size * size * 3)
        }
        // Over the pixels that do not see the lamp itself: at its edge, how much of a pixel it
        // covers is noise no shadow ray touches, and a few such pixels outweigh the whole room.
        fun rmse(a: FloatArray, b: FloatArray): Double {
            var sum = 0.0
            var n = 0
            for (p in 0 until setup.totalPixels) {
                if (maxOf(b[p * 3], b[p * 3 + 1], b[p * 3 + 2]) > 5f) continue
                for (c in 0..2) { val d = (a[p * 3 + c] - b[p * 3 + c]).toDouble(); sum += d * d }
                n += 3
            }
            return sqrt(sum / n)
        }

        // The light itself: long renders of each, which must agree region by region.
        val longWith = render(true, 8192, 11L)
        val longWithout = render(false, 8192, 12L)
        for (y0 in 0 until 64 step 16) for (x0 in 0 until 64 step 16) {
            val a = mean(longWith, x0, y0, 16)
            val b = mean(longWithout, x0, y0, 16)
            println("[nee test] $backend region ($x0, $y0): with shadow rays $a, without $b")
            assertTrue(b > 1e-3, "region ($x0, $y0) is black")
            assertTrue(abs(a / b - 1.0) < 0.03, "region ($x0, $y0): $a with shadow rays, $b without ($backend)")
        }
        // The noise: at 32 samples, how far each strays from the long render with shadow rays.
        val shortWith = rmse(render(true, 32, 21L), longWith)
        val shortWithout = rmse(render(false, 32, 22L), longWith)
        println("[nee test] $backend RMSE at 32 spp: with shadow rays $shortWith, without $shortWithout")
        assertTrue(shortWith < 0.8 * shortWithout, "shadow rays leave $shortWith of noise against $shortWithout without ($backend)")
    }
}
