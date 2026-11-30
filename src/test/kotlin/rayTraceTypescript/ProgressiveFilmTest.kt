package rayTraceTypescript

import org.junit.jupiter.api.Assertions.assertEquals
import org.junit.jupiter.api.Assertions.assertTrue
import org.junit.jupiter.api.Test
import rayTraceTypescript.gpu.TurntableSettings

/** A film of the image filling in: samples growing frame by frame, a later start, a cut-short turn. */
class ProgressiveFilmTest {

    @Test
    fun `samples grow by the same factor each frame and then hold`() {
        val film = TurntableSettings(seconds = 15.0, fps = 30, samples = 64, progressive = Triple(1, 1024, 300))
        assertEquals(1, film.samplesAt(0))
        assertEquals(32, film.samplesAt(150))
        assertEquals(1024, film.samplesAt(300))
        assertEquals(1024, film.samplesAt(449))
        for (frame in 1 until 300) assertTrue(film.samplesAt(frame) >= film.samplesAt(frame - 1), "frame $frame")
        // A curve of 2 holds them low for longer: halfway, 1024^(1/4) instead of 1024^(1/2).
        val held = film.copy(progressiveCurve = 2.0)
        assertEquals(6, held.samplesAt(150))
        assertEquals(1024, held.samplesAt(300))
        // Without it, every frame takes the film's samples.
        assertEquals(64, TurntableSettings(samples = 64).samplesAt(200))
    }

    @Test
    fun `a later start turns every frame by as much`() {
        val plain = TurntableSettings(seconds = 15.0, fps = 30)
        val later = plain.copy(start = 48.0)
        // 48 degrees is 60 frames of a 450-frame turn.
        assertEquals(plain.degrees(60), later.degrees(0), 1e-4f)
        assertEquals(plain.degrees(100) + 48f, later.degrees(100), 1e-4f)
        assertEquals(-48f, plain.copy(start = 48.0, reverse = true).degrees(0), 1e-4f)
    }

    @Test
    fun `a film cut short renders only its first frames`() {
        val film = TurntableSettings(seconds = 15.0, fps = 30, until = 330)
        assertEquals(450, film.framesPerTurn)
        assertEquals(330, film.framesRendered)
        assertEquals(450, TurntableSettings(seconds = 15.0, fps = 30, until = 9999).framesRendered)
    }
}
