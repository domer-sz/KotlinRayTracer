package rayTraceTypescript.gpu

import rayTraceTypescript.render.CameraSetup
import rayTraceTypescript.render.ImageDenoiser
import rayTraceTypescript.render.VideoEncoder
import java.nio.file.Path
import java.util.concurrent.Executors
import java.util.concurrent.Future

/**
 * What a turntable film is made of, with StlViewer's defaults: one turn of [seconds] at [fps]
 * frames a second, played [turns] times, [samples] per pixel each frame.
 */
data class TurntableSettings(
    val seconds: Double = 15.0,
    val turns: Int = 1,
    val fps: Int = 30,
    val samples: Int = 64,
    /** Clockwise seen from above instead of counter-clockwise. */
    val reverse: Boolean = false,
    /** The smaller file (about 0.085 bits per pixel and frame) rather than the best (0.15). */
    val compact: Boolean = true,
    /**
     * How far one "turn" goes, in degrees: 360, or less for a figure that looks the same turned
     * by less - a round brilliant, eight-fold, by 45 - which then loops as seamlessly and slower.
     */
    val sweep: Double = 360.0,
    /**
     * Swing instead of turn: from 0 out to [sweep], easing in and out (half a cosine), the last
     * frame at [sweep] itself - the outward half of a swing there and back, whose return is these
     * frames played backwards (ffmpeg's reverse filter), so only half of it is traced.
     */
    val swing: Boolean = false,
    /**
     * The turning glass's dispersion scale from the first number to the second and back over a
     * turn (half a cosine each way, so the film loops); in a swing from the first to the second,
     * whose reversed return brings it back. Null leaves the material as it is.
     */
    val dispersion: Pair<Float, Float>? = null,
    /**
     * Samples that grow frame by frame instead of [samples]: from the first number to the second,
     * by the same factor each frame, over the third number's frames, then the second - a film of
     * the image filling in as it turns. Null keeps [samples] throughout.
     */
    val progressive: Triple<Int, Int, Int>? = null,
    /**
     * How the samples' growth is spread over [progressive]'s frames: at a fraction t of the way
     * they stand at from (to / from)^(t^curve) - 1 even, more holding them low for longer.
     */
    val progressiveCurve: Double = 1.0,
    /** Where the turn starts, in degrees: frame 0 stands where frame start / step would stand. */
    val start: Double = 0.0,
    /** Only the turn's first frames, this many, for a film cut short; null renders them all. */
    val until: Int? = null
) {
    /** The samples per pixel [frame] is traced with: [samples], or [progressive]'s at that frame. */
    fun samplesAt(frame: Int): Int {
        val (from, to, over) = progressive ?: return samples
        if (frame >= over) return to
        val t = Math.pow(frame.toDouble() / maxOf(1, over), progressiveCurve)
        return maxOf(1, Math.round(from * Math.pow(to.toDouble() / from, t)).toInt())
    }

    /** Frames traced: the whole turn, or the first [until] of it. */
    val framesRendered: Int get() = until?.coerceIn(1, framesPerTurn) ?: framesPerTurn

    /** The dispersion scale at [frame] ([dispersion]); null without one. */
    fun dispersionScale(frame: Int): Float? {
        val (from, to) = dispersion ?: return null
        val t = if (swing) frame.toDouble() / (framesPerTurn - 1) else 2.0 * frame / framesPerTurn
        return (from + (to - from) * (1.0 - kotlin.math.cos(Math.PI * t)) / 2.0).toFloat()
    }

    /** Frames of one turn; the turns after the first are copies of it. */
    val framesPerTurn: Int get() = maxOf(2, Math.round(seconds * fps).toInt())

    /**
     * How far the figure has turned at [frame], in degrees: a full turn over the frames, the last
     * frame one step short of the first, so the turn loops without a doubled frame.
     */
    fun degrees(frame: Int): Float {
        val signed = if (reverse) -sweep else sweep
        val offset = if (reverse) -start else start
        if (swing) return (offset + signed * (1.0 - kotlin.math.cos(Math.PI * frame / (framesPerTurn - 1))) / 2.0).toFloat()
        return (offset + signed * frame / framesPerTurn).toFloat()
    }

    companion object {
        /** Settings from -Drt.turntable.seconds / .turns / .fps / .reverse / .quality / .degrees / .swing / .dispersion / .progressive / .start / .until and -Drt.samples. */
        fun fromProperties(defaultSamples: Int): TurntableSettings {
            fun prop(name: String) = System.getProperty("rt.turntable.$name")
            return TurntableSettings(
                seconds = prop("seconds")?.toDoubleOrNull()?.coerceIn(1.0, 60.0) ?: 15.0,
                turns = prop("turns")?.toIntOrNull()?.coerceIn(1, 10) ?: 1,
                fps = prop("fps")?.toIntOrNull()?.coerceIn(1, 120) ?: 30,
                samples = System.getProperty("rt.samples")?.toIntOrNull() ?: defaultSamples,
                reverse = prop("reverse")?.let { it != "false" && it != "off" } ?: false,
                compact = prop("quality") != "max",
                sweep = prop("degrees")?.toDoubleOrNull()?.takeIf { it > 0.0 }?.coerceAtMost(360.0) ?: 360.0,
                swing = prop("swing")?.let { it != "false" && it != "off" } ?: false,
                dispersion = prop("dispersion")?.let { setting ->
                    val n = setting.split(',').mapNotNull { it.trim().toFloatOrNull() }
                    require(n.size == 2 && n.all { it >= 0f }) { "-Drt.turntable.dispersion=$setting: expected from,to (scales of 0 or more)" }
                    n[0] to n[1]
                },
                // -Drt.turntable.progressive=from,to,seconds[,curve]: samples growing from `from` to
                // `to` over that long, held low for longer by a curve above 1.
                progressive = prop("progressive")?.let { setting ->
                    val n = setting.split(',').map { it.trim() }
                    val from = n.getOrNull(0)?.toIntOrNull(); val to = n.getOrNull(1)?.toIntOrNull()
                    val over = n.getOrNull(2)?.toDoubleOrNull()
                    require(n.size in 3..4 && from != null && to != null && over != null && from >= 1 && to >= from && over > 0.0) {
                        "-Drt.turntable.progressive=$setting: expected from,to,seconds[,curve] (samples from >= 1, to >= from)"
                    }
                    Triple(from, to, Math.round(over * (prop("fps")?.toIntOrNull()?.coerceIn(1, 120) ?: 30)).toInt())
                },
                progressiveCurve = prop("progressive")?.split(',')?.getOrNull(3)?.trim()?.toDoubleOrNull()?.takeIf { it > 0.0 } ?: 1.0,
                start = prop("start")?.toDoubleOrNull() ?: 0.0,
                // -Drt.turntable.until=<seconds>: only the turn's first so many seconds.
                until = prop("until")?.toDoubleOrNull()?.takeIf { it > 0.0 }?.let {
                    Math.round(it * (prop("fps")?.toIntOrNull()?.coerceIn(1, 120) ?: 30)).toInt()
                }
            )
        }
    }
}

/** How a film is getting on: [done] of [total] frames written after [elapsedNanos]. */
fun interface FilmProgress {
    fun report(done: Int, total: Int, elapsedNanos: Long)
}

/**
 * Where a film's frames spend their time, on average: the render thread readies the scene, traces
 * the image and the guides, then waits until the worker has the frame before in the film; the
 * worker denoises and encodes. A wait above zero means the worker sets the pace.
 */
internal class FrameTiming {
    private var frames = 0
    private var scene = 0L
    private var trace = 0L
    private var guides = 0L
    private var wait = 0L
    private val workerFrames = java.util.concurrent.atomic.AtomicInteger()
    private val denoise = java.util.concurrent.atomic.AtomicLong()
    private val encode = java.util.concurrent.atomic.AtomicLong()

    fun renderThread(sceneNs: Long, traceNs: Long, guidesNs: Long, waitNs: Long) {
        frames++
        scene += sceneNs
        trace += traceNs
        guides += guidesNs
        wait += waitNs
    }

    fun worker(denoiseNs: Long, encodeNs: Long) {
        workerFrames.incrementAndGet()
        denoise.addAndGet(denoiseNs)
        encode.addAndGet(encodeNs)
    }

    fun summary(): String {
        fun ms(total: Long, count: Int) = if (count == 0) 0 else total / count / 1_000_000
        val w = workerFrames.get()
        return "a frame on average: scene ${ms(scene, frames)} ms, trace ${ms(trace, frames)} ms, guides ${ms(guides, frames)} ms, " +
            "waiting for the frame before ${ms(wait, frames)} ms; beside it, denoising ${ms(denoise.get(), w)} ms and encoding ${ms(encode.get(), w)} ms"
    }
}

/**
 * Renders a turntable film frame by frame on the GPU and hands the frames to ffmpeg.
 *
 * Each frame is traced in slices of about [SLICE_MS] (well inside the display driver's two
 * second watchdog even when a hot card drops its clock), followed by the denoiser's guides; then
 * a worker denoises it and writes it to the film while the GPU already traces the next frame.
 * Only one frame waits at a time, which keeps the
 * order and the memory bounded. Every frame gets its own seed.
 */
object TurntableFilm {
    /** Samples for each frame's denoiser guides: they only see the first hit. */
    const val GUIDE_SAMPLES = 32
    /** Length each launch is aimed at; StlViewer settled on 100 ms after two driver resets. */
    const val SLICE_MS = 100.0
    /**
     * Frames from the end of the turn denoised, and thrown away, before frame 0 when the denoiser
     * is temporal: frame 0 then starts with the history the last frame ends with, so the film
     * does not jump where it loops - in its copied turns, and in a Reel played round and round.
     */
    const val PRIMING_FRAMES = 8

    /**
     * Renders the film into [output]. [sessionFor] readies the GPU for a frame - the figure turned
     * to that frame's angle - and returns the session to trace it in. Returns false, writing
     * nothing, when [cancelled] says so between frames; a failure throws and writes nothing either.
     *
     * [turn] is how the placed meshes ([rayTraceTypescript.gpu.PlacedMesh.turning]) turn from one
     * frame to the next, when only they turn. With it, a temporal denoiser gets the flow guide and
     * carries each frame into the next; without it, or with a session that cannot trace the flow,
     * every frame is denoised alone.
     */
    fun render(
        setup: CameraSetup,
        settings: TurntableSettings,
        denoiser: ImageDenoiser?,
        output: Path,
        sessionFor: (frame: Int) -> GpuSession,
        cancelled: () -> Boolean = { false },
        progress: FilmProgress = FilmProgress { _, _, _ -> },
        turn: FrameTurn? = null
    ): Boolean {
        val width = setup.imageWidth
        val height = setup.imageHeight
        // A denoiser that enlarges twice is handed frames traced at half the width and height.
        val traced = if (denoiser?.upscale == 2) setup.halved() else setup
        // A film cut short (until) is not a whole turn, so it cannot be copied into more.
        require(settings.until == null || settings.turns == 1) { "a film cut short (-Drt.turntable.until) has one turn, not ${settings.turns}" }
        val turnFrames = settings.framesPerTurn
        val frames = settings.framesRendered
        val encoder = VideoEncoder.start(
            output, width, height, settings.fps,
            VideoEncoder.bitrate(width, height, settings.fps, settings.compact)
        )
        val worker = Executors.newSingleThreadExecutor { Thread(it, "film-denoise").apply { isDaemon = true } }
        var pending: Future<*>? = null
        var finished = false
        val start = System.nanoTime()
        // Where a frame's time goes: on this thread, and on the worker beside it.
        val timing = FrameTiming()
        try {
            var baseSeed: Long? = null
            val temporal = denoiser?.temporal == true && turn != null
            // With a temporal denoiser, the last frames of the turn first, to give frame 0 a history.
            val priming = if (temporal) (turnFrames - minOf(PRIMING_FRAMES, turnFrames - 1) until turnFrames).toList() else emptyList()
            val order = priming + (0 until frames)
            for ((step, frame) in order.withIndex()) {
                if (cancelled()) break
                val primingStep = step < priming.size
                val sceneStart = System.nanoTime()
                val session = sessionFor(frame)
                // Frame to frame, only in step: a session that cannot trace the flow gets no history.
                val flowing = temporal && session.tracesFlow
                session.setTurn(if (flowing) turn else null)
                val traceStart = System.nanoTime()
                val seed = baseSeed ?: session.seed.also { baseSeed = it }
                session.seed = seed + frame
                session.setCamera(traced)
                session.traceSliced(GpuSession.MODE_IMAGE, traced, settings.samplesAt(frame), GpuSession.IMAGE, SLICE_MS)
                val image = FloatArray(traced.totalPixels * 3).also { session.read(GpuSession.IMAGE, it) }
                val guideStart = System.nanoTime()
                val guides = denoiser?.let {
                    GpuRenderer.renderGuides(session, traced, minOf(settings.samplesAt(frame), GUIDE_SAMPLES), SLICE_MS)
                }
                val flow = if (flowing) FloatArray(traced.totalPixels * 3).also { session.read(GpuSession.FLOW, it) } else null
                val waitStart = System.nanoTime()
                // The frame before must be in the film before this one goes after it.
                pending?.get()
                timing.renderThread(traceStart - sceneStart, guideStart - traceStart, waitStart - guideStart, System.nanoTime() - waitStart)
                if (!primingStep && frame > 0) progress.report(frame, frames, System.nanoTime() - start)
                pending = worker.submit {
                    val denoiseStart = System.nanoTime()
                    val clean = when {
                        denoiser == null || guides == null -> image
                        flow != null -> denoiser.denoiseNext(
                            traced.imageWidth, traced.imageHeight, image, guides.first, guides.second, flow, continuing = step > 0
                        )
                        else -> denoiser.denoise(traced.imageWidth, traced.imageHeight, image, guides.first, guides.second)
                    }
                    val encodeStart = System.nanoTime()
                    // A priming frame only builds the history.
                    if (!primingStep) encoder.write(clean)
                    timing.worker(encodeStart - denoiseStart, System.nanoTime() - encodeStart)
                }
            }
            pending?.get()
            if (cancelled()) return false
            progress.report(frames, frames, System.nanoTime() - start)
            encoder.finish(settings.turns)
            System.err.println("\n[film] ${timing.summary()}")
            finished = true
            return true
        } finally {
            worker.shutdownNow()
            if (!finished) encoder.abort()
        }
    }
}
