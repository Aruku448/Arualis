package com.arualis.app

import android.media.audiofx.Visualizer
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Zero-popup global audio output capture via Android's `Visualizer(0)` (AudioFlinger global output mix).
 * Requires only the one-time `RECORD_AUDIO` permission — NO recurring MediaProjection screen-capture
 * confirmation dialog and NO foreground service notification!
 */
class GlobalVisualizerCapture {

    companion object {
        private const val TAG = "ArualisVis"
    }

    private var visualizer: Visualizer? = null
    private val running = AtomicBoolean(false)

    fun start(): Boolean {
        stop()
        return try {
            val vis = Visualizer(0)
            val range = Visualizer.getCaptureSizeRange()
            val capSize = range[1].coerceAtMost(1024)
            vis.captureSize = capSize
            // Visualizer.getSamplingRate() returns milliHertz (e.g., 48_000_000 for 48 kHz)
            val sampleRateHz = (vis.samplingRate / 1000).coerceIn(8000, 192000)
            val maxRate = Visualizer.getMaxCaptureRate()

            val stereoBuf = FloatArray(capSize * 2)
            vis.setDataCaptureListener(
                object : Visualizer.OnDataCaptureListener {
                    override fun onWaveFormDataCapture(
                        v: Visualizer?,
                        waveform: ByteArray?,
                        samplingRate: Int
                    ) {
                        if (!running.get() || waveform == null || waveform.isEmpty()) return
                        val sr = (samplingRate / 1000).coerceIn(8000, 192000)
                        val n = waveform.size.coerceAtMost(capSize)
                        val out = if (n * 2 == stereoBuf.size) stereoBuf else FloatArray(n * 2)
                        for (i in 0 until n) {
                            // Android Visualizer waveform is unsigned 8-bit centered at 128
                            val s = ((waveform[i].toInt() and 0xFF) - 128) / 128.0f
                            out[i * 2] = s
                            out[i * 2 + 1] = s
                        }
                        NativeBridge.nativePushLoopbackPcm(out, n * 2, sr)
                    }

                    override fun onFftDataCapture(
                        v: Visualizer?,
                        fft: ByteArray?,
                        samplingRate: Int
                    ) {
                        // Unused: Rust PrismatonDsp computes constant-Q resonator bank directly from PCM
                    }
                },
                maxRate,
                true,
                false
            )
            vis.enabled = true
            visualizer = vis
            running.set(true)
            NativeBridge.nativeOnCaptureStateChanged(true, sampleRateHz)
            Log.i(TAG, "Global Visualizer(0) started (size=$capSize, rate=${sampleRateHz}Hz)")
            true
        } catch (e: Exception) {
            Log.w(TAG, "Global Visualizer(0) unavailable on this ROM: ${e.message}")
            stop()
            false
        }
    }

    fun stop() {
        if (running.getAndSet(false)) {
            NativeBridge.nativeOnCaptureStateChanged(false, 48000)
        }
        try {
            visualizer?.enabled = false
        } catch (_: Exception) {
        }
        try {
            visualizer?.release()
        } catch (_: Exception) {
        }
        visualizer = null
    }
}
