package com.arualis.app

import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.os.Process
import android.util.Log
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Zero-popup ambient microphone capture (`AudioRecord` MIC).
 * Ideal for speaker playback / desk visualizer setup — bypasses all Bluetooth, USB DAC,
 * and third-party `allowAudioPlaybackCapture="false"` restrictions.
 */
class MicAudioCapture {

    companion object {
        private const val TAG = "ArualisMic"
        private const val SAMPLE_RATE = 48000
    }

    private var recorder: AudioRecord? = null
    private var thread: Thread? = null
    private val running = AtomicBoolean(false)

    fun start(): Boolean {
        stop()
        val minBuf = AudioRecord.getMinBufferSize(
            SAMPLE_RATE,
            AudioFormat.CHANNEL_IN_MONO,
            AudioFormat.ENCODING_PCM_FLOAT
        ).coerceAtLeast(2048)

        val rec = try {
            AudioRecord.Builder()
                .setAudioSource(MediaRecorder.AudioSource.UNPROCESSED)
                .setAudioFormat(
                    AudioFormat.Builder()
                        .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                        .setSampleRate(SAMPLE_RATE)
                        .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                        .build()
                )
                .setBufferSizeInBytes(minBuf * 2)
                .build()
        } catch (_: Exception) {
            try {
                AudioRecord.Builder()
                    .setAudioSource(MediaRecorder.AudioSource.MIC)
                    .setAudioFormat(
                        AudioFormat.Builder()
                            .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                            .setSampleRate(SAMPLE_RATE)
                            .setChannelMask(AudioFormat.CHANNEL_IN_MONO)
                            .build()
                    )
                    .setBufferSizeInBytes(minBuf * 2)
                    .build()
            } catch (e: Exception) {
                Log.e(TAG, "Failed to create mic AudioRecord", e)
                return false
            }
        }

        if (rec.state != AudioRecord.STATE_INITIALIZED) {
            rec.release()
            return false
        }

        recorder = rec
        running.set(true)
        rec.startRecording()
        NativeBridge.nativeOnCaptureStateChanged(true, SAMPLE_RATE)

        thread = Thread({
            Process.setThreadPriority(Process.THREAD_PRIORITY_AUDIO)
            val mono = FloatArray(512)
            val stereo = FloatArray(1024)
            while (running.get()) {
                val read = rec.read(mono, 0, mono.size, AudioRecord.READ_BLOCKING)
                if (read > 0) {
                    for (i in 0 until read) {
                        val s = mono[i]
                        stereo[i * 2] = s
                        stereo[i * 2 + 1] = s
                    }
                    NativeBridge.nativePushLoopbackPcm(stereo, read * 2, SAMPLE_RATE)
                } else if (read < 0) {
                    Log.w(TAG, "Mic read error: $read")
                    break
                }
            }
        }, "arualis-mic-capture").apply { start() }
        Log.i(TAG, "Ambient mic capture started (${SAMPLE_RATE}Hz)")
        return true
    }

    fun stop() {
        if (running.getAndSet(false)) {
            NativeBridge.nativeOnCaptureStateChanged(false, SAMPLE_RATE)
        }
        try {
            recorder?.stop()
        } catch (_: Exception) {
        }
        try {
            thread?.join(400)
        } catch (_: Exception) {
        }
        thread = null
        try {
            recorder?.release()
        } catch (_: Exception) {
        }
        recorder = null
    }
}
