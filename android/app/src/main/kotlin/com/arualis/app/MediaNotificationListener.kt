package com.arualis.app

import android.content.ComponentName
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.media.MediaMetadata
import android.media.session.MediaController
import android.media.session.MediaSessionManager
import android.media.session.PlaybackState
import android.os.SystemClock
import android.service.notification.NotificationListenerService
import android.util.Log
import java.io.ByteArrayOutputStream
import java.lang.ref.WeakReference

class MediaNotificationListener : NotificationListenerService() {

    companion object {
        private const val TAG = "ArualisMedia"

        @Volatile
        private var instanceRef: WeakReference<MediaNotificationListener>? = null

        @Volatile
        private var activeController: MediaController? = null

        fun refreshNow(context: Context) {
            instanceRef?.get()?.refreshSessions()
        }

        fun sendCommand(context: Context, packageName: String, action: String, positionMs: Long) {
            val ctrl = activeController
            if (action != "raise" && packageName.isNotEmpty() && ctrl?.packageName != packageName) return
            when (action) {
                "play_pause" -> {
                    val state = ctrl?.playbackState?.state
                    if (state == PlaybackState.STATE_PLAYING) {
                        ctrl.transportControls?.pause()
                    } else {
                        ctrl?.transportControls?.play()
                    }
                }
                "next" -> ctrl?.transportControls?.skipToNext()
                "previous" -> ctrl?.transportControls?.skipToPrevious()
                "seek" -> if (positionMs >= 0) ctrl?.transportControls?.seekTo(positionMs)
                "raise" -> {
                    val pkg = packageName.ifEmpty { ctrl?.packageName ?: "" }
                    if (pkg.isNotEmpty()) {
                        try {
                            val launch = context.packageManager.getLaunchIntentForPackage(pkg)
                            if (launch != null) {
                                launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                                context.startActivity(launch)
                            }
                        } catch (e: Exception) {
                            Log.w(TAG, "Failed to raise media app $pkg", e)
                        }
                    }
                }
            }
        }
    }

    private var sessionManager: MediaSessionManager? = null
    private val trackedControllers = mutableListOf<MediaController>()

    private val sessionsListener = MediaSessionManager.OnActiveSessionsChangedListener { controllers ->
        bindControllers(controllers ?: emptyList())
    }

    private val controllerCallback = object : MediaController.Callback() {
        override fun onPlaybackStateChanged(state: PlaybackState?) {
            pushBestController()
        }

        override fun onMetadataChanged(metadata: MediaMetadata?) {
            pushBestController()
        }

        override fun onSessionDestroyed() {
            refreshSessions()
        }
    }

    override fun onListenerConnected() {
        super.onListenerConnected()
        instanceRef = WeakReference(this)
        NativeBridge.nativeOnNotificationListenerState(true)
        sessionManager = getSystemService(Context.MEDIA_SESSION_SERVICE) as? MediaSessionManager
        try {
            val component = ComponentName(this, MediaNotificationListener::class.java)
            sessionManager?.addOnActiveSessionsChangedListener(sessionsListener, component)
            refreshSessions()
        } catch (e: SecurityException) {
            Log.w(TAG, "NotificationListener permission missing", e)
        }
    }

    override fun onListenerDisconnected() {
        super.onListenerDisconnected()
        NativeBridge.nativeOnNotificationListenerState(false)
        clearTrackedControllers()
        activeController = null
        try {
            sessionManager?.removeOnActiveSessionsChangedListener(sessionsListener)
        } catch (_: Exception) {
        }
    }

    private fun refreshSessions() {
        val mgr = sessionManager ?: return
        try {
            val component = ComponentName(this, MediaNotificationListener::class.java)
            val list = mgr.getActiveSessions(component)
            bindControllers(list)
        } catch (e: SecurityException) {
            Log.w(TAG, "Cannot query active media sessions", e)
        }
    }

    private fun clearTrackedControllers() {
        for (c in trackedControllers) {
            try {
                c.unregisterCallback(controllerCallback)
            } catch (_: Exception) {
            }
        }
        trackedControllers.clear()
    }

    private fun bindControllers(controllers: List<MediaController>) {
        clearTrackedControllers()
        for (c in controllers) {
            if (c.packageName == packageName) continue
            try {
                c.registerCallback(controllerCallback)
                trackedControllers.add(c)
            } catch (_: Exception) {
            }
        }
        pushBestController()
    }

    private fun pushBestController() {
        // The list can be reordered and controllers recreated on pause.
        val chosen = trackedControllers.firstOrNull {
            it.playbackState?.state == PlaybackState.STATE_PLAYING
        } ?: trackedControllers.firstOrNull {
            it.sessionToken == activeController?.sessionToken &&
                it.playbackState?.state == PlaybackState.STATE_PAUSED
        } ?: trackedControllers.firstOrNull {
            it.playbackState?.state == PlaybackState.STATE_PAUSED && it.metadata != null
        } ?: trackedControllers.firstOrNull { it.metadata != null }

        activeController = chosen
        if (chosen == null) {
            NativeBridge.nativeOnMediaSessionCleared()
            return
        }

        val meta = chosen.metadata
        val state = chosen.playbackState
        val title = meta?.getString(MediaMetadata.METADATA_KEY_TITLE)
            ?: meta?.getString(MediaMetadata.METADATA_KEY_DISPLAY_TITLE)
            ?: ""
        val artist = meta?.getString(MediaMetadata.METADATA_KEY_ARTIST)
            ?: meta?.getString(MediaMetadata.METADATA_KEY_ALBUM_ARTIST)
            ?: ""
        val album = meta?.getString(MediaMetadata.METADATA_KEY_ALBUM) ?: ""

        if (title.isBlank() && artist.isBlank()) {
            return
        }

        val durationMs = meta?.getLong(MediaMetadata.METADATA_KEY_DURATION) ?: 0L
        val lengthSec = if (durationMs > 0L) durationMs / 1000.0 else 0.0
        val isPlaying = state?.state == PlaybackState.STATE_PLAYING
        val speed = state?.playbackSpeed?.toDouble()?.takeIf { it > 0.0 } ?: 1.0
        val rawPosMs = state?.position ?: 0L
        val lastUpdate = state?.lastPositionUpdateTime ?: 0L
        val extrapolatedPosMs = if (isPlaying && lastUpdate > 0L) {
            val elapsedMs = (SystemClock.elapsedRealtime() - lastUpdate).coerceAtLeast(0L)
            rawPosMs + (elapsedMs * speed).toLong()
        } else {
            rawPosMs
        }
        val clampedPosMs = if (durationMs > 0L) {
            extrapolatedPosMs.coerceIn(0L, durationMs)
        } else {
            extrapolatedPosMs.coerceAtLeast(0L)
        }
        val posSec = clampedPosMs / 1000.0

        val pkg = chosen.packageName ?: ""
        val playerName = try {
            val ai = packageManager.getApplicationInfo(pkg, 0)
            packageManager.getApplicationLabel(ai).toString()
        } catch (_: Exception) {
            pkg
        }

        val trackId = meta?.getString(MediaMetadata.METADATA_KEY_MEDIA_ID)
            ?: "$pkg|$title|$artist"

        val artBmp = meta?.getBitmap(MediaMetadata.METADATA_KEY_ALBUM_ART)
            ?: meta?.getBitmap(MediaMetadata.METADATA_KEY_ART)
            ?: meta?.getBitmap(MediaMetadata.METADATA_KEY_DISPLAY_ICON)
        var artBytes = artBmp?.let { encodeThumbnailJpeg(it) }
        var artUrl = ""

        if (artBytes == null) {
            val rawUri = meta?.getString(MediaMetadata.METADATA_KEY_ALBUM_ART_URI)
                ?: meta?.getString(MediaMetadata.METADATA_KEY_ART_URI)
                ?: meta?.getString(MediaMetadata.METADATA_KEY_DISPLAY_ICON_URI)
                ?: ""
            if (rawUri.startsWith("http://") || rawUri.startsWith("https://")) {
                artUrl = rawUri
            } else if (rawUri.startsWith("content://") || rawUri.startsWith("file://")) {
                artBytes = readUriBytes(rawUri)
            }
        }

        NativeBridge.nativeOnMediaSessionUpdate(
            packageName = pkg,
            playerName = playerName,
            trackId = trackId,
            isPlaying = isPlaying,
            title = title,
            artist = artist,
            album = album,
            lengthSec = lengthSec,
            positionSec = posSec,
            playbackRate = speed,
            artUrl = artUrl,
            artBytes = artBytes
        )
    }

    private fun readUriBytes(uriStr: String): ByteArray? {
        return try {
            val uri = android.net.Uri.parse(uriStr)
            contentResolver.openInputStream(uri)?.use { it.readBytes() }
                ?.takeIf { it.isNotEmpty() && it.size <= 8 * 1024 * 1024 }
        } catch (_: Exception) {
            null
        }
    }

    private fun encodeThumbnailJpeg(src: Bitmap): ByteArray? {
        return try {
            val maxDim = 512
            val bmp = if (src.width > maxDim || src.height > maxDim) {
                val scale = maxDim.toFloat() / maxOf(src.width, src.height).toFloat()
                Bitmap.createScaledBitmap(
                    src,
                    (src.width * scale).toInt().coerceAtLeast(1),
                    (src.height * scale).toInt().coerceAtLeast(1),
                    true
                )
            } else {
                src
            }
            val baos = ByteArrayOutputStream()
            bmp.compress(Bitmap.CompressFormat.JPEG, 86, baos)
            if (bmp !== src) bmp.recycle()
            baos.toByteArray()
        } catch (_: Exception) {
            null
        }
    }
}
