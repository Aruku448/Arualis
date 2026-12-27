package com.arualis.app

import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.drawable.Icon
import android.media.MediaMetadata
import android.media.session.MediaSession
import android.media.session.PlaybackState
import android.os.Build
import android.os.IBinder

/**
 * Lightweight foreground mediaPlayback service + MediaSession for Arualis's local audio engine.
 * Keeps local lossless playback alive with screen off and exposes lock-screen / Bluetooth AVRCP
 * transport controls (Play / Pause / Next / Previous) back into Rust.
 */
class LocalPlaybackService : Service() {

    companion object {
        const val ACTION_UPDATE = "com.arualis.app.LOCAL_UPDATE"
        const val ACTION_STOP = "com.arualis.app.LOCAL_STOP"
        const val ACTION_MEDIA_CMD = "com.arualis.app.LOCAL_MEDIA_CMD"
        const val EXTRA_PLAYING = "playing"
        const val EXTRA_TITLE = "title"
        const val EXTRA_ARTIST = "artist"
        const val EXTRA_CMD = "cmd"

        private const val CHANNEL_ID = "arualis_local_playback"
        private const val NOTIF_ID = 2002
    }

    private var mediaSession: MediaSession? = null
    private var isForeground = false
    private var curPlaying = false
    private var curTitle = "Arualis"
    private var curArtist = "本地无损播放"

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
        val session = MediaSession(this, "ArualisLocal")
        session.setCallback(object : MediaSession.Callback() {
            override fun onPlay() {
                NativeBridge.nativeOnLocalMediaAction("play")
            }

            override fun onPause() {
                NativeBridge.nativeOnLocalMediaAction("pause")
            }

            override fun onSkipToNext() {
                NativeBridge.nativeOnLocalMediaAction("next")
            }

            override fun onSkipToPrevious() {
                NativeBridge.nativeOnLocalMediaAction("prev")
            }

            override fun onStop() {
                NativeBridge.nativeOnLocalMediaAction("stop")
                stopSelfClean()
            }
        })
        session.isActive = true
        mediaSession = session
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopSelfClean()
                return START_NOT_STICKY
            }
            ACTION_MEDIA_CMD -> {
                val cmd = intent.getStringExtra(EXTRA_CMD) ?: ""
                if (cmd.isNotEmpty()) {
                    NativeBridge.nativeOnLocalMediaAction(cmd)
                }
                return START_STICKY
            }
            ACTION_UPDATE -> {
                curPlaying = intent.getBooleanExtra(EXTRA_PLAYING, false)
                curTitle = intent.getStringExtra(EXTRA_TITLE)?.takeIf { it.isNotBlank() } ?: "Arualis"
                curArtist = intent.getStringExtra(EXTRA_ARTIST)?.takeIf { it.isNotBlank() } ?: "本地音频"
                updateSessionAndNotification()
            }
        }
        return START_STICKY
    }

    override fun onDestroy() {
        mediaSession?.isActive = false
        mediaSession?.release()
        mediaSession = null
        super.onDestroy()
    }

    private fun stopSelfClean() {
        if (isForeground) {
            stopForeground(STOP_FOREGROUND_REMOVE)
            isForeground = false
        }
        stopSelf()
    }

    private fun updateSessionAndNotification() {
        val session = mediaSession ?: return
        val metadata = MediaMetadata.Builder()
            .putString(MediaMetadata.METADATA_KEY_TITLE, curTitle)
            .putString(MediaMetadata.METADATA_KEY_ARTIST, curArtist)
            .build()
        session.setMetadata(metadata)

        val actions = PlaybackState.ACTION_PLAY or
            PlaybackState.ACTION_PAUSE or
            PlaybackState.ACTION_PLAY_PAUSE or
            PlaybackState.ACTION_SKIP_TO_NEXT or
            PlaybackState.ACTION_SKIP_TO_PREVIOUS or
            PlaybackState.ACTION_STOP
        val state = PlaybackState.Builder()
            .setActions(actions)
            .setState(
                if (curPlaying) PlaybackState.STATE_PLAYING else PlaybackState.STATE_PAUSED,
                PlaybackState.PLAYBACK_POSITION_UNKNOWN,
                if (curPlaying) 1.0f else 0.0f
            )
            .build()
        session.setPlaybackState(state)

        val notif = buildNotification(session)
        if (!isForeground) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                startForeground(NOTIF_ID, notif, ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK)
            } else {
                startForeground(NOTIF_ID, notif)
            }
            isForeground = true
        } else {
            val nm = getSystemService(NotificationManager::class.java)
            nm?.notify(NOTIF_ID, notif)
        }
    }

    private fun buildNotification(session: MediaSession): Notification {
        val openIntent = Intent(this, MainActivity::class.java).apply {
            flags = Intent.FLAG_ACTIVITY_SINGLE_TOP or Intent.FLAG_ACTIVITY_CLEAR_TOP
        }
        val contentPi = PendingIntent.getActivity(
            this,
            0,
            openIntent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )

        val prevAction = Notification.Action.Builder(
            Icon.createWithResource(this, android.R.drawable.ic_media_previous),
            "上一首",
            cmdPendingIntent("prev", 1)
        ).build()
        val playPauseAction = Notification.Action.Builder(
            Icon.createWithResource(
                this,
                if (curPlaying) android.R.drawable.ic_media_pause else android.R.drawable.ic_media_play
            ),
            if (curPlaying) "暂停" else "播放",
            cmdPendingIntent("toggle", 2)
        ).build()
        val nextAction = Notification.Action.Builder(
            Icon.createWithResource(this, android.R.drawable.ic_media_next),
            "下一首",
            cmdPendingIntent("next", 3)
        ).build()

        return Notification.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_media_play)
            .setContentTitle(curTitle)
            .setContentText(curArtist)
            .setContentIntent(contentPi)
            .setOngoing(curPlaying)
            .setVisibility(Notification.VISIBILITY_PUBLIC)
            .addAction(prevAction)
            .addAction(playPauseAction)
            .addAction(nextAction)
            .setStyle(
                Notification.MediaStyle()
                    .setMediaSession(session.sessionToken)
                    .setShowActionsInCompactView(0, 1, 2)
            )
            .build()
    }

    private fun cmdPendingIntent(cmd: String, reqCode: Int): PendingIntent {
        val intent = Intent(this, LocalPlaybackService::class.java).apply {
            action = ACTION_MEDIA_CMD
            putExtra(EXTRA_CMD, cmd)
        }
        return PendingIntent.getService(
            this,
            reqCode,
            intent,
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        )
    }

    private fun ensureChannel() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val nm = getSystemService(NotificationManager::class.java) ?: return
            if (nm.getNotificationChannel(CHANNEL_ID) == null) {
                val ch = NotificationChannel(
                    CHANNEL_ID,
                    "Arualis 本地播放控制",
                    NotificationManager.IMPORTANCE_LOW
                ).apply {
                    description = "锁屏与蓝牙耳机媒体控制，保持本地无损音乐后台播放"
                    setShowBadge(false)
                }
                nm.createNotificationChannel(ch)
            }
        }
    }
}
