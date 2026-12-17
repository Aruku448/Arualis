package com.arualis.app

object NativeBridge {
    external fun nativeOnFilesPicked(paths: Array<String>)

    external fun nativeOnMediaSessionUpdate(
        packageName: String,
        playerName: String,
        trackId: String,
        isPlaying: Boolean,
        title: String,
        artist: String,
        album: String,
        lengthSec: Double,
        positionSec: Double,
        playbackRate: Double,
        artUrl: String,
        artBytes: ByteArray?
    )

    external fun nativeOnMediaSessionCleared()

    external fun nativeOnNotificationListenerState(enabled: Boolean)

    external fun nativeOnPermissionsState(recordAudio: Boolean, readAudio: Boolean)

    external fun nativeOnCaptureStateChanged(running: Boolean, sampleRate: Int)

    external fun nativeOnAudioDeviceChanged(deviceKey: String)

    external fun nativeOnWindowInsets(left: Int, top: Int, right: Int, bottom: Int)

    external fun nativeOnLocalMediaAction(action: String)

    external fun nativeOnLocaleEnv(utcOffsetMinutes: Int, tzId: String, localeTag: String)

    external fun nativePushLoopbackPcm(samples: FloatArray, count: Int, sampleRate: Int)
}
