package com.arualis.app

import android.Manifest
import android.app.Activity
import android.content.ComponentName
import android.content.ContentUris
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioManager
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.provider.MediaStore
import android.provider.OpenableColumns
import android.provider.Settings
import android.util.Log
import android.view.WindowManager
import android.widget.Toast
import androidx.core.app.ActivityCompat
import androidx.core.content.ContextCompat
import androidx.core.view.ViewCompat
import androidx.core.view.WindowCompat
import androidx.core.view.WindowInsetsCompat
import androidx.core.view.WindowInsetsControllerCompat
import com.google.androidgamesdk.GameActivity
import java.io.File
import java.io.FileOutputStream
import java.util.concurrent.Executors

class MainActivity : GameActivity() {

    companion object {
        private const val TAG = "ArualisMain"
        private const val REQ_PICK_AUDIO = 1001
        private const val REQ_RECORD_AUDIO = 1002
        private const val REQ_MEDIA_PROJECTION = 1003
        private const val REQ_READ_AUDIO = 1004

        init {
            System.loadLibrary("arualis")
        }
    }

    private val ioExecutor = Executors.newSingleThreadExecutor()
    private val globalVisualizer = GlobalVisualizerCapture()
    private val micCapture = MicAudioCapture()
    @Volatile
    private var captureMode = 0 // 0 = GlobalMix Visualizer(0), 1 = Ambient Mic, 2 = MediaProjection
    @Volatile
    private var captureWanted = false
    private var pendingCaptureAfterPermission = false
    private var pendingScanAfterPermission = false
    private var audioDeviceCallback: AudioDeviceCallback? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        applyImmersiveMode()
        registerWindowInsetsWatcher()
        reportLocaleEnv()
        syncNotificationListenerPermission()
        registerAudioDeviceWatcher()
    }

    private fun reportLocaleEnv() {
        val tz = java.util.TimeZone.getDefault()
        val offMin = tz.getOffset(System.currentTimeMillis()) / 60000
        val loc = java.util.Locale.getDefault().toLanguageTag()
        NativeBridge.nativeOnLocaleEnv(offMin, tz.id ?: "", loc)
    }

    private fun registerWindowInsetsWatcher() {
        ViewCompat.setOnApplyWindowInsetsListener(window.decorView) { view, insets ->
            val safe = insets.getInsetsIgnoringVisibility(
                WindowInsetsCompat.Type.displayCutout() or WindowInsetsCompat.Type.systemBars()
            )
            NativeBridge.nativeOnWindowInsets(safe.left, safe.top, safe.right, safe.bottom)
            ViewCompat.onApplyWindowInsets(view, insets)
        }
        ViewCompat.requestApplyInsets(window.decorView)
    }

    override fun onResume() {
        super.onResume()
        applyImmersiveMode()
        syncNotificationListenerPermission()
    }

    override fun onWindowFocusChanged(hasFocus: Boolean) {
        super.onWindowFocusChanged(hasFocus)
        if (hasFocus) {
            applyImmersiveMode()
        }
    }

    private fun applyImmersiveMode() {
        WindowCompat.setDecorFitsSystemWindows(window, false)
        val controller = WindowInsetsControllerCompat(window, window.decorView)
        controller.hide(WindowInsetsCompat.Type.systemBars())
        controller.systemBarsBehavior =
            WindowInsetsControllerCompat.BEHAVIOR_SHOW_TRANSIENT_BARS_BY_SWIPE
    }

    private fun isNotificationListenerEnabled(): Boolean {
        val cn = ComponentName(this, MediaNotificationListener::class.java)
        val flat = Settings.Secure.getString(contentResolver, "enabled_notification_listeners")
        return flat != null && flat.contains(cn.flattenToString())
    }

    private fun syncNotificationListenerPermission() {
        val enabled = isNotificationListenerEnabled()
        NativeBridge.nativeOnNotificationListenerState(enabled)
        if (enabled) {
            MediaNotificationListener.refreshNow(this)
        }
        syncRuntimePermissionsState()
    }

    private fun syncRuntimePermissionsState() {
        val hasRecord = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO
        ) == PackageManager.PERMISSION_GRANTED
        val readPerm = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            Manifest.permission.READ_MEDIA_AUDIO
        } else {
            Manifest.permission.READ_EXTERNAL_STORAGE
        }
        val hasRead = ContextCompat.checkSelfPermission(this, readPerm) == PackageManager.PERMISSION_GRANTED
        NativeBridge.nativeOnPermissionsState(hasRecord, hasRead)
        reportCurrentAudioOutputDevice()
    }

    private fun registerAudioDeviceWatcher() {
        val am = getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        val cb = object : AudioDeviceCallback() {
            override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) {
                reportCurrentAudioOutputDevice()
            }

            override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) {
                reportCurrentAudioOutputDevice()
            }
        }
        audioDeviceCallback = cb
        am.registerAudioDeviceCallback(cb, Handler(Looper.getMainLooper()))
        reportCurrentAudioOutputDevice()
    }

    private fun reportCurrentAudioOutputDevice() {
        val am = getSystemService(Context.AUDIO_SERVICE) as? AudioManager ?: return
        val outputs = am.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        val bt = outputs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                it.type == AudioDeviceInfo.TYPE_BLE_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_BLE_SPEAKER ||
                it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
        }
        val key = when {
            bt != null -> {
                val name = bt.productName?.toString()?.trim().orEmpty()
                if (name.isNotEmpty()) "bluetooth:$name" else "bluetooth"
            }
            outputs.any {
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_USB_DEVICE
            } -> "usb"
            outputs.any {
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                    it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES
            } -> "wired"
            else -> "speaker"
        }
        NativeBridge.nativeOnAudioDeviceChanged(key)
    }

    // -----------------------------------------------------------------------
    // Methods invoked from Rust via JNI (`src/android_bridge.rs`)
    // -----------------------------------------------------------------------

    @Suppress("unused")
    fun openAudioFilePicker() {
        runOnUiThread {
            val openDoc = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
                addCategory(Intent.CATEGORY_OPENABLE)
                type = "*/*"
                putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
                putExtra(
                    Intent.EXTRA_MIME_TYPES,
                    arrayOf(
                        "audio/*",
                        "application/ogg",
                        "application/x-flac",
                        "audio/flac",
                        "audio/mpeg",
                        "audio/wav",
                        "audio/x-wav",
                        "audio/mp4"
                    )
                )
            }
            try {
                @Suppress("DEPRECATION")
                startActivityForResult(openDoc, REQ_PICK_AUDIO)
            } catch (e: Exception) {
                Log.w(TAG, "ACTION_OPEN_DOCUMENT failed, falling back to ACTION_GET_CONTENT", e)
                val fallback = Intent(Intent.ACTION_GET_CONTENT).apply {
                    addCategory(Intent.CATEGORY_OPENABLE)
                    type = "audio/*"
                    putExtra(Intent.EXTRA_ALLOW_MULTIPLE, true)
                }
                try {
                    @Suppress("DEPRECATION")
                    startActivityForResult(Intent.createChooser(fallback, "选择音频文件"), REQ_PICK_AUDIO)
                } catch (e2: Exception) {
                    Log.e(TAG, "Failed to launch audio picker fallback", e2)
                }
            }
        }
    }

    @Suppress("unused")
    fun openNotificationListenerSettings() {
        runOnUiThread {
            try {
                startActivity(Intent(Settings.ACTION_NOTIFICATION_LISTENER_SETTINGS))
            } catch (e: Exception) {
                Log.e(TAG, "Failed to open notification listener settings", e)
            }
        }
    }

    @Suppress("unused")
    fun scanLocalMusicLibrary() {
        runOnUiThread {
            val perm = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                Manifest.permission.READ_MEDIA_AUDIO
            } else {
                Manifest.permission.READ_EXTERNAL_STORAGE
            }
            if (ContextCompat.checkSelfPermission(this, perm) != PackageManager.PERMISSION_GRANTED) {
                pendingScanAfterPermission = true
                ActivityCompat.requestPermissions(this, arrayOf(perm), REQ_READ_AUDIO)
                return@runOnUiThread
            }
            runMediaStoreScan()
        }
    }

    @Suppress("unused")
    fun openAppSystemSettings() {
        runOnUiThread {
            try {
                val intent = Intent(
                    Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                    Uri.fromParts("package", packageName, null)
                )
                startActivity(intent)
            } catch (e: Exception) {
                Log.e(TAG, "Failed to open app settings", e)
            }
        }
    }

    @Suppress("unused")
    fun requestRecordAudioPermission() {
        runOnUiThread {
            ActivityCompat.requestPermissions(
                this,
                arrayOf(Manifest.permission.RECORD_AUDIO),
                REQ_RECORD_AUDIO
            )
        }
    }

    @Suppress("unused")
    fun setAudioCaptureMode(mode: Int) {
        runOnUiThread {
            captureMode = mode.coerceIn(0, 2)
            if (captureWanted) {
                stopAllCapturesInternal()
                startAudioCapture()
            }
        }
    }

    @Suppress("unused")
    fun startAudioCapture() {
        runOnUiThread {
            captureWanted = true
            val hasRecord = ContextCompat.checkSelfPermission(
                this,
                Manifest.permission.RECORD_AUDIO
            ) == PackageManager.PERMISSION_GRANTED
            if (!hasRecord) {
                pendingCaptureAfterPermission = true
                ActivityCompat.requestPermissions(
                    this,
                    arrayOf(Manifest.permission.RECORD_AUDIO),
                    REQ_RECORD_AUDIO
                )
                return@runOnUiThread
            }
            startBestAudioCapture()
        }
    }

    private fun startBestAudioCapture() {
        stopAllCapturesInternal()
        when (captureMode) {
            1 -> {
                if (!micCapture.start()) {
                    Toast.makeText(this, "麦克风初始化失败", Toast.LENGTH_SHORT).show()
                }
            }
            2 -> {
                requestMediaProjection()
            }
            else -> {
                if (!globalVisualizer.start()) {
                    requestMediaProjection()
                }
            }
        }
    }

    private fun stopAllCapturesInternal() {
        globalVisualizer.stop()
        micCapture.stop()
        val intent = Intent(this, AudioCaptureService::class.java).apply {
            action = AudioCaptureService.ACTION_STOP
        }
        stopService(intent)
    }

    @Suppress("unused")
    fun stopAudioCapture() {
        runOnUiThread {
            captureWanted = false
            pendingCaptureAfterPermission = false
            stopAllCapturesInternal()
        }
    }

    override fun onDestroy() {
        stopAllCapturesInternal()
        audioDeviceCallback?.let { cb ->
            (getSystemService(Context.AUDIO_SERVICE) as? AudioManager)?.unregisterAudioDeviceCallback(cb)
        }
        audioDeviceCallback = null
        super.onDestroy()
    }

    @Suppress("unused")
    fun sendMediaCommand(packageName: String, action: String, positionMs: Long) {
        MediaNotificationListener.sendCommand(this, packageName, action, positionMs)
    }

    private fun requestMediaProjection() {
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as? MediaProjectionManager
        if (mpm == null) {
            Log.e(TAG, "MediaProjectionManager unavailable")
            return
        }
        try {
            @Suppress("DEPRECATION")
            startActivityForResult(mpm.createScreenCaptureIntent(), REQ_MEDIA_PROJECTION)
        } catch (e: Exception) {
            Log.e(TAG, "Failed to request MediaProjection", e)
        }
    }

    override fun onRequestPermissionsResult(
        requestCode: Int,
        permissions: Array<out String>,
        grantResults: IntArray
    ) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        syncRuntimePermissionsState()
        val granted = grantResults.isNotEmpty() &&
            grantResults[0] == PackageManager.PERMISSION_GRANTED
        if (requestCode == REQ_RECORD_AUDIO && pendingCaptureAfterPermission) {
            pendingCaptureAfterPermission = false
            if (granted) {
                startBestAudioCapture()
            } else {
                Toast.makeText(this, "需要音频权限以分析实时频谱", Toast.LENGTH_SHORT).show()
            }
        } else if (requestCode == REQ_READ_AUDIO && pendingScanAfterPermission) {
            pendingScanAfterPermission = false
            if (granted) {
                runMediaStoreScan()
            } else {
                Toast.makeText(this, "需要读取音频权限以扫描本机音乐库", Toast.LENGTH_SHORT).show()
            }
        }
    }

    private fun runMediaStoreScan() {
        ioExecutor.execute {
            val paths = mutableListOf<String>()
            val projection = arrayOf(
                MediaStore.Audio.Media._ID,
                MediaStore.Audio.Media.DATA,
                MediaStore.Audio.Media.DISPLAY_NAME,
                MediaStore.Audio.Media.DURATION
            )
            val selection = "${MediaStore.Audio.Media.IS_MUSIC} != 0 AND ${MediaStore.Audio.Media.DURATION} >= 15000"
            val sortOrder = "${MediaStore.Audio.Media.DATE_MODIFIED} DESC"
            try {
                contentResolver.query(
                    MediaStore.Audio.Media.EXTERNAL_CONTENT_URI,
                    projection,
                    selection,
                    null,
                    sortOrder
                )?.use { cursor ->
                    val idCol = cursor.getColumnIndex(MediaStore.Audio.Media._ID)
                    val dataCol = cursor.getColumnIndex(MediaStore.Audio.Media.DATA)
                    val nameCol = cursor.getColumnIndex(MediaStore.Audio.Media.DISPLAY_NAME)
                    val importDir = File(cacheDir, "imports").apply { mkdirs() }
                    while (cursor.moveToNext() && paths.size < 30) {
                        val directPath = if (dataCol >= 0) cursor.getString(dataCol) else null
                        if (!directPath.isNullOrEmpty()) {
                            val f = File(directPath)
                            if (f.isFile && f.canRead()) {
                                paths.add(f.absolutePath)
                                continue
                            }
                        }
                        if (idCol >= 0) {
                            val id = cursor.getLong(idCol)
                            val uri = ContentUris.withAppendedId(
                                MediaStore.Audio.Media.EXTERNAL_CONTENT_URI,
                                id
                            )
                            val name = if (nameCol >= 0) cursor.getString(nameCol) else "track_$id.mp3"
                            val safe = name.replace(Regex("[^a-zA-Z0-9._\\-\\u4e00-\\u9fff\\u3040-\\u30ff\\uac00-\\ud7af ]"), "_")
                            val dst = File(importDir, safe)
                            if (!dst.isFile || dst.length() == 0L) {
                                contentResolver.openInputStream(uri)?.use { input ->
                                    FileOutputStream(dst).use { output ->
                                        input.copyTo(output, 65536)
                                    }
                                }
                            }
                            if (dst.isFile && dst.length() > 0L) {
                                paths.add(dst.absolutePath)
                            }
                        }
                    }
                }
            } catch (e: Exception) {
                Log.e(TAG, "MediaStore music scan failed", e)
            }
            if (paths.isNotEmpty()) {
                NativeBridge.nativeOnFilesPicked(paths.toTypedArray())
            } else {
                runOnUiThread {
                    Toast.makeText(this, "未扫描到本机音频，请使用「+ 导入音频」", Toast.LENGTH_SHORT).show()
                }
            }
        }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        @Suppress("DEPRECATION")
        super.onActivityResult(requestCode, resultCode, data)
        if (resultCode != Activity.RESULT_OK || data == null) {
            return
        }
        when (requestCode) {
            REQ_PICK_AUDIO -> handlePickedAudioIntent(data)
            REQ_MEDIA_PROJECTION -> {
                val svc = Intent(this, AudioCaptureService::class.java).apply {
                    action = AudioCaptureService.ACTION_START
                    putExtra(AudioCaptureService.EXTRA_RESULT_CODE, resultCode)
                    putExtra(AudioCaptureService.EXTRA_RESULT_DATA, data)
                }
                ContextCompat.startForegroundService(this, svc)
            }
        }
    }

    private fun handlePickedAudioIntent(data: Intent) {
        val uris = mutableListOf<Uri>()
        data.clipData?.let { clip ->
            for (i in 0 until clip.itemCount) {
                clip.getItemAt(i)?.uri?.let { uris.add(it) }
            }
        }
        if (uris.isEmpty()) {
            data.data?.let { uris.add(it) }
        }
        if (uris.isEmpty()) return

        ioExecutor.execute {
            val importDir = File(cacheDir, "imports").apply { mkdirs() }
            val importedPaths = mutableListOf<String>()
            for (uri in uris) {
                try {
                    val displayName = queryDisplayName(uri) ?: "track_${System.currentTimeMillis()}.audio"
                    val safeName = displayName.replace(Regex("[^a-zA-Z0-9._\\-\\u4e00-\\u9fff\\u3040-\\u30ff\\uac00-\\ud7af ]"), "_")
                    val dst = File(importDir, safeName)
                    contentResolver.openInputStream(uri)?.use { input ->
                        FileOutputStream(dst).use { output ->
                            input.copyTo(output, bufferSize = 65536)
                        }
                    }
                    if (dst.isFile && dst.length() > 0) {
                        importedPaths.add(dst.absolutePath)
                    }
                } catch (e: Exception) {
                    Log.e(TAG, "Failed importing audio URI $uri", e)
                }
            }
            if (importedPaths.isNotEmpty()) {
                NativeBridge.nativeOnFilesPicked(importedPaths.toTypedArray())
            }
        }
    }

    @Suppress("unused")
    fun updateLocalPlaybackNotification(
        active: Boolean,
        playing: Boolean,
        title: String,
        artist: String
    ) {
        runOnUiThread {
            try {
                if (!active) {
                    val stopIntent = Intent(this, LocalPlaybackService::class.java).apply {
                        action = LocalPlaybackService.ACTION_STOP
                    }
                    stopService(stopIntent)
                    return@runOnUiThread
                }
                val svc = Intent(this, LocalPlaybackService::class.java).apply {
                    action = LocalPlaybackService.ACTION_UPDATE
                    putExtra(LocalPlaybackService.EXTRA_PLAYING, playing)
                    putExtra(LocalPlaybackService.EXTRA_TITLE, title)
                    putExtra(LocalPlaybackService.EXTRA_ARTIST, artist)
                }
                ContextCompat.startForegroundService(this, svc)
            } catch (e: Exception) {
                Log.w(TAG, "updateLocalPlaybackNotification failed: ${e.message}")
            }
        }
    }

    private fun queryDisplayName(uri: Uri): String? {
        return try {
            contentResolver.query(uri, arrayOf(OpenableColumns.DISPLAY_NAME), null, null, null)?.use { cursor ->
                if (cursor.moveToFirst()) {
                    val idx = cursor.getColumnIndex(OpenableColumns.DISPLAY_NAME)
                    if (idx >= 0) cursor.getString(idx) else null
                } else null
            }
        } catch (_: Exception) {
            null
        }
    }
}
