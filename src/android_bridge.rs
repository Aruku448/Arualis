#![cfg(target_os = "android")]

use std::collections::VecDeque;
use std::ffi::c_void;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

use jni::objects::{JByteArray, JClass, JFloatArray, JObject, JObjectArray, JString, JValue};
use jni::sys::{jboolean, jdouble, jint};
use jni::{JNIEnv, JavaVM};

use crate::streaming::{MprisCommand, MprisTrackInfo};

static JAVA_VM_PTR: AtomicUsize = AtomicUsize::new(0);
static ACTIVITY_PTR: AtomicUsize = AtomicUsize::new(0);
static INTERNAL_DATA_DIR: OnceLock<PathBuf> = OnceLock::new();
static PICKED_FILES: OnceLock<Mutex<VecDeque<PathBuf>>> = OnceLock::new();
static LOCAL_MEDIA_ACTIONS: OnceLock<Mutex<VecDeque<String>>> = OnceLock::new();
static LAST_LOCAL_NOTIF: OnceLock<Mutex<(bool, bool, String, String)>> = OnceLock::new();
static MEDIA_SESSION: OnceLock<Mutex<Option<MprisTrackInfo>>> = OnceLock::new();
static AUDIO_OUTPUT_DEVICE: OnceLock<Mutex<String>> = OnceLock::new();
static LOCALE_ENV: OnceLock<Mutex<(Option<i32>, String, String)>> = OnceLock::new();
static NOTIFICATION_LISTENER_ENABLED: AtomicBool = AtomicBool::new(false);
static RECORD_AUDIO_GRANTED: AtomicBool = AtomicBool::new(false);
static READ_AUDIO_GRANTED: AtomicBool = AtomicBool::new(false);
static CAPTURE_MODE: AtomicU32 = AtomicU32::new(0);
static CAPTURE_RUNNING: AtomicBool = AtomicBool::new(false);
static CAPTURE_SAMPLE_RATE: AtomicU32 = AtomicU32::new(48_000);
static WINDOW_INSETS_PX: [AtomicI32; 4] = [
    AtomicI32::new(0),
    AtomicI32::new(0),
    AtomicI32::new(0),
    AtomicI32::new(0),
];

/// Display cutout + system bars safe-area insets in physical pixels: `[left, top, right, bottom]`.
pub fn window_insets_px() -> [f32; 4] {
    [
        WINDOW_INSETS_PX[0].load(Ordering::Relaxed).max(0) as f32,
        WINDOW_INSETS_PX[1].load(Ordering::Relaxed).max(0) as f32,
        WINDOW_INSETS_PX[2].load(Ordering::Relaxed).max(0) as f32,
        WINDOW_INSETS_PX[3].load(Ordering::Relaxed).max(0) as f32,
    ]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AndroidCaptureMode {
    GlobalMix = 0,
    Microphone = 1,
    PlaybackCapture = 2,
}

impl AndroidCaptureMode {
    pub fn from_u32(v: u32) -> Self {
        match v {
            1 => Self::Microphone,
            2 => Self::PlaybackCapture,
            _ => Self::GlobalMix,
        }
    }
}

/// Bounded stereo-interleaved f32 PCM ring fed by `AudioCaptureService` via JNI.
struct PcmQueue {
    buf: Mutex<VecDeque<f32>>,
    cv: Condvar,
}

static LOOPBACK_PCM: OnceLock<PcmQueue> = OnceLock::new();

fn pcm_queue() -> &'static PcmQueue {
    LOOPBACK_PCM.get_or_init(|| PcmQueue {
        buf: Mutex::new(VecDeque::with_capacity(16_384)),
        cv: Condvar::new(),
    })
}

fn picked_files_queue() -> &'static Mutex<VecDeque<PathBuf>> {
    PICKED_FILES.get_or_init(|| Mutex::new(VecDeque::new()))
}

fn media_session_slot() -> &'static Mutex<Option<MprisTrackInfo>> {
    MEDIA_SESSION.get_or_init(|| Mutex::new(None))
}

fn audio_device_slot() -> &'static Mutex<String> {
    AUDIO_OUTPUT_DEVICE.get_or_init(|| Mutex::new("speaker".to_string()))
}

pub fn current_audio_device() -> String {
    audio_device_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

pub fn locale_env() -> (Option<i32>, String, String) {
    LOCALE_ENV
        .get_or_init(|| Mutex::new((None, String::new(), String::new())))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

pub fn set_android_env(vm_ptr: *mut c_void, activity_ptr: *mut c_void) {
    JAVA_VM_PTR.store(vm_ptr as usize, Ordering::Release);
    ACTIVITY_PTR.store(activity_ptr as usize, Ordering::Release);
}

pub fn set_internal_data_dir(dir: PathBuf) {
    let _ = INTERNAL_DATA_DIR.set(dir);
}

pub fn internal_data_dir() -> Option<PathBuf> {
    INTERNAL_DATA_DIR.get().cloned()
}

pub fn drain_picked_files() -> Vec<PathBuf> {
    let mut guard = picked_files_queue()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.drain(..).collect()
}

static MEDIA_WAKER: Mutex<Option<winit::event_loop::EventLoopProxy<()>>> = Mutex::new(None);

pub fn set_media_waker(proxy: Option<winit::event_loop::EventLoopProxy<()>>) {
    *MEDIA_WAKER.lock().unwrap_or_else(|e| e.into_inner()) = proxy;
}

fn local_media_actions_queue() -> &'static Mutex<VecDeque<String>> {
    LOCAL_MEDIA_ACTIONS.get_or_init(|| Mutex::new(VecDeque::new()))
}

pub fn drain_local_media_actions() -> Vec<String> {
    let mut guard = local_media_actions_queue()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    guard.drain(..).collect()
}

pub fn sync_local_playback_notification(active: bool, playing: bool, title: &str, artist: &str) {
    let slot =
        LAST_LOCAL_NOTIF.get_or_init(|| Mutex::new((false, false, String::new(), String::new())));
    let mut last = slot.lock().unwrap_or_else(|e| e.into_inner());
    if last.0 == active && last.1 == playing && last.2 == title && last.3 == artist {
        return;
    }
    *last = (active, playing, title.to_string(), artist.to_string());
    drop(last);

    let title_owned = title.to_string();
    let artist_owned = artist.to_string();
    with_activity(|env, activity| {
        let j_title = env
            .new_string(&title_owned)
            .unwrap_or_else(|_| env.new_string("").unwrap());
        let j_artist = env
            .new_string(&artist_owned)
            .unwrap_or_else(|_| env.new_string("").unwrap());
        let j_title_obj: JObject = j_title.into();
        let j_artist_obj: JObject = j_artist.into();
        if let Err(e) = env.call_method(
            activity,
            "updateLocalPlaybackNotification",
            "(ZZLjava/lang/String;Ljava/lang/String;)V",
            &[
                JValue::Bool(if active { 1 } else { 0 }),
                JValue::Bool(if playing { 1 } else { 0 }),
                JValue::Object(&j_title_obj),
                JValue::Object(&j_artist_obj),
            ],
        ) {
            log::error!("updateLocalPlaybackNotification JNI call failed: {e}");
        }
    });
}

pub fn poll_media_session() -> Option<MprisTrackInfo> {
    let mut info = media_session_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .clone()?;
    // Android MediaController only emits PlaybackState on state transitions (play/pause/seek),
    // NOT on a 150ms heartbeat. Extrapolate the stored monotonic anchor to `now` on every poll
    // so StreamingHub's PLL sees a smooth real-time clock (matching Windows SMTC `read_timeline`)
    // instead of thinking playback stalled at the anchor timestamp.
    let now = Instant::now();
    if info.is_playing {
        let elapsed = now
            .saturating_duration_since(info.captured_at)
            .as_secs_f64();
        let mut live_pos = info.position_sec + elapsed * info.playback_rate;
        if info.length_sec > 0.0 {
            live_pos = live_pos.clamp(0.0, info.length_sec);
        } else {
            live_pos = live_pos.max(0.0);
        }
        info.position_sec = live_pos;
    }
    info.captured_at = now;
    Some(info)
}

pub fn is_notification_listener_enabled() -> bool {
    NOTIFICATION_LISTENER_ENABLED.load(Ordering::Relaxed)
}

pub fn is_record_audio_granted() -> bool {
    RECORD_AUDIO_GRANTED.load(Ordering::Relaxed)
}

pub fn is_read_audio_granted() -> bool {
    READ_AUDIO_GRANTED.load(Ordering::Relaxed)
}

pub fn capture_mode() -> AndroidCaptureMode {
    AndroidCaptureMode::from_u32(CAPTURE_MODE.load(Ordering::Relaxed))
}

pub fn set_capture_mode(mode: AndroidCaptureMode) {
    let v = mode as u32;
    CAPTURE_MODE.store(v, Ordering::Relaxed);
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(
            activity,
            "setAudioCaptureMode",
            "(I)V",
            &[JValue::Int(v as jint)],
        ) {
            log::error!("setAudioCaptureMode JNI call failed: {e}");
        }
    });
}

pub fn request_record_audio_permission() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "requestRecordAudioPermission", "()V", &[]) {
            log::error!("requestRecordAudioPermission JNI call failed: {e}");
        }
    });
}

pub fn open_app_system_settings() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "openAppSystemSettings", "()V", &[]) {
            log::error!("openAppSystemSettings JNI call failed: {e}");
        }
    });
}

#[allow(dead_code)]
pub fn is_capture_running() -> bool {
    CAPTURE_RUNNING.load(Ordering::Relaxed)
}

pub fn capture_sample_rate() -> u32 {
    CAPTURE_SAMPLE_RATE.load(Ordering::Relaxed).max(8_000)
}

pub fn clear_loopback_pcm() {
    let q = pcm_queue();
    let mut guard = q.buf.lock().unwrap_or_else(|e| e.into_inner());
    guard.clear();
}

/// Wait up to `timeout` for stereo-interleaved f32 samples from Android `AudioCaptureService`.
pub fn pop_loopback_pcm(out: &mut Vec<f32>, max_samples: usize, timeout: Duration) -> usize {
    out.clear();
    let q = pcm_queue();
    let mut guard = q.buf.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_empty() {
        let (g, _) =
            q.cv.wait_timeout(guard, timeout)
                .unwrap_or_else(|e| e.into_inner());
        guard = g;
    }
    let take = guard.len().min(max_samples);
    // Keep stereo pair alignment
    let aligned = take & !1usize;
    for _ in 0..aligned {
        if let Some(s) = guard.pop_front() {
            out.push(s);
        }
    }
    aligned
}

pub fn notify_loopback_waiters() {
    pcm_queue().cv.notify_all();
}

// ---------------------------------------------------------------------------
// Rust -> Kotlin JNI calls via `GameActivity` GlobalRef saved in `android_main`
// ---------------------------------------------------------------------------

fn with_activity<F>(f: F)
where
    F: FnOnce(&mut JNIEnv<'_>, &JObject<'_>),
{
    let vm_ptr = JAVA_VM_PTR.load(Ordering::Acquire) as *mut c_void;
    let act_ptr = ACTIVITY_PTR.load(Ordering::Acquire) as *mut c_void;
    if vm_ptr.is_null() || act_ptr.is_null() {
        log::warn!("Android JVM/Activity pointers are not initialized yet");
        return;
    }
    let vm = match unsafe { JavaVM::from_raw(vm_ptr.cast()) } {
        Ok(v) => v,
        Err(e) => {
            log::error!("JavaVM::from_raw failed: {e}");
            return;
        }
    };
    let mut env = match vm.attach_current_thread() {
        Ok(e) => e,
        Err(e) => {
            log::error!("attach_current_thread failed: {e}");
            return;
        }
    };
    let activity = unsafe { JObject::from_raw(act_ptr.cast()) };
    f(&mut env, &activity);
    if env.exception_check().unwrap_or(false) {
        let _ = env.exception_describe();
        let _ = env.exception_clear();
    }
    // `activity` is a borrowed GlobalRef owned by GameActivity; never delete it.
    std::mem::forget(activity);
}

pub fn request_open_audio_files() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "openAudioFilePicker", "()V", &[]) {
            log::error!("openAudioFilePicker JNI call failed: {e}");
        }
    });
}

pub fn request_scan_local_music() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "scanLocalMusicLibrary", "()V", &[]) {
            log::error!("scanLocalMusicLibrary JNI call failed: {e}");
        }
    });
}

pub fn request_notification_listener_permission() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "openNotificationListenerSettings", "()V", &[]) {
            log::error!("openNotificationListenerSettings JNI call failed: {e}");
        }
    });
}

pub fn start_audio_capture() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "startAudioCapture", "()V", &[]) {
            log::error!("startAudioCapture JNI call failed: {e}");
        }
    });
}

pub fn stop_audio_capture() {
    with_activity(|env, activity| {
        if let Err(e) = env.call_method(activity, "stopAudioCapture", "()V", &[]) {
            log::error!("stopAudioCapture JNI call failed: {e}");
        }
    });
}

pub fn send_media_command(bus_name: &str, cmd: MprisCommand) {
    let (action, pos_ms): (&str, i64) = match cmd {
        MprisCommand::PlayPause => ("play_pause", -1),
        MprisCommand::Next => ("next", -1),
        MprisCommand::Previous => ("previous", -1),
        MprisCommand::Raise => ("raise", -1),
        MprisCommand::SeekTo { position_us, .. } => ("seek", (position_us / 1000).max(0)),
    };
    with_activity(|env, activity| {
        let Ok(j_pkg) = env.new_string(bus_name) else {
            return;
        };
        let Ok(j_action) = env.new_string(action) else {
            return;
        };
        if let Err(e) = env.call_method(
            activity,
            "sendMediaCommand",
            "(Ljava/lang/String;Ljava/lang/String;J)V",
            &[
                JValue::Object(&j_pkg),
                JValue::Object(&j_action),
                JValue::Long(pos_ms),
            ],
        ) {
            log::error!("sendMediaCommand JNI call failed: {e}");
        }
    });
}

// ---------------------------------------------------------------------------
// Kotlin -> Rust JNI callbacks (`com.arualis.app.NativeBridge`)
// ---------------------------------------------------------------------------

fn jstring_to_rust(env: &mut JNIEnv<'_>, s: JString<'_>) -> String {
    if s.is_null() {
        return String::new();
    }
    env.get_string(&s)
        .map(|js| js.to_string_lossy().into_owned())
        .unwrap_or_default()
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnFilesPicked<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    paths: JObjectArray<'local>,
) {
    if paths.is_null() {
        return;
    }
    let Ok(len) = env.get_array_length(&paths) else {
        return;
    };
    let mut guard = picked_files_queue()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    for i in 0..len {
        if let Ok(elem) = env.get_object_array_element(&paths, i) {
            let jstr = JString::from(elem);
            let path_str = jstring_to_rust(&mut env, jstr);
            if !path_str.is_empty() {
                guard.push_back(PathBuf::from(path_str));
            }
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnMediaSessionUpdate<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    package_name: JString<'local>,
    player_name: JString<'local>,
    track_id: JString<'local>,
    is_playing: jboolean,
    title: JString<'local>,
    artist: JString<'local>,
    album: JString<'local>,
    length_sec: jdouble,
    position_sec: jdouble,
    playback_rate: jdouble,
    art_url_j: JString<'local>,
    art_bytes: JByteArray<'local>,
) {
    let bus_name = jstring_to_rust(&mut env, package_name);
    let player_name = jstring_to_rust(&mut env, player_name);
    let track_id = jstring_to_rust(&mut env, track_id);
    let title = jstring_to_rust(&mut env, title);
    let artist = jstring_to_rust(&mut env, artist);
    let album = jstring_to_rust(&mut env, album);
    let mut art_url = jstring_to_rust(&mut env, art_url_j);

    let art = if art_bytes.is_null() {
        None
    } else {
        env.convert_byte_array(&art_bytes)
            .ok()
            .filter(|v| !v.is_empty())
            .map(Arc::new)
    };

    if let Some(ref bytes) = art {
        // Synthetic stable URL hashed from image bytes so StreamingHub detects async cover arrivals
        // (matching the Windows SMTC `smtc://<hash>` convention).
        let mut hash: u64 = 0xcbf29ce484222325;
        for &b in bytes.iter().step_by((bytes.len() / 256).max(1)) {
            hash ^= b as u64;
            hash = hash.wrapping_mul(0x100000001b3);
        }
        hash ^= bytes.len() as u64;
        art_url = format!("android://{hash:016x}");
    }

    if title.trim().is_empty() && artist.trim().is_empty() {
        return;
    }

    let info = MprisTrackInfo {
        bus_name,
        player_name: if player_name.is_empty() {
            "Android Media".to_string()
        } else {
            player_name
        },
        track_id,
        is_playing: is_playing != 0,
        title,
        artist,
        album,
        art_url,
        art_bytes: art,
        mpris_url: String::new(),
        length_sec: if length_sec.is_finite() && length_sec > 0.0 {
            length_sec
        } else {
            0.0
        },
        position_sec: if position_sec.is_finite() && position_sec >= 0.0 {
            position_sec
        } else {
            0.0
        },
        playback_rate: if playback_rate.is_finite() && playback_rate > 0.0 {
            playback_rate
        } else {
            1.0
        },
        captured_at: Instant::now(),
    };

    let mut slot = media_session_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *slot = Some(info);
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnMediaSessionCleared<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
) {
    let mut slot = media_session_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    *slot = None;
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnNotificationListenerState<
    'local,
>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    enabled: jboolean,
) {
    NOTIFICATION_LISTENER_ENABLED.store(enabled != 0, Ordering::Relaxed);
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnPermissionsState<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    record_audio: jboolean,
    read_audio: jboolean,
) {
    RECORD_AUDIO_GRANTED.store(record_audio != 0, Ordering::Relaxed);
    READ_AUDIO_GRANTED.store(read_audio != 0, Ordering::Relaxed);
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnCaptureStateChanged<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    running: jboolean,
    sample_rate: jint,
) {
    CAPTURE_RUNNING.store(running != 0, Ordering::Relaxed);
    if sample_rate >= 8_000 {
        CAPTURE_SAMPLE_RATE.store(sample_rate as u32, Ordering::Relaxed);
    }
    notify_loopback_waiters();
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnAudioDeviceChanged<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    device_key: JString<'local>,
) {
    let key = jstring_to_rust(&mut env, device_key);
    if !key.is_empty() {
        let mut slot = audio_device_slot()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        *slot = key;
    }
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnWindowInsets<'local>(
    _env: JNIEnv<'local>,
    _class: JClass<'local>,
    left: jint,
    top: jint,
    right: jint,
    bottom: jint,
) {
    WINDOW_INSETS_PX[0].store(left.max(0), Ordering::Relaxed);
    WINDOW_INSETS_PX[1].store(top.max(0), Ordering::Relaxed);
    WINDOW_INSETS_PX[2].store(right.max(0), Ordering::Relaxed);
    WINDOW_INSETS_PX[3].store(bottom.max(0), Ordering::Relaxed);
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnLocalMediaAction<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    action: JString<'local>,
) {
    let act = jstring_to_rust(&mut env, action);
    if !act.is_empty() {
        let mut guard = local_media_actions_queue()
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        guard.push_back(act);
        drop(guard);
        if let Some(proxy) = MEDIA_WAKER
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
        {
            let _ = proxy.send_event(());
        }
    }
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativeOnLocaleEnv<'local>(
    mut env: JNIEnv<'local>,
    _class: JClass<'local>,
    utc_offset_minutes: jint,
    tz_id: JString<'local>,
    locale_tag: JString<'local>,
) {
    let tz = jstring_to_rust(&mut env, tz_id);
    let loc = jstring_to_rust(&mut env, locale_tag);
    let slot = LOCALE_ENV.get_or_init(|| Mutex::new((None, String::new(), String::new())));
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    *guard = (Some(utc_offset_minutes), tz, loc);
}

#[no_mangle]
pub extern "system" fn Java_com_arualis_app_NativeBridge_nativePushLoopbackPcm<'local>(
    env: JNIEnv<'local>,
    _class: JClass<'local>,
    samples: JFloatArray<'local>,
    count: jint,
    sample_rate: jint,
) {
    if samples.is_null() || count <= 0 {
        return;
    }
    if sample_rate >= 8_000 {
        CAPTURE_SAMPLE_RATE.store(sample_rate as u32, Ordering::Relaxed);
    }
    let n = count as usize;
    let mut tmp = vec![0.0_f32; n];
    if env.get_float_array_region(&samples, 0, &mut tmp).is_err() {
        return;
    }

    let q = pcm_queue();
    let mut guard = q.buf.lock().unwrap_or_else(|e| e.into_inner());
    // Cap backlog at ~0.5s stereo (48_000 floats) to keep latency ultra-low
    const MAX_BACKLOG: usize = 48_000;
    if guard.len() + n > MAX_BACKLOG {
        let drop_n = ((guard.len() + n) - MAX_BACKLOG + 1) & !1usize;
        for _ in 0..drop_n.min(guard.len()) {
            guard.pop_front();
        }
    }
    guard.extend(tmp);
    q.cv.notify_one();
}
