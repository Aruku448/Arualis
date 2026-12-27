use cpal::traits::DeviceTrait;
use cpal::SupportedStreamConfig;

/// CPAL owns a dedicated ALSA output thread. Linux interprets priority
/// target zero as the calling thread, so leave the UI and decoder untouched.
#[cfg(target_os = "linux")]
pub(super) fn prioritize_output_thread() {
    use rustix::process::{getpriority_process, setpriority_process};

    // Respect an inherited nice value. Keep normal scheduling and tolerate
    // the common case where the user cannot lower the nice value.
    if getpriority_process(None) == Ok(0) {
        let _ = setpriority_process(None, -6);
    }
}

/// Query when opening a stream, outside the audio callback. On ALSA the CPAL
/// default can be 44.1 kHz even when PipeWire is already running at 192 kHz.
pub fn output_config(
    device: &cpal::Device,
    #[cfg(target_os = "linux")] preferred_rate: Option<u32>,
) -> Result<SupportedStreamConfig, String> {
    #[cfg(target_os = "linux")]
    if let Some(rate) = preferred_rate {
        if let Ok(ranges) = device.supported_output_configs() {
            if let Some(config) = stereo_config(ranges, rate) {
                return Ok(config);
            }
        }
    }
    device
        .default_output_config()
        .map_err(|e| format!("Failed to query output config: {e}"))
}

/// Use the routed endpoint for latency profiles. Desktop callers should poll
/// on a background thread because the system audio service may block.
#[cfg(not(target_os = "linux"))]
pub fn output_device_key() -> String {
    #[cfg(target_os = "android")]
    {
        crate::android_bridge::current_audio_device()
    }
    #[cfg(not(target_os = "android"))]
    {
        use cpal::traits::HostTrait;
        cpal::default_host()
            .default_output_device()
            .and_then(|device| device.name().ok())
            .filter(|name| !name.trim().is_empty())
            .unwrap_or_else(|| "default".into())
    }
}

#[cfg(target_os = "linux")]
fn stereo_config(
    ranges: impl IntoIterator<Item = cpal::SupportedStreamConfigRange>,
    rate: u32,
) -> Option<SupportedStreamConfig> {
    use cpal::SampleFormat::{F32, I16, I32, U16};
    const PRIORITY: [cpal::SampleFormat; 4] = [F32, I32, I16, U16];
    ranges
        .into_iter()
        .filter(|range| range.channels() == 2)
        .filter_map(|range| {
            let rank = PRIORITY.iter().position(|&f| f == range.sample_format())?;
            Some((rank, range.try_with_sample_rate(cpal::SampleRate(rate))?))
        })
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, config)| config)
}

#[cfg(target_os = "linux")]
fn pactl(args: &[&str]) -> Option<String> {
    let output = std::process::Command::new("pactl")
        .env("LC_ALL", "C")
        .args(args)
        .output()
        .ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_owned())
}

#[cfg(target_os = "linux")]
fn sink_name() -> Option<String> {
    pactl(&["get-default-sink"]).filter(|name| !name.is_empty())
}

#[cfg(target_os = "linux")]
pub fn default_sink() -> Option<(String, Option<u32>)> {
    let name = sink_name()?;
    let rate = pactl(&["list", "short", "sinks"]).and_then(|list| sink_rate(&list, &name));
    Some((name, rate))
}

#[cfg(target_os = "linux")]
fn sink_rate(list: &str, name: &str) -> Option<u32> {
    // Match the entire second column. Pro Audio ports can share a long prefix.
    let mut row = list
        .lines()
        .map(str::split_ascii_whitespace)
        .find(|cols| cols.clone().nth(1) == Some(name))?;
    row.find_map(|token| token.strip_suffix("Hz")?.parse().ok())
        .filter(|rate| (8_000..=768_000).contains(rate))
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use cpal::{SampleFormat, SampleRate, SupportedBufferSize, SupportedStreamConfigRange};

    #[test]
    fn matches_the_complete_endpoint_and_preserves_its_rate() {
        let sinks = "7\tur12-10\tPipeWire\ts16le 2ch 48000Hz\tRUNNING\n\
                     8\tur12-1\tPipeWire\ts32le 2ch 192000Hz\tRUNNING";
        assert_eq!(sink_rate(sinks, "ur12-1"), Some(192_000));
        assert_eq!(sink_rate(sinks, "ur12"), None);
        assert_eq!(
            sink_rate("7 ur12 PipeWire s16le 2ch 0Hz RUNNING", "ur12"),
            None
        );
    }

    #[test]
    fn selects_supported_stereo_formats_at_the_requested_rate_or_defers_to_cpal() {
        let range = |channels, format, max| {
            SupportedStreamConfigRange::new(
                channels,
                SampleRate(44_100),
                SampleRate(max),
                SupportedBufferSize::Unknown,
                format,
            )
        };
        let ranges = [
            range(1, SampleFormat::F32, 384_000),
            range(2, SampleFormat::F64, 384_000),
            range(2, SampleFormat::I16, 192_000),
            range(2, SampleFormat::I32, 192_000),
            range(2, SampleFormat::F32, 96_000),
        ];
        let config = stereo_config(ranges, 96_000).unwrap();
        assert_eq!(config.channels(), 2);
        assert_eq!(config.sample_rate().0, 96_000);
        assert_eq!(config.sample_format(), SampleFormat::F32);
        assert_eq!(
            stereo_config(ranges, 192_000).unwrap().sample_format(),
            SampleFormat::I32
        );
        assert!(stereo_config(ranges, 384_000).is_none());
    }
}
