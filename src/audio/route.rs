//! Desktop endpoint discovery may call external audio services. Keep it off the
//! render and audio threads, and retain at most one unread update.
use super::device;
#[cfg(not(target_os = "android"))]
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OutputRoute {
    pub key: String,
    pub rate: Option<u32>,
}

impl OutputRoute {
    pub(super) fn detect() -> Self {
        #[cfg(target_os = "linux")]
        {
            let (key, rate) = device::default_sink().unwrap_or_else(|| ("default".into(), None));
            Self { key, rate }
        }
        #[cfg(not(target_os = "linux"))]
        Self {
            key: device::output_device_key(),
            rate: None,
        }
    }
}

pub struct RouteMonitor {
    pub current: OutputRoute,
    #[cfg(not(target_os = "android"))]
    events: Arc<Mutex<Option<OutputRoute>>>,
}

impl RouteMonitor {
    pub fn new() -> Self {
        let current = OutputRoute::detect();
        #[cfg(not(target_os = "android"))]
        let events = {
            let latest = Arc::new(Mutex::new(None));
            let target = Arc::downgrade(&latest);
            std::thread::Builder::new()
                .name("arualis-output-route".into())
                .spawn(move || loop {
                    std::thread::sleep(std::time::Duration::from_secs(2));
                    let Some(slot) = target.upgrade() else { break };
                    // Discovery may block. Only lock to replace the last observation.
                    let route = OutputRoute::detect();
                    *slot.lock().unwrap_or_else(|e| e.into_inner()) = Some(route);
                })
                .expect("spawn output monitor");
            latest
        };
        Self {
            current,
            #[cfg(not(target_os = "android"))]
            events,
        }
    }

    pub fn poll(&mut self) -> Option<OutputRoute> {
        #[cfg(not(target_os = "android"))]
        let next = self.events.try_lock().ok()?.take()?;
        #[cfg(target_os = "android")]
        let next = OutputRoute::detect();
        if next == self.current || (next.key == "default" && self.current.key != "default") {
            return None;
        }
        Some(std::mem::replace(&mut self.current, next))
    }
}

#[cfg(all(test, not(target_os = "android")))]
mod tests {
    use super::*;

    fn route(key: &str, rate: u32) -> OutputRoute {
        OutputRoute {
            key: key.into(),
            rate: Some(rate),
        }
    }

    #[test]
    fn a_busy_ui_observes_only_the_latest_endpoint_and_rate() {
        let mut monitor = RouteMonitor {
            current: route("a", 48_000),
            events: Default::default(),
        };
        for next in [route("b", 96_000), route("c", 96_000), route("c", 44_100)] {
            *monitor.events.lock().unwrap() = Some(next);
        }
        assert_eq!(monitor.poll(), Some(route("a", 48_000)));
        assert_eq!(monitor.current, route("c", 44_100));
        assert!(monitor.poll().is_none());
        *monitor.events.lock().unwrap() = Some(route("c", 48_000));
        assert_eq!(monitor.poll(), Some(route("c", 44_100)));
    }
}
