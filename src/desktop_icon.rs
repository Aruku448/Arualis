use winit::window::{Icon, WindowAttributes};

const LARGE: &[u8] = include_bytes!("../assets/brand/arualis-256.png");
#[cfg(target_os = "windows")]
const SMALL: &[u8] = include_bytes!("../assets/brand/arualis-32.png");

fn icon(png: &[u8]) -> Option<Icon> {
    let pixels = image::load_from_memory_with_format(png, image::ImageFormat::Png)
        .ok()?
        .into_rgba8();
    let (width, height) = pixels.dimensions();
    Icon::from_rgba(pixels.into_raw(), width, height).ok()
}

pub(super) fn apply(attributes: WindowAttributes) -> WindowAttributes {
    #[cfg(target_os = "linux")]
    let attributes = {
        // winit shares this name between Wayland app_id and X11 WM_CLASS.
        // Wayland resolves the icon via the matching .desktop file.
        use winit::platform::wayland::WindowAttributesExtWayland;
        attributes.with_name("com.arualis.app", "arualis")
    };

    #[cfg(target_os = "windows")]
    let (attributes, window_icon) = {
        use winit::platform::windows::WindowAttributesExtWindows;
        (attributes.with_taskbar_icon(icon(LARGE)), icon(SMALL))
    };
    #[cfg(not(target_os = "windows"))]
    let window_icon = icon(LARGE);

    attributes.with_window_icon(window_icon)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_window_icon_decodes_without_a_display() {
        let attrs = apply(WindowAttributes::default());
        assert!(attrs.window_icon.is_some());
        #[cfg(target_os = "windows")]
        assert!(icon(LARGE).is_some());
    }
}
