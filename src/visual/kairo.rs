//! Chapter colours from the printed sleeve and the corresponding window.
use super::palette::smoothstep_f32 as ease;
use glam::Vec3;
use serde::Deserialize;
use std::sync::OnceLock;

#[derive(Deserialize, Debug)]
pub(crate) struct Chapter {
    pub spread: String,
    cover: [[u8; 3]; 3],
    pub window: [[f32; 3]; 3],
    titles: Vec<String>,
}
pub fn chapters() -> &'static [Chapter] {
    static TABLE: OnceLock<Vec<Chapter>> = OnceLock::new();
    TABLE.get_or_init(|| {
        serde_json::from_str(include_str!("chapter_colors.json"))
            .expect("bundled KAIRO chapter data")
    })
}
pub fn lookup(album: &str, title: &str) -> Option<&'static Chapter> {
    if !album.starts_with("The world is too small(wide) we are to live comfortably") {
        return None;
    }
    chapters().iter().find(|p| {
        p.titles
            .iter()
            .any(|s| s.eq_ignore_ascii_case(title.trim()))
    })
}
impl Chapter {
    pub fn color(&self, e: f32) -> [f32; 3] {
        let pigment = |i: usize| Vec3::from(self.cover[i].map(|n| n as f32 / 255.));
        let shadow = Vec3::from(self.window[2]).lerp(pigment(0), 0.24);
        let body = Vec3::from(self.window[1]).lerp(pigment(1), 0.76);
        shadow
            .lerp(body, ease(0.01, 0.46, e))
            .lerp(pigment(2), ease(0.43, 0.95, e))
            .to_array()
    }
    pub fn background(&self) -> [f64; 4] {
        let [r, g, b] = self.window[0].map(|v| f64::from(v).powf(2.2) * 0.006);
        [r, g, b, 1.]
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn booklet_order_survives_disc_change() {
        let album = "The world is too small(wide) we are to live comfortably. (Disc 2)";
        assert_eq!(chapters().iter().map(|c| c.titles.len()).sum::<usize>(), 24);
        assert_eq!(
            lookup(album, "今世、また会えるだなんて").unwrap().spread,
            "IMG-12"
        );
        assert_eq!(lookup(album, " sleeping").unwrap().spread, "IMG-16");
        assert!(lookup("unrelated", "sleeping").is_none());
        assert!(lookup(album, "君と私と穏やかな旅").is_none());
    }

    #[test]
    fn rehearsal_toggles_are_independent_and_seek_clears_the_motion() {
        use crate::visual::{CameraUniform, VisualizerScene};
        let mut scene = VisualizerScene::new();
        scene.chapter = Some(&chapters()[7]);
        scene.sleeping = Some(Box::default());
        let base = CameraUniform::from_scene(&scene, 16. / 9.);
        let score = scene.sleeping.as_mut().unwrap();
        for _ in 0..32 {
            score.push(340.0, &[0.6; super::super::FIELD_COLS], 125);
        }
        let point = |s: &super::super::sleeping::Score| s.displace(20, 0., 4., 2., 0.6);
        assert_eq!(point(score), (4., 2.));
        score.particles = true;
        assert_ne!(point(score), (4., 2.));
        assert_eq!(
            base.view_proj,
            CameraUniform::from_scene(&scene, 16. / 9.).view_proj
        );
        scene.sleeping.as_mut().unwrap().camera = true;
        scene.sync_score(52., 1. / 60.);
        assert_eq!(point(scene.sleeping.as_ref().unwrap()), (4., 2.));
        assert_ne!(
            base.view_proj,
            CameraUniform::from_scene(&scene, 16. / 9.).view_proj
        );
        assert_eq!(scene.ambient_sky_stops().0, chapters()[7].window);
    }
}
