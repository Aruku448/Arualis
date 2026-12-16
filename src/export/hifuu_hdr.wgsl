// ============================================================================
// Arualis 4K HDR10 (BT.2020 ST.2084 PQ) Hifuu Train & Physical Atmosphere Shader
// ============================================================================
// Combines:
//   1) Prime 26.3-inspired Rayleigh + Mie + Ozone physical atmosphere & starfield
//   2) Procedural sunlit/moonlit volumetric clouds scrolling with train motion
//   3) Seamless parallax city/forest skyline silhouette behind the train window
//   4) Arualis 3D Light-Sea + 4-Mip Jimenez HDR Bloom (Linear BT.2020)
//   5) Hifuu Train Carriage (Renko + Maribel -> Empty Seats crossfade) with rail sway
//   6) 4K egui Bilingual AMLL Lyrics & Booklet Metadata Showcase Overlay
//   7) Exact BT.2020 ST.2084 PQ encoding + GPU `p010le` YUV420 10-bit packer
// ============================================================================

struct HifuuUniforms {
    /// [time_sec, sun_elev_rad, train_opacity, empty_mix]
    u0: vec4<f32>,
    /// [bloom_intensity, exposure, agx_sat, skyline_mix (0=city, 1=forest)]
    u1: vec4<f32>,
    /// [scroll_phase, cloud_density, light_sea_gain, ui_nits_scale]
    u2: vec4<f32>,
    /// [sky_reveal (0=pure black intro, 1=full window), train_speed (0..1), moon_vis (0..1), hdr_peak_nits]
    u3: vec4<f32>,
};

@group(0) @binding(0) var hdr_scene_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var ui_overlay_tex: texture_2d<f32>;
@group(0) @binding(3) var train_both_tex: texture_2d<f32>;
@group(0) @binding(4) var train_empty_tex: texture_2d<f32>;
@group(0) @binding(5) var city_skyline_tex: texture_2d<f32>;
@group(0) @binding(6) var forest_skyline_tex: texture_2d<f32>;
@group(0) @binding(7) var lin_sampler: sampler;
@group(0) @binding(8) var repeat_sampler: sampler;
@group(0) @binding(9) var<uniform> hu: HifuuUniforms;

struct FullscreenOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) vid: u32) -> FullscreenOut {
    let x = f32((vid & 1u) << 2u) - 1.0;
    let y = f32((vid & 2u) << 1u) - 1.0;
    var out: FullscreenOut;
    out.pos = vec4<f32>(x, -y, 0.0, 1.0);
    out.uv = vec2<f32>(x * 0.5 + 0.5, y * 0.5 + 0.5);
    return out;
}

// --- Color Space Helpers ---
fn rec709_to_rec2020(c: vec3<f32>) -> vec3<f32> {
    let r = 0.6274040 * c.r + 0.3292820 * c.g + 0.0433136 * c.b;
    let g = 0.0690970 * c.r + 0.9195400 * c.g + 0.0113612 * c.b;
    let b = 0.0163916 * c.r + 0.0880132 * c.g + 0.8955950 * c.b;
    return max(vec3<f32>(r, g, b), vec3<f32>(0.0));
}

fn luma_rec2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
}

// Exact SMPTE ST.2084 PQ EOTF^-1 (input: normalized linear luminance where 1.0 = 10,000 nits)
fn linear_to_pq(x: vec3<f32>) -> vec3<f32> {
    let m1 = 0.1593017578125;
    let m2 = 78.84375;
    let c1 = 0.8359375;
    let c2 = 18.8515625;
    let c3 = 18.6875;
    let y = clamp(x, vec3<f32>(0.0), vec3<f32>(1.0));
    let ym1 = pow(y, vec3<f32>(m1));
    let num = vec3<f32>(c1) + c2 * ym1;
    let den = vec3<f32>(1.0) + c3 * ym1;
    return pow(clamp(num / den, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(m2));
}

// Exact HDR Rec.2020 AgX curve (preserving full HDR headroom up to `peak`)
fn agx_hdr_rec2020(x: vec3<f32>, peak: f32, shoulder_start: f32, exponent: f32, sat: f32) -> vec3<f32> {
    let inset = 0.15;
    var v = max(mix(x, vec3<f32>(luma_rec2020(x)), inset), vec3<f32>(0.0));
    let head = max(v - vec3<f32>(shoulder_start), vec3<f32>(0.0));
    let span = max(0.1, peak - shoulder_start);
    let shoulder = vec3<f32>(shoulder_start) + span * head / (vec3<f32>(span) + head);
    v = select(v, shoulder, v >= vec3<f32>(shoulder_start));
    v = pow(clamp(v, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(exponent))
        + max(v - vec3<f32>(1.0), vec3<f32>(0.0));
    v = max(mix(vec3<f32>(luma_rec2020(v)), v, sat), vec3<f32>(0.0));
    v = (v - inset * vec3<f32>(luma_rec2020(v))) / (1.0 - inset);
    return max(v, vec3<f32>(0.0));
}

// --- Noise & Procedural Volumetric Cloud / Star Helpers ---
fn hash21(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm_cloud(p_in: vec2<f32>) -> f32 {
    var p = p_in;
    var acc = 0.0;
    var amp = 0.52;
    let rot = mat2x2<f32>(0.80, -0.60, 0.60, 0.80);
    for (var i = 0; i < 5; i++) {
        acc += amp * value_noise(p);
        p = rot * p * 2.06 + vec2<f32>(17.3, 9.2);
        amp *= 0.48;
    }
    return acc;
}

// Prime 26.3-inspired Rayleigh + Mie + Ozone Physical Atmosphere Sky (Linear Rec.709 -> Rec.2020)
fn eval_physical_sky(uv: vec2<f32>, time: f32, sun_elev: f32, moon_vis: f32, cloud_density: f32) -> vec3<f32> {
    let moon_elev = 0.418879; // 24 deg
    // Horizon sits around uv.y = 0.72 (just above the train window sill!)
    let horizon_y = 0.72;
    let view_y = clamp((horizon_y - uv.y) / horizon_y, -0.15, 1.0);
    let view_x = (uv.x - 0.5) * 1.7777;
    let view_dir = normalize(vec3<f32>(view_x, max(view_y, 0.005) * 0.75, 1.0));

    let sun_az = -0.35 + sin(time * 0.015) * 0.08;
    let sun_dir = normalize(vec3<f32>(sin(sun_az) * cos(sun_elev), sin(sun_elev), cos(sun_az) * cos(sun_elev)));
    let moon_az = 0.42;
    let moon_dir = normalize(vec3<f32>(sin(moon_az) * cos(moon_elev), sin(moon_elev), cos(moon_az) * cos(moon_elev)));

    // Optical airmass along view ray (Kasten-Young approximation)
    let elev_deg = max(view_y, 0.0) * 65.0;
    let airmass = 1.0 / (max(view_y, 0.018) + 0.15 * pow(elev_deg + 3.885, -1.253));

    // Rayleigh + Ozone extinction coefficients (wavelength-dependent RGB)
    let beta_r = vec3<f32>(0.058, 0.135, 0.331);
    let beta_o = vec3<f32>(0.028, 0.062, 0.006);
    let beta_m = vec3<f32>(0.022, 0.024, 0.028);

    // Sun optical depth & transmittance
    let sun_h = max(sun_dir.y, -0.25);
    let sun_airmass = 1.0 / (max(sun_h, 0.02) + 0.14);
    let sun_trans = exp(-(beta_r * 1.2 + beta_o * 1.4 + beta_m) * min(sun_airmass, 18.0));

    // Day / Twilight / Night smooth blend factors
    let day_factor = smoothstep(-0.08, 0.18, sun_dir.y);
    let twilight_factor = exp(-pow((sun_dir.y + 0.04) * 7.5, 2.0));
    let night_factor = smoothstep(0.06, -0.20, sun_dir.y);

    // Rayleigh zenith-to-horizon scatter
    let rayleigh_t = 1.0 - exp(-beta_r * min(airmass, 10.0) * 0.65);
    let day_sky = rayleigh_t * (vec3<f32>(0.42, 0.66, 1.15) * day_factor + sun_trans * 0.55);

    // Rich Ozone + Mie twilight band (high-contrast obsidian-indigo zenith melting into crimson-rose horizon!)
    let horizon_glow = exp(-max(view_y, 0.0) * 6.8);
    let cos_sun = max(dot(view_dir, sun_dir), 0.0);
    let mie_phase = (1.0 - 0.76 * 0.76) / (4.0 * 3.14159 * pow(max(1.0 + 0.76 * 0.76 - 2.0 * 0.76 * cos_sun, 0.04), 1.5));
    let twilight_horizon = mix(vec3<f32>(0.88, 0.22, 0.18), vec3<f32>(0.68, 0.26, 0.48), clamp(view_y * 2.6, 0.0, 1.0));
    let twilight_zenith = vec3<f32>(0.008, 0.010, 0.036);
    let twilight_sky = mix(twilight_zenith, twilight_horizon, horizon_glow) * twilight_factor * 0.52
        + vec3<f32>(1.25, 0.42, 0.22) * mie_phase * twilight_factor * 0.24;

    // Direct solar disc + Mie corona (when above horizon)
    let sun_disc = smoothstep(0.9993, 0.99985, cos_sun) * smoothstep(-0.02, 0.04, sun_dir.y);
    let sun_halo = pow(cos_sun, 28.0) * 0.42 * smoothstep(-0.08, 0.10, sun_dir.y);
    let sun_contrib = (sun_trans * (sun_disc * 9.0 + sun_halo)) * (0.6 + 0.8 * day_factor);

    // OLED-grade Deep Velvet Obsidian Night Sky (true pitch-dark zenith, zero milky gray wash!)
    let night_zenith = vec3<f32>(0.0008, 0.0014, 0.0055);
    let night_horizon = vec3<f32>(0.006, 0.009, 0.024);
    let night_sky = mix(night_zenith, night_horizon, exp(-max(view_y, 0.0) * 5.2)) * night_factor;

    let cos_moon = max(dot(view_dir, moon_dir), 0.0);
    // Natural photographic moon angular radius + subtle procedural lunar maria (no flat white disk!)
    let moon_disc = smoothstep(0.99974, 0.99989, cos_moon) * smoothstep(0.0, 0.08, moon_dir.y);
    let moon_delta = (view_dir - moon_dir * cos_moon) * 62.0;
    let maria = 0.72 + 0.28 * fbm_cloud(moon_delta.xy * 2.8 + vec2<f32>(3.1, 1.7));
    let moon_limb = clamp(smoothstep(0.99974, 0.99993, cos_moon), 0.0, 1.0);
    let moon_surface = moon_disc * maria * (0.70 + 0.30 * moon_limb);
    let moon_halo = (pow(cos_moon, 140.0) * 0.22 + pow(cos_moon, 22.0) * 0.036 + pow(cos_moon, 6.0) * 0.009) * night_factor;
    let moon_contrib = vec3<f32>(0.84, 0.88, 1.02) * (moon_surface * 2.4 + moon_halo) * moon_vis;

    // Crisp HDR Starfield (twinkling sharply out of pure velvet obsidian!)
    var stars = vec3<f32>(0.0);
    if (night_factor > 0.02 && view_y > 0.01) {
        let star_uv = vec2<f32>(uv.x * 240.0 + time * 0.08, uv.y * 135.0);
        let cell = floor(star_uv);
        let f = fract(star_uv) - 0.5;
        let rnd = hash21(cell);
        if (rnd > 0.972) {
            let jitter = (vec2<f32>(hash21(cell + 13.7), hash21(cell + 71.3)) - 0.5) * 0.65;
            let d = length(f - jitter);
            let twinkle = 0.62 + 0.38 * sin(time * (1.8 + rnd * 4.5) + rnd * 62.8);
            let mag = pow((rnd - 0.972) / 0.028, 2.4);
            let core = exp(-d * d * 56.0) * (0.28 + 3.2 * mag) * twinkle;
            let star_tint = mix(vec3<f32>(0.78, 0.86, 1.0), vec3<f32>(1.0, 0.86, 0.68), hash21(cell + 5.1));
            stars = star_tint * core * night_factor * smoothstep(0.02, 0.22, view_y);
        }
    }

    // Physically Accurate Astronomical Meteors (fast ~0.48s atmospheric entry, steep radiant angle,
    // razor-thin incandescent blue-white plasma head + ablation flicker + rapidly cooling ion trail!)
    var meteor = vec3<f32>(0.0);
    if (night_factor > 0.25 && view_y > 0.14) {
        for (var mi = 0; mi < 2; mi++) {
            let m_t0 = select(168.5, 232.2, mi == 1);
            let m_dur = select(0.48, 0.42, mi == 1);
            let m_age = time - m_t0;
            if (m_age > 0.0 && m_age < m_dur) {
                let prog = m_age / m_dur;
                // Sharp atmospheric ignition -> brief peak ablation -> rapid burnout
                let env = pow(sin(prog * 3.14159), 1.35) * (0.85 + 0.15 * sin(m_age * 68.0));
                let start_p = select(vec2<f32>(0.34, 0.07), vec2<f32>(0.68, 0.06), mi == 1);
                let vel = select(vec2<f32>(0.16, 0.13), vec2<f32>(-0.15, 0.135), mi == 1);
                let head = start_p + vel * prog;
                // Correct for 16:9 aspect ratio so perpendicular width is razor-thin & isotropic!
                let asp_v = vec2<f32>(1.7778, 1.0);
                let dir_a = normalize(vel * asp_v);
                let rel_a = (uv - head) * asp_v;
                let along = dot(rel_a, dir_a);
                let perp = length(rel_a - dir_a * along);

                // Trail length grows as meteor ablates, decaying exponentially behind the head
                let trail_len = 0.085 * (0.4 + 0.6 * prog);
                let in_trail = smoothstep(-trail_len, -0.002, along) * smoothstep(0.0025, -0.0005, along);
                let trail_decay = exp(along / max(trail_len * 0.42, 0.01));
                // Ultra-fine 1.2px plasma filament (no fat cartoonish glow!)
                let core_line = exp(-perp * perp * 2200000.0) * in_trail * trail_decay;
                let ion_sheath = exp(-perp * perp * 320000.0) * in_trail * trail_decay * 0.16;
                let head_spark = exp(-dot(rel_a, rel_a) * 480000.0);

                // Physical color temperature: blue-white Mg/Ca plasma at head -> cooling amber-violet ion wake
                let wake_t = clamp(-along / max(trail_len, 0.01), 0.0, 1.0);
                let wake_col = mix(vec3<f32>(1.1, 1.25, 1.55), vec3<f32>(0.85, 0.42, 0.28), wake_t);
                meteor += (wake_col * (core_line * 2.4 + ion_sheath) + vec3<f32>(1.6, 1.85, 2.3) * head_spark * 2.2) * env * night_factor;
            }
        }
    }

    var sky_709 = day_sky + twilight_sky + sun_contrib + night_sky + moon_contrib + stars + meteor;

    // High-Contrast Backlit Volumetric Cloud Wisps (dark velvet interiors + luminous gold/rose rims!)
    if (view_y > 0.015 && cloud_density > 0.01) {
        let plane_t = 1.45 / (view_y + 0.15);
        let cloud_p = vec2<f32>(view_dir.x * plane_t * 0.55 + time * 0.042, plane_t * 0.36);
        let n_base = fbm_cloud(cloud_p * 1.55);
        let n_detail = fbm_cloud(cloud_p * 3.3 + vec2<f32>(time * 0.015, 0.0));
        let density = smoothstep(0.54, 0.82, n_base * 0.78 + n_detail * 0.26) * cloud_density;
        let horizon_fade = smoothstep(0.02, 0.26, view_y) * smoothstep(0.92, 0.35, view_y);
        let c_alpha = clamp(density * horizon_fade * 0.78, 0.0, 0.82);

        let n_sun = fbm_cloud(cloud_p * 1.55 + vec2<f32>(sun_dir.x, 0.25) * 0.20);
        let rim = pow(clamp((n_base - n_sun) * 3.8 + 0.28, 0.0, 1.4), 1.6);
        let cloud_day = mix(vec3<f32>(0.08, 0.11, 0.18), vec3<f32>(1.15, 0.94, 0.84), rim) * day_factor;
        let cloud_twi = mix(vec3<f32>(0.018, 0.012, 0.038), vec3<f32>(1.30, 0.42, 0.44), rim) * twilight_factor;
        let cloud_ngt = mix(vec3<f32>(0.002, 0.003, 0.009), vec3<f32>(0.08, 0.09, 0.16), rim) * night_factor;
        let cloud_col = cloud_day + cloud_twi + cloud_ngt;

        sky_709 = mix(sky_709, cloud_col, c_alpha);
    }

    // Fade sky cleanly into pure obsidian below the horizon so the 3D Light-Sea floor stays pitch-black!
    let below_horizon = smoothstep(0.84, 0.64, uv.y);
    return rec709_to_rec2020(max(sky_709 * below_horizon, vec3<f32>(0.0)));
}

@fragment
fn fs_hifuu_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let time = hu.u0.x;
    let sun_elev = hu.u0.y;
    let train_opacity = hu.u0.z;
    let empty_mix = hu.u0.w;

    let bloom_gain = hu.u1.x;
    let exposure = hu.u1.y;
    let agx_sat = hu.u1.z;
    let skyline_mix = hu.u1.w;

    let scroll_phase = hu.u2.x;
    let cloud_density = hu.u2.y;
    let sea_gain = hu.u2.z;
    let ui_nits_scale = hu.u2.w;

    let sky_reveal = hu.u3.x;
    let train_speed = hu.u3.y;
    let moon_vis = hu.u3.z;
    let hdr_peak_nits = hu.u3.w;

    // Physical train rail-sway driven by actual `train_speed` (starts gently with opening rail sound,
    // cruises rhythmically with subtle rail-joint double-clack, and damps smoothly to stillness on braking!)
    let rail_clack = sin(scroll_phase * 58.0) * 0.45 + sin(scroll_phase * 116.0 + 0.6) * 0.25;
    let sway_amp = train_speed * train_opacity;
    let sway_x = (sin(time * 1.55) * 0.00055 + rail_clack * 0.00028) * sway_amp;
    let sway_y = (sin(time * 3.10) * 0.00068 + rail_clack * 0.00052) * sway_amp;
    // Gentle final brake-settle longitudinal dip right as speed drops below 0.15
    let brake_settle = sin(clamp(train_speed / 0.15, 0.0, 1.0) * 3.14159) * 0.00065 * select(0.0, 1.0, time > 270.0);

    // 1. Physical Atmosphere + Volumetric Clouds + Stars (faded in from PURE BLACK at intro!)
    let sky_uv = clamp(in.uv + vec2<f32>(sway_x * 0.35, sway_y * 0.35), vec2<f32>(0.0), vec2<f32>(1.0));
    let raw_sky_2020 = eval_physical_sky(sky_uv, time, sun_elev, moon_vis, cloud_density) * sky_reveal;

    // Exterior contrast sculpting: keep upper sky & twilight horizon luminous, while deepening the lower
    // window band so Arualis's 3D Light-Sea pops with razor-sharp OLED figure-ground contrast!
    let lower_contrast = mix(0.42, 1.0, smoothstep(0.76, 0.32, in.uv.y));
    var bg_2020 = raw_sky_2020 * lower_contrast;

    // 2. Parallax Distant Obsidian City / Forest Skyline driven by integrated `scroll_phase`
    //    (accelerates from standstill at opening rail sound, brakes to a complete station stop at 5:00!)
    if (train_opacity > 0.01 && sky_reveal > 0.01 && in.uv.y > 0.50 && in.uv.y < 0.90) {
        let sky_u = fract(in.uv.x * 0.82 + scroll_phase);
        let sky_v = clamp((in.uv.y - 0.52) / 0.36, 0.0, 1.0);
        let city_a = textureSample(city_skyline_tex, repeat_sampler, vec2<f32>(sky_u, sky_v)).a;
        let forest_a = textureSample(forest_skyline_tex, repeat_sampler, vec2<f32>(sky_u * 1.15, sky_v)).a;
        let sil_a = mix(city_a, forest_a, skyline_mix) * train_opacity * sky_reveal * 0.96;
        // Deep obsidian silhouette (maximum contrast behind the 3D Light-Sea!)
        let obsidian_sil = raw_sky_2020 * 0.02 + rec709_to_rec2020(vec3<f32>(0.0005, 0.0008, 0.0018));
        bg_2020 = mix(bg_2020, obsidian_sil, sil_a);

        // Delicate twinkling distant golden city lights inside the city silhouette
        let night_city = smoothstep(0.05, -0.14, sun_elev) * (1.0 - skyline_mix * 0.75);
        if (city_a > 0.75 && night_city > 0.05 && sky_v > 0.18 && sky_v < 0.92) {
            let win_uv = vec2<f32>(sky_u * 420.0, sky_v * 68.0);
            let wcell = floor(win_uv);
            let wf = fract(win_uv);
            let wr = hash21(wcell + vec2<f32>(19.3, 7.1));
            if (wr > 0.91 && wf.x > 0.28 && wf.x < 0.72 && wf.y > 0.30 && wf.y < 0.70) {
                let lamp_col = mix(vec3<f32>(1.1, 0.76, 0.34), vec3<f32>(1.0, 0.56, 0.42), hash21(wcell + 4.7));
                bg_2020 += rec709_to_rec2020(lamp_col) * (0.10 + 0.22 * fract(wr * 37.0)) * night_city * sil_a;
            }
        }
    }

    // 3. Arualis 3D Light-Sea + Exact Live-Arualis Creamy 4-Mip Bloom
    //    Projected optically onto the dark train window glass (with physical rail sway lag & Fresnel!)
    let glass_lag = vec2<f32>(sway_x * 0.75, sway_y * 0.75 + brake_settle * 0.5);
    let sea_uv = clamp(in.uv + glass_lag, vec2<f32>(0.0), vec2<f32>(1.0));
    let scene_2020 = textureSample(hdr_scene_tex, lin_sampler, sea_uv).rgb;
    let bloom_2020 = textureSample(bloom_tex, lin_sampler, sea_uv).rgb;

    let side_t = smoothstep(0.18, 0.82, in.uv.x);
    let renko_grade = rec709_to_rec2020(vec3<f32>(1.24, 0.68, 0.58));   // Renko: Crimson-Gold
    let center_grade = rec709_to_rec2020(vec3<f32>(1.10, 0.96, 0.78));  // Center: Pure Molten Gold
    let maribel_grade = rec709_to_rec2020(vec3<f32>(1.15, 0.84, 1.05)); // Maribel: Rose-Gold / Lilac-Blush
    let stereo_grade = select(
        mix(renko_grade, center_grade, side_t * 2.0),
        mix(center_grade, maribel_grade, (side_t - 0.5) * 2.0),
        side_t > 0.5
    );
    let glass_edge_x = smoothstep(0.02, 0.14, in.uv.x) * smoothstep(0.98, 0.86, in.uv.x);
    let glass_edge_y = smoothstep(0.02, 0.12, in.uv.y) * smoothstep(0.96, 0.84, in.uv.y);
    let glass_env = mix(1.0, 0.35 + 0.65 * glass_edge_x * glass_edge_y, train_opacity);
    let diag_sheen = exp(-pow(((in.uv.x - 0.48) * 0.8 + (in.uv.y - 0.38) * 1.1) * 4.8, 2.0)) * 0.004 * train_opacity * sky_reveal;
    let glass_sheen_2020 = (raw_sky_2020 * 0.14 + bloom_2020 * 0.08) * diag_sheen;

    // Exact live-Arualis creamy bloom balance (0.52 factor) with crisp figure-ground contrast
    let sea_hdr_2020 = (scene_2020 + bloom_2020 * bloom_gain * 0.52) * stereo_grade * sea_gain * glass_env;

    // Combine exterior sky + glass-projected 3D light-sea + faint glass sheen
    var hdr_2020 = (bg_2020 + sea_hdr_2020 + glass_sheen_2020) * exposure;

    // 4. Widescreen Pushed-In Framing (85%+ Window Vista!):
    //    Physical carriage sway & braking settle synchronized with the FLAC train audio!
    if (train_opacity > 0.005) {
        let t_uv = vec2<f32>(
            (in.uv.x - 0.5) * 0.90 + 0.5 + sway_x + brake_settle,
            (in.uv.y - 0.42) * 0.86 + 0.42 - 0.052 + sway_y
        );
        let in_bounds = t_uv.x >= 0.0 && t_uv.x <= 1.0 && t_uv.y >= 0.0 && t_uv.y <= 1.0;

        if (in_bounds) {
            // 4A) Restrained Warm-Ivory Characters with Spot-Colored Hat/Ribbon/Tie (NEVER blinding HDR white!)
            let char_vis = (1.0 - empty_mix) * train_opacity;
            if (char_vis > 0.005) {
                let ch = textureSample(train_empty_tex, lin_sampler, t_uv);
                let ch_lin = pow(max(ch.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
                let ch_2020 = rec709_to_rec2020(ch_lin);

                // Subtle exterior backlight rim wrap tinted Crimson-Gold on Renko (left) & Rose-Gold on Maribel (right)!
                let to_center = normalize(vec2<f32>(0.5, 0.46) - t_uv + vec2<f32>(1e-5, 0.0));
                let ch_in_a = textureSample(train_empty_tex, lin_sampler, t_uv + to_center * vec2<f32>(0.0028, 0.0046)).a;
                let char_rim = clamp((ch.a - ch_in_a) * 1.9, 0.0, 1.0);
                let rim_tint = mix(
                    rec709_to_rec2020(vec3<f32>(1.0, 0.34, 0.32)), // Renko Crimson-Gold Rim
                    rec709_to_rec2020(vec3<f32>(1.0, 0.68, 0.80)), // Maribel Rose-Gold Rim
                    smoothstep(0.35, 0.65, in.uv.x)
                );

                // Restrained soft museum-ivory luminance (~0.34..0.44 linear -> comfortable, silky, zero glare!)
                let ivory_gain = 0.34 + 0.10 * smoothstep(-0.22, 0.12, sun_elev);
                let char_lit = ch_2020 * ivory_gain
                    + (bloom_2020 * 0.065 + rim_tint * 0.18) * char_rim
                    + bloom_2020 * 0.025 * ch_2020;

                hdr_2020 = mix(hdr_2020, char_lit, clamp(ch.a * char_vis, 0.0, 1.0));
            }

            // 4B) Obsidian-Black Carriage with Delicate Shimmering Gold-Foil Veining (on top of lower skirts!)
            let car = textureSample(train_both_tex, lin_sampler, t_uv);
            let car_lin = pow(max(car.rgb, vec3<f32>(0.0)), vec3<f32>(2.2));
            let car_2020 = rec709_to_rec2020(car_lin);
            // Detect gold-foil lines (brighter than obsidian base) and give them a subtle metallic shimmer!
            let gold_mask = clamp((luma_rec2020(car_2020) - 0.012) * 3.2, 0.0, 1.0);
            let shimmer = 0.72 + 0.28 * sin(in.uv.x * 12.0 - time * 0.75);
            let foil_tint = mix(
                rec709_to_rec2020(vec3<f32>(1.08, 0.84, 0.68)), // Warm Antique Gold (left)
                rec709_to_rec2020(vec3<f32>(1.10, 0.88, 0.78)), // Soft Champagne Gold (right)
                in.uv.x
            );
            let obsidian_base = rec709_to_rec2020(vec3<f32>(0.0022, 0.0025, 0.0042));
            let car_lit = mix(
                obsidian_base,
                car_2020 * foil_tint * (0.48 * shimmer + 0.35 * luma_rec2020(bloom_2020)),
                gold_mask
            );
            hdr_2020 = mix(hdr_2020, car_lit, clamp(car.a * train_opacity, 0.0, 1.0));
        }
    }

    // Subtle cinema vignette
    let centered = in.uv - vec2<f32>(0.5, 0.5);
    let vig = clamp(1.0 - dot(centered, centered) * 0.20, 0.80, 1.0);

    // 5. High-Contrast OLED HDR10 AgX Tone Mapping (grounded black floor + punchy 1.28 contrast!)
    let peak_ratio = hdr_peak_nits / 203.0;
    let grounded = max(hdr_2020 - vec3<f32>(0.0012), vec3<f32>(0.0));
    let mapped_2020 = agx_hdr_rec2020(grounded, peak_ratio, 0.85, 1.28, agx_sat) * vig;
    let scene_nits_2020 = mapped_2020 * 203.0;

    // 6. 4K UI Overlay (AMLL Bilingual Lyrics + Booklet Track Metadata Card)
    //    `ui_overlay_tex` is `Rgba8UnormSrgb` (hardware sRGB->Linear Rec.709 on sample, premultiplied alpha from egui)
    let ui = textureSample(ui_overlay_tex, lin_sampler, in.uv);
    let ui_2020_nits = rec709_to_rec2020(ui.rgb) * (203.0 * ui_nits_scale);
    let final_nits_2020 = ui_2020_nits + scene_nits_2020 * (1.0 - ui.a);

    // Encode exact SMPTE ST.2084 PQ (BT.2020)
    let pq_rgb = linear_to_pq(final_nits_2020 / 10000.0);
    return vec4<f32>(pq_rgb, 1.0);
}

// ============================================================================
// GPU Compute Shader: Pack 4K BT.2020 PQ RGB -> Exact 10-bit `p010le` YUV 4:2:0
// ============================================================================
// One thread processes one 2x2 pixel quad:
//   - Writes 4 Y samples (2 u32s in Y plane)
//   - Writes 1 chroma-averaged (U, V) pair (1 u32 in interleaved UV plane)
// Limited-range 10-bit ITU-R BT.2020 NCL:
//   Y  = round(64 + 876 * Y')  << 6
//   Cb = round(512 + 896 * Cb) << 6
//   Cr = round(512 + 896 * Cr) << 6
// ============================================================================
struct PackParams {
    width: u32,
    height: u32,
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var pq_tex: texture_2d<f32>;
@group(0) @binding(1) var<storage, read_write> p010_out: array<u32>;
@group(0) @binding(2) var<uniform> pp: PackParams;

fn rgb_to_y_10(rgb: vec3<f32>) -> u32 {
    let y = dot(clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.2627, 0.6780, 0.0593));
    let y10 = u32(clamp(round(64.0 + 876.0 * y), 64.0, 940.0));
    return y10 << 6u;
}

fn rgb_to_uv_10(rgb: vec3<f32>) -> vec2<u32> {
    let c = clamp(rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let y = dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
    let cb = (c.b - y) / 1.8814;
    let cr = (c.r - y) / 1.4746;
    let u10 = u32(clamp(round(512.0 + 896.0 * cb), 64.0, 960.0));
    let v10 = u32(clamp(round(512.0 + 896.0 * cr), 64.0, 960.0));
    return vec2<u32>(u10 << 6u, v10 << 6u);
}

@compute @workgroup_size(8, 8, 1)
fn cs_pack_p010(@builtin(global_invocation_id) gid: vec3<u32>) {
    let qx = gid.x;
    let qy = gid.y;
    let half_w = pp.width >> 1u;
    let half_h = pp.height >> 1u;
    if (qx >= half_w || qy >= half_h) {
        return;
    }

    let x0 = qx << 1u;
    let y0 = qy << 1u;

    let c00 = textureLoad(pq_tex, vec2<i32>(i32(x0),      i32(y0)),      0).rgb;
    let c10 = textureLoad(pq_tex, vec2<i32>(i32(x0 + 1u), i32(y0)),      0).rgb;
    let c01 = textureLoad(pq_tex, vec2<i32>(i32(x0),      i32(y0 + 1u)), 0).rgb;
    let c11 = textureLoad(pq_tex, vec2<i32>(i32(x0 + 1u), i32(y0 + 1u)), 0).rgb;

    let y00 = rgb_to_y_10(c00);
    let y10 = rgb_to_y_10(c10);
    let y01 = rgb_to_y_10(c01);
    let y11 = rgb_to_y_10(c11);

    // Y plane: `half_w` u32s per row (each u32 holds 2 little-endian u16 Y samples)
    let y_row0 = y0 * half_w + qx;
    let y_row1 = (y0 + 1u) * half_w + qx;
    p010_out[y_row0] = y00 | (y10 << 16u);
    p010_out[y_row1] = y01 | (y11 << 16u);

    // UV plane starts right after Y plane (`pp.height * half_w` u32s)
    let avg_rgb = (c00 + c10 + c01 + c11) * 0.25;
    let uv = rgb_to_uv_10(avg_rgb);
    let uv_base = pp.height * half_w;
    p010_out[uv_base + qy * half_w + qx] = uv.x | (uv.y << 16u);
}
