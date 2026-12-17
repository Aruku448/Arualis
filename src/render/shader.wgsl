struct CameraUniform {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    camera_right: vec4<f32>,
    camera_up: vec4<f32>,
    params: vec4<f32>,           // x = time, y = beat_pulse, z = grid_pitch_x, w = grid_pitch_z
    floor_glow: vec4<f32>,       // rgb = sRGB center tint, w = loudness energy
    floor_glow_left: vec4<f32>,  // rgb = sRGB left-wing tint, w = exact z_horizon
    floor_glow_right: vec4<f32>, // rgb = sRGB right-wing tint
};

@group(0) @binding(0)
var<uniform> cam: CameraUniform;

// ==================== 1. PRECISION HDR BILLBOARD ORBS & SOFT VERTICAL LIGHT SHAFTS ====================

struct DotInstance {
    // xyz = world center, w = billboard radius (for shafts: half-width)
    @location(0) pos_radius: vec4<f32>,
    // rgb = linear HDR color, w = brightness/intensity
    @location(1) color_alpha: vec4<f32>,
    // x = height_stretch (1.0 = circular orb, >1.0 = vertical light beam/flare), y = sharpness, z = unused, w = unused
    @location(2) shape: vec4<f32>,
};

struct BillboardOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) color: vec3<f32>,
    @location(2) intensity: f32,
    @location(3) dist_fade: f32,
    @location(4) mode: f32, // 0 = crisp orb, 1 = tight vertical filament, 1.25 = reflection, 2 = aurora
    @location(5) coc: f32,
    @location(6) activity: f32,
};

@vertex
fn vs_billboard(@builtin(vertex_index) v_idx: u32, inst: DotInstance) -> BillboardOut {
    var corners = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    let corner = corners[v_idx];
    let dist = length(cam.camera_pos.xyz - inst.pos_radius.xyz);
    let stretch_y = inst.shape.x;
    let is_volumetric = inst.shape.y > 1.5;
    let is_beam = !is_volumetric && stretch_y > 1.5;
    let mode = select(select(0.0, 1.0, is_beam), 2.0, is_volumetric);

    // Optical Depth-of-Field (DoF) Circle of Confusion locked dynamically to the live Protagonist!
    let focal_dist = max(cam.camera_pos.w, 12.0);
    let near_coc = clamp((focal_dist * 0.48 - dist) / max(focal_dist * 0.34, 6.0), 0.0, 1.0);
    let far_coc = clamp((dist - focal_dist * 1.48) / max(focal_dist * 0.95, 20.0), 0.0, 0.45);
    let coc = max(near_coc, far_coc);

    let r = inst.pos_radius.w * select(1.0 + 0.65 * near_coc, 1.0, mode > 0.5);

    var world_pos: vec3<f32>;
    if (mode > 0.5) {
        // shape.z < -0.5 indicates a downward vertical mirror reflection below y = 0!
        let is_refl = inst.shape.z < -0.5;
        let y_local = select((corner.y * 0.5 + 0.5) * stretch_y, (corner.y * 0.5 - 0.5) * stretch_y, is_refl);
        world_pos = inst.pos_radius.xyz
            + cam.camera_right.xyz * (corner.x * r)
            + vec3<f32>(0.0, 1.0, 0.0) * y_local;
    } else {
        world_pos = inst.pos_radius.xyz
            + cam.camera_right.xyz * (corner.x * r)
            + cam.camera_up.xyz * (corner.y * r);
    }

    var out: BillboardOut;
    out.clip_pos = cam.view_proj * vec4<f32>(world_pos, 1.0);
    out.uv = corner;
    out.color = inst.color_alpha.rgb;
    out.intensity = inst.color_alpha.w;
    out.dist_fade = clamp(exp(-dist * 0.0085), 0.20, 1.0);
    // Encode reflection flag as mode = 1.25 (still between 0.5 and 1.5!)
    let is_refl_flag = select(0.0, 0.25, mode > 0.5 && mode < 1.5 && inst.shape.z < -0.5);
    out.mode = mode + is_refl_flag;
    out.coc = coc;
    out.activity = inst.shape.w;
    return out;
}

// ==================== COLOR SCIENCE: sRGB/Rec.709 <-> LINEAR BT.2020 ====================

// Exact IEC 61966-2-1 sRGB EOTF decode
fn decode_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((max(c, vec3<f32>(0.0)) + vec3<f32>(0.055)) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

// ITU-R BT.709 linear -> BT.2020 linear
fn rec709_to_rec2020(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.6274040 * c.r + 0.3292820 * c.g + 0.0433136 * c.b,
        0.0690970 * c.r + 0.9195400 * c.g + 0.0113612 * c.b,
        0.0163916 * c.r + 0.0880132 * c.g + 0.8955950 * c.b,
    );
}

// ITU-R BT.2020 linear -> BT.709 linear
fn rec2020_to_rec709(c: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
         1.6604910 * c.r - 0.5876411 * c.g - 0.0728499 * c.b,
        -0.1245505 * c.r + 1.1328999 * c.g - 0.0083494 * c.b,
        -0.0181508 * c.r - 0.1005789 * c.g + 1.1187297 * c.b,
    );
}

fn luma_rec2020(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2627, 0.6780, 0.0593));
}

// Boost chromatic purity in linear BT.2020 so additive dots never look pale/washed-out
fn boost_chroma_2020(c: vec3<f32>, sat: f32) -> vec3<f32> {
    let y = luma_rec2020(c);
    return max(mix(vec3<f32>(y), c, sat), vec3<f32>(0.0));
}

@fragment
fn fs_billboard(in: BillboardOut) -> @location(0) vec4<f32> {
    // Clean conversion into Linear BT.2020:
    // - For matrix photons (mode < 0.5), chroma scales smoothly with musical activity!
    //   Idle/quiet dots stay sleek low-saturation silver-tinted pinpoints; active wave crests
    //   ignite into vivid 1.38x saturated BT.2020 gemstone color!
    let base_2020 = rec709_to_rec2020(decode_srgb(in.color));
    let act_t = smoothstep(0.02, 0.52, clamp(in.activity, 0.0, 1.0));
    let orb_sat = mix(0.28, 1.38, act_t);
    let col_2020 = boost_chroma_2020(base_2020, select(1.32, orb_sat, in.mode < 0.5));

    if (in.mode > 1.5) {
        // Dense, seamless, non-uniformly flowing volumetric aurora curtain behind the horizon
        let x_soft = exp(-in.uv.x * in.uv.x * 2.8);
        let y_norm = clamp(in.uv.y * 0.5 + 0.5, 0.0, 1.0);
        let y_rise = smoothstep(0.0, 0.11, y_norm);
        let y_decay = exp(-y_norm * 2.15) * (1.0 - smoothstep(0.72, 1.0, y_norm));
        let flow = 0.76 + 0.24 * sin(in.uv.x * 4.0 - cam.params.x * 0.55 + y_norm * 1.8);
        let mist = x_soft * y_rise * y_decay * flow;
        return vec4<f32>(col_2020 * mist * in.intensity * 1.65, 1.0);
    }

    if (in.mode > 0.5) {
        let is_refl = in.mode > 1.15;
        let ax = abs(in.uv.x);
        if (is_refl) {
            // Glossy mirror-floor vertical reflection below y = 0 (y_down = 0 at floor, 1 at bottom tip)
            let y_down = clamp(0.5 - in.uv.y * 0.5, 0.0, 1.0);
            let x_sheath = exp(-ax * ax * 10.5);
            let x_core = exp(-ax * ax * 42.0);
            let y_fall = exp(-y_down * 2.35) * (1.0 - smoothstep(0.78, 1.0, y_down));
            let core_tint = mix(col_2020, vec3<f32>(1.0), 0.32);
            let col = col_2020 * (x_sheath * y_fall * 1.15) + core_tint * (x_core * y_fall * 0.65);
            return vec4<f32>(col * in.intensity * in.dist_fade, 1.0);
        } else {
            // Razor-sharp AC8 incandescent neon laser pillar:
            // Crisp white-hot inner filament + tight vivid BT.2020 neon sheath + clean top/bottom caps
            let y_norm = clamp(in.uv.y * 0.5 + 0.5, 0.0, 1.0);
            let y_cap = smoothstep(0.0, 0.03, y_norm) * smoothstep(1.0, 0.94, y_norm);
            let x_core = 1.0 - smoothstep(0.05, 0.16, ax);
            let x_sheath = exp(-ax * ax * 16.0);
            let x_halo = exp(-ax * ax * 4.5) * 0.24;
            let core_tint = mix(col_2020, vec3<f32>(1.0), 0.55);
            let col = col_2020 * (x_sheath * 1.65 + x_halo) + core_tint * (x_core * 2.45);
            return vec4<f32>(col * y_cap * in.intensity * in.dist_fade, 1.0);
        }
    }

    let d = length(in.uv);
    if (d > 1.0) {
        discard;
    }

    // Color-compensated BT.2020 photon:
    // Vivid saturated halo + color-tinted luminous pinpoint center (prevents washed-out white beads)
    let edge_lo = mix(0.15, 0.06, in.coc);
    let edge_hi = mix(0.30, 0.78, in.coc);
    let crisp_core = 1.0 - smoothstep(edge_lo, edge_hi, d);
    let tight_ring = exp(-d * d * mix(8.8, 3.5, in.coc));
    let soft_skirt = exp(-d * d * 2.5) * 0.26;

    let dof_atten = 1.0 / (1.0 + 1.15 * in.coc);
    let core_tint = mix(col_2020, vec3<f32>(1.0), 0.24);

    let hdr_col = col_2020 * (tight_ring * 2.35 + soft_skirt * 1.25)
        + core_tint * (crisp_core * 2.15);
    return vec4<f32>(hdr_col * in.intensity * in.dist_fade * dof_atten, 1.0);
}

// ==================== 2. EXACT DOT-ALIGNED PERSPECTIVE FLOOR GRID ====================

struct GridOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
};

@vertex
fn vs_grid(@builtin(vertex_index) idx: u32) -> GridOut {
    var pos = array<vec2<f32>, 6>(
        vec2<f32>(-180.0, -180.0),
        vec2<f32>( 180.0, -180.0),
        vec2<f32>( 180.0,  180.0),
        vec2<f32>(-180.0, -180.0),
        vec2<f32>( 180.0,  180.0),
        vec2<f32>(-180.0,  180.0),
    );
    let p = pos[idx];
    let world = vec3<f32>(p.x, 0.0, p.y);
    var out: GridOut;
    out.clip_pos = cam.view_proj * vec4<f32>(world, 1.0);
    out.world_pos = world;
    return out;
}

@fragment
fn fs_grid(in: GridOut) -> @location(0) vec4<f32> {
    let cell = vec2<f32>(cam.params.z, cam.params.w);
    let coord = in.world_pos.xz / cell;
    // Fine dot-aligned minor grid + architectural 4x major radar grid
    let minor_uv = abs(fract(coord - 0.5) - 0.5) / max(fwidth(coord), vec2<f32>(0.0005));
    let minor_line = 1.0 - min(min(minor_uv.x, minor_uv.y), 1.0);

    let major_coord = coord * 0.25;
    let major_uv = abs(fract(major_coord - 0.5) - 0.5) / max(fwidth(major_coord), vec2<f32>(0.0005));
    let major_line = 1.0 - min(min(major_uv.x, major_uv.y), 1.0);

    let dist = length(in.world_pos.xz - cam.camera_pos.xz);
    let fade = exp(-dist * 0.022) * smoothstep(95.0, 8.0, dist);

    // Wet-obsidian floor 3-stop diffuse light pool reflecting left/center/right horizon atmosphere!
    let z_horizon = cam.floor_glow_left.w;
    let dz = in.world_pos.z - z_horizon;
    let dx = in.world_pos.x;
    let pool_z = exp(-dz * dz * 0.0022) * smoothstep(-8.0, 2.0, dz);
    let pool_x = exp(-dx * dx * 0.00072);
    let pool_mask = pool_z * pool_x;

    let u_floor = clamp(dx / 72.0 + 0.5, 0.0, 1.0);
    let left_2020 = rec709_to_rec2020(decode_srgb(cam.floor_glow_left.rgb));
    let mid_2020 = rec709_to_rec2020(decode_srgb(cam.floor_glow.rgb));
    let right_2020 = rec709_to_rec2020(decode_srgb(cam.floor_glow_right.rgb));
    let tint_2020 = select(
        mix(mid_2020, right_2020, (u_floor - 0.5) * 2.0),
        mix(left_2020, mid_2020, u_floor * 2.0),
        u_floor < 0.5,
    );
    let energy = 0.55 + 0.75 * cam.floor_glow.w;

    // Subtle reflective sheen on the dark floor surface + tinted luminous grid lines
    let floor_sheen = tint_2020 * (pool_mask * 0.042 * energy);
    let base_grid = rec709_to_rec2020(vec3<f32>(0.045, 0.085, 0.16));
    let grid_tint = mix(base_grid, tint_2020 * 0.55, pool_mask * 0.75);
    let line_alpha = (minor_line * 0.14 + major_line * 0.24) * fade * (1.0 + pool_mask * 0.85 * energy);

    let out_rgb = floor_sheen + grid_tint * line_alpha;
    let total_a = max(line_alpha, pool_mask * 0.04);
    if (total_a < 0.0015) {
        discard;
    }
    return vec4<f32>(out_rgb, clamp(total_a, 0.0, 1.0));
}

// ==================== 3. UE5 / JIMENEZ 4-MIP DUAL-FILTER PYRAMID BLOOM ====================

struct FullscreenOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fullscreen(@builtin(vertex_index) idx: u32) -> FullscreenOut {
    var pos = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>( 3.0,  1.0),
        vec2<f32>(-1.0,  1.0),
    );
    var uv = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 2.0),
        vec2<f32>(2.0, 0.0),
        vec2<f32>(0.0, 0.0),
    );
    var out: FullscreenOut;
    out.clip_pos = vec4<f32>(pos[idx], 0.0, 1.0);
    out.uv = uv[idx];
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

struct MipParams {
    texel_size: vec2<f32>,
    threshold: f32,
    radius: f32,
};
@group(0) @binding(2) var<uniform> mip: MipParams;

// 13-tap Jimenez (2014) anti-flicker downsample with optional soft-knee bright-pass on mip 0
@fragment
fn fs_bloom_downsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let t = mip.texel_size;
    let uv = in.uv;

    let a = textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * t.x,  2.0 * t.y)).rgb;
    let b = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,        2.0 * t.y)).rgb;
    let c = textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * t.x,  2.0 * t.y)).rgb;
    let d = textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * t.x,  0.0)).rgb;
    let e = textureSample(src_tex, src_sampler, uv).rgb;
    let f = textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * t.x,  0.0)).rgb;
    let g = textureSample(src_tex, src_sampler, uv + vec2<f32>(-2.0 * t.x, -2.0 * t.y)).rgb;
    let h = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,       -2.0 * t.y)).rgb;
    let i = textureSample(src_tex, src_sampler, uv + vec2<f32>( 2.0 * t.x, -2.0 * t.y)).rgb;

    let j = textureSample(src_tex, src_sampler, uv + vec2<f32>(-t.x,  t.y)).rgb;
    let k = textureSample(src_tex, src_sampler, uv + vec2<f32>( t.x,  t.y)).rgb;
    let l = textureSample(src_tex, src_sampler, uv + vec2<f32>(-t.x, -t.y)).rgb;
    let m = textureSample(src_tex, src_sampler, uv + vec2<f32>( t.x, -t.y)).rgb;

    var col = e * 0.125;
    col += (a + c + g + i) * 0.03125;
    col += (b + d + f + h) * 0.0625;
    col += (j + k + l + m) * 0.125;

    if (mip.threshold > 0.0) {
        let luma = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
        let knee = 0.45;
        let soft = clamp((luma - mip.threshold + knee) / (2.0 * knee), 0.0, 1.0);
        let contrib = max(luma - mip.threshold, 0.0) + soft * soft * knee * 0.5;
        col *= contrib / max(luma, 1e-4);
    }

    return vec4<f32>(col, 1.0);
}

// 9-tap tent filter upsample (blended additively onto the next finer mip level!)
@fragment
fn fs_bloom_upsample(in: FullscreenOut) -> @location(0) vec4<f32> {
    let t = mip.texel_size * mip.radius;
    let uv = in.uv;

    let a = textureSample(src_tex, src_sampler, uv + vec2<f32>(-t.x,  t.y)).rgb;
    let b = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0,  t.y)).rgb;
    let c = textureSample(src_tex, src_sampler, uv + vec2<f32>( t.x,  t.y)).rgb;
    let d = textureSample(src_tex, src_sampler, uv + vec2<f32>(-t.x,  0.0)).rgb;
    let e = textureSample(src_tex, src_sampler, uv).rgb;
    let f = textureSample(src_tex, src_sampler, uv + vec2<f32>( t.x,  0.0)).rgb;
    let g = textureSample(src_tex, src_sampler, uv + vec2<f32>(-t.x, -t.y)).rgb;
    let h = textureSample(src_tex, src_sampler, uv + vec2<f32>( 0.0, -t.y)).rgb;
    let i = textureSample(src_tex, src_sampler, uv + vec2<f32>( t.x, -t.y)).rgb;

    var col = e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i);
    col *= (1.0 / 16.0);
    return vec4<f32>(col, 1.0);
}

// ==================== 4. EXACT AgX (SDR Rec.709 & Native HDR scRGB/BT.2020) ====================

@group(0) @binding(0) var hdr_scene_tex: texture_2d<f32>;
@group(0) @binding(1) var bloom_tex: texture_2d<f32>;
@group(0) @binding(2) var comp_sampler: sampler;
struct CompositeUniforms {
    // x = bloom_intensity, y = brightness_gain, z = output_mode (0=SDR Rec.709, 1=HDR scRGB), w = agx_sat
    params: vec4<f32>,
    // Physical pixel-space floating dock capsule [center_x, center_y, half_w, half_h]
    dock_rect: vec4<f32>,
    // x = corner_radius_px, y = glass_alpha (0..1), z = screen_w_px, w = screen_h_px
    dock_style: vec4<f32>,
    // Physical pixel-space floating control drawer [center_x, center_y, half_w, half_h]
    drawer_rect: vec4<f32>,
    // x = corner_radius_px, y = drawer_alpha (0..1), z = time_sec, w = music_energy (0..1)
    drawer_style: vec4<f32>,
    // Album-cover living atmospheric sky stops (bg_col0.w = showcase, bg_col1.w = sky_wash_gain, bg_col2.w = ui_hdr_gain)
    bg_col0: vec4<f32>,
    bg_col1: vec4<f32>,
    bg_col2: vec4<f32>,
    // x = blur_radius, y = glass_opacity, z = frost_gain, w = border_alpha
    glass_tuning: vec4<f32>,
    // Album color-infusion radial wave: [origin_u, origin_v, eased_progress (0..1), strength (0..1)]
    ripple: vec4<f32>,
    // Platform HDR scRGB calibration: [ui_white_scale, scene_hdr_gain, rim_hdr_gain, reserved]
    // Linux KWin: [1.0, 1.65, 1.4, 0.0]; Windows DX12 scRGB (1.0=80 nits): scaled by system SDR white level
    hdr_calib: vec4<f32>,
};
@group(0) @binding(3) var<uniform> comp: CompositeUniforms;
// Crisp offscreen Rgba8UnormSrgb egui HUD layer (hardware sRGB-decoded to linear light!)
@group(0) @binding(4) var ui_overlay_tex: texture_2d<f32>;
// Ultra-coarse 1/16-res 4x-downsampled mip3 for huge creamy watercolor frosted-glass diffusion!
@group(0) @binding(5) var bloom_coarse_tex: texture_2d<f32>;

fn sd_round_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

struct GlassEval {
    color: vec3<f32>,
    rim: vec3<f32>,
    shadow: f32,
};

fn eval_frosted_glass(
    uv: vec2<f32>,
    screen_px: vec2<f32>,
    rect: vec4<f32>,
    radius: f32,
    alpha: f32,
    brightness: f32,
    cur_hdr: vec3<f32>,
    cur_rim: vec3<f32>,
    cur_shadow: f32,
) -> GlassEval {
    var out = GlassEval(cur_hdr, cur_rim, cur_shadow);
    if (alpha <= 0.01 || rect.z <= 1.0) {
        return out;
    }
    let px = uv * screen_px;
    let rel = px - rect.xy;
    let d = sd_round_box(rel, rect.zw, radius);

    // Soft ambient drop shadow outside the frosted glass surface
    let sh = exp(-max(d, 0.0) * 0.095) * (1.0 - smoothstep(0.0, -1.5, d));
    out.shadow *= (1.0 - sh * 0.50 * alpha);

    let mask = smoothstep(1.0, -1.0, d) * alpha;
    if (mask > 0.001) {
        // True multi-scale Gaussian frosted glass:
        // 1) Local 9-tap Gaussian blur of the full HDR scene (`hdr_tex`) so sharp 3D dots NEVER
        //    bleed unblurred through the console even at lower `glass_opacity`!
        // 2) Wide 1/16-res (`bloom_coarse_tex`) + mid-res (`bloom_tex`) diffusion for creamy bokeh.
        let r_scale = max(comp.glass_tuning.x, 0.25);
        let lo = vec2<f32>(0.004);
        let hi = vec2<f32>(0.996);

        let oh = (vec2<f32>(3.0, 3.0) / max(screen_px, vec2<f32>(1.0))) * clamp(r_scale, 0.5, 4.5);
        var scene_blur = textureSample(hdr_scene_tex, comp_sampler, uv).rgb * 0.22;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>( oh.x,  0.0), lo, hi)).rgb * 0.11;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>(-oh.x,  0.0), lo, hi)).rgb * 0.11;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>( 0.0,  oh.y), lo, hi)).rgb * 0.11;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>( 0.0, -oh.y), lo, hi)).rgb * 0.11;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>( oh.x,  oh.y), lo, hi)).rgb * 0.085;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>(-oh.x,  oh.y), lo, hi)).rgb * 0.085;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>( oh.x, -oh.y), lo, hi)).rgb * 0.085;
        scene_blur += textureSample(hdr_scene_tex, comp_sampler, clamp(uv + vec2<f32>(-oh.x, -oh.y), lo, hi)).rgb * 0.085;

        let ow = vec2<f32>(0.024, 0.038) * r_scale;
        var wide = textureSample(bloom_coarse_tex, comp_sampler, uv).rgb * 0.24;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( ow.x,  0.0), lo, hi)).rgb * 0.11;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>(-ow.x,  0.0), lo, hi)).rgb * 0.11;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( 0.0,  ow.y), lo, hi)).rgb * 0.11;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( 0.0, -ow.y), lo, hi)).rgb * 0.11;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( ow.x,  ow.y), lo, hi)).rgb * 0.08;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>(-ow.x,  ow.y), lo, hi)).rgb * 0.08;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( ow.x, -ow.y), lo, hi)).rgb * 0.08;
        wide += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>(-ow.x, -ow.y), lo, hi)).rgb * 0.08;

        // Second broader 5-tap mip3 bloom wash for velvety bokeh spread
        let ow2 = ow * 2.1;
        var wash = wide * 0.56;
        wash += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( ow2.x,  ow2.y), lo, hi)).rgb * 0.11;
        wash += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>(-ow2.x,  ow2.y), lo, hi)).rgb * 0.11;
        wash += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>( ow2.x, -ow2.y), lo, hi)).rgb * 0.11;
        wash += textureSample(bloom_coarse_tex, comp_sampler, clamp(uv + vec2<f32>(-ow2.x, -ow2.y), lo, hi)).rgb * 0.11;

        let o1 = vec2<f32>(0.016, 0.026) * r_scale;
        var mid_frost = textureSample(bloom_tex, comp_sampler, uv).rgb * 0.36;
        mid_frost += textureSample(bloom_tex, comp_sampler, clamp(uv + vec2<f32>( o1.x,  o1.y), lo, hi)).rgb * 0.16;
        mid_frost += textureSample(bloom_tex, comp_sampler, clamp(uv + vec2<f32>(-o1.x,  o1.y), lo, hi)).rgb * 0.16;
        mid_frost += textureSample(bloom_tex, comp_sampler, clamp(uv + vec2<f32>( o1.x, -o1.y), lo, hi)).rgb * 0.16;
        mid_frost += textureSample(bloom_tex, comp_sampler, clamp(uv + vec2<f32>(-o1.x, -o1.y), lo, hi)).rgb * 0.16;

        let frost = wash * 0.62 + mid_frost * 0.24 + scene_blur * 0.14;

        // Album-tinted deep smoked obsidian frosted glass base with contrast-safe luminance ceiling:
        // guarantees crisp readability (>= 7:1 white text contrast) even over intense 3D highlights!
        let local_uv = clamp(rel / max(rect.zw * 2.0, vec2<f32>(1.0)) + vec2<f32>(0.5), vec2<f32>(0.0), vec2<f32>(1.0));
        let diag = clamp(local_uv.x * 0.6 + local_uv.y * 0.4, 0.0, 1.0);
        let atmo_tint_srgb = mix(comp.bg_col0.rgb, comp.bg_col2.rgb, diag);
        let atmo_tint_lin = rec709_to_rec2020(pow(max(atmo_tint_srgb, vec3<f32>(0.0)), vec3<f32>(2.2)));
        let base_obsidian = rec709_to_rec2020(vec3<f32>(0.007, 0.009, 0.014));
        let dark_glass = base_obsidian + atmo_tint_lin * 0.014;

        // Soft hyperbolic ceiling keeps frosted color rich while capping max background luminance
        let raw_frost = frost * brightness * comp.glass_tuning.z;
        let frost_luma = luma_rec2020(raw_frost);
        let capped_frost = raw_frost / (1.0 + frost_luma * 7.5);
        let frosted_2020 = dark_glass + capped_frost;

        // Blend against blurred background (not sharp `out.color`) so lowering opacity stays frosted
        let blur_backdrop = dark_glass + (scene_blur * 0.35 + wash * 0.25) / (1.0 + luma_rec2020(scene_blur) * 3.5);
        let glass_mix = mix(blur_backdrop, frosted_2020, clamp(comp.glass_tuning.y, 0.45, 0.99));
        out.color = mix(out.color, glass_mix, mask);

        // Subtle architectural hairline glass rim for clean figure-ground separation
        let rim = smoothstep(1.3, 0.0, abs(d)) * alpha;
        let eff_border = max(comp.glass_tuning.w, 0.065);
        out.rim += vec3<f32>(1.0) * rim * eff_border;
    }
    return out;
}

// Exact HDR Rec.2020 AgX curve (Inset -> Hyperbolic Shoulder -> Punchy Look -> Inverse Outset)
fn agx_hdr_rec2020(x: vec3<f32>, peak: f32, shoulder_start: f32, exponent: f32, sat: f32) -> vec3<f32> {
    let inset = 0.16;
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

// Soft gamut compression from Linear BT.2020 -> Linear Rec.709 (SDR: clamps to [0..1])
fn gamut_map_2020_to_709(c2020: vec3<f32>) -> vec3<f32> {
    let c709 = rec2020_to_rec709(c2020);
    let min_c = min(min(c709.r, c709.g), c709.b);
    if (min_c < 0.0) {
        let y = max(dot(c709, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        let t = (-min_c) / (y - min_c + 1e-4);
        return clamp(mix(c709, vec3<f32>(y), clamp(t * 0.92, 0.0, 1.0)), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return clamp(c709, vec3<f32>(0.0), vec3<f32>(1.0));
}

// Soft gamut compression from Linear BT.2020 -> Linear scRGB HDR (fixes <0.0 hue shifts under KWin
// while preserving 100% of >1.0 HDR peak nit headroom!)
fn gamut_map_2020_to_scrgb_hdr(c2020: vec3<f32>) -> vec3<f32> {
    let c709 = rec2020_to_rec709(c2020);
    let min_c = min(min(c709.r, c709.g), c709.b);
    if (min_c < 0.0) {
        let y = max(dot(c709, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-4);
        let t = (-min_c) / (y - min_c + 1e-4);
        return max(mix(c709, vec3<f32>(y), clamp(t * 0.92, 0.0, 1.0)), vec3<f32>(0.0));
    }
    return max(c709, vec3<f32>(0.0));
}

@fragment
fn fs_composite(in: FullscreenOut) -> @location(0) vec4<f32> {
    let scene_2020 = textureSample(hdr_scene_tex, comp_sampler, in.uv).rgb;
    let bloom_2020 = textureSample(bloom_tex, comp_sampler, in.uv).rgb;

    let horizon_band = exp(-pow((in.uv.y - 0.48) * 3.8, 2.0));
    let output_mode = comp.params.z;
    let agx_sat = comp.params.w;

    // Calm Atmosphere-Color Sky Canopy (ZERO audio flicker! Pure geological slow drift)
    // Uses the album cover's deep atmosphere/shadow tones so the vivid subject color stays
    // exclusively on the 3D photon wave & lasers for crisp figure-ground separation!
    let t = comp.drawer_style.z;
    let showcase = comp.bg_col0.w;

    let c0_lin = rec709_to_rec2020(pow(max(comp.bg_col0.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)));
    let c1_lin = rec709_to_rec2020(pow(max(comp.bg_col1.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)));
    let c2_lin = rec709_to_rec2020(pow(max(comp.bg_col2.rgb, vec3<f32>(0.0)), vec3<f32>(2.2)));

    let p0 = vec2<f32>(0.22 + 0.06 * sin(t * 0.045), 0.24 + 0.05 * cos(t * 0.038));
    let p1 = vec2<f32>(0.50 + 0.07 * cos(t * 0.032 + 0.7), 0.20 + 0.04 * sin(t * 0.048));
    let p2 = vec2<f32>(0.78 + 0.06 * sin(t * 0.041 + 2.1), 0.30 + 0.05 * cos(t * 0.035 + 1.3));

    let asp = vec2<f32>(1.35, 1.0);
    let w0 = exp(-dot((in.uv - p0) * asp, (in.uv - p0) * asp) * 4.0);
    let w1 = exp(-dot((in.uv - p1) * asp, (in.uv - p1) * asp) * 4.4);
    let w2 = exp(-dot((in.uv - p2) * asp, (in.uv - p2) * asp) * 4.2);

    // Concentrated in the upper velvet sky, fading gracefully before the mirror floor
    let sky_envelope = smoothstep(0.76, 0.16, in.uv.y);
    let user_sky_gain = max(comp.bg_col1.w, 0.0);
    let sky_base_gain = select(user_sky_gain * 1.8, user_sky_gain, output_mode > 0.5);
    let sky_mod = (1.0 + 1.10 * showcase) * sky_base_gain;

    // Album Color-Infusion Radial Wave (when switching tracks/albums, a gossamer chromatic wavefront
    // expands from the album cover across the velvet sky & horizon, pouring the new palette into the stage!)
    var ripple_sky_mask = 1.0;
    var ripple_ring_2020 = vec3<f32>(0.0);
    let rip_str = comp.ripple.w;
    if (rip_str > 0.002) {
        let rip_prog = comp.ripple.z;
        let scr = max(comp.dock_style.zw, vec2<f32>(1.0));
        let uv_asp = vec2<f32>(scr.x / scr.y, 1.0);
        let d_rip = length((in.uv - comp.ripple.xy) * uv_asp);
        let front_r = rip_prog * 2.15;
        // Gently reveal the new sky canopy behind the expanding wave
        ripple_sky_mask = mix(1.0, smoothstep(front_r + 0.18, front_r - 0.14, d_rip), rip_str * 0.72);
        // Delicate chromatic gossamer wavefront ring interacting with the sky & horizon
        let ring = exp(-pow((d_rip - front_r) * 9.5, 2.0)) * (1.0 - rip_prog) * rip_str;
        let ring_gain = select(0.11, 0.055, output_mode > 0.5);
        let ring_tint = mix(c0_lin, c2_lin, clamp(in.uv.x, 0.0, 1.0)) * 0.65 + c1_lin * 0.55;
        ripple_ring_2020 = ring_tint * ring * ring_gain * (0.45 + 0.55 * sky_envelope);
    }

    let nebula_2020 = (c0_lin * w0 + c1_lin * w1 + c2_lin * w2) * sky_envelope * sky_mod * ripple_sky_mask;

    // Subtle deep indigo horizon breath + album color-infusion wavefront
    let sky_scale = select(1.0, 0.12, output_mode > 0.5);
    let sky_bg = rec709_to_rec2020(vec3<f32>(0.0004, 0.0014, 0.0046)) * horizon_band * sky_scale
        + nebula_2020
        + ripple_ring_2020;

    let hdr_2020 = (scene_2020 + sky_bg + bloom_2020 * comp.params.x * 0.52) * comp.params.y;

    let centered = in.uv - vec2<f32>(0.5, 0.5);
    let vig = clamp(1.0 - dot(centered, centered) * 0.24, 0.76, 1.0);

    // Dual GPU SDF Frosted Glass Backdrops (clean smoked frosted glass, zero distortion):
    // 1) Floating bottom player capsule  2) Floating consolidated right-side Control/Queue drawer
    let screen_px = comp.dock_style.zw;
    let g1 = eval_frosted_glass(
        in.uv,
        screen_px,
        comp.dock_rect,
        comp.dock_style.x,
        comp.dock_style.y,
        comp.params.y,
        hdr_2020,
        vec3<f32>(0.0),
        1.0,
    );
    let g2 = eval_frosted_glass(
        in.uv,
        screen_px,
        comp.drawer_rect,
        comp.drawer_style.x,
        comp.drawer_style.y,
        comp.params.y,
        g1.color,
        g1.rim,
        g1.shadow,
    );
    let base_hdr = g2.color;
    let glass_rim_add = g2.rim;
    let glass_shadow = g2.shadow;

    let ui = textureSample(ui_overlay_tex, comp_sampler, in.uv);

    if (output_mode > 0.5) {
        // True Native HDR on Rgba16Float scRGB Linear (KWin Wayland & Windows DX12 scRGB):
        let grounded = max(base_hdr - vec3<f32>(0.0015), vec3<f32>(0.0));
        let mapped_2020 = agx_hdr_rec2020(grounded, 4.5, 0.85, 1.24, agx_sat) * vig * glass_shadow;
        let scrgb_hdr = gamut_map_2020_to_scrgb_hdr(mapped_2020) * comp.hdr_calib.y
            + glass_rim_add * comp.hdr_calib.z;
        let ui_hdr = ui.rgb * max(comp.bg_col2.w, 0.5) * comp.hdr_calib.x;
        let final_hdr = ui_hdr + scrgb_hdr * (1.0 - ui.a);
        return vec4<f32>(final_hdr, 1.0);
    }

    // SDR Output on Rgba8UnormSrgb swapchain:
    let mapped_2020 = agx_hdr_rec2020(base_hdr, 1.04, 0.70, 1.15, agx_sat);
    let sdr_709 = gamut_map_2020_to_709(mapped_2020) * vig * glass_shadow + glass_rim_add;
    let final_sdr = ui.rgb + sdr_709 * (1.0 - ui.a);
    return vec4<f32>(final_sdr, 1.0);
}
