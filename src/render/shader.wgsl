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
// x = bloom_intensity, y = brightness_gain, z = output_mode (0=SDR Rec.709, 1=HDR scRGB), w = agx_sat
@group(0) @binding(3) var<uniform> comp_params: vec4<f32>;
// Crisp offscreen Rgba8UnormSrgb egui HUD layer (hardware sRGB-decoded to linear light!)
@group(0) @binding(4) var ui_overlay_tex: texture_2d<f32>;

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
    let output_mode = comp_params.z;
    let agx_sat = comp_params.w;

    // Keep dark sky genuinely pitch-black in HDR (prevents lifted grey floor on HDR/OLED displays!)
    let sky_scale = select(1.0, 0.12, output_mode > 0.5);
    let sky_bg = rec709_to_rec2020(vec3<f32>(0.0004, 0.0014, 0.0046)) * horizon_band * sky_scale;

    let hdr_2020 = (scene_2020 + sky_bg + bloom_2020 * comp_params.x * 0.52) * comp_params.y;

    let centered = in.uv - vec2<f32>(0.5, 0.5);
    let vig = clamp(1.0 - dot(centered, centered) * 0.24, 0.76, 1.0);

    let ui = textureSample(ui_overlay_tex, comp_sampler, in.uv);

    if (output_mode > 0.5) {
        // True Native HDR on Rgba16Float scRGB Linear (KWin Wayland):
        let grounded = max(hdr_2020 - vec3<f32>(0.0015), vec3<f32>(0.0));
        let mapped_2020 = agx_hdr_rec2020(grounded, 4.5, 0.85, 1.24, agx_sat) * vig;
        let scrgb_hdr = gamut_map_2020_to_scrgb_hdr(mapped_2020) * 1.65;
        // Composite sRGB-decoded egui UI at comfortable 160-nit SDR paper white (2.0 * 80 nits)
        // with premultiplied alpha so dark glass panels stay true deep dark glass in HDR!
        let ui_hdr = ui.rgb * 2.0;
        let final_hdr = ui_hdr + scrgb_hdr * (1.0 - ui.a);
        return vec4<f32>(final_hdr, 1.0);
    }

    // SDR Output on Rgba8UnormSrgb swapchain:
    let mapped_2020 = agx_hdr_rec2020(hdr_2020, 1.04, 0.70, 1.15, agx_sat);
    let sdr_709 = gamut_map_2020_to_709(mapped_2020) * vig;
    let final_sdr = ui.rgb + sdr_709 * (1.0 - ui.a);
    return vec4<f32>(final_sdr, 1.0);
}
