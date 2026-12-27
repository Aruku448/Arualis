// Preserve the live scRGB grade at a nominal 203-nit diffuse white.
@fragment
fn fs_live_pq(in: FullscreenOut) -> @location(0) vec4<f32> {
    let rgb = composite_color(in).rgb;
    let linear = rec709_to_rec2020(rgb) * (203.0 / 10000.0) * comp.hdr_calib.w;
    let p = pow(clamp(linear, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(0.1593017578125));
    let e = (0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p);
    return vec4<f32>(pow(e, vec3<f32>(78.84375)), 1.0);
}
