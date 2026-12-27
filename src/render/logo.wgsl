// Colours are sRGB, as in the cover extractor and the source artwork.
struct Logo {
    shadow: vec3f, tint: f32,
    primary: vec3f, crest: f32,
    highlight: vec3f, wake: f32,
    phase: f32, glint: f32, opacity: f32, padding: f32,
}
@group(0) @binding(0) var<uniform> frames: array<Logo, 3>;
@group(0) @binding(1) var artwork: texture_2d<f32>;
@group(0) @binding(2) var filtering: sampler;

struct Vertex {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) slot: u32,
}

@vertex
fn vertex(@builtin(vertex_index) index: u32, @builtin(instance_index) slot: u32) -> Vertex {
    let uv = vec2f(f32((index << 1u) & 2u), f32(index & 2u));
    return Vertex(vec4f(uv * vec2f(2., -2.) + vec2f(-1., 1.), 0., 1.), uv, slot);
}

fn to_linear(c: vec3f) -> vec3f {
    return select(pow((c + 0.055) / 1.055, vec3f(2.4)), c / 12.92, c <= vec3f(0.04045));
}

@fragment
fn fragment(in: Vertex) -> @location(0) vec4f {
    let f = frames[in.slot];
    let uv = in.uv;
    let x = uv.x;
    let base = textureSample(artwork, filtering, uv);

    // Signed vertical distance from the V2 crossbar, in icon coordinates.
    let mid = 0.724 - 0.242 * smoothstep(0.05, 0.77, x) + 0.12 * smoothstep(0.70, 0.91, x);
    let y = uv.y - mid;
    let ribbon = 1. - smoothstep(0.026, 0.084, abs(y));
    let trail = 1. - smoothstep(0.00, 0.045, abs(y - 0.062));
    let travel = 6.2831853 * (f.phase - 0.62 * x);
    let lift = f.crest * (0.012 + 0.015 * sin(travel)) * ribbon
             + f.wake * (0.009 + 0.013 * sin(travel - 0.75)) * trail;
    let displaced = textureSample(artwork, filtering, uv + vec2f(0., lift));
    // Keep both the letter's outline and its counter stationary.
    let original = mix(base.rgb, displaced.rgb, displaced.a);
    let value = max(original.r, max(original.g, original.b));
    let fold = mix(f.primary, f.shadow, smoothstep(0.40, 0.64, x));
    let dye = mix(fold, f.highlight, ribbon * 0.87);
    let hue = dye / max(0.001, max(dye.r, max(dye.g, dye.b)));
    let silk = mix(hue, vec3f(1.), 0.24 + 0.76 * smoothstep(0.57, 1., value));
    var rgb = mix(original, silk * value, f.tint * 0.90);

    let sweep = max(0., cos(6.2831853 * (f.phase - 0.75 * x - 0.10)));
    let shimmer = f.glint * ribbon * sweep * sweep * sweep;
    rgb = mix(rgb, vec3f(1.), 0.59 * shimmer + 0.17 * f.wake * trail);
    let alpha = base.a * f.opacity;
    return vec4f(to_linear(rgb) * alpha, alpha);
}
