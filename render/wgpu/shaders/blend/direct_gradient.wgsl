/// Direct complex blend shader for gradient fills (`Overlay` / `HardLight`).
// NOTE: The `common.wgsl` source is prepended to this before compilation.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) mult_color: vec4<f32>,
    @location(2) add_color: vec4<f32>,
    @location(3) parent_uv: vec2<f32>,
};

@group(1) @binding(0) var<uniform> transforms: array<common__Transforms, max_transforms>;

struct Gradient {
    focal_point: f32,
    interpolation: i32,
    shape: i32,
    repeat: i32,
};

@group(2) @binding(0) var<uniform> gradient: Gradient;
@group(2) @binding(1) var texture: texture_2d<f32>;
@group(2) @binding(2) var texture_sampler: sampler;
@group(3) @binding(0) var parent_texture: texture_2d<f32>;
@group(3) @binding(1) var parent_sampler: sampler;
override is_hardlight: bool = false;

@vertex
fn main_vertex(in: common__VertexInputUv, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
    let pos = common__globals.global_matrix * (transforms[instanceIndex].world_matrix * vec4<f32>(in.position.x, in.position.y, 0.0, 1.0));
    let ndc = pos.xy / pos.w;
    let parent_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return VertexOutput(pos, in.uv.xy / in.uv.z, transforms[instanceIndex].mult_color, transforms[instanceIndex].add_color, parent_uv);
}

fn find_t(uv: vec2<f32>) -> f32 {
    if (gradient.shape == 1) {
        // linear
        return uv.x;
    } if (gradient.shape == 2) {
        // radial
        return length(uv * 2.0 - 1.0);
    } else {
        // focal
        let uv = uv * 2.0 - 1.0;
        var d: vec2<f32> = vec2<f32>(gradient.focal_point, 0.0) - uv;
        let l = length(d);
        d = d / l;
        return l / (sqrt(1.0 - gradient.focal_point * gradient.focal_point * d.y * d.y) + gradient.focal_point * d.x);
    }
}

fn blend_func(src: vec3<f32>, dst: vec3<f32>) -> vec3<f32> {
    let cond = select(dst, src, is_hardlight);
    let low = 2.0 * src * dst;
    let high = 1.0 - 2.0 * (1.0 - dst) * (1.0 - src);
    return select(high, low, cond <= vec3<f32>(0.5));
}

@fragment
fn main_fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    var t: f32 = find_t(in.uv);

    if (gradient.repeat == 1) {
        // Pad
        t = saturate(t);
    } else if (gradient.repeat == 2) {
        // Reflect
        if (t < 0.0) {
            t = -t;
        }
        if ((i32(t) & 1) == 0) {
            t = fract(t);
        } else {
            t = 1.0 - fract(t);
        }
    } else if (gradient.repeat == 3) {
        // Repeat
        t = fract(t);
    }

    var color = textureSample(texture, texture_sampler, vec2<f32>(t, 0.0));
    if (gradient.interpolation != 0) {
        color = common__linear_to_srgb(color);
    }
    let out = saturate(color * in.mult_color + in.add_color);
    let alpha = saturate(out.a);
    let src = vec4<f32>(out.rgb * alpha, alpha);
    let dst = textureSample(parent_texture, parent_sampler, in.parent_uv);

    if (src.a > 0.0) {
        let src_rgb = src.rgb / src.a;
        let dst_rgb = select(vec3<f32>(0.0), dst.rgb / dst.a, dst.a > 0.0);
        return vec4<f32>(
            src.rgb * (1.0 - dst.a) + dst.rgb * (1.0 - src.a) + src.a * dst.a * blend_func(src_rgb, dst_rgb),
            src.a + dst.a * (1.0 - src.a),
        );
    } else {
        if (true) {
            discard;
        }
        return dst;
    }
}
