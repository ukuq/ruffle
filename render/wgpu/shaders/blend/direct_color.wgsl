/// Direct complex blend shader for solid color fills (`Overlay` / `HardLight`).
// NOTE: The `common.wgsl` source is prepended to this before compilation.

struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) parent_uv: vec2<f32>,
};

@group(1) @binding(0) var<uniform> transforms: array<common__Transforms, max_transforms>;
@group(2) @binding(0) var parent_texture: texture_2d<f32>;
@group(2) @binding(1) var parent_sampler: sampler;
override is_hardlight: bool = false;

@vertex
fn main_vertex(in: VertexInput, @builtin(instance_index) instanceIndex: u32) -> VertexOutput {
    let pos = common__globals.global_matrix * (transforms[instanceIndex].world_matrix * vec4<f32>(in.position.x, in.position.y, 0.0, 1.0));
    let color = saturate(in.color * transforms[instanceIndex].mult_color + transforms[instanceIndex].add_color);
    let ndc = pos.xy / pos.w;
    let parent_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return VertexOutput(pos, vec4<f32>(color.rgb * color.a, color.a), parent_uv);
}

fn blend_func(src: vec3<f32>, dst: vec3<f32>) -> vec3<f32> {
    let cond = select(dst, src, is_hardlight);
    let low = 2.0 * src * dst;
    let high = 1.0 - 2.0 * (1.0 - dst) * (1.0 - src);
    return select(high, low, cond <= vec3<f32>(0.5));
}

@fragment
fn main_fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    let dst = textureSample(parent_texture, parent_sampler, in.parent_uv);
    let src = in.color;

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
