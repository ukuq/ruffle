/// Direct complex blend shader for bitmap shape fills (`Overlay` / `HardLight`).
// NOTE: The `common.wgsl` source is prepended to this before compilation.

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
    @location(1) mult_color: vec4<f32>,
    @location(2) add_color: vec4<f32>,
    @location(3) parent_uv: vec2<f32>,
};

@group(1) @binding(0) var<uniform> transforms: array<common__Transforms, max_transforms>;
@group(2) @binding(0) var texture: texture_2d<f32>;
@group(2) @binding(1) var texture_sampler: sampler;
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

fn blend_func(src: vec3<f32>, dst: vec3<f32>) -> vec3<f32> {
    let cond = select(dst, src, is_hardlight);
    let low = 2.0 * src * dst;
    let high = 1.0 - 2.0 * (1.0 - dst) * (1.0 - src);
    return select(high, low, cond <= vec3<f32>(0.5));
}

@fragment
fn main_fragment(in: VertexOutput) -> @location(0) vec4<f32> {
    var color: vec4<f32> = textureSample(texture, texture_sampler, in.uv);
    // Texture is premultiplied by alpha.
    // Unmultiply alpha, apply color transform, remultiply alpha.
    if (color.a > 0.0) {
        color = vec4<f32>(color.rgb / color.a, color.a);
        color = saturate(color * in.mult_color + in.add_color);
        color = vec4<f32>(color.rgb * color.a, color.a);
    }
    let dst = textureSample(parent_texture, parent_sampler, in.parent_uv);

    if (color.a > 0.0) {
        let src_rgb = color.rgb / color.a;
        let dst_rgb = select(vec3<f32>(0.0), dst.rgb / dst.a, dst.a > 0.0);
        return vec4<f32>(
            color.rgb * (1.0 - dst.a) + dst.rgb * (1.0 - color.a) + color.a * dst.a * blend_func(src_rgb, dst_rgb),
            color.a + dst.a * (1.0 - color.a),
        );
    } else {
        if (true) {
            discard;
        }
        return dst;
    }
}
