extends CompositorEffect
## Copies how far away everything is (160 x 120) out of a drawn frame.

const WIDE := 160
const HIGH := 120
const CODE := "#version 450
layout(local_size_x = 8, local_size_y = 8, local_size_z = 1) in;
layout(set = 0, binding = 0) uniform sampler2D depth;
layout(set = 0, binding = 1, std430) restrict writeonly buffer Out { float d[]; } o;
void main() {
	ivec2 p = ivec2(gl_GlobalInvocationID.xy);
	o.d[p.y * 160 + p.x] = textureLod(depth, (vec2(p) + 0.5) / vec2(160.0, 120.0), 0.0).r;
}"
var rd: RenderingDevice
var shader: RID
var pipe: RID
var sampler: RID
var out: RID


func _init() -> void:
	effect_callback_type = EFFECT_CALLBACK_TYPE_POST_TRANSPARENT
	access_resolved_depth = true
	rd = RenderingServer.get_rendering_device()
	var src := RDShaderSource.new()
	src.source_compute = CODE
	shader = rd.shader_create_from_spirv(rd.shader_compile_spirv_from_source(src))
	pipe = rd.compute_pipeline_create(shader)
	sampler = rd.sampler_create(RDSamplerState.new())
	out = rd.storage_buffer_create(WIDE * HIGH * 4)


func _render_callback(_type: int, data: RenderData) -> void:
	var b := data.get_render_scene_buffers() as RenderSceneBuffersRD
	if b == null or b.get_internal_size().x == 0:
		return
	var u := RDUniform.new()
	u.uniform_type = RenderingDevice.UNIFORM_TYPE_SAMPLER_WITH_TEXTURE
	u.binding = 0
	u.add_id(sampler)
	u.add_id(b.get_depth_layer(0))
	var v := RDUniform.new()
	v.uniform_type = RenderingDevice.UNIFORM_TYPE_STORAGE_BUFFER
	v.binding = 1
	v.add_id(out)
	var list := rd.compute_list_begin()
	rd.compute_list_bind_compute_pipeline(list, pipe)
	rd.compute_list_bind_uniform_set(list, UniformSetCacheRD.get_cache(shader, 0, [u, v]), 0)
	rd.compute_list_dispatch(list, WIDE / 8, HIGH / 8, 1)
	rd.compute_list_end()


func read() -> PackedByteArray:
	return rd.buffer_get_data(out)
