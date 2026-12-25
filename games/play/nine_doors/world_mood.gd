extends RefCounted
## Smooth, zero-hitch lighting/sky/fog switcher operating on Look.here when travelling between Hub, 18 World Biomes, and Final Sanctum.

const Look := preload("res://kit/look.gd")


static func apply(light_name: String, look_preset: Dictionary, seed_yaw := 0.4) -> void:
	if Look.blind or not is_instance_valid(Look.here):
		return
	var h := Look.here
	if h.sky == null or h.sun == null or h.env == null:
		return
	var effective := light_name
	if look_preset.id == "night_lamps" and effective not in ["night", "polar", "ember", "dusk", "alien"]:
		effective = "dusk" if effective in ["sunset", "dawn", "afternoon"] else "night"
	var out: Dictionary = Look.OUTDOORS.get(effective, Look.OUTDOORS.morning)
	var plain: bool = h.dress_of.get("flat_sky", false) or h.dress_of.get("simple", false)
	var high := deg_to_rad(float(out.sun[0]))
	var way := Vector3(0, sin(high), -cos(high)).rotated(Vector3.UP, seed_yaw)
	var sky: ShaderMaterial = h.sky
	sky.set_shader_parameter("inside", 0.0)
	var sky_top := Color(out.sky[0])
	var sky_side := Color(out.sky[1])
	var sky_ground := Color(out.sky[2])
	if effective == "winter":
		sky_top = Color("468ee0")
		sky_side = Color("a8d4f8")
	sky.set_shader_parameter("top", sky_top)
	sky.set_shader_parameter("side", sky_side)
	sky.set_shader_parameter("ground", sky_ground)
	sky.set_shader_parameter("sun_color", Color(out.sun[1]))
	sky.set_shader_parameter("sun_way", way)
	sky.set_shader_parameter("sun_glow", 0.25 if out.has("soft") else 0.72)
	sky.set_shader_parameter("cover", minf(float(out.clouds[0]), 1.0))
	sky.set_shader_parameter("cloud_lit", Color(out.clouds[1]))
	sky.set_shader_parameter("cloud_dark", Color(out.clouds[2]))
	sky.set_shader_parameter("softness", 0.03 if plain else 0.14)
	sky.set_shader_parameter("moon", float(out.get("moon", 0.0)))
	sky.set_shader_parameter("sun_size", float(out.get("sun_size", 0.055 if out.has("moon") else 0.0001 if out.has("soft") else 0.032)))
	sky.set_shader_parameter("stars", float(out.get("stars", 0.0)))
	sky.set_shader_parameter("nebula", float(out.get("nebula", 0.0)))
	sky.set_shader_parameter("lights", float(out.get("lights", 0.0)))
	sky.set_shader_parameter("planet", float(out.get("planet", 0.0)))
	var low := Vector3(way.x, 0, way.z).normalized()
	var up := maxf(asin(clampf(way.y, -1.0, 1.0)), deg_to_rad(22.0))
	h.sun.basis = Basis.looking_at(-(low * cos(up) + Vector3.UP * sin(up)), Vector3.UP if up < 1.5 else Vector3.RIGHT)
	h.sun.light_color = Color(out.sun[1])
	var dim_k := maxf(0.78, float(h.dress_of.get("dim", 1.0)))
	h.sun_power = maxf(0.68, 1.2 * float(out.sun[2]) * dim_k)
	h.sun.light_energy = h.sun_power
	var dark_mood: bool = (effective in ["night", "dusk", "ember", "storm", "polar", "alien"]) or (look_preset.id == "night_lamps")
	var amb_floor := 0.64 if effective in ["storm", "ember", "night"] else (0.58 if dark_mood else 0.48)
	h.env.ambient_light_energy = maxf(amb_floor, float(h.dress_of.get("lift", 1.0)) * 0.85 * float(out.fill))
	if float(out.fog[1]) > 0.0:
		h.env.fog_enabled = true
		h.env.fog_light_color = Look._paler(Color(out.fog[0]), 0.35)
		var sight := maxf(float(out.fog[1]), 28.0)
		if h.dress_of.get("simple", false):
			h.env.fog_mode = Environment.FOG_MODE_DEPTH
			h.env.fog_depth_begin = minf(20.0, sight * 0.36)
			h.env.fog_depth_end = clampf(sight, 42.0, 105.0)
			h.env.fog_density = 1.0
		else:
			h.env.fog_mode = Environment.FOG_MODE_EXPONENTIAL
			h.env.fog_density = 0.95 / sight
			h.env.fog_sky_affect = clampf(1.0 - sight / 180.0, 0.0, 0.72)
	else:
		h.env.fog_enabled = false
	if h.fill:
		h.fill.light_color = sky_side.lerp(Color.WHITE, 0.65)
		h.fill.light_energy = maxf(float(out.self), 0.42 if dark_mood else 0.14)
	if h.screen:
		h.screen.set_shader_parameter("shade", Color(out.tone[0]))
		h.screen.set_shader_parameter("light", Color(out.tone[1]))
