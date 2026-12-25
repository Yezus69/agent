extends RefCounted
## The stuffs the house is made of, each made once. Colours come from the points, so one stuff serves many tints.
## A name with "_l" at its end keeps its grain on things that move.

const FROM := {  # name -> [surface of the library, metres of one repeat, roughness, bump]
	"panel": ["wood/dark_wood_diff", 1.7, 0.62, 0.7], "oak": ["wood/walnut_wood_grain", 1.6, 0.6, 0.6], "plain": ["wood/wood_grain_3", 1.5, 0.8, 0.8],
	"plaster": ["plaster/white_plaster_02_diff", 1.6, 1.0, 0.8], "lime": ["plaster/cracked_concrete_wall_diff", 2.7, 1.0, 1.0], "tile": ["home/white_square_tiles", 1.1, 0.5, 1.0],
	"brick": ["brick_wall/red_brick_03_diff", 1.5, 1.0, 1.0], "stone": ["stone_wall/stone_brick_wall_001_diff", 2.4, 1.0, 1.0], "rough": ["stone_wall/rustic_stone_wall_02_diff", 1.9, 1.0, 1.0], "boards": ["planks/weathered_brown_planks_diff", 1.8, 0.95, 1.0],
	"f_parquet": ["wood/dark_wood_parquet", 2.2, 0.5, 0.6], "f_warm": ["wood/warm_wood_parquet", 2.2, 0.5, 0.6], "f_planks": ["wood/dark_wood_planks", 2.4, 0.55, 0.8], "f_brown": ["wood/warm_wood_planks", 2.4, 0.6, 0.8],
	"f_checker": ["home/checkers", 2.4, 0.25, 0.5], "f_tiles": ["floor_tiles_08/floor_tiles_08_diff", 1.6, 0.6, 1.0], "f_flower": ["home/flower_ceramic", 1.6, 0.35, 0.6], "f_black": ["home/black_square_tiles", 1.8, 0.35, 0.7],
	"f_stone": ["stone_tiles/granite_tile_04_diff", 2.2, 0.85, 1.0], "f_slab": ["stone_tiles/large_grey_tiles_diff", 3.0, 0.9, 1.0], "f_marble": ["home/black_marble_tiles", 2.0, 0.2, 0.4],
	"cloth": ["fabric/floral_jacquard_diff", 0.6, 1.0, 0.6], "linen": ["fabric/hessian_230_diff", 0.4, 1.0, 0.6], "leather": ["leather/leather_red_02_coll1", 0.7, 0.7, 0.6],
}
static var held := {}


static func of(name_: String) -> Material:
	if held.has(name_):
		return held[name_]
	var m: Material
	var k := name_.trim_suffix("_l")
	if FROM.has(k):
		var f: Array = FROM[k]
		var s: StandardMaterial3D = Lib.surface(f[0], null, f[1]).duplicate()
		s.uv1_world_triplanar = false  # the house itself stands at the origin; so all have the same switches, and the card one thing to prepare
		s.normal_enabled = true
		s.ao_enabled = true
		s.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
		s.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
		s.vertex_color_use_as_albedo = true
		s.vertex_color_is_srgb = true
		s.normal_scale = f[3]
		if s.roughness_texture == null or f[2] < 0.6:
			s.roughness_texture = null
			s.roughness = f[2]
		s.metallic_texture = null
		s.metallic = 0.0
		s.metallic_specular = 0.5 if f[2] < 0.6 else 0.3
		if k == "cloth":
			s.albedo_color = Color(2.4, 2.4, 2.4)  # its picture is dark grey: the colour comes from the points
		if k in ["cloth", "linen"]:
			s.cull_mode = BaseMaterial3D.CULL_DISABLED
			s.backlight_enabled = true
			s.backlight = Color(0.12, 0.12, 0.14)
		m = s
	else:
		match k:
			"paper":
				var p := ShaderMaterial.new()
				p.shader = preload("paper.gdshader")
				var g: StandardMaterial3D = Lib.surface("wallpaper/decrepit_wallpaper_diff", null, 2.5)
				p.set_shader_parameter("grime", g.albedo_texture)
				p.set_shader_parameter("bumps", g.normal_texture)
				m = p
			"rug":
				var p := ShaderMaterial.new()
				p.shader = preload("rug.gdshader")
				p.set_shader_parameter("weave", Lib.surface("fabric/hessian_230_diff", null, 0.3).albedo_texture)
				m = p
			"web":
				var p := ShaderMaterial.new()
				p.shader = preload("web.gdshader")
				m = p
			"mark":
				var p := ShaderMaterial.new()
				p.shader = preload("mark.gdshader")
				m = p
			"brass", "iron", "steel", "black", "white", "paint":
				var s := plain()
				s.albedo_color = {"brass": Color(0.78, 0.58, 0.28), "iron": Color(0.2, 0.2, 0.22), "steel": Color(0.6, 0.62, 0.64), "black": Color(0.03, 0.03, 0.035), "white": Color(0.85, 0.83, 0.78), "paint": Color.WHITE}[k]
				s.metallic = {"brass": 0.85, "iron": 0.6, "steel": 0.8}.get(k, 0.0)
				s.roughness = {"brass": 0.34, "iron": 0.55, "steel": 0.35, "white": 0.3, "paint": 0.55}.get(k, 0.9)
				m = s
			"glass":
				var s := StandardMaterial3D.new()
				s.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				s.albedo_color = Color(0.5, 0.62, 0.8, 0.16)
				s.roughness = 0.12
				s.metallic_specular = 0.8
				s.cull_mode = BaseMaterial3D.CULL_DISABLED
				m = s
			"water":
				var s := StandardMaterial3D.new()
				s.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
				s.albedo_color = Color(0.02, 0.025, 0.02, 0.96)
				s.roughness = 0.06
				s.metallic_specular = 0.9
				s.cull_mode = BaseMaterial3D.CULL_DISABLED
				m = s
			"glow":
				var s := StandardMaterial3D.new()
				s.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
				s.vertex_color_use_as_albedo = true
				s.vertex_color_is_srgb = true
				s.albedo_color = Color(2.2, 2.2, 2.2)
				m = s
			_:
				push_error("no stuff called " + name_)
				m = StandardMaterial3D.new()
	held[name_] = m
	return m


## A plain stuff of one colour that glows by itself.
static func shining(c: Color, power := 1.5) -> StandardMaterial3D:
	var key := "shine%s%s" % [c.to_html(), power]
	if not held.has(key):
		var s := plain()
		s.albedo_color = c
		s.emission = c
		s.emission_energy_multiplier = power
		s.roughness = 0.3
		held[key] = s
	return held[key]


## One colour, no picture.
static func plain() -> StandardMaterial3D:
	var s := StandardMaterial3D.new()
	s.vertex_color_use_as_albedo = true
	s.vertex_color_is_srgb = true
	s.emission_enabled = true
	s.emission = Color.BLACK
	return s


static var _tamed := {}
static var _bulbs := []


## The models of the library come with two dozen kinds of material. Made alike they need three, and the first picture is there much sooner.
static func tame(n: Node3D) -> Node3D:
	for x in n.find_children("*", "MeshInstance3D", true, false):
		if not x.mesh is ArrayMesh:
			continue
		if not _tamed.has(x.mesh):
			_tamed[x.mesh] = _without(x.mesh)
		x.mesh = _tamed[x.mesh]
		for i in x.mesh.get_surface_count():
			var m = x.get_active_material(i)
			if not m is BaseMaterial3D or _tamed.has(m):
				continue
			_tamed[m] = true
			var clear: bool = m.transparency != BaseMaterial3D.TRANSPARENCY_DISABLED and (m.albedo_texture != null or m.albedo_color.a < 0.98)
			m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA if clear else BaseMaterial3D.TRANSPARENCY_DISABLED
			m.cull_mode = BaseMaterial3D.CULL_DISABLED
			m.vertex_color_use_as_albedo = false
			m.vertex_color_is_srgb = false
			m.normal_enabled = x.mesh.surface_get_format(i) & Mesh.ARRAY_FORMAT_TANGENT != 0
			m.ao_enabled = false
			if m.metallic_texture == null:
				m.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
			if m.roughness_texture == null:
				m.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
			m.metallic = minf(m.metallic, 0.7)  # dull with age: bare metal is black where there is nothing to mirror
			var c: Color = m.albedo_color
			var most := maxf(c.r, maxf(c.g, c.b))
			if m.albedo_texture == null and most > 0.55:  # a white without a picture burns in the light of the torch
				m.albedo_color = Color(c.r * 0.55 / most, c.g * 0.53 / most, c.b * 0.49 / most, c.a)
			if m.emission_enabled:
				if m.emission_operator == BaseMaterial3D.EMISSION_OP_MULTIPLY:
					m.emission_operator = BaseMaterial3D.EMISSION_OP_ADD
					m.emission = Color.BLACK
				_bulbs.append([m, m.emission_energy_multiplier])
				m.emission_energy_multiplier = 0.0
	return n


## The mesh without its stiff flames (ours move) and without the lines of a drawing.
static func _without(mesh: ArrayMesh) -> ArrayMesh:
	var o := mesh
	for i in range(mesh.get_surface_count() - 1, -1, -1):
		var m := mesh.surface_get_material(i)
		if m and "flame" in m.resource_name or mesh.surface_get_primitive_type(i) != Mesh.PRIMITIVE_TRIANGLES:
			if o == mesh:
				o = mesh.duplicate()
			o.surface_remove(i)
	_tamed[o] = o
	return o


## Whether the glass of the electric lamps glows.
static func current(on: bool) -> void:
	for b in _bulbs:
		b[0].emission_energy_multiplier = b[1] if on else 0.0
