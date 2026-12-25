extends RefCounted
## Morning in the house: a sky, a low sun through real windows, soft window light, lamps.

const J := preload("res://play/strange_kitchen/joinery.gd")
const UP := Vector3.UP

var sun: DirectionalLight3D
var env: Environment


func make(game: Node3D, plan, lamps: Array, r: RandomNumberGenerator) -> void:
	var house = plan.h
	var skies := ["outdoor/golf_course_sunrise", "outdoor/meadow_2", "outdoor/green_sanctuary", "outdoor/sunny_vondelpark", "outdoor/kiara_1_dawn", "outdoor/limpopo_golf_course", "outdoor/lauter_waterfall", "outdoor/flower_road"]
	var pick: String = skies[r.randi() % skies.size()]
	var grey := pick in ["outdoor/lauter_waterfall"]
	var warm := r.randf_range(0.0, 1.0)
	# the sun comes in over the garden, low, so that it reaches the floor of the kitchen
	var gf: Transform3D = Transform3D()
	var side: String = plan.garden_door.side_a
	gf = house.side(plan.garden_door.a, side)
	var out := -gf.basis.z  # away from the house
	var yaw := atan2(out.x, out.z) + r.randf_range(-0.6, 0.6)
	sun = DirectionalLight3D.new()
	sun.rotation = Vector3(-r.randf_range(0.5, 0.78), yaw, 0)
	sun.light_color = Color(1.0, 0.93, 0.82).lerp(Color(1.0, 0.8, 0.58), warm)
	sun.light_energy = 0.7 if grey else 3.1
	sun.light_indirect_energy = 1.0
	if not J.seen:
		game.add_child(sun)
		return
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_4_SPLITS
	sun.directional_shadow_max_distance = 34.0
	sun.directional_shadow_split_1 = 0.12
	sun.directional_shadow_split_2 = 0.28
	sun.directional_shadow_split_3 = 0.55
	sun.shadow_bias = 0.04
	sun.shadow_normal_bias = 1.0
	sun.light_angular_distance = 0.6
	game.add_child(sun)
	env = Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = Lib.sky(pick)
	env.background_energy_multiplier = 1.0
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color(0.94, 0.95, 1.0).lerp(Color(1.0, 0.95, 0.88), 0.5)
	env.ambient_light_energy = 0.34
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_AGX
	env.tonemap_exposure = 1.12
	env.ssao_enabled = true
	env.ssao_radius = 0.7
	env.ssao_intensity = 2.2
	env.ssao_power = 1.4
	env.ssil_enabled = true
	env.ssil_radius = 3.0
	env.ssil_intensity = 0.9
	env.glow_enabled = true
	env.glow_intensity = 0.35
	env.glow_bloom = 0.02
	env.glow_hdr_threshold = 1.3
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.12
	env.adjustment_contrast = 1.03
	var w := WorldEnvironment.new()
	w.environment = env
	game.add_child(w)
	# daylight that comes in through every opening
	for h in house.holes:
		if not h.kind in ["window", "glassdoor"] or h.a == "":
			continue
		var f: Transform3D = house.side(h.a, h.side_a)
		var y: float = house.levels[h.level]
		var mid := Vector3(h.mid, y + 0.5 * (h.sill + h.head), h.at) if h.axis == "x" else Vector3(h.at, y + 0.5 * (h.sill + h.head), h.mid)
		var l := AreaLight3D.new()
		l.area_size = Vector2(h.w, h.head - h.sill)
		l.area_range = 8.0
		l.light_color = Color(0.86, 0.93, 1.0)
		l.light_energy = 1.5 if not grey else 1.9
		l.light_specular = 0.4
		l.shadow_enabled = false
		game.add_child(l)
		l.global_transform = Transform3D(f.basis.rotated(UP, PI), mid + f.basis.z * 0.1)
	for q in lamps:
		var l := OmniLight3D.new()
		l.light_color = Color(1.0, 0.86, 0.68)
		l.light_energy = 0.75
		l.omni_range = 5.5
		l.omni_attenuation = 1.3
		l.shadow_enabled = false
		game.add_child(l)
		l.position = q.at - UP * 0.12
