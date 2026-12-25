extends RefCounted
const WATER = preload("res://play/last_street/water.gdshader")
const BUILDINGS = ["city_builder_bits/building_a_withoutbase", "city_builder_bits/building_e_withoutbase", "city_builder_bits/building_f_withoutbase", "city_builder_bits/building_g_withoutbase", "city_builder_bits/building_h_withoutbase"]
const PINE = "stylized_nature_megakit/pine_3"
const PALM = "ultimate_stylized_nature/palmtree_3"
const TREE = "forest_nature/tree_2_e_color1"
const CLIFF = "pirate_kit/environment_cliff2"
const DUNE = "pirate_kit/environment_cliff1"
const CONCRETE = "9395a1"
const INK = "232540"
const GOLD = "ffbf3d"
const SNOW = "fff5e2"
var v
var a
var k: int
var h: Vector3
var m
var r: RandomNumberGenerator


func raise_venue(visual, arena):
	v = visual
	a = arena
	k = a.kind
	h = a.half
	m = v.trim
	r = v.dice
	if k in [2, 6, 9]:
		var water := MeshInstance3D.new()
		var surface := PlaneMesh.new()
		surface.size = Vector2(265, 265)
		surface.subdivide_width = 96
		surface.subdivide_depth = 96
		water.mesh = surface
		water.position.y = -0.235 if k == 6 else - 0.33
		water.material_override = ShaderMaterial.new()
		water.material_override.shader = WATER
		water.material_override.set_shader_parameter("deep", Color("2f826d" if k == 6 else "139ac1"))
		v.add_child(water)
	else:
		v.box(Vector3(0, -0.61 if k != 7 else - 19, 0), Vector3(160, 1, 160), a.FLOORS[k], Color("dedfe9"), 7.1)
	for i in 4:
		var dir := Vector3.FORWARD.rotated(Vector3.UP, i * PI / 2)
		var right := dir.cross(Vector3.UP)
		var edge := dir * absf(h.dot(dir))
		var half := absf(h.dot(right))
		border(edge, right, half, i)
		skyline(edge, right, dir, half, i)
	for j in 26:
		var p := Vector3.FORWARD.rotated(Vector3.UP, TAU * (j + r.randf() * 0.45) / 26) * r.randf_range(54, 78)
		if k in [0, 3, 7, 13]:
			v.prop("simplebuildings/flat2", p - Vector3.UP * (18 if k == 7 else 0.5), r.randf_range(16, 34), roundf(j / 4.0) * PI / 2)
		elif k not in [2, 9] or j % 4 == 1:
			v.prop(DUNE if k in [2, 9, 10] else CLIFF, p - Vector3.UP * 5.8, r.randf_range(11, 28), r.randf() * TAU)
	if k in [0, 3, 5, 7, 11, 13]:
		lines()
	elif k == 6:
		causeway()
	elif k in [1, 2, 4, 8, 9, 10, 12]:
		ground()
	if k in [5, 12, 0]:
		festoons()
	if k in [3, 5, 11]:
		for j in 5:
			var p = Vector3.FORWARD.rotated(Vector3.UP, j * 1.21) * r.randf_range(40, 58)
			p.y = r.randf_range(12, 24)
			v.prop(["hot_air_balloon/hot_air_balloon_c7ebf5a3", "hot_air_balloon/balloon_7dab0b93"][j % 2] if k == 5 else ("spaceships/spaceship" if k == 11 else "airplane/airplane_628232dd"), p, 8.5 if k == 5 else 2.4, j * 1.21)
	if k == 4:
		for x in [-1, 1]:
			for z in [-1, 1]:
				v.prop("medieval_hexagon/building_tower_a_red" if x * z == 1 else "medieval_hexagon/building_tower_a_blue", Vector3(x * (h.x + 2), -0.3, z * (h.z + 2)), 14.6)
	if k == 13:
		rails()
	if k == 9:
		v.prop("lighthouse/low_poly_lighthouse_c8699147", Vector3(-h.x - 10, -1.6, -h.z - 6), 23)
	if k == 3:
		var p := Vector3(h.x + 8, 0, -h.z - 6)
		v.box(p + Vector3.UP * 5, Vector3(3, 10, 3), "concrete")
		v.box(p + Vector3.UP * 11, Vector3(6, 2, 6), "metal", Color("436179"))
		v.box(p + Vector3.UP * 12.25, Vector3(6.7, 0.5, 6.7), "metal")
		for i in 4:
			cube(p + Vector3.UP * 10.05 + Vector3(2.86, 0, 2.86).rotated(Vector3.UP, i * PI / 2), Vector3(0.29, 4.3, 0.29), "fff5e2")
		v.prop("helicopter/low_poly_helicopter_5bbed2de", Vector3(-h.x - 12, 0, -h.z - 8), 4.4, 0.7)


func cube(p: Vector3, size: Vector3, color: String, kind := "paint"):
	m.color = Color(color)
	m.box(kind, p, size, 0)


func border(center: Vector3, right: Vector3, w: float, i: int):
	var dir := center.normalized()
	var cross := right.abs()
	var d := dir.abs()
	var base := center + dir * 0.25
	cube(base + Vector3.UP * 0.875, cross * (2 * w) + d * 0.58 + Vector3.UP * 0.085, INK)
	cube(base - dir * 0.28 + Vector3.UP * 0.797, cross * (2 * w) + d * 0.07 + Vector3.UP * 0.058, v.amber.to_html(false), "glow")
	var count := ceili(w / 2.75)
	for j in count:
		var p := base + right * (2.0 * (j + 0.5) / count - 1.0) * w
		cube(p + Vector3.UP * 0.5, Vector3(0.67, 1, 0.67), INK)
		cube(p + Vector3.UP * 1.02, Vector3(0.55, 0.07, 0.55), GOLD, "glow")
		if k == 4:
			v.box(p + Vector3.UP * 1.54, cross * 2.2 + Vector3.UP + d * 0.52, "castle wall")
		if j % 3 == 1 and (v.dark or k in [0, 3, 5, 7, 11, 13]):
			var base_light := p + Vector3.UP * 1.03
			m.color = Color(INK)
			m.tube("paint", base_light, base_light + Vector3.UP * 4, 0.073, 8)
			cube(base_light + Vector3.UP * 4, cross * 0.6 + Vector3.UP + d * 0.4, INK)
			cube(base_light + Vector3.UP * 4 - dir * 0.21, cross * 0.44 + Vector3.UP * 0.86 + d * 0.09, "fff4af", "glow")
			if v.dark:
				v.lamp(base_light + Vector3.UP * 3.6 - dir * 0.52, 13, Color("47ddff" if (i + j) % 2 else "ff9e48"), 7.5)
		if k in [1, 6, 10, 12]:
			v.prop("forest_nature/bush_1_f_color1", p + dir * 1.0 - Vector3.UP * 0.28, r.randf_range(1.1, 1.95), r.randf() * TAU)


func skyline(edge: Vector3, right: Vector3, dir: Vector3, w: float, i: int):
	var front: float = i * PI / 2 + PI
	var mid := edge + dir * 6
	match k:
		0:
			for j in range(-2, 3):
				var p = mid + right * j * 10.75
				v.prop(BUILDINGS[(r.randi() % 4) + 1], p - Vector3.UP * 0.17, 0, front)
				if j % 2 == 0:
					v.prop(TREE, p - dir * 4.35 - Vector3.UP * 0.2, 5.65, j)
		1:
			for j in range(-2, 3):
				var p = mid + right * j * 10.75
				v.prop("simplebuildings/house3" if j % 2 else "simplebuildings/house2", p - Vector3.UP * 0.2, 7.35, front)
				v.prop(PINE, p + right * 4.1 - dir * 2 - Vector3.UP * 0.2, r.randf_range(7, 12), r.randf() * TAU)
				v.prop(PINE, p - right * 3.95 - dir * 3 - Vector3.UP * 0.2, 5.1, j)
			for j in 11:
				v.prop(PINE, mid + dir * 10 + right * (j - 5) * 4.2 - Vector3.UP * 0.3, r.randf_range(7, 16), j)
		2, 9:
			if i % 2 == 0:
				var s = v.prop("pirate_kit/ship_large" if k == 2 else "ships/sail_ship", mid + dir * (3 if k == 2 else 14) - Vector3.UP * (3.6 if k == 2 else 1.3), 22.5 if k == 2 else 13.5, front + 1.4)
				if k == 2:
					s.rotate_object_local(Vector3.BACK, 0.37)
			for j in [1, -1]:
				var p = mid + right * j * w * 0.82 - dir * 0.75
				v.prop(DUNE, p - Vector3.UP * 1.6, 4.55, front)
				v.prop(PALM, p + right * j * 2.6 - Vector3.UP * 0.7, 8.1 if k == 2 else 11.25, j * 0.43)
				v.prop(PALM, p + right * j * 1.6 - dir - Vector3.UP * 0.4, 6.71, j * 2.45)
		3:
			for j in [-1, 1]:
				v.prop("airplane/plane_3f90a4eb" if i % 2 else "airplane/airplane_628232dd", mid + right * j * w * 0.46 + dir * 3 - Vector3.UP * 0.2, 4.3, front + j * 0.48)
			for j in range(-1, 2):
				v.prop("ultimatetexturedbuildings/1story_gableroof", mid + dir * 18 + right * j * 15 - Vector3.UP * 0.26, 10, front)
		4:
			v.box(mid + Vector3.UP * 2.24, right.abs() * (w * 2.1) + dir.abs() * 2.3 + Vector3.UP * 5.1, "castle wall", Color("a098bb"))
			for j in range(-6, 7):
				v.box(mid + Vector3.UP * 5.65 + right * j * 2.9, right.abs() * 1.68 + dir.abs() * 2.31 + Vector3.UP * 1.76, "castle wall", Color("bdb2cc"))
			v.prop("medieval_hexagon/building_castle_blue" if i % 2 else "medieval_hexagon/building_castle_red", mid + dir * 12 - Vector3.UP, 26, front)
		5:
			if i % 2 == 0:
				v.prop("ferris_wheel/ferris_wheel_d41b44b6", mid + dir * 4 - Vector3.UP * 0.33, 26, front + 0.24)
			else:
				v.prop("hot_air_balloon/balloon_7dab0b93", mid + Vector3.UP * 3, 12)
			for j in range(-3, 4):
				v.prop("fantasy_props_megakit/stall_cart_empty", mid - dir * 3.8 + right * j * 5.6 - Vector3.UP * 0.13, 3.8, front)
				v.prop(TREE, mid + right * (j * 5.6 + 2.6) - Vector3.UP * 0.18, r.randf_range(4, 8), j)
		6:
			for j in range(-3, 4):
				var p := mid + right * j * 6.6 - Vector3.UP * 0.54
				v.prop("hut/low_poly_fisherman_s_hut_0bdd5a0d" if j % 3 == 0 else "halloween_bits/tree_dead_large", p, 5.8 if j % 3 == 0 else r.randf_range(7, 12), front)
				v.prop("medieval_hexagon/waterplant_c", p - dir * 4, 2.18, j)
				v.prop(TREE, p + dir * 5, r.randf_range(10, 17), j)
		7:
			for j in range(-2, 3):
				var p := mid + right * j * 14.0 + dir * r.randf_range(5, 10) - Vector3.UP * 14.5
				v.prop("simplebuildings/flat" if j % 2 else "simplebuildings/flat2", p, r.randf_range(12, 23), front)
			if i % 2:
				v.prop("crane/building_crane_low_poly_3b445aa9", mid - Vector3.UP * 7, 24, front)
		8:
			for j in range(-2, 3):
				var p := mid + right * j * 10
				v.prop("medieval_hexagon/building_mine_blue" if j == 0 else CLIFF, p - Vector3.UP, 9 if j == 0 else r.randf_range(8.5, 14.0), front)
				v.prop(PINE, p + dir * 4 - Vector3.UP * 0.22, 15.2, j)
		10:
			v.prop("farmbuildings/barn", mid + dir * 3 - Vector3.UP * 0.22, 10.0, front)
			v.prop("farmbuildings/silo_house", mid + right * 10 - Vector3.UP * 0.3, 12, front)
			v.prop("farmbuildings/watertower", mid - right * 11 - Vector3.UP * 0.18, 14, front)
			for j in 12:
				v.prop("halloween_bits/tree_pine_orange_medium", mid + dir * 15 + right * (j - 6) * 4.5 - Vector3.UP * 0.3, r.randf_range(7, 15), j)
		11:
			v.prop("space_base_bits/basemodule_e", mid + dir * 3 - Vector3.UP * 0.33, 9, front)
			v.prop("rocket/rocket_bc63edfb", mid + right * 12.4 + dir * 5 - Vector3.UP * 0.24, 16, front)
			v.prop("space_base_bits/lander_b", mid - right * 12.4 + dir * 3 - Vector3.UP * 0.24, 7, front)
		12:
			v.prop("temple/japanese_temple_9e296178", mid + dir * 6 - Vector3.UP * 0.6, 19, front)
			for j in range(-4, 5):
				v.prop(TREE, mid + right * j * 4.5 - Vector3.UP * 0.25, r.randf_range(6, 14), j)
				v.prop("medieval_dungeon/column", mid - dir * 3.8 + right * j * 4.5 - Vector3.UP * 0.3, r.randf_range(5, 9), front)
		13:
			for j in [-1, 0, 1]:
				var p = mid + right * 14.3 * j - dir * 1.1
				v.prop("publictransport/train", p - Vector3.UP * 0.12, 4.35, front + PI / 2)
				v.prop("ultimatetexturedbuildings/1story_gableroof", p + dir * 11 - Vector3.UP * 0.25, 13, front)
			v.prop("zombieapocalypsekit/water_tower", mid + dir * 4 - Vector3.UP * 0.22, 16, front)


func lines():
	for j in a.xs.size():
		var x: float = a.xs[j]
		var outer = j == 0 or j == a.xs.size() - 1
		var color = SNOW if k in [0, 3] else v.amber.to_html(false)
		if k == 0 or k == 3:
			v.box(Vector3(x, 0.006, 0), Vector3(4.8, 0.012, h.z * 2), "asphalt", Color("a2a2ad"), 4.5)
		for sign_ in [-1, 1]:
			cube(Vector3(x + sign_*1.89, 0.015, 0), Vector3(0.09, 0.012, 2 * h.z), GOLD if outer else color)
		for i in range(-7, 8):
			if absf(i * 3.25) > h.z - 1:
				continue
			cube(Vector3(x, 0.016, i * 3.25), Vector3(0.11, 0.012, 1.2), color)
		if k in [3, 0]:
			var z: float = a.zs[1]
			for i in 6:
				cube(Vector3(x + (i - 2.5) * 0.51, 0.019, z), Vector3(0.27, 0.011, 1.82), SNOW)
	if k in [5, 7, 11]:
		for z in a.zs:
			cube(Vector3(0, 0.012, z + 1.26), Vector3(h.x * 2, 0.012, 0.18), INK)
			cube(Vector3(0, 0.013, z + 1.44), Vector3(h.x * 2, 0.012, 0.11), GOLD)
			for x in a.xs:
				m.color = Color(INK)
				m.ring("paint", Vector3(x, 0.008, z), 1.24, 0.057, 10)


func causeway():
	for z in a.zs:
		for x in a.xs:
			for f in [-1, 1]:
				var p := Vector3(x + f * 1.62, 0.0, z + 1.58)
				m.color = Color("643942")
				m.tube("wood", p - Vector3.UP * 0.41, p + Vector3.UP * 0.71, 0.136, 9)
				m.color = Color("ffce87")
				m.ring("glow", p + Vector3.UP * 0.58, 0.14, 0.027)
				v.prop("medieval_hexagon/waterplant_c", p + Vector3(f, 0, 1) - Vector3.UP * 0.4, r.randf_range(0.55, 1.55), r.randf() * TAU)


func rails():
	for x in [a.xs[0], a.xs[-1]]:
		for j in range(-30, 31):
			if absf(j * 0.78) < h.z:
				cube(Vector3(x, 0.023, j * 0.78), Vector3(2.4, 0.047, 0.29), "704337", "wood")
		for q in [-1, 1]:
			cube(Vector3(x + q * 0.79, 0.065, 0), Vector3(0.125, 0.092, h.z * 2), CONCRETE, "metal")


func ground():
	var plants := ["stylized_nature_megakit/plant_7_big", "stylized_nature_megakit/flower_4_group"]
	var field := k in [10, 12, 4]
	for j in 88:
		var p := Vector3(r.randf_range(-1, 1) * h.x, 0.0, r.randf_range(-1, 1) * h.z)
		if field and j % 3 == 0:
			v.prop(plants[j % 2], p, 0.13 if j % 2 == 0 else 0.39, j)
		else:
			m.color = Color(["edd4b5", "f3e5db", "988676"][j % 3]) if k != 1 else Color("eff4ff")
			m.ball("stone", p - Vector3.UP * 0.015, r.randf_range(0.07, 0.24), 0.26, 5)
	if k in [9, 2]:
		for j in 14:
			var edge := 1 if j % 2 else - 1
			v.prop(PALM, Vector3(edge * (h.x + 4.35), -0.75, r.randf_range(-h.z, h.z)), r.randf_range(6, 10), r.randf() * TAU)
	if k == 2:
		for z in [a.zs[0], a.zs[-1]]:
			v.box(Vector3(0, 0.015, z), Vector3(h.x * 2.0, 0.04, 3.85), "planks", Color("e4ccb8"))
	if k in [1, 10, 12, 4]:
		for x in a.xs:
			var tone := Color("c3d1e7") if k == 1 else Color("ad977a")
			v.box(Vector3(x, 0.005, 0), Vector3(3.25, 0.01, h.z * 2), "snow" if k == 1 else ("grass path" if k == 10 else "cobblestones"), tone)
	if k == 8:
		rails()


func festoons():
	for z in [-h.z + 2.2, 0.0, h.z - 2.2]:
		var count := ceili(h.x * 1.33)
		for i in [-1, 1]:
			var p := Vector3(i * (h.x + 0.27), 0.9, z)
			m.color = Color(INK)
			m.tube("metal", p, p + Vector3.UP * 6.5, 0.085)
		var before := Vector3.ZERO
		for j in count + 1:
			var t := 2.0 * j / count - 1.0
			var p := Vector3(t * (h.x + 0.27), 5.8 + t * t * 1.6, z)
			if j > 0:
				m.color = Color(INK)
				m.tube("paint", before, p, 0.022, 4)
			m.color = Color(["ff4350", "ffda57", "10f4f1", "ff7eca"][j % 4])
			m.ball("glow", p - Vector3.UP * 0.103, 0.111, 1.45, 7)
			before = p
