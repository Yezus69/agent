extends Node3D
## What makes a town look lived in: boats, flower boxes, bunting, smoke, gulls, a bench, goods before the houses. Solid things come from chance r, the rest is looks.

const F := "fantasy_props_megakit/"
const N := "ultimate_stylized_nature/"
var town
var gulls := []
var time := 0.0


func dress(t, busy: Array) -> void:
	town = t
	var r: RandomNumberGenerator = town.r
	var p = town.p
	var b = town.b
	# boats: beside the pier, along the wall, at anchor
	var boats := ["boat/small_boat_64629529", "boat/fishing_boat_743fb848", "boat/small_wooden_boat_b6d5e398", "boat/boat_f2962a9d"]
	var side: float = town.one([-1.0, 1.0])
	for q in [[town.pier.x + side * 2.9, town.pier.long - 3.2, 0.05], [town.pier.x + side * 16.0, 13.0, 1.1], [town.pier.x - side * 17.0, 19.0, 2.3], [town.pier.x + side * 8.0, 27.0, 0.6]]:
		var at := Vector3(q[0], town.WATER - 0.38, q[1])
		if absf(at.x) < town.half + 14.0:
			b.add(town.one(boats), Transform3D(Basis(Vector3.UP, q[2] + r.randf_range(-0.2, 0.2)), at))
			p.block(at, Vector3(1.6, 1.0, 3.4), q[2])
	# goods and benches before the fronts nobody uses
	for q in town.places:
		var turn := Basis(Vector3.UP, q.yaw)
		if busy.any(func(o): return o.distance_to(q.at) < 3.0) or r.randf() < 0.25:
			continue
		var set_: Array = town.one([[[F + "bench", 0.0, 0.25, 0.0]], [[F + "barrel", -0.5, 0.25, 0.0], [F + "crate_wooden", 0.4, 0.2, 0.2]], [[F + "barrel_apples", 0.5, 0.25, 0.0], [F + "farmcrate_carrot", -0.4, 0.15, 0.1]],
			[[F + "barrel_holder", 0.0, 0.25, 0.0]], [[F + "vase_2", -0.6, 0.2, 0.0], [N + "bush_small_flowers", 0.5, 0.2, 0.0]], [[F + "cage_small", 0.4, 0.2, 0.3], [F + "bag", -0.6, 0.2, 0.0]]])
		for e in set_:
			var at: Vector3 = q.at + turn * Vector3(e[1], 0, e[2])
			b.add(e[0], Transform3D(Basis(Vector3.UP, q.yaw + e[3]), at))
			p.block(at, Vector3(2.4 if e[0].ends_with("bench") else 0.75, 0.6, 0.6), q.yaw)
	# the garden: beds, bushes, the kennel
	var g: Dictionary = town.garden
	var ken := Vector3(lerpf(g.c.x, g.far.x, 0.45), g.y, g.c.z - 1.9)
	var wood := "planks/brown_planks_05_diff_painted"
	p.box(ken + Vector3(0, 0, -0.5), Vector3(1.3, 0.9, 1.1), wood, 0.0, "bk")
	p.box(ken + Vector3(-0.5, 0, 0.05), Vector3(0.3, 0.9, 0.08), wood, 0.0, "b", false)
	p.box(ken + Vector3(0.5, 0, 0.05), Vector3(0.3, 0.9, 0.08), wood, 0.0, "b", false)
	for e in [-1.0, 1.0]:
		var a := ken + Vector3(e * 0.8, 0.82, -1.15)
		var c := ken + Vector3(0, 1.45, -1.15)
		var z := Vector3(0, 0, 1.4)
		if e > 0:
			p.quad("roof tiles *#c86048", a + z, a, c, c + z)
			p.quad(wood, a, a + z, c + z, c, 0.5, 0.5)
		else:
			p.quad("roof tiles *#c86048", a, a + z, c + z, c)
			p.quad(wood, a + z, a, c, c + z, 0.5, 0.5)
	for i in 7:
		var at := Vector3(lerpf(g.x0 + 0.9, g.x1 - 0.9, r.randf()), g.y, g.z1 + r.randf_range(0.7, 1.3))
		if at.distance_to(ken) > 1.6 and at.distance_to(g.far) > 1.8:
			b.add(N + town.one(["bush_small_flowers", "bush_flowers", "plant_1", "bush"]), Transform3D(Basis(Vector3.UP, r.randf() * TAU).scaled(Vector3.ONE * r.randf_range(0.6, 0.9)), at))
	for i in 10:
		var x: float = lerpf(g.x0 + 0.6, g.x1 - 0.6, i / 9.0)
		if absf(x - g.gate.x) > 1.4:
			b.add(N + ["flower_1_clump", "flower_2_clump", "plant_flowers"][i % 3], Transform3D(Basis(Vector3.UP, i * 1.7), Vector3(x, g.y, g.z0 - 0.7)))
	set_process(p.seen)
	if not p.seen:
		return
	# looks only from here on
	var q := RandomNumberGenerator.new()
	q.seed = int(town.half * 1000.0 + town.pier.x * 77.0)
	for w in town.sills:
		if q.randf() < 0.42:
			var t3: Transform3D = w
			p.box(t3 * Vector3(0, 0.98, -0.3), Vector3(1.15, 0.2, 0.26), wood, t3.basis.get_euler().y, "", false)
			for i in 4:
				b.add(N + ["flower_1", "flower_2", "flower_1_clump", "flower_2_clump"][(i + int(t3.origin.x)) % 4], t3 * Transform3D(Basis(Vector3.UP, i * 2.1).scaled(Vector3.ONE * 0.75), Vector3(-0.42 + 0.28 * i, 1.14, -0.3)))
	_bunting(q)
	_smoke(q)
	_birds(q)


## Strings of little flags across the high street.
func _bunting(q: RandomNumberGenerator) -> void:
	var s: Dictionary = town.streets[1]
	var tones := [Color("#d84838"), Color("#f0c040"), Color("#3878b8"), Color("#f4ead8"), Color("#48a068")]
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var n := 0
	for x in range(-int(town.half) + 9, int(town.half) - 6, 13):
		var x0: float = x + q.randf_range(-2, 2)
		if x0 > town.garden.x0 - 1 and x0 < town.garden.x1 + 1 and town.garden.street == 1 or town.square.street == 1 and x0 > town.square.x0 and x0 < town.square.x1:
			continue
		var a := Vector3(x0, s.y + 5.6, s.z0 + 0.1)
		var b := Vector3(x0 + q.randf_range(-3, 3), s.y + 5.6, s.z1 - 0.1)
		if town.square.street == 0 and absf(x0 - town.square.c.x) < (town.square.x1 - town.square.x0) / 2 + 1.0:
			continue
		var m := 15
		for i in m:
			var u := a.lerp(b, i / float(m)) - Vector3(0, 0.75 * sin(PI * i / m), 0)
			var v := a.lerp(b, (i + 1.0) / m) - Vector3(0, 0.75 * sin(PI * (i + 1.0) / m), 0)
			var c: Color = tones[(i + n) % 5]
			for w in [[u, v, (u + v) / 2 - Vector3(0, 0.42, 0)], [u, v + Vector3(0, 0.03, 0), u + Vector3(0, 0.03, 0)]]:
				for k in 3:
					st.set_color(c if w[2].y < u.y - 0.1 else Color("#d8c8a8"))
					st.set_normal(Vector3(0.5, 0.5, 0.2).normalized())
					st.add_vertex(w[k])
		n += 1
	if n == 0:
		return
	var o := MeshInstance3D.new()
	o.mesh = st.commit()
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.vertex_color_is_srgb = true
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	mat.roughness = 0.9
	o.material_override = mat
	town.p.add_child(o)


func _smoke(q: RandomNumberGenerator) -> void:
	var list: Array = town.stacks.duplicate()
	for i in mini(6, list.size()):
		var at: Vector3 = list.pop_at(q.randi() % list.size())
		var c := CPUParticles3D.new()
		c.position = at
		c.amount = 12
		c.lifetime = 5.0
		c.preprocess = 5.0
		c.direction = Vector3(0.35, 1, 0.1)
		c.spread = 8.0
		c.gravity = Vector3(0.12, 0.05, 0.0)
		c.initial_velocity_min = 0.5
		c.initial_velocity_max = 0.8
		c.scale_amount_min = 0.5
		c.scale_amount_max = 0.9
		var g := Curve.new()
		g.add_point(Vector2(0, 0.35))
		g.add_point(Vector2(1, 1.6))
		c.scale_amount_curve = g
		var ramp := Gradient.new()
		ramp.set_color(0, Color(0.85, 0.85, 0.88, 0.5))
		ramp.set_color(1, Color(0.9, 0.9, 0.93, 0.0))
		c.color_ramp = ramp
		var m := QuadMesh.new()
		m.size = Vector2(1.1, 1.1)
		var a := StandardMaterial3D.new()
		a.billboard_mode = BaseMaterial3D.BILLBOARD_PARTICLES
		a.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		a.vertex_color_use_as_albedo = true
		var tex := GradientTexture2D.new()
		tex.fill = GradientTexture2D.FILL_RADIAL
		tex.fill_from = Vector2(0.5, 0.5)
		tex.fill_to = Vector2(1.0, 0.5)
		var gr := Gradient.new()
		gr.set_color(0, Color(1, 1, 1, 0.9))
		gr.set_color(1, Color(1, 1, 1, 0))
		tex.gradient = gr
		a.albedo_texture = tex
		m.material = a
		c.mesh = m
		c.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		town.p.add_child(c)


func _birds(q: RandomNumberGenerator) -> void:
	var m := StandardMaterial3D.new()
	m.albedo_color = Color("#f4f4f0")
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	for i in 7:
		var n := Node3D.new()
		add_child(n)
		var wings := []
		for e in [-1.0, 1.0]:
			var st := SurfaceTool.new()
			st.begin(Mesh.PRIMITIVE_TRIANGLES)
			for v in [Vector3(0, 0, -0.16), Vector3(e * 0.55, 0.05, -0.02), Vector3(0, 0, 0.14), Vector3(e * 0.55, 0.05, -0.02), Vector3(e * 1.0, -0.02, 0.16), Vector3(e * 0.4, 0.02, 0.12)]:
				st.set_normal(Vector3.UP)
				st.add_vertex(v)
			var w := MeshInstance3D.new()
			w.mesh = st.commit()
			w.material_override = m
			n.add_child(w)
			wings.append(w)
		var body := MeshInstance3D.new()
		var c := CapsuleMesh.new()
		c.radius = 0.09
		c.height = 0.6
		body.mesh = c
		body.material_override = m
		body.rotation.x = PI / 2
		n.add_child(body)
		gulls.append({"n": n, "wings": wings, "mid": Vector3(q.randf_range(-20, 20) + town.pier.x, q.randf_range(8, 15), q.randf_range(2, 16)), "far": q.randf_range(6, 15), "luck": q.randf() * TAU, "speed": q.randf_range(0.3, 0.5) * [-1, 1][i % 2]})


func _process(d: float) -> void:
	time += d
	for g in gulls:
		var a: float = g.luck + time * g.speed
		g.n.position = g.mid + Vector3(cos(a) * g.far, 0.8 * sin(a * 2.3), sin(a) * g.far * 0.7)
		g.n.rotation.y = -a + (PI if g.speed > 0 else 0.0)
		var flap := sin(time * 7.0 + g.luck) * 0.45 * smoothstep(-0.3, 0.5, sin(time * 0.7 + g.luck))
		g.wings[0].rotation.z = -flap
		g.wings[1].rotation.z = flap
