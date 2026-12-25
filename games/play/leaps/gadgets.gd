extends RefCounted

const Make := preload("res://kit/items_make.gd")
const Look := preload("res://kit/look.gd")
const Base := preload("res://kit/items_base.gd")


## Textured finish monument with glowing beacon pillar & ground ring so every stretch end is unmistakable.
class StretchBeacon extends Node3D:
	var color := Color("ffd43b")
	var radius := 1.65
	var style_idx := 0
	var open := true
	var _ring: Node3D
	var _beam: Node3D
	var _top_star: Node3D
	var _t := 0.0

	func setup(c: Color, idx: int, r_val := 1.65) -> void:
		color = c
		style_idx = idx % 4
		radius = r_val
		if DisplayServer.get_name() == "headless":
			return
		var m := Make.new()
		m.color = Color("767068")
		m.turned("stone", Vector3.ZERO, [[0, 0], [1.45, 0], [1.45, 0.14], [1.22, 0.24], [0, 0.24]], 18)
		m.color = color
		match style_idx:
			0:
				for sx in [-1.0, 1.0]:
					m.tube("shiny", Vector3(sx * 1.45, 0.14, 0), Vector3(sx * 1.45, 3.1, 0), 0.13, 12)
					m.ball("gold", Vector3(sx * 1.45, 3.22, 0), 0.22, 1.0, 12)
				m.box("gold", Vector3(0, 3.15, 0), Vector3(3.2, 0.24, 0.34), 0.05)
			1:
				for i in 4:
					var a := TAU * i / 4.0 + PI * 0.25
					m.tube("stone", Vector3(cos(a) * 1.15, 0.14, sin(a) * 1.15), Vector3(cos(a) * 0.85, 3.2, sin(a) * 0.85), 0.11, 10)
				m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 3.25, 0)), 0.9, 0.09, 20)
			2:
				m.turned("gold", Vector3(0, 0.24, 0), [[0, 0], [0.55, 0], [0.42, 0.4], [0.22, 2.2], [0.42, 2.5], [0, 3.2]], 8, true)
			_:
				for sx in [-1.0, 1.0]:
					m.box("wood", Vector3(sx * 1.4, 1.6, 0), Vector3(0.24, 3.2, 0.24), 0.03)
				m.box("paint", Vector3(0, 3.1, 0), Vector3(3.3, 0.35, 0.18), 0.04)
		add_child(m.node())
		_top_star = Node3D.new()
		_top_star.position = Vector3(0, 3.8, 0)
		var sm := Make.new()
		sm.color = color.lightened(0.2)
		sm.cut("glow", Vector3.ZERO, Make.star(0.48), 0.18, 0.04)
		_top_star.add_child(sm.node())
		add_child(_top_star)
		_ring = Look.ring(self, color, radius * 0.92)
		_ring.position.y = 0.26
		_beam = Look.beacon(self, color, 8.5, 0.72)
		_beam.position.y = 0.25

	func _process(d: float) -> void:
		_t += d
		if _top_star:
			_top_star.rotation.y += d * 1.8
			_top_star.position.y = 3.75 + 0.18 * sin(_t * 2.8)
			_top_star.visible = open
		if _beam:
			_beam.visible = open
		if _ring:
			_ring.visible = open


## Spring-damped platform that sinks smoothly under the hero's feet and rises back when clear.
class SinkerPad extends Node3D:
	var body: AnimatableBody3D
	var size := Vector3(2.5, 0.45, 2.5)
	var sink_rate := 1.45
	var rise_rate := 1.7
	var max_sink := 3.8
	var y_off := 0.0
	var warned := false

	func setup(sz: Vector3, rate: float, look_name: String, tint: Color) -> void:
		size = sz
		sink_rate = rate
		body = AnimatableBody3D.new()
		body.sync_to_physics = false
		body.collision_layer = 1
		body.collision_mask = 0
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = size
		cs.shape = bx
		cs.position.y = -size.y * 0.5
		body.add_child(cs)
		add_child(body)
		if DisplayServer.get_name() == "headless":
			return
		var m := Make.new()
		m.color = tint
		m.box(look_name if look_name in ["stone", "wood", "metal"] else "stone", Vector3(0, -size.y * 0.5, 0), size, 0.05)
		m.color = Color("ff8038")
		for s in [-1.0, 1.0]:
			m.box("glow", Vector3(0, -0.04, s * (size.z * 0.5 + 0.02)), Vector3(size.x * 0.85, 0.07, 0.05), 0.01)
			m.box("glow", Vector3(s * (size.x * 0.5 + 0.02), -0.04, 0), Vector3(0.05, 0.07, size.z * 0.85), 0.01)
		body.add_child(m.node())

	func reset_pad() -> void:
		y_off = 0.0
		if body:
			body.position = Vector3.ZERO

	func _physics_process(d: float) -> void:
		var stood := false
		if is_instance_valid(Yard.me):
			var p := body.to_local(Yard.me.global_position)
			if absf(p.x) < size.x * 0.5 + 0.25 and absf(p.z) < size.z * 0.5 + 0.25 and p.y > -0.25 and p.y < 0.45:
				stood = true
		if stood:
			y_off = maxf(-max_sink, y_off - sink_rate * d)
		else:
			y_off = minf(0.0, y_off + rise_rate * d)
		body.position = Vector3(0.03 * sin(y_off * 24.0) if stood else 0.0, y_off, 0.0)


## Overhead gantry with a massive pendulum iron/wood hammer swinging across the path.
class PendulumHammer extends Node3D:
	var arm: Node3D
	var head: Node3D
	var pivot_y := 5.6
	var arm_len := 4.4
	var max_angle := 0.95
	var speed := 1.7
	var phase := 0.0
	var t := 0.0
	var _cool := 0.0

	func setup(h_pivot: float, length: float, spd: float, ph: float, span_x: float, tint: Color) -> void:
		pivot_y = h_pivot
		arm_len = length
		speed = spd
		phase = ph
		if DisplayServer.get_name() != "headless":
			var m := Make.new()
			m.color = Color("525864")
			for sx in [-1.0, 1.0]:
				m.box("stone", Vector3(sx * span_x * 0.5, pivot_y * 0.5, 0), Vector3(0.55, pivot_y + 0.5, 0.55), 0.04)
			m.box("metal", Vector3(0, pivot_y + 0.15, 0), Vector3(span_x + 0.8, 0.42, 0.45), 0.04)
			m.color = Color("d8a840")
			m.tube("metal", Vector3(0, pivot_y, -0.35), Vector3(0, pivot_y, 0.35), 0.22, 14)
			add_child(m.node())
		arm = Node3D.new()
		arm.position = Vector3(0, pivot_y, 0)
		add_child(arm)
		head = Node3D.new()
		head.position = Vector3(0, -arm_len, 0)
		arm.add_child(head)
		if DisplayServer.get_name() != "headless":
			var am := Make.new()
			am.color = Color("6b4c30")
			am.tube("wood", Vector3.ZERO, Vector3(0, -arm_len, 0), 0.11, 10)
			am.color = tint
			am.box("metal", Vector3(0, -arm_len, 0), Vector3(1.55, 0.88, 0.92), 0.07)
			am.color = Color("ffd048")
			for sx in [-1.0, 1.0]:
				am.box("metal", Vector3(sx * 0.78, -arm_len, 0), Vector3(0.12, 0.96, 0.98), 0.02)
			arm.add_child(am.node())

	func _physics_process(d: float) -> void:
		t += d
		_cool = maxf(0.0, _cool - d)
		var ang := max_angle * sin(t * speed + phase)
		arm.rotation.z = ang
		if _cool <= 0.0 and is_instance_valid(Yard.me):
			var hp := head.global_position
			var p := Yard.me.global_position + Vector3(0, Yard.tall * 0.5, 0)
			var dx := absf(p.x - hp.x)
			var dy := absf(p.y - hp.y)
			var dz := absf(p.z - hp.z)
			if dx < 0.95 and dy < 0.85 and dz < 0.72:
				_cool = 0.85
				var swing_dir := cos(t * speed + phase)
				var push_from := hp - Vector3(signf(swing_dir) if absf(swing_dir) > 0.1 else 1.0, 0, 0)
				Base.strike(Yard.me, 0.24, push_from, "struck by a swinging hammer", 8.5)


## Rhythmic sliding portcullis gate with clear red/green signal lamps.
class RhythmGate extends Node3D:
	var leaf: AnimatableBody3D
	var lamp_mat: StandardMaterial3D
	var wide := 3.4
	var high := 3.0
	var open_time := 2.4
	var shut_time := 1.9
	var phase := 0.0
	var t := 0.0
	var is_open := true

	func setup(w: float, h: float, t_open: float, t_shut: float, ph: float) -> void:
		wide = w
		high = h
		open_time = t_open
		shut_time = t_shut
		phase = ph
		# Frame pillars + lintel
		var frame_b := StaticBody3D.new()
		frame_b.collision_layer = 1
		frame_b.collision_mask = 0
		for sx in [-1.0, 1.0]:
			var cs := CollisionShape3D.new()
			var bx := BoxShape3D.new()
			bx.size = Vector3(0.45, high + 0.5, 0.6)
			cs.shape = bx
			cs.position = Vector3(sx * (wide * 0.5 + 0.22), (high + 0.5) * 0.5, 0)
			frame_b.add_child(cs)
		add_child(frame_b)
		leaf = AnimatableBody3D.new()
		leaf.sync_to_physics = false
		leaf.collision_layer = 1
		leaf.collision_mask = 0
		var lcs := CollisionShape3D.new()
		var lbx := BoxShape3D.new()
		lbx.size = Vector3(wide - 0.08, high, 0.26)
		lcs.shape = lbx
		lcs.position = Vector3(0, high * 0.5, 0)
		leaf.add_child(lcs)
		add_child(leaf)
		if DisplayServer.get_name() == "headless":
			return
		var fm := Make.new()
		fm.color = Color("6b6f78")
		for sx in [-1.0, 1.0]:
			fm.box("stone", Vector3(sx * (wide * 0.5 + 0.22), (high + 0.5) * 0.5, 0), Vector3(0.48, high + 0.5, 0.62), 0.04)
		fm.box("stone", Vector3(0, high + 0.35, 0), Vector3(wide + 1.0, 0.55, 0.68), 0.05)
		add_child(fm.node())
		var lm := Make.new()
		lm.color = Color("3c424d")
		var bars := maxi(4, roundi(wide / 0.42))
		for i in bars:
			var bx_pos := -wide * 0.44 + float(i) * (wide * 0.88) / maxf(1.0, float(bars - 1))
			lm.tube("metal", Vector3(bx_pos, 0.08, 0), Vector3(bx_pos, high, 0), 0.055, 8)
		for y in [0.25, high * 0.5, high - 0.2]:
			lm.box("metal", Vector3(0, y, 0), Vector3(wide - 0.08, 0.14, 0.16), 0.02)
		leaf.add_child(lm.node())
		lamp_mat = StandardMaterial3D.new()
		lamp_mat.albedo_color = Color("45ff65")
		lamp_mat.emission_enabled = true
		lamp_mat.emission = Color("45ff65")
		lamp_mat.emission_energy_multiplier = 2.2
		for sz in [-1.0, 1.0]:
			var orb := MeshInstance3D.new()
			var sp := SphereMesh.new()
			sp.radius = 0.2
			sp.height = 0.4
			orb.mesh = sp
			orb.material_override = lamp_mat
			orb.position = Vector3(0, high + 0.36, sz * 0.38)
			add_child(orb)

	func _physics_process(d: float) -> void:
		t += d
		var cycle := open_time + shut_time
		var c := fposmod(t + phase * cycle, cycle)
		var lift := 0.0
		if c < open_time:
			var edge := minf(c, open_time - c)
			lift = clampf(edge / 0.32, 0.0, 1.0)
		else:
			lift = 0.0
		is_open = lift > 0.72
		leaf.position.y = lift * (high + 0.15)
		if lamp_mat:
			var col := Color("45ff65") if is_open else (Color("ffcf38") if c > cycle - 0.45 else Color("ff3b2f"))
			lamp_mat.albedo_color = col
			lamp_mat.emission = col


## Dynamic water volume whose surface rises/oscillates or floods on trigger.
class RisingWater extends Node3D:
	var area: Area3D
	var shape_node: CollisionShape3D
	var visual: MeshInstance3D
	var size_xz := Vector2(14.0, 18.0)
	var base_y := 0.0
	var low_h := 0.5
	var high_h := 6.0
	var cur_h := 0.5
	var target_h := 0.5
	var mode_kind := "oscillate"  # "oscillate" | "surge" | "valve"
	var speed := 1.0
	var t := 0.0
	var water_color := Color("2b8ec0")
	var push_vel := Vector3.ZERO

	func setup(xz: Vector2, y_floor: float, lo: float, hi: float, mode: String, spd: float, col: Color, push := Vector3.ZERO) -> void:
		size_xz = xz
		base_y = y_floor
		low_h = lo
		high_h = hi
		cur_h = lo
		target_h = lo
		mode_kind = mode
		speed = spd
		water_color = col
		push_vel = push
		area = Area3D.new()
		area.collision_layer = 16
		area.collision_mask = 0
		area.monitoring = false
		area.add_to_group("zone")
		area.add_to_group("water")
		area.set_meta("kind", "water")
		area.set_meta("push", push_vel)
		area.set_meta("hurt", 0.0)
		shape_node = CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(size_xz.x, maxf(0.2, cur_h), size_xz.y)
		shape_node.shape = bx
		area.add_child(shape_node)
		add_child(area)
		if DisplayServer.get_name() != "headless":
			visual = MeshInstance3D.new()
			var pm := PlaneMesh.new()
			pm.size = size_xz
			pm.subdivide_width = 10
			pm.subdivide_depth = 10
			visual.mesh = pm
			var sh := ShaderMaterial.new()
			sh.shader = preload("res://kit/place_water.gdshader")
			sh.set_shader_parameter("shallow", water_color.lightened(0.24))
			sh.set_shader_parameter("deep", water_color.darkened(0.4))
			visual.material_override = sh
			add_child(visual)
		_sync()

	func flood() -> void:
		target_h = high_h

	func reset_water() -> void:
		t = 0.0
		if mode_kind == "surge":
			cur_h = low_h
			target_h = low_h
			_sync()

	func _sync() -> void:
		var h := maxf(0.25, cur_h)
		(shape_node.shape as BoxShape3D).size = Vector3(size_xz.x, h, size_xz.y)
		area.position = Vector3(0, base_y + h * 0.5, 0)
		var gy := global_position.y if is_inside_tree() else position.y
		var top_w := gy + base_y + cur_h
		area.set_meta("top", top_w)
		area.set_meta("surface", top_w)
		if visual:
			visual.position = Vector3(0, base_y + cur_h, 0)

	func _physics_process(d: float) -> void:
		t += d
		if mode_kind == "oscillate":
			cur_h = lerpf(low_h, high_h, 0.5 - 0.5 * cos(t * speed))
		elif mode_kind == "surge":
			cur_h = minf(high_h, low_h + t * speed)
		else:
			cur_h = move_toward(cur_h, target_h, speed * d)
		_sync()


## Bobbing, drifting ice floe / wooden raft over water.
class DriftFloe extends Node3D:
	var body: AnimatableBody3D
	var size := Vector3(2.8, 0.4, 2.8)
	var amp := Vector3(2.4, 0.0, 0.0)
	var speed := 1.1
	var phase := 0.0
	var t := 0.0

	func setup(sz: Vector3, drift: Vector3, spd: float, ph: float, col: Color, look_kind := "stone") -> void:
		size = sz
		amp = drift
		speed = spd
		phase = ph
		body = AnimatableBody3D.new()
		body.sync_to_physics = false
		body.collision_layer = 1
		body.collision_mask = 0
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = size
		cs.shape = bx
		cs.position.y = -size.y * 0.5
		body.add_child(cs)
		add_child(body)
		if DisplayServer.get_name() == "headless":
			return
		var m := Make.new()
		m.color = col
		m.box(look_kind, Vector3(0, -size.y * 0.45, 0), size, 0.12)
		m.color = col.lightened(0.25)
		m.box(look_kind, Vector3(0, -0.02, 0), Vector3(size.x * 0.86, 0.08, size.z * 0.86), 0.06)
		body.add_child(m.node())

	func _physics_process(d: float) -> void:
		t += d
		var s := sin(t * speed + phase)
		var bob := 0.07 * sin(t * 2.6 + phase * 1.7)
		body.position = amp * s + Vector3(0, bob, 0)


## Upward-lifting luminous bubble vent column.
class BubbleColumn extends Node3D:
	var radius := 1.45
	var height := 7.0
	var lift := 9.2
	var _orbs := []
	var _t := 0.0

	func setup(rad: float, h: float, lift_spd: float, col := Color("7beeff")) -> void:
		radius = rad
		height = h
		lift = lift_spd
		var area := Area3D.new()
		area.collision_layer = 16
		area.collision_mask = 0
		area.monitoring = false
		area.add_to_group("zone")
		area.set_meta("kind", "wind")
		area.set_meta("push", Vector3(0, lift, 0))
		area.set_meta("hurt", 0.0)
		area.set_meta("top", (global_position.y if is_inside_tree() else position.y) + height)
		var cs := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = radius
		cyl.height = height
		cs.shape = cyl
		cs.position.y = height * 0.5
		area.add_child(cs)
		add_child(area)
		if DisplayServer.get_name() == "headless":
			return
		var m := Make.new()
		m.color = Color("465460")
		m.turned("stone", Vector3.ZERO, [[0, 0], [radius * 0.95, 0], [radius * 0.82, 0.25], [radius * 0.55, 0.28], [0, 0.22]], 16)
		m.color = col
		m.ring("glow", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.28, 0)), radius * 0.65, 0.06, 18)
		add_child(m.node())
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(col, 0.52)
		bmat.emission_enabled = true
		bmat.emission = col
		bmat.emission_energy_multiplier = 1.2
		bmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		for i in 12:
			var sp := MeshInstance3D.new()
			var sm := SphereMesh.new()
			var r_orb := 0.16 + 0.14 * float(i % 3)
			sm.radius = r_orb
			sm.height = r_orb * 2.0
			sm.radial_segments = 10
			sm.rings = 6
			sp.mesh = sm
			sp.material_override = bmat
			add_child(sp)
			_orbs.append([sp, float(i) / 12.0, float(i) * 1.9, radius * (0.2 + 0.48 * float((i * 7) % 5) / 4.0)])

	func _process(d: float) -> void:
		_t += d
		for e in _orbs:
			var frac := fposmod(_t * 0.55 + e[1], 1.0)
			var ang: float = e[2] + _t * 1.6
			e[0].position = Vector3(cos(ang) * e[3], 0.3 + frac * (height - 0.5), sin(ang) * e[3])
			var sc := sin(frac * PI)
			e[0].scale = Vector3.ONE * maxf(0.15, sc)


## Turnable brass sluice wheel (triggers "turn knob" & "raise water").
class SluiceValve extends Node3D:
	signal turned_on
	var wheel_node: Node3D
	var done := false
	var reach := 1.9
	var _spin := 0.0

	func setup() -> void:
		add_to_group("use")
		add_to_group("usable")
		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		sb.collision_mask = 0
		var cs := CollisionShape3D.new()
		var cyl := CylinderShape3D.new()
		cyl.radius = 0.42
		cyl.height = 1.1
		cs.shape = cyl
		cs.position.y = 0.55
		sb.add_child(cs)
		add_child(sb)
		if DisplayServer.get_name() == "headless":
			return
		var pm := Make.new()
		pm.color = Color("5a606c")
		pm.turned("metal", Vector3.ZERO, [[0, 0], [0.46, 0], [0.34, 0.25], [0.22, 0.95], [0, 0.98]], 14)
		add_child(pm.node())
		wheel_node = Node3D.new()
		wheel_node.position = Vector3(0, 1.02, 0)
		var wm := Make.new()
		wm.color = Color("e8b238")
		wm.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3.ZERO), 0.46, 0.055, 20)
		for i in 4:
			var a := TAU * i / 4.0
			wm.tube("gold", Vector3.ZERO, Vector3(cos(a) * 0.45, 0, sin(a) * 0.45), 0.035, 8)
		wm.ball("gold", Vector3.ZERO, 0.1, 1.0, 10)
		wheel_node.add_child(wm.node())
		add_child(wheel_node)
		Look.ring(self, Color("66e0ff"), 0.85)

	func hint() -> String:
		return "Turn sluice wheel" if not done else "Valve open"

	func stand() -> Vector3:
		return global_position

	func use(_by: Node = null) -> bool:
		if done:
			return false
		done = true
		remove_from_group("usable")
		Yard.did("turn knob")
		Yard.did("raise water")
		Look.burst("shine", global_position + Vector3(0, 1.1, 0), {"color": Color("7beeff")})
		turned_on.emit()
		return true

	func _physics_process(d: float) -> void:
		if done and _spin < TAU * 1.5:
			_spin += d * 5.2
			if wheel_node:
				wheel_node.rotation.y = _spin


## Placement socket that accepts carried OR pushed RigidBody3D crates/tokens and triggers stack/sort/weigh-down.
class StackSocket extends Node3D:
	signal placed(item)
	var accepts_tag := "crate"
	var did_name := "put down"
	var done := false
	var reach := 2.3
	var seat_y := 0.0
	var pad_color := Color("ffcf48")
	var _ring: Node3D
	var _seated: RigidBody3D

	func setup(tag: String, play_tag: String, col: Color, y_seat := 0.0, size_xz := 1.25) -> void:
		accepts_tag = tag
		did_name = play_tag
		pad_color = col
		seat_y = y_seat
		add_to_group("use")
		add_to_group("usable")
		if DisplayServer.get_name() == "headless":
			return
		var m := Make.new()
		m.color = col.darkened(0.25)
		m.box("metal", Vector3(0, 0.03, 0), Vector3(size_xz, 0.07, size_xz), 0.02)
		m.color = col
		m.box("glow", Vector3(0, 0.06, 0), Vector3(size_xz * 0.72, 0.04, size_xz * 0.72), 0.01)
		add_child(m.node())
		_ring = Look.ring(self, col, size_xz * 0.72)

	func hint() -> String:
		return "Place " + accepts_tag.replace("_", " ") if not done else "Placed"

	func stand() -> Vector3:
		return global_position

	func take(_by: Node, t: Node) -> bool:
		if done or not (t is RigidBody3D):
			return false
		if str(t.get_meta("tag", "")) != accepts_tag:
			return false
		_seat(t)
		return true

	func _seat(t: RigidBody3D) -> void:
		done = true
		_seated = t
		remove_from_group("usable")
		t.remove_from_group("carry")
		t.freeze = true
		t.collision_layer = 1
		t.collision_mask = 1 | 8
		t.global_transform = Transform3D(Basis.IDENTITY, global_position + Vector3(0, seat_y, 0))
		t.linear_velocity = Vector3.ZERO
		t.angular_velocity = Vector3.ZERO
		Yard.did("put down")
		if did_name != "" and did_name != "put down":
			Yard.did(did_name)
		Look.burst("shine", global_position + Vector3(0, seat_y + 0.5, 0), {"color": pad_color})
		if _ring:
			_ring.visible = false
		placed.emit(t)

	func _physics_process(_d: float) -> void:
		if done:
			return
		var root := get_parent()
		if root == null:
			return
		for n in root.get_children():
			if n is RigidBody3D and not n.freeze and str(n.get_meta("tag", "")) == accepts_tag:
				var d: Vector3 = n.global_position - (global_position + Vector3(0, seat_y, 0))
				if Vector2(d.x, d.z).length() < 0.85 and absf(d.y) < 1.1:
					_seat(n)
					return


## Real Jolt RigidBody3D crate (pushable, carryable, stackable, solid step).
static func make_loose_crate(parent: Node, at: Vector3, sz: float, col: Color, tag := "crate", mass := 24.0) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.position = at
	rb.mass = mass
	rb.linear_damp = 1.6
	rb.angular_damp = 6.0
	rb.axis_lock_angular_x = true
	rb.axis_lock_angular_z = true
	rb.collision_layer = 1 | 8
	rb.collision_mask = 1 | 8
	rb.add_to_group("carry")
	rb.add_to_group("weight")
	rb.set_meta("kilos", mass)
	rb.set_meta("tag", tag)
	var cs := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(sz, sz, sz)
	cs.shape = bx
	cs.position.y = sz * 0.5
	rb.add_child(cs)
	if DisplayServer.get_name() != "headless":
		var m := Make.new()
		m.color = col
		m.box("wood", Vector3(0, sz * 0.5, 0), Vector3(sz * 0.92, sz * 0.92, sz * 0.92), 0.03)
		m.color = col.darkened(0.32)
		for y in [0.08 * sz, 0.92 * sz]:
			m.box("wood", Vector3(0, y, 0), Vector3(sz, 0.14 * sz, sz), 0.02)
		for sx in [-1.0, 1.0]:
			for sz_i in [-1.0, 1.0]:
				m.box("metal", Vector3(sx * sz * 0.45, sz * 0.5, sz_i * sz * 0.45), Vector3(0.12 * sz, sz * 0.96, 0.12 * sz), 0.015)
		rb.add_child(m.node())
	parent.add_child(rb)
	return rb


## Real Jolt RigidBody3D carryable sorting token (sun/moon/gemstone block).
static func make_loose_token(parent: Node, at: Vector3, col: Color, shape_name: String, tag: String) -> RigidBody3D:
	var rb := RigidBody3D.new()
	rb.position = at
	rb.mass = 12.0
	rb.linear_damp = 2.0
	rb.angular_damp = 6.0
	rb.axis_lock_angular_x = true
	rb.axis_lock_angular_z = true
	rb.collision_layer = 1 | 8
	rb.collision_mask = 1 | 8
	rb.add_to_group("carry")
	rb.add_to_group("weight")
	rb.set_meta("kilos", 12.0)
	rb.set_meta("tag", tag)
	var cs := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(0.68, 0.68, 0.68)
	cs.shape = bx
	cs.position.y = 0.34
	rb.add_child(cs)
	if DisplayServer.get_name() != "headless":
		var m := Make.new()
		m.color = col
		m.box("shiny", Vector3(0, 0.34, 0), Vector3(0.64, 0.64, 0.64), 0.06)
		m.color = Color.WHITE
		m.cut("glow", Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3(0, 0.67, 0)), Make.shape(shape_name, 0.22), 0.04, 0.01)
		rb.add_child(m.node())
	parent.add_child(rb)
	return rb


## Tall loose stone obelisk that topples across a chasm when pushed to form a walkable bridge!
class DominoPillar extends RigidBody3D:
	signal toppled_down
	var done := false
	var tall_h := 5.2
	var fall_dir := Vector3.FORWARD

	func setup(h: float, w: float, d: float, col: Color, dir: Vector3) -> void:
		tall_h = h
		fall_dir = dir.normalized()
		mass = 32.0
		linear_damp = 0.4
		angular_damp = 0.7
		collision_layer = 1 | 8
		collision_mask = 1 | 8
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(w, h, d)
		cs.shape = bx
		cs.position.y = h * 0.5
		add_child(cs)
		if DisplayServer.get_name() != "headless":
			var m := Make.new()
			m.color = col
			m.box("stone", Vector3(0, h * 0.5, 0), Vector3(w, h, d), 0.05)
			m.color = Color("f4c848")
			m.box("gold", Vector3(0, h * 0.5, 0), Vector3(w + 0.06, 0.24, d + 0.06), 0.02)
			m.box("gold", Vector3(0, h - 0.25, 0), Vector3(w + 0.06, 0.24, d + 0.06), 0.02)
			add_child(m.node())

	func pushed(_by: Node, way: Vector3, _speed: float) -> void:
		if done:
			return
		sleeping = false
		var push_v := fall_dir if way.dot(fall_dir) > 0.2 else way
		apply_impulse(push_v * 115.0, Vector3(0, tall_h * 0.85, 0))

	func _physics_process(_d: float) -> void:
		if done or freeze:
			return
		var up_y := global_basis.y.y
		if up_y < 0.22:
			done = true
			Yard.did("topple")
			Look.burst("dust", global_position + fall_dir * (tall_h * 0.5), {"size": 1.6})
			toppled_down.emit()


## Rolling wooden barrels tumbling down a chute (real loose RigidBody3D obstacles!).
class RollingBarrelChute extends Node3D:
	var barrels := []
	var spawns := []
	var end_z := 2.0
	var chute_push := Vector3(0, 0, 1.0)
	var _cool := 0.0

	func setup(pts: Array, reset_z: float, col: Color, roll_dir: Vector3, loose_list: Array) -> void:
		spawns = pts
		end_z = reset_z
		chute_push = roll_dir.normalized()
		for i in pts.size():
			var rb := RigidBody3D.new()
			rb.position = pts[i]
			rb.mass = 26.0
			rb.linear_damp = 0.05
			rb.angular_damp = 0.05
			rb.collision_layer = 8
			rb.collision_mask = 1 | 8
			var cs := CollisionShape3D.new()
			var sp := SphereShape3D.new()
			sp.radius = 0.58
			cs.shape = sp
			rb.add_child(cs)
			if DisplayServer.get_name() != "headless":
				var m := Make.new()
				m.color = col
				m.turned("wood", Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(-0.55, 0, 0)), [[0, 0], [0.46, 0.02], [0.56, 0.3], [0.58, 0.55], [0.56, 0.8], [0.46, 1.08], [0, 1.1]], 16)
				m.color = Color("3c424c")
				for sx in [-0.34, 0.34]:
					m.ring("metal", Transform3D(Basis(Vector3.BACK, PI * 0.5), Vector3(sx, 0, 0)), 0.56, 0.04, 18)
				rb.add_child(m.node())
			add_child(rb)
			barrels.append([rb, pts[i]])
			loose_list.append(rb)

	func _physics_process(d: float) -> void:
		_cool = maxf(0.0, _cool - d)
		for e in barrels:
			var rb: RigidBody3D = e[0]
			if rb.freeze:
				continue
			rb.apply_central_force(chute_push * 110.0)
			if rb.position.z > end_z or rb.position.y < -8.0:
				rb.position = e[1]
				rb.linear_velocity = chute_push * 3.5
				rb.angular_velocity = Vector3.ZERO
			if _cool <= 0.0 and is_instance_valid(Yard.me):
				var p := Yard.me.global_position + Vector3(0, 0.65, 0)
				if rb.global_position.distance_to(p) < 0.95:
					_cool = 0.8
					Base.strike(Yard.me, 0.20, rb.global_position, "flattened by a rolling barrel", 6.5)


## Visible flowing wind streaks inside a wind corridor so the player sees gust direction.
class WindRibbon extends Node3D:
	var size := Vector3(5, 3, 8)
	var dir := Vector3.RIGHT
	var _streaks := []
	var _t := 0.0

	func setup(sz: Vector3, push_vec: Vector3) -> void:
		size = sz
		dir = push_vec.normalized()
		if DisplayServer.get_name() == "headless":
			return
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.92, 0.97, 1.0, 0.55)
		mat.emission_enabled = true
		mat.emission = Color(0.85, 0.95, 1.0)
		mat.emission_energy_multiplier = 0.8
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		var yaw := atan2(dir.x, dir.z)
		for i in 14:
			var mi := MeshInstance3D.new()
			var bm := BoxMesh.new()
			bm.size = Vector3(0.07, 0.05, 1.8)
			mi.mesh = bm
			mi.material_override = mat
			mi.rotation.y = yaw
			add_child(mi)
			_streaks.append([mi, float(i) / 14.0, (float((i * 5) % 7) / 6.0 - 0.5), (float((i * 3) % 5) / 4.0)])

	func _process(d: float) -> void:
		_t += d
		var side := dir.cross(Vector3.UP).normalized()
		var span := absf(dir.x) * size.x + absf(dir.z) * size.z
		var across := absf(side.x) * size.x + absf(side.z) * size.z
		for e in _streaks:
			var f := fposmod(_t * 1.15 + e[1], 1.0)
			e[0].position = dir * ((f - 0.5) * span) + side * (e[2] * across * 0.85) + Vector3(0, 0.4 + e[3] * (size.y - 0.6), 0)


## Quicksand basin that slows walking and gently pulls standing heroes downward until they hop!
class QuicksandBed extends Node3D:
	var size := Vector3(8.0, 2.2, 14.0)
	var sink_speed := 0.75

	func setup(sz: Vector3, sink := 0.75) -> void:
		size = sz
		sink_speed = sink
		# Solid soft bed below
		var sb := StaticBody3D.new()
		sb.collision_layer = 1
		sb.collision_mask = 0
		var cs := CollisionShape3D.new()
		var bx := BoxShape3D.new()
		bx.size = Vector3(size.x, 0.4, size.z)
		cs.shape = bx
		cs.position.y = -size.y
		sb.add_child(cs)
		add_child(sb)
		# Mud slow zone
		var area := Area3D.new()
		area.collision_layer = 16
		area.collision_mask = 0
		area.monitoring = false
		area.add_to_group("zone")
		area.set_meta("kind", "mud")
		area.set_meta("push", Vector3.ZERO)
		area.set_meta("hurt", 0.0)
		area.set_meta("top", global_position.y if is_inside_tree() else position.y)
		var acs := CollisionShape3D.new()
		var abx := BoxShape3D.new()
		abx.size = size
		acs.shape = abx
		acs.position.y = -size.y * 0.5 + 0.25
		area.add_child(acs)
		add_child(area)
		if DisplayServer.get_name() == "headless":
			return
		var mi := MeshInstance3D.new()
		var pm := PlaneMesh.new()
		pm.size = Vector2(size.x, size.z)
		mi.mesh = pm
		var sh := ShaderMaterial.new()
		sh.shader = Shader.new()
		sh.shader.code = """shader_type spatial;
void fragment() {
	vec2 p = UV * 6.0;
	float w = sin(p.x * 2.5 + TIME * 1.4) * cos(p.y * 2.5 - TIME * 1.1);
	vec3 a = vec3(0.74, 0.56, 0.30);
	vec3 b = vec3(0.56, 0.39, 0.19);
	ALBEDO = mix(b, a, 0.5 + 0.45 * w);
	ROUGHNESS = 0.92;
}"""
		mi.material_override = sh
		add_child(mi)

	func _physics_process(d: float) -> void:
		if not is_instance_valid(Yard.me):
			return
		var p := to_local(Yard.me.global_position)
		if absf(p.x) < size.x * 0.5 and absf(p.z) < size.z * 0.5 and p.y < 0.2 and p.y > -size.y + 0.1:
			if Yard.me.has_method("is_on_floor") and Yard.me.is_on_floor():
				Yard.me.global_position.y -= sink_speed * d
			elif "velocity" in Yard.me and Yard.me.velocity.y <= 0.1:
				Yard.me.global_position.y -= sink_speed * 0.65 * d
			if p.y < -size.y + 0.55:
				Base.strike(Yard.me, 0.25, global_position, "swallowed by quicksand", 0.0)
				Yard.me.global_position.y -= 50.0  # trigger stretch reset
