extends Node3D
## Dynamic rising storm sea, buoyant rowing boats & log rafts, destructible wood-and-rope builds,
## swirling whirlpools, and the Kraken's Arm patrolling swallowed island rims.

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const WATER_SHADER := preload("res://play/storm_island/storm_water.gdshader")

var seen := DisplayServer.get_name() != "headless"
var sea_level := 0.0
var sea_target := 0.0
var sea_speed := 0.22
var sea_mesh: MeshInstance3D
var sea_mat: ShaderMaterial
var water_area: Area3D
var water_shape: BoxShape3D
var boats := []        # Array of Boat nodes
var builds := []       # Array of BuildPiece nodes
var whirlpools := []   # Array of Whirlpool nodes
var krakens := []      # Array of KrakenArm nodes
var game: Node3D
var clock := 0.0


func setup(g: Node3D, initial_level := 0.0) -> void:
	game = g
	sea_level = initial_level
	sea_target = initial_level
	_build_sea()


func _build_sea() -> void:
	water_area = Area3D.new()
	water_area.name = "StormSeaZone"
	water_area.collision_layer = 16
	water_area.collision_mask = 0
	water_area.add_to_group("zone")
	water_area.set_meta("kind", "water")
	water_area.set_meta("top", sea_level)
	var cs := CollisionShape3D.new()
	water_shape = BoxShape3D.new()
	water_shape.size = Vector3(520.0, 44.0, 520.0)
	cs.shape = water_shape
	water_area.add_child(cs)
	water_area.position = Vector3(0.0, sea_level - 22.0, 0.0)
	add_child(water_area)

	if not seen:
		return
	var pm := PlaneMesh.new()
	pm.size = Vector2(360.0, 360.0)
	pm.subdivide_width = 56
	pm.subdivide_depth = 56
	sea_mat = ShaderMaterial.new()
	sea_mat.shader = WATER_SHADER
	sea_mesh = MeshInstance3D.new()
	sea_mesh.mesh = pm
	sea_mesh.material_override = sea_mat
	sea_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	sea_mesh.position = Vector3(0.0, sea_level, 0.0)
	add_child(sea_mesh)

	# Far horizon sea skirt so the ocean meets the stormy sky everywhere
	var skirt := PlaneMesh.new()
	skirt.size = Vector2(1200.0, 1200.0)
	var sm := StandardMaterial3D.new()
	sm.albedo_color = Color(0.03, 0.075, 0.11)
	sm.roughness = 0.25
	var skirt_mi := MeshInstance3D.new()
	skirt_mi.mesh = skirt
	skirt_mi.material_override = sm
	skirt_mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	skirt_mi.position = Vector3(0.0, -0.35, 0.0)
	sea_mesh.add_child(skirt_mi)


func set_sea_palette(deep_c: Color, shallow_c: Color, foam_c: Color) -> void:
	if sea_mat:
		sea_mat.set_shader_parameter("deep", deep_c)
		sea_mat.set_shader_parameter("shallow", shallow_c)
		sea_mat.set_shader_parameter("foam_col", foam_c)


func set_doom_ring(pos: Vector3, radius: float, strength: float) -> void:
	if sea_mat:
		sea_mat.set_shader_parameter("doom_pos", Vector2(pos.x, pos.z))
		sea_mat.set_shader_parameter("doom_radius", radius)
		sea_mat.set_shader_parameter("doom_strength", strength)


func set_flash(amount: float) -> void:
	if sea_mat:
		sea_mat.set_shader_parameter("storm_flash", amount)


func _physics_process(d: float) -> void:
	clock += d
	if absf(sea_target - sea_level) > 0.002:
		sea_level = move_toward(sea_level, sea_target, sea_speed * d)
		water_area.position.y = sea_level - 22.0
		water_area.set_meta("top", sea_level)
		if sea_mesh:
			sea_mesh.position.y = sea_level
	# Clean dead builds
	for i in range(builds.size() - 1, -1, -1):
		if not is_instance_valid(builds[i]) or not builds[i].is_inside_tree():
			builds.remove_at(i)


func wave_y(x: float, z: float) -> float:
	return sea_level + (sin(x * 0.24 + z * 0.14 + clock * 1.9) * 0.45 + sin(x * -0.17 + z * 0.31 + clock * 2.4) * 0.35) * 0.24


# ===================================================================================================
# BUOYANT ROWING BOAT & LOG RAFT
# ===================================================================================================
func spawn_boat(at: Vector3, yaw: float, kind := "rowboat", label_name := "Rowing Boat") -> Node3D:
	var b := Craft.new()
	b.sea = self
	b.game = game
	b.kind = kind
	b.label_name = label_name
	b.position = Vector3(at.x, maxf(at.y, sea_level + 0.05), at.z)
	b.rotation.y = yaw
	add_child(b)
	boats.append(b)
	Yard.thing(b, "raft" if kind == "raft" else "boat", {"use": true, "good": true, "size": Vector3(2.0, 1.0, 3.6)})
	return b


class Craft extends StaticBody3D:
	var sea: Node3D
	var game: Node3D
	var kind := "rowboat"
	var label_name := "Rowing Boat"
	var rider: Node3D = null
	var vel := Vector3.ZERO
	var yaw := 0.0
	var hp := 1.0
	var oar_t := 0.0
	var oar_l: Node3D
	var oar_r: Node3D
	var dismount_cool := 0.0
	var auto_target := Vector3.INF
	var auto_timer := 0.0

	func _ready() -> void:
		yaw = rotation.y
		collision_layer = 1 | 8
		collision_mask = 0
		add_to_group("use")
		add_to_group("boat")
		var cs := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(1.8, 0.45, 3.2) if kind == "rowboat" else Vector3(2.5, 0.32, 2.8)
		cs.shape = box
		cs.position = Vector3(0.0, 0.22, 0.0)
		add_child(cs)
		if sea.seen:
			var model_id := "raft/wooden_raft_41bb5e64" if kind == "raft" else "boat/small_boat_64629529"
			var vis := Lib.make(model_id, 0.42 if kind == "raft" else 1.05)
			if kind == "rowboat":
				vis.rotation.y = PI
			add_child(vis)
			if kind == "rowboat":
				oar_l = _make_oar(-1.0)
				oar_r = _make_oar(1.0)
				add_child(oar_l)
				add_child(oar_r)

	func _make_oar(side_s: float) -> Node3D:
		var pivot := Node3D.new()
		pivot.position = Vector3(side_s * 0.72, 0.52, 0.0)
		var m := Make.new()
		m.color = Color("7b5431")
		m.tube("wood", Vector3.ZERO, Vector3(side_s * 1.45, -0.18, 0.0), 0.032, 6)
		m.color = Color("5a3b20")
		m.box("wood", Vector3(side_s * 1.55, -0.22, 0.0), Vector3(0.5, 0.04, 0.16), 0.01)
		pivot.add_child(m.node())
		return pivot

	func hint() -> String:
		if rider == Yard.me:
			return "Step ashore (A)"
		return "Board " + label_name

	func use(by: Node = null) -> bool:
		if by == null or not is_instance_valid(by):
			return false
		if rider == by:
			dismount()
			return true
		if rider != null:
			return false
		board(by)
		return true

	func board(by: Node3D) -> void:
		rider = by
		dismount_cool = 0.45
		if by == Yard.me:
			by.stop(true)
			Yard.did("ride")
			Yard.did("float")
			if game and game.has_method("on_player_boarded_craft"):
				game.on_player_boarded_craft(self)

	func dismount(landing := Vector3.INF) -> void:
		if rider == null:
			return
		var b := rider
		rider = null
		if is_instance_valid(b):
			var out_pos := landing
			if out_pos == Vector3.INF:
				var f := -global_basis.z
				out_pos = global_position + Vector3(f.x, 0.0, f.z).normalized() * 1.9 + Vector3(0.0, 0.6, 0.0)
				if game and game.world:
					var gy: float = game.world.height_at(out_pos.x, out_pos.z)
					out_pos.y = maxf(out_pos.y, gy + 0.2)
			b.global_position = out_pos
			if b == Yard.me:
				b.stop(false)
				b.velocity = Vector3(vel.x * 0.4, 2.2, vel.z * 0.4)

	func _physics_process(d: float) -> void:
		dismount_cool = maxf(0.0, dismount_cool - d)
		var g_y: float = game.world.height_at(global_position.x, global_position.z) if game and game.world else -5.0
		var water_y: float = sea.wave_y(global_position.x, global_position.z)
		var target_y := maxf(water_y - 0.12, g_y + 0.02)
		global_position.y = lerpf(global_position.y, target_y, 1.0 - exp(-9.0 * d))

		if auto_target != Vector3.INF and auto_timer > 0.0:
			auto_timer -= d
			var to := Vector3(auto_target.x - global_position.x, 0.0, auto_target.z - global_position.z)
			if to.length() > 0.8:
				var dir := to.normalized()
				yaw = lerp_angle(yaw, atan2(-dir.x, -dir.z), 3.0 * d)
				vel = vel.move_toward(dir * 6.5, 9.0 * d)
			else:
				auto_timer = 0.0
				auto_target = Vector3.INF
				if rider == Yard.me:
					dismount()
		elif rider == Yard.me and is_instance_valid(rider):
			var stick := Input.get_vector("left", "right", "forward", "back")
			var cam := get_viewport().get_camera_3d()
			var wish := Vector3.ZERO
			if cam and stick.length() > 0.08:
				var cf := -cam.global_basis.z
				var cy := atan2(-cf.x, -cf.z)
				wish = Vector3(stick.x, 0.0, stick.y).rotated(Vector3.UP, cy)
			var top_spd := 8.8 if kind == "rowboat" else 6.6
			if wish.length() > 0.1:
				var dir := wish.normalized()
				yaw = rotate_toward(yaw, atan2(-dir.x, -dir.z), 3.6 * d)
				vel = vel.move_toward(dir * top_spd * wish.length(), 11.0 * d)
				oar_t += d * 6.8
			else:
				vel = vel.move_toward(Vector3.ZERO, 4.5 * d)
			# Keep player seated on the thwart & facing forward
			rider.global_position = global_position + Vector3(0.0, 0.42, 0.0)
			rider.face = yaw
			if dismount_cool <= 0.0 and (Input.is_action_just_pressed("a") or Input.is_action_just_pressed("x")):
				dismount()
		else:
			vel = vel.move_toward(Vector3.ZERO, 3.2 * d)

		# Apply whirlpool pull to craft
		for w in sea.whirlpools:
			if is_instance_valid(w):
				vel += w.pull_at(global_position) * d * 0.7

		# Move horizontally, stop gently if hitting high dry land (> 0.65m above water)
		if vel.length_squared() > 0.001:
			var next_p := global_position + vel * d
			next_p.x = clampf(next_p.x, -74.0, 74.0)
			next_p.z = clampf(next_p.z, -74.0, 74.0)
			var next_g: float = game.world.height_at(next_p.x, next_p.z) if game and game.world else -5.0
			if next_g > sea.sea_level + 0.55:
				vel *= 0.25
				if rider == Yard.me and dismount_cool <= 0.0 and auto_timer <= 0.0:
					# Smooth beach landing: slide onto shore edge
					global_position.x = lerpf(global_position.x, next_p.x, 0.2)
					global_position.z = lerpf(global_position.z, next_p.z, 0.2)
			else:
				global_position.x = next_p.x
				global_position.z = next_p.z

		# Pitch & roll with waves (looks only)
		var roll := sin(sea.clock * 2.1 + global_position.x * 0.2) * 0.07
		var pitch := cos(sea.clock * 1.7 + global_position.z * 0.2) * 0.05
		rotation = Vector3(pitch, yaw, roll)
		if oar_l and oar_r:
			oar_l.rotation.y = sin(oar_t) * 0.55
			oar_l.rotation.z = cos(oar_t) * 0.22
			oar_r.rotation.y = -sin(oar_t) * 0.55
			oar_r.rotation.z = -cos(oar_t) * 0.22


# ===================================================================================================
# DESTRUCTIBLE ONE-BUTTON BUILDS (LOW WALL, RAMP, LADDER)
# ===================================================================================================
func place_build(kind: String, at: Vector3, yaw: float, owner_side := "me") -> Node3D:
	var bp := BuildPiece.new()
	bp.kind = kind
	bp.owner_side = owner_side
	bp.seen = seen
	bp.position = at
	bp.rotation.y = yaw
	add_child(bp)
	builds.append(bp)
	if seen:
		Marks.burst(self, at + Vector3(0.0, 0.8, 0.0), "dust", 1.1, Color("b89668"))
	if owner_side == "me":
		Yard.did("craft")
		Yard.did("prepare")
	return bp


class BuildPiece extends StaticBody3D:
	var kind := "wall"   # "wall" | "ramp" | "ladder"
	var owner_side := "me"
	var seen := true
	var hp := 1.0
	var max_hp := 1.0
	var vis: Node3D
	var hit_flash := 0.0

	func _ready() -> void:
		collision_layer = 1 | 8
		collision_mask = 0
		add_to_group("destructible")
		add_to_group("build")
		match kind:
			"wall":
				max_hp = 1.0
				hp = 1.0
				var cs := CollisionShape3D.new()
				var b := BoxShape3D.new()
				b.size = Vector3(2.8, 1.35, 0.36)
				cs.shape = b
				cs.position = Vector3(0.0, 0.675, 0.0)
				add_child(cs)
				if seen:
					vis = _make_wall_mesh()
					add_child(vis)
			"ramp":
				max_hp = 0.85
				hp = 0.85
				var cs := CollisionShape3D.new()
				var b := BoxShape3D.new()
				b.size = Vector3(2.4, 0.22, 3.6)
				cs.shape = b
				cs.position = Vector3(0.0, 1.1, -1.35)
				cs.rotation.x = 0.64
				add_child(cs)
				if seen:
					vis = _make_ramp_mesh()
					add_child(vis)
			"ladder":
				max_hp = 0.75
				hp = 0.75
				add_to_group("climb")
				var cs := CollisionShape3D.new()
				var b := BoxShape3D.new()
				b.size = Vector3(0.9, 3.8, 0.22)
				cs.shape = b
				cs.position = Vector3(0.0, 1.9, 0.0)
				add_child(cs)
				if seen:
					vis = _make_ladder_mesh()
					add_child(vis)

	func _make_wall_mesh() -> Node3D:
		var m := Make.new()
		m.color = Color("6e4d2e")
		for i in 4:
			var y := 0.2 + i * 0.32
			m.color = Color("704f30") if i % 2 == 0 else Color("5c3e24")
			m.box("wood", Vector3(0.0, y, 0.0), Vector3(2.8, 0.27, 0.16), 0.02)
		m.color = Color("4b321d")
		for x in [-1.2, 0.0, 1.2]:
			m.tube("wood", Vector3(x, -0.05, -0.1), Vector3(x, 1.48, -0.1), 0.075, 7)
			m.tube("wood", Vector3(x, 0.0, 0.45), Vector3(x, 0.95, -0.05), 0.05, 6)
		# Rope lashings
		m.color = Color("c5ab76")
		for x in [-1.2, 0.0, 1.2]:
			m.box("cloth", Vector3(x, 1.08, 0.0), Vector3(0.24, 0.14, 0.28), 0.02)
			m.box("cloth", Vector3(x, 0.35, 0.0), Vector3(0.24, 0.14, 0.28), 0.02)
		return m.node()

	func _make_ramp_mesh() -> Node3D:
		var m := Make.new()
		m.color = Color("765434")
		var slope_b := Basis(Vector3.RIGHT, 0.64)
		for i in 9:
			var t := float(i) / 8.0
			var pos := Vector3(0.0, 0.12 + t * 2.0, -0.15 - t * 2.65)
			m.color = Color("765434") if i % 2 == 0 else Color("634328")
			m.box("wood", Transform3D(slope_b, pos), Vector3(2.35, 0.11, 0.34), 0.02)
		m.color = Color("4c331e")
		for x in [-1.05, 1.05]:
			m.tube("wood", Vector3(x, 0.0, 0.0), Vector3(x, 2.2, -2.85), 0.075, 7)
			m.tube("wood", Vector3(x, 0.0, -2.75), Vector3(x, 2.15, -2.75), 0.075, 7)
		m.color = Color("c5ab76")
		for x in [-1.05, 1.05]:
			m.box("cloth", Vector3(x, 2.05, -2.75), Vector3(0.22, 0.16, 0.22), 0.02)
		return m.node()

	func _make_ladder_mesh() -> Node3D:
		var m := Make.new()
		m.color = Color("6b492b")
		for x in [-0.36, 0.36]:
			m.tube("wood", Vector3(x, 0.0, 0.0), Vector3(x, 3.85, 0.0), 0.05, 7)
		for i in 11:
			m.color = Color("b69764") if i % 2 == 0 else Color("8b663f")
			m.tube("wood", Vector3(-0.38, 0.28 + i * 0.33, 0.0), Vector3(0.38, 0.28 + i * 0.33, 0.0), 0.032, 6)
		return m.node()

	func take_hit(share: float, from = null, _why := "", _push := 0.0) -> bool:
		hp -= share * 1.4
		hit_flash = 0.15
		if seen:
			Marks.burst(get_parent(), global_position + Vector3(0.0, 0.9, 0.0), "dust", 1.1, Color("b48c58"))
			if vis:
				vis.scale = Vector3(1.0, maxf(0.45, hp / max_hp), 1.0)
		if hp <= 0.0:
			if from == Yard.me:
				Yard.did("break")
			if seen:
				Marks.burst(get_parent(), global_position + Vector3(0.0, 0.9, 0.0), "smoke", 1.6, Color("8a6a44"))
			queue_free()
		return true


# ===================================================================================================
# WHIRLPOOLS IN FLOODED STRAITS
# ===================================================================================================
func spawn_whirlpool(at: Vector3, radius := 6.5) -> Node3D:
	var w := Whirlpool.new()
	w.sea = self
	w.radius = radius
	w.position = Vector3(at.x, sea_level + 0.05, at.z)
	add_child(w)
	whirlpools.append(w)
	Yard.thing(w, "whirlpool", {"hurts": true, "size": Vector3(radius * 1.6, 0.5, radius * 1.6)})
	return w


class Whirlpool extends Node3D:
	var sea: Node3D
	var radius := 6.5
	var active := false
	var spin_node: Node3D
	var tick_hurt := 0.0

	func _ready() -> void:
		if sea.seen:
			spin_node = Node3D.new()
			add_child(spin_node)
			var m := Make.new()
			for ring in 3:
				var r_val := radius * (0.3 + 0.28 * ring)
				m.color = Color(0.68, 0.84, 0.88) if ring > 0 else Color(0.04, 0.10, 0.14)
				for k in 10:
					var a := TAU * float(k) / 10.0 + ring * 0.5
					var a2 := a + 0.42
					var p1 := Vector3(cos(a) * r_val, 0.06 - ring * 0.01, sin(a) * r_val)
					var p2 := Vector3(cos(a2) * (r_val * 0.9), 0.05, sin(a2) * (r_val * 0.9))
					m.tube("glow" if ring == 2 else "shiny", p1, p2, 0.11 + 0.03 * ring, 5)
			spin_node.add_child(m.node())
		visible = false

	func pull_at(p: Vector3) -> Vector3:
		if not active:
			return Vector3.ZERO
		var d := Vector3(global_position.x - p.x, 0.0, global_position.z - p.z)
		var far := d.length()
		if far > radius or far < 0.2:
			return Vector3.ZERO
		var k := 1.0 - far / radius
		var inward := d.normalized()
		var tang := Vector3(-inward.z, 0.0, inward.x)
		return (inward * 4.2 + tang * 5.2) * k * lerpf(0.7, 1.3, Yard.hard)

	func _physics_process(d: float) -> void:
		var g_y: float = sea.game.world.height_at(global_position.x, global_position.z) if sea.game and sea.game.world else -5.0
		active = sea.sea_level > g_y + 0.8
		visible = active
		global_position.y = sea.sea_level + 0.08
		if not active:
			return
		if spin_node:
			spin_node.rotation.y += 2.6 * d
		# Pull swimmers in water near the vortex
		var me := Yard.me
		if is_instance_valid(me) and me.get("mode") == "swim":
			var pull := pull_at(me.global_position)
			if pull.length_squared() > 0.01:
				me.velocity += pull * d * 2.2
				if Vector2(me.global_position.x - global_position.x, me.global_position.z - global_position.z).length() < 2.1:
					tick_hurt += d
					if tick_hurt >= 0.7:
						tick_hurt = 0.0
						me.take_hit(0.08, self, "dragged by a whirlpool", 2.0)


# ===================================================================================================
# KRAKEN'S ARM AT THE DROWNED RIM
# ===================================================================================================
func spawn_kraken(center: Vector3, orbit_r: float, activate_at_tide: int) -> Node3D:
	var k := KrakenArm.new()
	k.sea = self
	k.center = center
	k.orbit_r = orbit_r
	k.activate_at_tide = activate_at_tide
	k.position = center + Vector3(orbit_r, sea_level - 8.0, 0.0)
	add_child(k)
	krakens.append(k)
	Yard.thing(k, "kraken arm", {"hurts": true, "size": Vector3(2.0, 7.5, 2.0)})
	return k


class KrakenArm extends Node3D:
	var sea: Node3D
	var center := Vector3.ZERO
	var orbit_r := 18.0
	var activate_at_tide := 1
	var angle := 0.0
	var state := "submerged"  # submerged | patrol | windup | slam | retreat
	var state_t := 0.0
	var hp := 1.0
	var model: Node3D
	var warn_ring: Node3D
	var slam_target := Vector3.ZERO
	var body_col: StaticBody3D

	func _ready() -> void:
		angle = float(activate_at_tide) * 1.9
		body_col = StaticBody3D.new()
		body_col.collision_layer = 4
		body_col.collision_mask = 0
		var cs := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = 0.95
		cap.height = 7.0
		cs.shape = cap
		cs.position = Vector3(0.0, 3.5, 0.0)
		body_col.add_child(cs)
		add_child(body_col)
		if sea.seen:
			model = Lib.make("pirate_kit/characters_tentacle", 8.2)
			# Tint abyssal indigo-slate so it fits the dark storm ocean
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color(0.16, 0.14, 0.24)
			mat.roughness = 0.28
			mat.metallic = 0.08
			for mi in model.find_children("*", "MeshInstance3D", true, false):
				mi.material_override = mat
			add_child(model)
		visible = false

	func take_hit(share: float, from = null, _why := "", _push := 0.0) -> bool:
		if state in ["submerged", "retreat"]:
			return false
		hp -= share
		if sea.seen and model:
			Marks.flash(model)
			Marks.burst(sea, global_position + Vector3(0.0, 3.5, 0.0), "splash", 1.8, Color(0.55, 0.78, 0.85))
		if hp <= 0.0:
			state = "retreat"
			state_t = 0.0
			hp = 1.0
			if from == Yard.me:
				Yard.did("down a foe")
				Yard.treat("drove back the kraken")
			if is_instance_valid(warn_ring):
				warn_ring.queue_free()
				warn_ring = null
		return true

	func _physics_process(d: float) -> void:
		if sea.game == null:
			return
		var tide_stage: int = sea.game.tide_stage
		if tide_stage < activate_at_tide:
			visible = false
			return
		visible = true
		state_t += d
		match state:
			"submerged":
				global_position = Vector3(center.x + cos(angle) * orbit_r, sea.sea_level - 7.5, center.z + sin(angle) * orbit_r)
				if state_t > 2.2:
					state = "patrol"
					state_t = 0.0
			"patrol":
				angle += d * 0.28
				var tx := center.x + cos(angle) * orbit_r
				var tz := center.z + sin(angle) * orbit_r
				global_position = Vector3(tx, lerpf(global_position.y, sea.sea_level - 1.2, 3.0 * d), tz)
				rotation.y = -angle
				if sea.seen and model:
					Lib.play(model, "idle", 0.2, 0.9)
				# Look for anyone near the drowned rim
				var victim := _find_victim()
				if victim != null and state_t > 1.8:
					slam_target = victim.global_position
					state = "windup"
					state_t = 0.0
					if sea.seen:
						warn_ring = Marks.ground(sea, "circle", Vector3(slam_target.x, maxf(slam_target.y, sea.sea_level) + 0.12, slam_target.z), 0.0, 3.6)
			"windup":
				var to := slam_target - global_position
				rotation.y = lerp_angle(rotation.y, atan2(-to.x, -to.z), 5.0 * d)
				global_position.y = lerpf(global_position.y, sea.sea_level + 0.6, 4.0 * d)
				var wind_s := lerpf(1.35, 0.85, Yard.hard)
				if is_instance_valid(warn_ring):
					warn_ring.fill = clampf(state_t / wind_s, 0.0, 1.0)
				if state_t >= wind_s:
					state = "slam"
					state_t = 0.0
					if is_instance_valid(warn_ring):
						warn_ring.queue_free()
						warn_ring = null
					if sea.seen and model:
						Lib.play(model, "attack1", 0.08, 1.4)
					_do_slam()
			"slam":
				if state_t > 1.1:
					state = "patrol"
					state_t = 0.0
			"retreat":
				global_position.y = lerpf(global_position.y, sea.sea_level - 8.5, 3.2 * d)
				if state_t > 8.5:
					state = "patrol"
					state_t = 0.0

	func _find_victim() -> Node3D:
		var best: Node3D = null
		var best_d := 12.0
		if is_instance_valid(Yard.me):
			var fd := Vector2(Yard.me.global_position.x - global_position.x, Yard.me.global_position.z - global_position.z).length()
			if fd < best_d and Yard.me.global_position.y < sea.sea_level + 3.0:
				best_d = fd
				best = Yard.me
		for c in sea.game.all_fighters():
			if c == Yard.me or not is_instance_valid(c):
				continue
			if c.get("downed") == true or c.get("eliminated") == true:
				continue
			var fd := Vector2(c.global_position.x - global_position.x, c.global_position.z - global_position.z).length()
			if fd < best_d and c.global_position.y < sea.sea_level + 3.0:
				best_d = fd
				best = c
		return best

	func _do_slam() -> void:
		if sea.seen:
			Marks.burst(sea, slam_target + Vector3(0.0, 0.5, 0.0), "splash", 2.4, Color(0.75, 0.9, 0.96))
			Marks.wave(sea, Vector3(slam_target.x, maxf(slam_target.y, sea.sea_level) + 0.15, slam_target.z), 5.0, 0.55)
		var dmg := lerpf(0.14, 0.28, Yard.hard)
		for f in sea.game.all_fighters():
			if not is_instance_valid(f):
				continue
			if f.global_position.distance_to(slam_target) < 3.8:
				if f.has_method("take_hit"):
					f.take_hit(dmg, self, "struck by the Kraken's arm", 8.5)
				if f == Yard.me and sea.game.has_method("emit_sound"):
					sea.game.emit_sound("Kraken Slam", slam_target, 42.0, "kraken")
