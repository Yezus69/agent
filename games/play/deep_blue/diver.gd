extends "res://kit/hero.gd"
## Deep-sea diver controller: full 3D swimming, surface buoyancy, depth pressure & breath,
## headlamp with battery (snuffable by boss), harpoon launcher, and underwater cutter.

signal harpoon_fired(bolt: Node3D)
signal lamp_toggled(on: bool)

const Marks := preload("res://kit/marks.gd")

const SEA_LEVEL := 0.0
const HARPOON_SPEED := 30.0

var has_harpoon := false
var has_cutter := false
var upgrade_lung := false
var upgrade_fins := false
var upgrade_lamp := false

var battery := 1.0
var lamp_on := true
var lamp_snuffed := 0.0
var in_air_pocket := false
var in_bell := false
var in_thermal_vent := false
var depth := 0.0
var pressure := 0.0

var _harpoon_cd := 0.0
var _drown_tick := 0.0
var _lamp_light: SpotLight3D
var _lamp_fill: OmniLight3D
var _bubble_t := 0.0
var _swim_pitch := 0.0
var _ration_done := false
var _seen := DisplayServer.get_name() != "headless"


func _init(changes := {}) -> void:
	var cfg := {
		"model": "ultimatemodularcharacters/astronaut",
		"tall": 1.68,
		"wide": 0.36,
		"free": false,
		"run": 4.8,
		"walk": 2.8,
		"swim": 5.4,
		"sprint": 8.4,
		"stamina": 4.6,
		"gain": 13.0,
		"brake": 12.0,
		"turn": 9.5,
		"jump": 1.2,
		"crouch": true,
		"climb": 0.0,
		"ledge": false,
		"carry": true,
		"throw": 7.5,
		"push": 95.0,
		"breath": 0.0,
		"weapon": "fists",
		"power": 0.25,
		"reach": 1.7,
		"heavy": 0.0,
		"lock": 22.0,
		"bottom": -48.0,
		"bottom_costs": 1.0,
		"lives": 4,
		"mercy": 0.9,
		"dead": 1.4,
		"buttons": {
			"jump": "a",
			"crouch": "zl",
			"use": "x",
			"throw": "b",
			"strike": "b",
			"sprint": "r",
			"dodge": "",
			"lock": "l",
			"shoot": "",
			"aim": "",
			"block": "",
			"heavy": "",
		},
	}
	cfg.merge(changes, true)
	super("adventurer", cfg)


func _ready() -> void:
	super()
	for extra in ["y", "zr", "a", "zl", "r", "x", "b", "l"]:
		if extra not in pad.uses:
			pad.uses.append(extra)
	if _seen:
		_setup_diver_gear()


func _setup_diver_gear() -> void:
	# Twin yellow scuba tanks on back
	if look and look.model:
		var rig := Node3D.new()
		rig.name = "ScubaRig"
		var tank_mat := StandardMaterial3D.new()
		tank_mat.albedo_color = Color(0.95, 0.72, 0.12)
		tank_mat.metallic = 0.45
		tank_mat.roughness = 0.35
		var strap_mat := StandardMaterial3D.new()
		strap_mat.albedo_color = Color(0.16, 0.18, 0.22)
		strap_mat.roughness = 0.7
		var cyl := CylinderMesh.new()
		cyl.top_radius = 0.095
		cyl.bottom_radius = 0.095
		cyl.height = 0.56
		cyl.radial_segments = 12
		for sx in [-0.11, 0.11]:
			var t := MeshInstance3D.new()
			t.mesh = cyl
			t.material_override = tank_mat
			t.position = Vector3(sx, 1.18, 0.22)
			rig.add_child(t)
		var valve := MeshInstance3D.new()
		var box := BoxMesh.new()
		box.size = Vector3(0.30, 0.08, 0.10)
		valve.mesh = box
		valve.material_override = strap_mat
		valve.position = Vector3(0, 1.48, 0.22)
		rig.add_child(valve)
		# Headlamp housing on helmet
		var bezel := MeshInstance3D.new()
		var lmesh := SphereMesh.new()
		lmesh.radius = 0.07
		lmesh.height = 0.14
		bezel.mesh = lmesh
		var lmat := StandardMaterial3D.new()
		lmat.albedo_color = Color(1.0, 0.96, 0.78)
		lmat.emission_enabled = true
		lmat.emission = Color(1.0, 0.94, 0.72)
		lmat.emission_energy_multiplier = 2.6
		bezel.material_override = lmat
		bezel.position = Vector3(0, 1.56, -0.18)
		rig.add_child(bezel)
		look.model.add_child(rig)
	# Real SpotLight3D headlamp (casts crisp underwater light through volumetric fog)
	_lamp_light = SpotLight3D.new()
	_lamp_light.light_color = Color(0.95, 0.98, 1.0)
	_lamp_light.light_energy = 5.0
	_lamp_light.spot_range = 34.0
	_lamp_light.spot_angle = 38.0
	_lamp_light.spot_attenuation = 1.05
	_lamp_light.shadow_enabled = false
	_lamp_light.position = Vector3(0, 1.45, 0)
	add_child(_lamp_light)
	# Soft close fill so diver & immediate walls stay legible in abyss
	_lamp_fill = OmniLight3D.new()
	_lamp_fill.light_color = Color(0.70, 0.92, 1.0)
	_lamp_fill.light_energy = 0.95
	_lamp_fill.omni_range = 8.5
	_lamp_fill.omni_attenuation = 1.35
	_lamp_fill.position = Vector3(0, 1.2, 0)
	add_child(_lamp_fill)


func apply_upgrade(kind: String) -> void:
	match kind:
		"lung":
			upgrade_lung = true
			breath = 1.0
		"fins":
			upgrade_fins = true
			s.swim = 6.9 * Yard.feel.get("run", 1.0)
			s.sprint = 10.4 * Yard.feel.get("run", 1.0)
			s.stamina = 6.5
		"lamp":
			upgrade_lamp = true
			battery = 1.0
			if _lamp_light:
				_lamp_light.spot_range = 42.0
				_lamp_light.light_energy = 5.4


func snuff_lamp(secs: float) -> void:
	lamp_on = false
	lamp_snuffed = maxf(lamp_snuffed, secs)
	lamp_toggled.emit(false)


func _physics_process(d: float) -> void:
	super(d)
	if mode == "dead" or mode == "off":
		in_air_pocket = false
		in_bell = false
		in_thermal_vent = false
		return
	depth = maxf(0.0, SEA_LEVEL - (global_position.y + 0.75 * s.tall))
	pressure = clampf(depth / 26.0, 0.0, 1.0)
	_harpoon_cd = maxf(0.0, _harpoon_cd - d)
	lamp_snuffed = maxf(0.0, lamp_snuffed - d)

	# Headlamp toggle with Y
	if pad.pressed("y") and lamp_snuffed <= 0.0:
		if not lamp_on and battery > 0.02:
			lamp_on = true
			did("light")
			lamp_toggled.emit(true)
		elif lamp_on:
			lamp_on = false
			if not _ration_done and depth < 10.0:
				_ration_done = true
				did("ration")
			lamp_toggled.emit(false)

	# Battery management: drains gently only while ON underwater
	var at_surface: bool = global_position.y >= SEA_LEVEL - 1.35
	if at_surface or in_bell:
		battery = minf(1.0, battery + d * 0.85)
	elif lamp_on:
		var life_secs: float = (120.0 if upgrade_lamp else 72.0) * lerpf(1.25, 0.78, Yard.hard)
		var drain_scale: float = 1.0 if depth > 6.0 else 0.35
		battery = maxf(0.0, battery - d * drain_scale / life_secs)
		if battery <= 0.0:
			lamp_on = false
			lamp_toggled.emit(false)

	# Breath & depth pressure
	if at_surface or in_air_pocket or in_bell or in_thermal_vent:
		var was_low: bool = breath < 0.38
		breath = minf(1.0, breath + d * 0.95)
		_drown_tick = 0.0
		if was_low and breath >= 0.65 and health < 0.85:
			heal(0.12)
			did("heal in danger")
	elif mode == "swim" or depth > 0.5:
		var base_breath: float = lerpf(46.0, 28.0, Yard.hard) * (1.85 if upgrade_lung else 1.0)
		var p_mult: float = 1.0 + pressure * (0.45 if upgrade_lung else 1.15)
		breath = maxf(0.0, breath - (d / base_breath) * p_mult)
		if breath <= 0.0:
			_drown_tick -= d
			if _drown_tick <= 0.0:
				_drown_tick = 1.0
				_lose(0.14, "ran out of air")

	# Harpoon launch with ZR
	if has_harpoon and _harpoon_cd <= 0.0 and hands.holds == null and pad.pressed("zr"):
		_fire_harpoon()

	# Reset per-tick zone flags (props re-set them each physics step)
	in_air_pocket = false
	in_bell = false
	in_thermal_vent = false


func _zones(d: float) -> void:
	_feel()
	if _zone_push != Vector3.ZERO and mode in ["ground", "air", "swim", "wall"]:
		move_and_collide(_zone_push * d)
	if _zone_hurt > 0.0:
		_burn -= d
		if _burn <= 0.0:
			_burn = 0.4
			look.tint(Color(1, 0.35, 0.1), 0.25)
			_lose(_zone_hurt * 0.4, "stung by " + zone)
	else:
		_burn = 0.0


func _swim(d: float) -> void:
	var deep := _deep()
	if deep < 0.35 * s.tall and global_position.y > SEA_LEVEL + 0.15:
		_go("ground" if is_on_floor() else "air")
		_leapt = true
		_peak = global_position.y
		return
	var under: bool = deep > 0.82 * s.tall
	var fast: float = s.swim * hands.slows()
	if s.sprint > 0.0:
		sprinting = down("sprint") and (wish.length() > 0.25 or down("jump") or down("crouch")) and not _tired and hands.holds == null
		if sprinting:
			fast = s.sprint
	var to := wish * fast
	var lift := float(down("jump")) - float(down("crouch"))
	# 3D camera-pitch swimming when pushing forward
	if pad.stick.y < -0.08 and pad.human and s.steer == "camera":
		var fwd_push: float = -pad.stick.y
		var aim_pitch: float = view_up
		# When near surface and aiming up, cap climb cleanly at surface unless jumping
		if not under and aim_pitch > 0.0:
			aim_pitch = 0.0
		var ahead := Vector3(-sin(view), 0, -cos(view)) * fwd_push * fast
		to += ahead * (cos(aim_pitch) - 1.0) + UP * sin(aim_pitch) * fwd_push * fast * 1.15
	to.y += lift * 0.85 * fast
	# Surface cap: float cleanly with head above water
	var surf_rest: float = SEA_LEVEL - 0.92
	if global_position.y >= surf_rest and to.y > 0.0:
		to.y = clampf((surf_rest - global_position.y) * 5.0, -1.5, 0.6)
	elif not under and lift == 0.0 and absf(to.y) < 0.25:
		to.y = clampf((surf_rest - global_position.y) * 4.0, -1.2, 1.5)
	_turn(d, 0.85)
	var accel: float = s.gain if to.length() > 0.15 else s.brake * 0.55
	velocity = velocity.move_toward(to, accel * d)
	var prev_v := velocity
	move_and_slide()
	_touch(prev_v)
	_peak = global_position.y
	# Smooth visual body tilt
	var target_pitch: float = clampf(velocity.y / maxf(fast, 1.0) * 0.45, -0.55, 0.55) if under else 0.0
	_swim_pitch = lerpf(_swim_pitch, target_pitch, 1.0 - exp(-6.0 * d))


func _process(d: float) -> void:
	if not _seen:
		return
	if look and look.model:
		look.model.rotation.x = _swim_pitch
	if _lamp_light:
		var active: bool = lamp_on and battery > 0.0 and mode != "dead"
		_lamp_light.visible = active
		_lamp_fill.visible = active
		if active:
			var aim_basis := Basis.from_euler(Vector3(view_up, view, 0))
			_lamp_light.global_transform = Transform3D(aim_basis, global_position + Vector3(0, 1.42, 0))
			var low_flicker: float = 1.0 if battery > 0.14 else (0.55 + 0.45 * sin(Time.get_ticks_msec() * 0.035))
			var base_e: float = 6.2 if upgrade_lamp else 5.0
			_lamp_light.light_energy = base_e * low_flicker
			_lamp_fill.light_energy = (1.2 if upgrade_lamp else 0.95) * low_flicker
	# Periodic rising breath bubbles when underwater
	if mode == "swim" and depth > 0.8:
		_bubble_t -= d
		if _bubble_t <= 0.0:
			_bubble_t = 0.55 if sprinting else 1.05
			Marks.burst(get_parent(), global_position + Vector3(0, 1.55, 0), "splash", 0.35, Color(0.75, 0.95, 1.0))


func _fire_harpoon() -> void:
	_harpoon_cd = 0.42
	did("shoot")
	var cam := get_viewport().get_camera_3d()
	var origin: Vector3 = global_position + Vector3(0, 1.25, 0) + forward() * 0.45
	var aim_dir: Vector3 = -cam.global_basis.z.normalized() if cam else forward()
	# Gentle aim-assist toward locked foe or nearest foe within 18 deg cone
	var target_pt: Vector3 = origin + aim_dir * 32.0
	var best_foe: Node3D = null
	var best_score: float = 1e9
	if is_instance_valid(foe) and foe.is_inside_tree():
		best_foe = foe
	else:
		for n in get_tree().get_nodes_in_group("sea_foe"):
			if not is_instance_valid(n) or not n.is_inside_tree() or n.get("dead"):
				continue
			var aim_at: Vector3 = n.aim_point() if n.has_method("aim_point") else n.global_position + Vector3(0, 0.7, 0)
			var to_f: Vector3 = aim_at - origin
			var dist: float = to_f.length()
			if dist > 26.0 or dist < 0.4:
				continue
			var dot: float = aim_dir.dot(to_f / dist)
			if dot > 0.90:
				var sc: float = dist * (1.25 - dot)
				if sc < best_score:
					best_score = sc
					best_foe = n
	if best_foe:
		target_pt = best_foe.aim_point() if best_foe.has_method("aim_point") else best_foe.global_position + Vector3(0, 0.7, 0)
		aim_dir = (target_pt - origin).normalized()
	face = atan2(-aim_dir.x, -aim_dir.z)
	if look:
		look.act("shoot", 0.25)
	var dmg: float = 0.45 if upgrade_lamp else 0.34
	var bolt := HarpoonBolt.new(self, origin, aim_dir, HARPOON_SPEED, dmg)
	get_parent().add_child(bolt)
	harpoon_fired.emit(bolt)


func come_back(at := Vector3.INF) -> void:
	super(at)
	breath = 1.0
	battery = maxf(battery, 0.85)
	lamp_on = true
	lamp_snuffed = 0.0
	if global_position.y < SEA_LEVEL - 0.5:
		_go("swim")


class HarpoonBolt extends Node3D:
	var owner_diver: Node3D
	var dir: Vector3
	var speed: float
	var damage: float
	var age := 0.0
	var _ray := PhysicsRayQueryParameters3D.new()

	func _init(by: Node3D, from: Vector3, d_: Vector3, spd: float, dmg: float) -> void:
		owner_diver = by
		dir = d_.normalized()
		speed = spd
		damage = dmg
		position = from

	func _ready() -> void:
		if dir.length_squared() > 0.001:
			var up_v := Vector3.UP if absf(dir.y) < 0.96 else Vector3.RIGHT
			look_at(global_position + dir, up_v)
		if DisplayServer.get_name() != "headless":
			var shaft := MeshInstance3D.new()
			var cyl := CylinderMesh.new()
			cyl.top_radius = 0.022
			cyl.bottom_radius = 0.032
			cyl.height = 1.15
			cyl.radial_segments = 8
			shaft.mesh = cyl
			shaft.rotation.x = PI * 0.5
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color(0.85, 0.92, 0.98)
			mat.metallic = 0.75
			mat.roughness = 0.22
			mat.emission_enabled = true
			mat.emission = Color(0.4, 0.85, 1.0)
			mat.emission_energy_multiplier = 1.4
			shaft.material_override = mat
			add_child(shaft)
		_ray.collision_mask = 1 | 4 | 8
		if is_instance_valid(owner_diver) and owner_diver is CollisionObject3D:
			_ray.exclude = [owner_diver.get_rid()]

	func _physics_process(d: float) -> void:
		age += d
		if age > 1.35:
			queue_free()
			return
		var nxt: Vector3 = global_position + dir * speed * d
		# Direct sphere check against sea_foe for generous, reliable underwater hit detection
		for n in get_tree().get_nodes_in_group("sea_foe"):
			if not is_instance_valid(n) or not n.is_inside_tree() or n.get("dead"):
				continue
			var pt: Vector3 = n.aim_point() if n.has_method("aim_point") else n.global_position + Vector3(0, 0.7, 0)
			var hit_r: float = n.hit_radius if "hit_radius" in n else 1.25
			var seg := nxt - global_position
			var t := clampf((pt - global_position).dot(seg) / maxf(seg.length_squared(), 1e-6), 0.0, 1.0)
			var closest := global_position + seg * t
			if closest.distance_to(pt) <= hit_r:
				var moving: bool = "velocity" in n and n.velocity.length() > 1.2
				if n.has_method("take_hit"):
					n.take_hit(damage, owner_diver, "harpoon", 5.5)
				if is_instance_valid(owner_diver) and owner_diver == Yard.me:
					Yard.did("hit")
					if moving:
						Yard.did("moving target")
				Marks.burst(get_parent(), closest, "sparks", 0.9, Color(0.55, 0.95, 1.0))
				queue_free()
				return
		# Also check walls & breakables via ray
		_ray.from = global_position
		_ray.to = nxt
		var hit := get_world_3d().direct_space_state.intersect_ray(_ray)
		if hit:
			var col = hit.collider
			var target: Node = col
			while target is Node3D:
				if target.has_method("take_hit"):
					target.take_hit(damage, owner_diver, "harpoon", 5.0)
					if is_instance_valid(owner_diver) and owner_diver == Yard.me:
						Yard.did("hit")
					break
				target = target.get_parent()
			Marks.burst(get_parent(), hit.position, "splash", 0.7, Color(0.75, 0.95, 1.0))
			queue_free()
			return
		global_position = nxt
