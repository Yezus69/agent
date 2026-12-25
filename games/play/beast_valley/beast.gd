extends CharacterBody3D
## House-sized Apex Beast with 4 distinct species, living vertex-shader animation,
## 3 breakable weak spots (horn, wing/sail, tail), telegraphed attacks
## (roar, charge, tail sweep, rock throw, dig & erupt, wing/leap slam),
## and multi-stage retreats (flies or limps/burrows to Arena and Cave Nest).

signal stage_retreat(dest: String)
signal part_broken(part_name: String)
signal roared(at: Vector3)
signal slain

const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const Props := preload("res://play/beast_valley/props.gd")
const ANIM_SHADER := preload("res://play/beast_valley/beast_anim.gdshader")

const SPECIES := [
	{
		"id": "wyrm", "title": "Dreadscale Wyrm",
		"model": "dragon/animal_planet_foam_2headed_dragon",
		"tall": 5.8, "radius": 2.4, "yaw_off": 0.0,
		"fwd": Vector3(0, 0, -1), "right": Vector3(1, 0, 0),
		"wings": true, "flies_retreat": true, "digs": false,
		"accent": Color(0.28, 0.68, 1.0), "glow": Color(0.95, 0.42, 0.12),
		"parts": [
			{"id": "horn", "label": "HORN", "offset": Vector3(0.0, 3.6, -3.2), "r": 1.75, "hp_share": 0.22, "color": Color(0.82, 0.66, 0.28)},
			{"id": "wing", "label": "WING", "offset": Vector3(2.0, 3.2, -0.3), "r": 2.1, "hp_share": 0.22, "color": Color(0.28, 0.65, 0.92)},
			{"id": "tail", "label": "TAIL", "offset": Vector3(0.0, 1.4, 3.9), "r": 1.9, "hp_share": 0.22, "color": Color(0.75, 0.38, 0.22)},
		],
		"shot": "fireball",
	},
	{
		"id": "behemoth", "title": "Ironhorn Behemoth",
		"model": "dinosaur/dino_5",
		"tall": 5.2, "radius": 2.5, "yaw_off": -PI * 0.5,
		"fwd": Vector3(-1, 0, 0), "right": Vector3(0, 0, -1),
		"wings": false, "flies_retreat": false, "digs": true,
		"accent": Color(0.88, 0.64, 0.30), "glow": Color(1.0, 0.55, 0.15),
		"parts": [
			{"id": "horn", "label": "HORN", "offset": Vector3(0.0, 2.95, -2.7), "r": 1.85, "hp_share": 0.23, "color": Color(0.85, 0.75, 0.48)},
			{"id": "wing", "label": "CREST", "offset": Vector3(0.0, 3.65, -1.55), "r": 2.0, "hp_share": 0.22, "color": Color(0.72, 0.46, 0.24)},
			{"id": "tail", "label": "TAIL", "offset": Vector3(0.0, 1.35, 3.4), "r": 1.85, "hp_share": 0.22, "color": Color(0.65, 0.52, 0.32)},
		],
		"shot": "rock",
	},
	{
		"id": "tyrant", "title": "Spineback Tyrant",
		"model": "dinosaur/schleich_spinosaurus_action_figure",
		"tall": 6.1, "radius": 2.3, "yaw_off": 0.0,
		"fwd": Vector3(0, 0, -1), "right": Vector3(1, 0, 0),
		"wings": false, "flies_retreat": false, "digs": true,
		"accent": Color(0.92, 0.45, 0.22), "glow": Color(1.0, 0.35, 0.12),
		"parts": [
			{"id": "horn", "label": "CREST", "offset": Vector3(0.0, 3.9, -3.0), "r": 1.75, "hp_share": 0.22, "color": Color(0.86, 0.65, 0.30)},
			{"id": "wing", "label": "SAIL", "offset": Vector3(0.0, 4.6, 0.2), "r": 2.1, "hp_share": 0.22, "color": Color(0.85, 0.36, 0.18)},
			{"id": "tail", "label": "TAIL", "offset": Vector3(0.0, 1.5, 4.1), "r": 1.9, "hp_share": 0.22, "color": Color(0.72, 0.56, 0.32)},
		],
		"shot": "rock",
	},
	{
		"id": "rex", "title": "Fangjaw Rex",
		"model": "dinosaur/dino_3",
		"tall": 6.0, "radius": 2.35, "yaw_off": PI * 0.5,
		"fwd": Vector3(1, 0, 0), "right": Vector3(0, 0, 1),
		"wings": false, "flies_retreat": false, "digs": false,
		"accent": Color(0.55, 0.82, 0.32), "glow": Color(1.0, 0.42, 0.12),
		"parts": [
			{"id": "horn", "label": "HORN", "offset": Vector3(0.0, 4.0, -3.3), "r": 1.8, "hp_share": 0.22, "color": Color(0.86, 0.76, 0.45)},
			{"id": "wing", "label": "RIDGE", "offset": Vector3(0.0, 3.9, -0.4), "r": 2.0, "hp_share": 0.22, "color": Color(0.55, 0.76, 0.32)},
			{"id": "tail", "label": "TAIL", "offset": Vector3(0.0, 1.7, 4.1), "r": 1.9, "hp_share": 0.22, "color": Color(0.48, 0.60, 0.30)},
		],
		"shot": "rock",
	},
]

var spec := {}
var land = null
var pillars := []
var hero: Node3D

# Health & stages
var hp_max := 140.0
var hp := 140.0
var stage := 0          # 0=hunting_ground, 1=arena, 2=nest
var retreated_1 := false
var retreated_2 := false
var dead := false
var engaged := false
var enraged := false

# Parts: id -> {label, offset, r, hp, max_hp, broken, node}
var parts := {}

# State machine
var mode := "prowl"     # prowl, stalk, wind, hit, rest, stunned, trapped, dig_down, dig_move, dig_up, fly_retreat, limp_retreat, sleep, dead
var mode_t := 0.0
var atk := ""           # roar, charge, tail, rocks, dig, leap
var face := 0.0
var home := Vector3.ZERO
var cool := 1.4
var atk_cd := {}
var hit_done := false
var rock_shots := 0

# Retreat trajectory
var retreat_dest := ""
var retreat_path := []
var retreat_idx := 0
var fly_start := Vector3.ZERO
var fly_end := Vector3.ZERO
var fly_dur := 5.5
var dig_target := Vector3.ZERO
var leap_start := Vector3.ZERO
var leap_end := Vector3.ZERO
var charge_dir := Vector3.FORWARD
var charge_dist := 0.0

# Visual nodes & shader drivers
var pivot := Node3D.new()
var model: Node3D
var shader_mats := []
var telegraph: Node3D
var anim_t := 0.0
var stride_phase := 0.0
var stride_amp := 0.0
var rear_amt := 0.0
var tail_whip := 0.0
var wing_flap := 0.0
var dig_sink := 0.0
var hit_flash := 0.0
var glow_amt := 0.0
var glow_col := Color(1.0, 0.45, 0.1)
var _seen := DisplayServer.get_name() != "headless"
var _last_crumb := Vector3.ZERO


func setup(species_idx: int, start_pos: Vector3, land_ref, arena_pillars: Array, player: Node3D) -> void:
	spec = SPECIES[species_idx % SPECIES.size()]
	land = land_ref
	pillars = arena_pillars
	hero = player
	home = start_pos
	position = start_pos
	_last_crumb = start_pos

	# Scale HP & combat pace by Yard.hard (sweet spot: 125-175s full multi-stage hunt!)
	hp_max = lerpf(1040.0, 1240.0, Yard.hard)
	hp = hp_max

	for p in spec.parts:
		parts[p.id] = {
			"id": p.id, "label": p.label, "offset": p.offset, "r": p.r,
			"hp": hp_max * p.hp_share, "max_hp": hp_max * p.hp_share,
			"broken": false, "color": p.color, "node": null,
		}


func _ready() -> void:
	name = "Beast"
	collision_layer = 4
	collision_mask = 1
	floor_max_angle = deg_to_rad(52)
	add_to_group("fighter")
	add_to_group("beast")

	# Solid capsule collision matching house-sized torso
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = spec.radius
	cap.height = spec.tall
	col.shape = cap
	col.position.y = spec.tall * 0.5
	add_child(col)

	add_child(pivot)
	if _seen:
		_build_visual()

	Yard.thing(self, spec.title, {"hurts": true, "size": Vector3(spec.radius * 2.2, spec.tall, spec.radius * 3.6)})
	set_process(_seen)


func _build_visual() -> void:
	model = Lib.make(spec.model, spec.tall)
	model.rotation.y = spec.yaw_off
	pivot.add_child(model)

	# Compute mesh-local AABB & wrap textures in beast_anim.gdshader so the giant beast moves organically!
	var meshes := model.find_children("*", "MeshInstance3D", true, false)
	for m in meshes:
		if not m.mesh:
			continue
		var aabb: AABB = m.mesh.get_aabb()
		for surf_i in m.mesh.get_surface_count():
			var orig: Material = m.get_active_material(surf_i)
			var sm := ShaderMaterial.new()
			sm.shader = ANIM_SHADER
			if orig is BaseMaterial3D:
				if orig.albedo_texture:
					sm.set_shader_parameter("albedo_tex", orig.albedo_texture)
				sm.set_shader_parameter("tint_color", orig.albedo_color)
			sm.set_shader_parameter("bb_min", aabb.position)
			sm.set_shader_parameter("bb_size", aabb.size.max(Vector3.ONE * 0.01))
			sm.set_shader_parameter("fwd_axis", spec.fwd)
			sm.set_shader_parameter("right_axis", spec.right)
			sm.set_shader_parameter("up_axis", Vector3.UP)
			sm.set_shader_parameter("has_wings", 1.0 if spec.wings else 0.0)
			m.set_surface_override_material(surf_i, sm)
			shader_mats.append(sm)

	# Weak-spot anchor nodes on the beast's sculpted horn/crest, wing/sail, and tail
	# (no rigid protruding cones that detach during GPU vertex-shader head/tail animation!)
	for pid in parts:
		var pd: Dictionary = parts[pid]
		var holder := Node3D.new()
		holder.position = pd.offset
		pivot.add_child(holder)
		pd.node = holder


func part_world_pos(pid: String) -> Vector3:
	if not parts.has(pid):
		return global_position + Vector3(0, 2.0, 0)
	return global_transform * parts[pid].offset


func _pace_k() -> float:
	return lerpf(0.84, 1.15, Yard.hard)


func _wind_k() -> float:
	return lerpf(1.25, 0.82, Yard.hard)


func _dmg_k() -> float:
	return lerpf(0.72, 1.38, Yard.hard)


func is_retreating() -> bool:
	return mode in ["fly_retreat", "limp_retreat"]


func is_vulnerable() -> bool:
	return mode in ["stunned", "trapped", "rest", "sleep"]


func is_part_broken(pid: String) -> bool:
	return parts.has(pid) and parts[pid].broken


func broken_count() -> int:
	var n := 0
	for pid in parts:
		if parts[pid].broken:
			n += 1
	return n


# ---- Combat Harm & Weak-Spot System --------------------------------------------------------------------------------
func take_hit(share: float, from = null, why := "", push := 3.0) -> bool:
	if dead or is_retreating() or mode == "dig_move":
		return false
	# Wake immediately if sleeping in nest
	if mode == "sleep":
		engaged = true
		_go("rest")
		cool = 0.5

	# Convert Hero share into weighty Beast HP damage!
	var base_dmg := share * 20.5
	if mode in ["stunned", "trapped"]:
		base_dmg *= 1.35

	# Detect which weak spot (if any) was struck based on attacker / impact position
	var hit_at: Vector3 = global_position + Vector3(0, 2.2, 0)
	if from is Node3D:
		hit_at = from.global_position + Vector3(0, 1.2, 0)
	elif from is Vector3:
		hit_at = from

	var best_part := ""
	var best_d := 1e9
	for pid in parts:
		var pd: Dictionary = parts[pid]
		if pd.broken:
			continue
		var wp := part_world_pos(pid)
		var d := Vector2(hit_at.x - wp.x, hit_at.z - wp.z).length()
		if d < pd.r + 2.3 and d < best_d:
			best_d = d
			best_part = pid

	var dmg := base_dmg
	var is_weak := false
	if best_part != "":
		is_weak = true
		dmg *= 1.25
		Yard.did("weak spot")
		var pd: Dictionary = parts[best_part]
		pd.hp -= dmg * (1.25 if push >= 6.0 else 1.0)
		if pd.hp <= 0.0 and not pd.broken:
			_break_part(best_part)

	hp = maxf(0.0, hp - dmg)
	hit_flash = 1.0
	engaged = true

	if _seen:
		var num_col := Color(1.0, 0.85, 0.25) if is_weak else Color.WHITE
		Look.number(hit_at.lerp(global_position + Vector3(0, 2.8, 0), 0.35), int(roundf(dmg)), num_col, 1.25 if is_weak else 1.0)
		Marks.burst(get_parent(), hit_at, "sparks" if is_weak else "blood", 1.1)

	if hp <= 0.0:
		_die()
		return true

	# Enrage below 35% HP!
	if not enraged and hp <= hp_max * 0.35:
		enraged = true

	# Check stage retreats (clamp HP cleanly at threshold so beast ALWAYS escapes to Arena & Nest!)
	if not retreated_1 and hp <= hp_max * 0.65:
		retreated_1 = true
		stage = 1
		hp = maxf(hp, hp_max * 0.64)
		Yard.did("boss phase")
		stage_retreat.emit("arena")
		return true
	if retreated_1 and not retreated_2 and hp <= hp_max * 0.30:
		retreated_2 = true
		stage = 2
		hp = maxf(hp, hp_max * 0.29)
		Yard.did("boss phase")
		stage_retreat.emit("nest")
		return true

	return true


func _break_part(pid: String) -> void:
	var pd: Dictionary = parts[pid]
	pd.broken = true
	var wp := part_world_pos(pid)
	if is_instance_valid(pd.node):
		pd.node.queue_free()
		pd.node = null
	# Bonus stagger & chunk damage (respect stage retreat threshold so no retreat is ever skipped!)
	var bonus := hp_max * 0.045
	var floor_hp := 1.0
	if not retreated_1:
		floor_hp = hp_max * 0.64
	elif not retreated_2:
		floor_hp = hp_max * 0.29
	hp = maxf(floor_hp, hp - bonus)
	_clear_telegraph()
	_go("stunned")
	cool = 3.2
	Yard.did("stun")
	Yard.did("weak spot")
	# Spawn a real RigidBody3D trophy shard that flies off & bounces across the valley!
	var shard := Props.LooseProp.new("shard", wp + Vector3(0, 0.5, 0), face)
	get_parent().add_child(shard)
	var out_v := (wp - global_position)
	out_v.y = 0.0
	if out_v.length() < 0.1:
		out_v = Vector3(1, 0, 0)
	shard.apply_central_impulse(out_v.normalized() * 75.0 + Vector3(0, 95.0, 0))
	if _seen:
		Marks.burst(get_parent(), wp, "sparks", 2.4, pd.color)
		Marks.burst(get_parent(), wp, "dust", 1.8)
		Look.number(global_position + Vector3(0, 2.6, 0), pd.label + " BROKEN!", Color(1.0, 0.82, 0.18), 1.45)
		Look.shake(0.35, 0.45)
	Yard.treat("broke beast " + pd.label.to_lower())
	part_broken.emit(pd.label)


func trap_hit(trap_at: Vector3) -> void:
	if dead or is_retreating() or mode == "dig_move":
		return
	var dmg := hp_max * 0.06
	hp = maxf(1.0, hp - dmg)
	hit_flash = 1.0
	global_position.y = land.y(global_position.x, global_position.z)
	_clear_telegraph()
	_go("trapped")
	cool = 3.6
	Yard.did("stun")
	Yard.did("lure")
	Yard.did("outplay")
	if _seen:
		Marks.burst(get_parent(), trap_at + Vector3(0, 0.8, 0), "sparks", 2.2, Color(1.0, 0.72, 0.2))
		Look.number(global_position + Vector3(0, 3.6, 0), "TRAPPED! -%d" % int(dmg), Color(1.0, 0.8, 0.2), 1.55)
		Look.shake(0.35, 0.4)


func boulder_hit(boulder_at: Vector3) -> void:
	if dead or is_retreating():
		return
	var dmg := hp_max * 0.17
	hp = maxf(1.0, hp - dmg)
	hit_flash = 1.0
	global_position.y = land.y(global_position.x, global_position.z)
	_clear_telegraph()
	_go("stunned")
	cool = 4.6
	Yard.did("stun")
	Yard.did("lure")
	Yard.did("outplay")
	if _seen:
		Marks.burst(get_parent(), boulder_at, "dust", 2.8)
		Marks.burst(get_parent(), boulder_at, "sparks", 2.2)
		Look.number(global_position + Vector3(0, 4.2, 0), "CRUSHED! -%d" % int(dmg), Color(1.0, 0.55, 0.18), 1.7)
		Look.shake(0.55, 0.6)
	# Also damage Horn/Crest heavily!
	if not is_part_broken("horn"):
		parts["horn"].hp -= dmg * 0.9
		if parts["horn"].hp <= 0.0:
			_break_part("horn")
	if not retreated_1 and hp <= hp_max * 0.65:
		retreated_1 = true
		stage = 1
		hp = maxf(hp, hp_max * 0.64)
		Yard.did("boss phase")
		stage_retreat.emit("arena")
	elif retreated_1 and not retreated_2 and hp <= hp_max * 0.30:
		retreated_2 = true
		stage = 2
		hp = maxf(hp, hp_max * 0.29)
		Yard.did("boss phase")
		stage_retreat.emit("nest")


func begin_retreat(dest_name: String, waypoints: Array) -> void:
	if dead:
		return
	_clear_telegraph()
	retreat_dest = dest_name
	home = waypoints[-1]
	if spec.flies_retreat:
		fly_start = global_position
		fly_end = waypoints[-1]
		fly_dur = clampf(fly_start.distance_to(fly_end) / 10.5, 4.5, 7.5)
		_go("fly_retreat")
	else:
		retreat_path = waypoints.duplicate()
		retreat_idx = 0
		_go("limp_retreat")
	if _seen:
		Marks.wave(get_parent(), global_position + Vector3(0, 0.3, 0), 10.0, 0.8, spec.accent)
		Look.shake(0.3, 0.4)


func _die() -> void:
	dead = true
	_clear_telegraph()
	_go("dead")
	if _seen:
		Marks.burst(get_parent(), global_position + Vector3(0, 2.5, 0), "dust", 3.2)
		Marks.burst(get_parent(), global_position + Vector3(0, 3.0, 0), "sparks", 2.6, spec.accent)
		Look.shake(0.6, 0.8)
	slain.emit()


func _go(to: String) -> void:
	mode = to
	mode_t = 0.0
	hit_done = false
	rock_shots = 0


func _clear_telegraph() -> void:
	if is_instance_valid(telegraph):
		telegraph.queue_free()
	telegraph = null


# ---- Main Physics Brain --------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	anim_t += d
	mode_t += d
	hit_flash = maxf(0.0, hit_flash - d * 4.5)
	for k in atk_cd:
		atk_cd[k] = maxf(0.0, atk_cd[k] - d)

	if dead:
		# Collapse smoothly onto its side
		pivot.rotation.z = lerpf(pivot.rotation.z, 1.35, minf(1.0, d * 2.5))
		pivot.position.y = lerpf(pivot.position.y, -0.5, minf(1.0, d * 2.5))
		stride_amp = lerpf(stride_amp, 0.0, d * 5.0)
		glow_amt = 0.0
		return

	# Reset per-step target anim curves
	var tgt_stride := 0.0
	var tgt_rear := 0.0
	var tgt_whip := 0.0
	var tgt_wing := 0.0
	var tgt_sink := 0.0
	var tgt_glow := 0.25 if enraged else 0.0

	var to_hero := Vector3.ZERO
	var flat_dist := 999.0
	if is_instance_valid(hero) and hero.mode != "dead":
		to_hero = hero.global_position - global_position
		flat_dist = Vector2(to_hero.x, to_hero.z).length()

	match mode:
		"prowl":
			# Patrol slowly around current territory until hunter gets within sight (24m)
			var patrol_pt := home + Vector3(sin(anim_t * 0.35) * 6.5, 0.0, cos(anim_t * 0.28) * 6.5)
			_steer_toward(patrol_pt, 3.2, d)
			tgt_stride = 0.7
			if flat_dist < 24.0:
				engaged = true
				_start_attack("roar")

		"sleep":
			# Curled resting in its Cave Nest, slowly recovering tiny HP on hard until hunter approaches (<18m)
			if Yard.hard > 0.35 and hp < hp_max * 0.42:
				hp = minf(hp_max * 0.42, hp + hp_max * 0.004 * d)
			pivot.position.y = lerpf(pivot.position.y, -0.85, d * 2.5)
			if flat_dist < 17.5:
				pivot.position.y = 0.0
				engaged = true
				_start_attack("roar")

		"fly_retreat":
			var u := clampf(mode_t / fly_dur, 0.0, 1.0)
			var pos := fly_start.lerp(fly_end, u)
			var arc := sin(PI * u) * 19.0
			pos.y = maxf(pos.y, land.y(pos.x, pos.z)) + arc
			var fwd := fly_end - fly_start
			if Vector2(fwd.x, fwd.z).length() > 0.2:
				face = rotate_toward(face, atan2(-fwd.x, -fwd.z), 4.0 * d)
			global_position = pos
			tgt_wing = 1.4
			tgt_stride = 0.0
			if _seen and int(mode_t * 10.0) != int((mode_t - d) * 10.0):
				Marks.burst(get_parent(), global_position - Vector3(0, 1.5, 0), "sparks", 0.9, spec.accent)
			if u >= 1.0:
				global_position = land.on(fly_end.x, fly_end.z)
				if retreat_dest == "nest":
					_go("sleep")
				else:
					_go("prowl")
					cool = 1.5

		"limp_retreat":
			if retreat_idx >= retreat_path.size():
				if retreat_dest == "nest":
					_go("sleep")
				else:
					_go("prowl")
					cool = 1.5
			else:
				var wp: Vector3 = retreat_path[retreat_idx]
				_steer_toward(wp, 8.0, d)
				tgt_stride = 1.15
				if global_position.distance_to(_last_crumb) > 5.0:
					_last_crumb = global_position
					if _seen:
						Marks.burst(get_parent(), global_position + Vector3(0, 0.25, 0), "blood", 1.2)
				if Vector2(wp.x - global_position.x, wp.z - global_position.z).length() < 4.0:
					retreat_idx += 1

		"stunned", "trapped":
			cool -= d
			global_position.y = lerpf(global_position.y, land.y(global_position.x, global_position.z), minf(1.0, d * 12.0))
			pivot.rotation.z = lerpf(pivot.rotation.z, 0.28 if mode == "stunned" else 0.12 * sin(anim_t * 16.0), d * 6.0)
			pivot.position.y = lerpf(pivot.position.y, -0.45 if mode == "stunned" else -0.15, d * 6.0)
			if _seen and mode == "stunned" and int(mode_t * 3.0) != int((mode_t - d) * 3.0):
				Marks.burst(get_parent(), part_world_pos("horn") + Vector3(0, 0.8, 0), "stars", 0.9)
			if cool <= 0.0:
				pivot.rotation.z = 0.0
				pivot.position.y = 0.0
				_go("stalk")
				cool = 0.8

		"rest":
			cool -= d
			global_position.y = lerpf(global_position.y, land.y(global_position.x, global_position.z), minf(1.0, d * 10.0))
			pivot.rotation.z = lerpf(pivot.rotation.z, 0.0, d * 5.0)
			pivot.position.y = lerpf(pivot.position.y, 0.0, d * 5.0)
			if flat_dist < 40.0 and is_instance_valid(hero):
				face = rotate_toward(face, atan2(-to_hero.x, -to_hero.z), 1.8 * d)
			if cool <= 0.0:
				_go("stalk")

		"stalk":
			cool -= d
			pivot.rotation.z = lerpf(pivot.rotation.z, 0.0, d * 6.0)
			pivot.position.y = lerpf(pivot.position.y, 0.0, d * 6.0)
			if not is_instance_valid(hero) or hero.mode == "dead" or flat_dist > 44.0:
				_steer_toward(home, 4.5, d)
				tgt_stride = 0.8
			else:
				var stalk_speed := (5.6 if enraged else 4.6) * _pace_k()
				if flat_dist > 5.8:
					_steer_toward(hero.global_position, stalk_speed, d)
					tgt_stride = 1.05
				else:
					face = rotate_toward(face, atan2(-to_hero.x, -to_hero.z), 3.4 * d)
					tgt_stride = 0.25
				if cool <= 0.0:
					_pick_attack(flat_dist, to_hero)

		"wind":
			var wind_dur := _attack_wind(atk) * _wind_k()
			tgt_glow = 0.95
			glow_col = Color(1.0, 0.2, 0.1) if atk in ["charge", "leap"] else Color(1.0, 0.58, 0.12)
			# Track player during first 65% of wind-up, then lock direction so player can dodge fairly!
			if mode_t < wind_dur * 0.65 and is_instance_valid(hero):
				face = rotate_toward(face, atan2(-to_hero.x, -to_hero.z), 3.6 * d)
				charge_dir = Vector3(-sin(face), 0.0, -cos(face))
				leap_end = hero.global_position
				if is_instance_valid(telegraph):
					if atk == "charge":
						telegraph.rotation.y = face
					elif atk == "leap":
						telegraph.global_position = Vector3(leap_end.x, land.y(leap_end.x, leap_end.z) + 0.06, leap_end.z)
			if is_instance_valid(telegraph):
				telegraph.fill = clampf(mode_t / maxf(wind_dur, 0.01), 0.0, 1.0)
			match atk:
				"roar":
					tgt_rear = 0.85
					tgt_wing = 1.0
				"charge":
					tgt_stride = 0.9
					tgt_rear = -0.15
				"tail":
					tgt_whip = -0.85
				"rocks":
					tgt_rear = 0.45
				"leap":
					tgt_rear = 0.6
					tgt_wing = 1.2
			if mode_t >= wind_dur:
				_clear_telegraph()
				_go("hit")
				charge_dist = 0.0
				leap_start = global_position

		"hit":
			_step_attack(d, flat_dist)
			match atk:
				"roar":
					tgt_rear = 1.15
					tgt_wing = 1.2
				"charge":
					tgt_stride = 1.7
				"tail":
					tgt_whip = 1.25
				"leap":
					tgt_wing = 1.3

		"dig_down":
			tgt_sink = clampf(mode_t / 1.1, 0.0, 1.0)
			tgt_glow = 0.5
			if _seen and int(mode_t * 8.0) != int((mode_t - d) * 8.0):
				Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "dust", 1.8)
			if mode_t >= 1.1:
				dig_target = hero.global_position if is_instance_valid(hero) else home
				_go("dig_move")
				if _seen:
					telegraph = Marks.ground(get_parent(), "circle", Vector3(dig_target.x, land.y(dig_target.x, dig_target.z) + 0.08, dig_target.z), 0.0, 4.6, 360.0, Color(1.0, 0.35, 0.1))

		"dig_move":
			tgt_sink = 1.1
			var spd := 9.2 * _pace_k()
			var to_dig := dig_target - global_position
			to_dig.y = 0.0
			if to_dig.length() > 1.2:
				var mv := to_dig.normalized() * spd * d
				global_position += mv
				global_position.y = land.y(global_position.x, global_position.z)
				face = atan2(-to_dig.x, -to_dig.z)
			if is_instance_valid(hero) and mode_t < 1.1:
				dig_target = dig_target.lerp(hero.global_position, d * 2.2)
				if is_instance_valid(telegraph):
					telegraph.global_position = Vector3(dig_target.x, land.y(dig_target.x, dig_target.z) + 0.08, dig_target.z)
					telegraph.fill = clampf(mode_t / 1.75, 0.0, 1.0)
			if _seen and int(mode_t * 10.0) != int((mode_t - d) * 10.0):
				Marks.burst(get_parent(), global_position + Vector3(0, 0.3, 0), "dust", 1.6)
			if mode_t >= 1.75:
				_clear_telegraph()
				_go("dig_up")

		"dig_up":
			tgt_sink = maxf(0.0, 1.0 - mode_t / 0.55)
			tgt_rear = 0.7 * (1.0 - tgt_sink)
			if not hit_done and mode_t >= 0.18:
				hit_done = true
				_scatter_loose(11.0, 9.5)
				if _seen:
					Marks.burst(get_parent(), global_position + Vector3(0, 0.8, 0), "dust", 2.8)
					Marks.wave(get_parent(), global_position + Vector3(0, 0.25, 0), 7.5, 0.55, Color(0.95, 0.55, 0.2))
					Look.shake(0.45, 0.5)
				if is_instance_valid(hero) and flat_dist < 4.8:
					hero.take_hit(0.22 * _dmg_k(), self, "erupted on by " + spec.title, 8.5)
			if mode_t >= 0.75:
				_go("rest")
				cool = lerpf(1.7, 1.0, Yard.hard)

	# Softly push hunter out of inner trunk cylinder so player never gets stuck inside the beast
	if is_instance_valid(hero) and hero.mode != "dead" and mode not in ["fly_retreat", "dig_move"]:
		var sep := hero.global_position - global_position
		var flat_sep := Vector3(sep.x, 0.0, sep.z)
		var min_r: float = spec.radius + 0.35
		if flat_sep.length() < min_r and flat_sep.length() > 0.01 and absf(sep.y) < spec.tall:
			hero.global_position += flat_sep.normalized() * (min_r - flat_sep.length()) * 0.45

	rotation.y = face

	# Smoothly blend procedural vertex animation uniforms
	stride_amp = lerpf(stride_amp, tgt_stride, minf(1.0, d * 8.0))
	stride_phase += d * (4.2 + 5.2 * stride_amp)
	rear_amt = lerpf(rear_amt, tgt_rear, minf(1.0, d * 7.0))
	tail_whip = lerpf(tail_whip, tgt_whip, minf(1.0, d * 9.0))
	wing_flap = lerpf(wing_flap, tgt_wing, minf(1.0, d * 6.0))
	dig_sink = lerpf(dig_sink, tgt_sink, minf(1.0, d * 9.0))
	glow_amt = lerpf(glow_amt, tgt_glow, minf(1.0, d * 8.0))


func _steer_toward(target_pt: Vector3, speed: float, d: float) -> void:
	var to := target_pt - global_position
	to.y = 0.0
	if to.length() < 0.25:
		return
	var dir := to.normalized()
	face = rotate_toward(face, atan2(-dir.x, -dir.z), 3.0 * d)
	var fwd := Vector3(-sin(face), 0.0, -cos(face))
	var step_v := fwd * speed * d
	var nx := clampf(global_position.x + step_v.x, -68.0, 68.0)
	var nz := clampf(global_position.z + step_v.z, -68.0, 68.0)
	global_position = Vector3(nx, land.y(nx, nz), nz)


func _attack_wind(a: String) -> float:
	match a:
		"swipe": return 0.56
		"roar": return 0.80
		"charge": return 0.98 if is_part_broken("horn") else 0.82
		"tail": return 0.74
		"rocks": return 0.82
		"leap": return 1.05 if is_part_broken("wing") else 0.85
	return 0.78


func _pick_attack(flat_dist: float, _to_hero: Vector3) -> void:
	var choices := []
	if flat_dist < 6.8 and atk_cd.get("swipe", 0.0) <= 0.0:
		choices.append("swipe")
		choices.append("swipe")
	if flat_dist < 8.5 and atk_cd.get("tail", 0.0) <= 0.0:
		choices.append("tail")
		choices.append("tail")
	if flat_dist > 4.8 and flat_dist < 22.0 and atk_cd.get("charge", 0.0) <= 0.0:
		choices.append("charge")
		choices.append("charge")
	if flat_dist > 7.5 and flat_dist < 26.0 and atk_cd.get("rocks", 0.0) <= 0.0:
		choices.append("rocks")
	if spec.digs and flat_dist > 5.2 and flat_dist < 22.0 and atk_cd.get("dig", 0.0) <= 0.0:
		choices.append("dig")
	if (spec.wings or spec.id == "tyrant") and flat_dist > 4.5 and flat_dist < 18.0 and atk_cd.get("leap", 0.0) <= 0.0:
		choices.append("leap")
	if flat_dist < 11.0 and atk_cd.get("roar", 0.0) <= 0.0:
		choices.append("roar")

	if choices.is_empty():
		choices = ["swipe" if flat_dist < 6.5 else "charge"]
	var chosen: String = choices[Yard.r.randi() % choices.size()]
	if chosen == "dig":
		atk_cd["dig"] = 10.0
		Yard.did("dig")
		_go("dig_down")
	else:
		_start_attack(chosen)


func _scatter_loose(rad: float, force: float) -> void:
	for n in get_tree().get_nodes_in_group("loose_prop"):
		if n is RigidBody3D and is_instance_valid(n):
			var d: Vector3 = n.global_position - global_position
			var flat := Vector3(d.x, 0.0, d.z)
			if flat.length() < rad and flat.length() > 0.05:
				n.sleeping = false
				n.apply_central_impulse(flat.normalized() * n.mass * force + Vector3(0, n.mass * 4.2, 0))


func _start_attack(a: String) -> void:
	atk = a
	_clear_telegraph()
	_go("wind")
	if is_instance_valid(hero):
		var to := hero.global_position - global_position
		charge_dir = Vector3(to.x, 0.0, to.z).normalized() if Vector2(to.x, to.z).length() > 0.1 else Vector3(-sin(face), 0.0, -cos(face))
		leap_end = hero.global_position
	if _seen:
		var gy := global_position.y + 0.08
		match a:
			"swipe":
				telegraph = Marks.ground(get_parent(), "cone", Vector3(global_position.x, gy, global_position.z), face, 6.4, 130.0, Color(1.0, 0.45, 0.12))
			"charge":
				telegraph = Marks.ground(get_parent(), "lane", Vector3(global_position.x, gy, global_position.z), face, 18.0, 4.6, Color(1.0, 0.22, 0.12))
			"tail":
				var r_tail := 5.8 if is_part_broken("tail") else 8.2
				telegraph = Marks.ground(get_parent(), "circle", Vector3(global_position.x, gy, global_position.z), 0.0, r_tail, 360.0, Color(1.0, 0.55, 0.12))
			"leap":
				telegraph = Marks.ground(get_parent(), "circle", Vector3(leap_end.x, land.y(leap_end.x, leap_end.z) + 0.08, leap_end.z), 0.0, 5.2, 360.0, Color(1.0, 0.25, 0.12))
			"roar":
				telegraph = Marks.ground(get_parent(), "circle", Vector3(global_position.x, gy, global_position.z), 0.0, 9.5, 360.0, Color(1.0, 0.72, 0.2))


func _step_attack(d: float, flat_dist: float) -> void:
	match atk:
		"swipe":
			if not hit_done and mode_t >= 0.10:
				hit_done = true
				atk_cd["swipe"] = 2.4
				var fwd := Vector3(-sin(face), 0.0, -cos(face))
				if _seen:
					Marks.burst(get_parent(), global_position + fwd * 3.8 + Vector3(0, 1.4, 0), "sparks", 1.5, Color(1.0, 0.65, 0.22))
					Look.shake(0.22, 0.25)
				if is_instance_valid(hero) and flat_dist < 6.4:
					var to_h := Vector3(hero.global_position.x - global_position.x, 0.0, hero.global_position.z - global_position.z).normalized()
					if fwd.dot(to_h) > 0.25:
						hero.take_hit(0.15 * _dmg_k(), self, "mauled by " + spec.title, 7.0)
			if mode_t >= 0.42:
				_go("rest")
				cool = lerpf(1.05, 0.52, Yard.hard)

		"roar":
			if not hit_done:
				hit_done = true
				atk_cd["roar"] = 12.0
				_scatter_loose(12.0, 9.0)
				roared.emit(global_position)
				if _seen:
					Marks.wave(get_parent(), global_position + Vector3(0, 0.6, 0), 12.5, 0.7, spec.accent)
					Look.shake(0.38, 0.55)
				if is_instance_valid(hero) and flat_dist < 10.0:
					hero.take_hit(0.08 * _dmg_k(), self, "deafened by " + spec.title + "'s roar", 6.5)
			if mode_t >= 0.62:
				_go("rest")
				cool = lerpf(0.95, 0.48, Yard.hard)

		"charge":
			if charge_dist == 0.0:
				Yard.did("chased")
			var spd := (12.0 if is_part_broken("horn") else 15.8) * _pace_k()
			var max_len := 18.0
			var mv := charge_dir * spd * d
			var nx := clampf(global_position.x + mv.x, -72.0, 72.0)
			var nz := clampf(global_position.z + mv.z, -72.0, 72.0)
			global_position = Vector3(nx, land.y(nx, nz), nz)
			charge_dist += mv.length()
			_scatter_loose(6.5, 11.0)
			if _seen and int(mode_t * 12.0) != int((mode_t - d) * 12.0):
				Marks.burst(get_parent(), global_position + Vector3(0, 0.3, 0), "dust", 1.1)

			# Hit hunter along the charge lane
			if not hit_done and is_instance_valid(hero) and flat_dist < spec.radius + 1.6:
				hit_done = true
				var dmg := (0.16 if is_part_broken("horn") else 0.24) * _dmg_k()
				hero.take_hit(dmg, self, "trampled by " + spec.title, 9.5)

			# Crash into an Arena stone pillar -> stunned & dizzy!
			for pp in pillars:
				if Vector2(pp.x - global_position.x, pp.z - global_position.z).length() < spec.radius + 1.1 and charge_dist > 4.0:
					atk_cd["charge"] = 6.0
					_go("stunned")
					cool = 3.4
					Yard.did("stun")
					Yard.did("outplay")
					if _seen:
						Marks.burst(get_parent(), pp + Vector3(0, 2.0, 0), "dust", 2.5)
						Look.number(global_position + Vector3(0, 3.8, 0), "CRASHED!", Color(1.0, 0.8, 0.2), 1.4)
						Look.shake(0.45, 0.45)
					return

			if charge_dist >= max_len or mode_t >= 1.55:
				atk_cd["charge"] = 5.5
				_go("rest")
				cool = lerpf(1.9, 1.1, Yard.hard)

		"tail":
			# Sweeps rapidly through a huge 220-degree arc
			face += d * 4.6
			if not hit_done and mode_t >= 0.14:
				hit_done = true
				atk_cd["tail"] = 4.5
				_scatter_loose(11.0, 9.5)
				var tail_r := 5.8 if is_part_broken("tail") else 8.2
				if _seen:
					Marks.wave(get_parent(), global_position + Vector3(0, 0.8, 0), tail_r, 0.38, Color(1.0, 0.65, 0.25))
					Look.shake(0.25, 0.3)
				if is_instance_valid(hero) and flat_dist < tail_r and hero.global_position.y < global_position.y + 3.0:
					var dmg := (0.13 if is_part_broken("tail") else 0.20) * _dmg_k()
					hero.take_hit(dmg, self, "swept by " + spec.title + "'s tail", 8.0)
			if mode_t >= 0.55:
				_go("rest")
				cool = lerpf(1.6, 0.9, Yard.hard)

		"rocks":
			var want_shots := 3 if enraged or Yard.hard > 0.6 else 2
			if rock_shots < want_shots and mode_t >= rock_shots * 0.28:
				rock_shots += 1
				var from := global_position + Vector3(0, spec.tall * 0.65, 0) + Vector3(-sin(face), 0, -cos(face)) * 2.5
				var target_p := hero.global_position if is_instance_valid(hero) else home
				var spread := Vector3((rock_shots - 1.5) * 2.6, 0.0, (rock_shots % 2) * 1.8)
				Shots.fire(spec.shot, get_parent(), from, target_p + spread, {"by": self, "hurts": 0.15 * _dmg_k(), "blast": 2.0, "tall": 1.1})
			if mode_t >= want_shots * 0.28 + 0.35:
				atk_cd["rocks"] = 6.5
				_go("rest")
				cool = lerpf(1.6, 0.95, Yard.hard)

		"leap":
			var air_dur := 1.05 if is_part_broken("wing") else 0.85
			var u := clampf(mode_t / air_dur, 0.0, 1.0)
			var pos := leap_start.lerp(leap_end, u)
			pos.y = maxf(pos.y, land.y(pos.x, pos.z)) + sin(PI * u) * (5.2 if is_part_broken("wing") else 7.2)
			global_position = pos
			if u >= 1.0:
				global_position = land.on(leap_end.x, leap_end.z)
				atk_cd["leap"] = 8.0
				_scatter_loose(12.0, 10.5)
				if _seen:
					Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), "dust", 2.8)
					Look.shake(0.5, 0.5)
				Shots.fire("wave", get_parent(), global_position + Vector3(0, 0.1, 0), global_position, {"by": self, "far": 9.5 if is_part_broken("wing") else 12.5, "hurts": 0.14 * _dmg_k(), "colour": spec.accent})
				if is_instance_valid(hero) and Vector2(hero.global_position.x - global_position.x, hero.global_position.z - global_position.z).length() < 4.6:
					hero.take_hit(0.22 * _dmg_k(), self, "crushed by " + spec.title, 9.0)
				_go("rest")
				cool = lerpf(2.0, 1.15, Yard.hard)


func _process(_d: float) -> void:
	if not _seen:
		return
	var limp := 0.95 if (mode == "limp_retreat" or hp <= hp_max * 0.32) else 0.0
	for sm: ShaderMaterial in shader_mats:
		sm.set_shader_parameter("anim_time", anim_t)
		sm.set_shader_parameter("stride_phase", stride_phase)
		sm.set_shader_parameter("stride_amp", stride_amp)
		sm.set_shader_parameter("limp_amt", limp)
		sm.set_shader_parameter("rear_amt", rear_amt)
		sm.set_shader_parameter("tail_whip", tail_whip)
		sm.set_shader_parameter("wing_flap", wing_flap)
		sm.set_shader_parameter("dig_sink", dig_sink)
		sm.set_shader_parameter("hit_flash", hit_flash)
		sm.set_shader_parameter("glow_amt", glow_amt)
		sm.set_shader_parameter("glow_color", Vector3(glow_col.r, glow_col.g, glow_col.b))
