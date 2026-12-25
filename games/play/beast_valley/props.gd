extends Node
## Interactive hunting props, real RigidBody3D loose physics objects, & living wildlife ecosystem:
## Tracks, Sun-Herbs, Simmering Camp Cauldron, Supply Chest, Rideable Horse,
## Iron Jaw Traps, RigidBody3D Perched Trap Boulders, Loose Barrels/Crates/Stones,
## and Wildlife (Timber Wolves & Wild Prey).

const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")


# ---- Beast Track Clue ----------------------------------------------------------------------------------------------
class TrackSpot extends Node3D:
	var index := 0
	var examined := false
	var ring: Node3D

	func _init(idx: int, at: Vector3) -> void:
		index = idx
		position = at
		name = "Track_%d" % idx

	func _ready() -> void:
		add_to_group("interact")
		if DisplayServer.get_name() != "headless":
			var prop_id: String = ["halloween_bits/bone_a", "ultimatenature/treestump_moss", "halloween_bits/ribcage"][index % 3]
			var m := Lib.make(prop_id, 0.78 if index < 2 else 1.25)
			m.rotation.y = index * 1.4
			add_child(m)
			ring = Look.ring(self, Color(1.0, 0.84, 0.25), 1.45)
			Look.beacon(self, Color(1.0, 0.85, 0.3), 4.5, 0.45)
		Yard.thing(self, "beast track", {"good": true, "use": true, "size": Vector3(1.6, 1.0, 1.6)})

	func mark_done() -> void:
		examined = true
		if is_instance_valid(ring):
			ring.queue_free()
		for i in range(get_child_count() - 1, 0, -1):
			get_child(i).queue_free()
		if DisplayServer.get_name() != "headless":
			Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "stars", 1.3, Color(1.0, 0.88, 0.35))
		Yard.forget(self)


# ---- Glowing Sun-Herb ----------------------------------------------------------------------------------------------
class HerbNode extends Node3D:
	var picked := false
	var ring: Node3D

	func _init(at: Vector3, idx: int) -> void:
		position = at
		name = "Herb_%d" % idx

	func _ready() -> void:
		add_to_group("interact")
		if DisplayServer.get_name() != "headless":
			var m := Lib.make("stylized_nature_megakit/flower_4_group", 0.96)
			add_child(m)
			ring = Look.ring(self, Color(0.96, 0.88, 0.25), 0.98)
		Yard.thing(self, "sun herb", {"good": true, "use": true, "size": Vector3(0.9, 0.9, 0.9)})

	func pick() -> void:
		picked = true
		if DisplayServer.get_name() != "headless":
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "leaves", 1.2, Color(0.35, 0.95, 0.45))
		Yard.did("take")
		Yard.forget(self)
		visible = false


# ---- Camp Brewing Cauldron (simmers herbs into Elixirs over 4s so player can prep while it cooks!) -----------------
class CampCauldron extends Node3D:
	var state := "idle"     # idle, brewing, ready
	var brew_t := 0.0
	var brew_dur := 6.2
	var ring: Node3D
	var _seen := DisplayServer.get_name() != "headless"
	var _puff_cd := 0.0

	func _init(at: Vector3) -> void:
		position = at
		name = "CampCauldron"

	func _ready() -> void:
		add_to_group("interact")
		if _seen:
			var pot := Lib.make("fantasy_props_megakit/cauldron", 0.92)
			add_child(pot)
			ring = Look.ring(self, Color(0.35, 0.92, 0.52), 1.15)
		Yard.thing(self, "brewing cauldron", {"use": true, "good": true, "size": Vector3(1.0, 0.92, 1.0)})

	func start_brew() -> void:
		state = "brewing"
		brew_t = 0.0
		Yard.did("craft")
		Yard.did("stir")
		Yard.did("prepare")
		if _seen:
			if is_instance_valid(ring):
				ring.queue_free()
			ring = Look.ring(self, Color(1.0, 0.78, 0.25), 1.35)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.7, 0), "magic", 1.2, Color(0.4, 0.95, 0.45))

	func collect() -> void:
		state = "idle"
		brew_t = 0.0
		Yard.did("cook")
		Yard.did("pour")
		if _seen:
			if is_instance_valid(ring):
				ring.queue_free()
			ring = Look.ring(self, Color(0.35, 0.92, 0.52), 1.15)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.8, 0), "stars", 1.5, Color(0.35, 1.0, 0.55))

	func _physics_process(d: float) -> void:
		if state != "brewing":
			return
		brew_t += d
		_puff_cd -= d
		if _seen and _puff_cd <= 0.0:
			_puff_cd = 0.55
			Marks.burst(get_parent(), global_position + Vector3(0, 0.78, 0), "smoke", 0.28, Color(0.72, 0.96, 0.78))
		if brew_t >= brew_dur:
			state = "ready"
			if _seen:
				if is_instance_valid(ring):
					ring.queue_free()
				ring = Look.ring(self, Color(0.32, 1.0, 0.52), 1.65)
				Marks.burst(get_parent(), global_position + Vector3(0, 0.85, 0), "stars", 1.4, Color(0.4, 1.0, 0.55))


# ---- Hunter's Supply Chest at Camp ---------------------------------------------------------------------------------
class SupplyChest extends Node3D:
	var opened := false
	var ring: Node3D
	var closed_m: Node3D
	var open_m: Node3D
	var _seen := DisplayServer.get_name() != "headless"

	func _init(at: Vector3, yaw: float) -> void:
		position = at
		rotation.y = yaw
		name = "SupplyChest"

	func _ready() -> void:
		add_to_group("interact")
		if _seen:
			closed_m = Lib.make("ultimaterpg/chest_closed", 0.92)
			open_m = Lib.make("ultimaterpg/chest_open", 0.92)
			open_m.visible = false
			add_child(closed_m)
			add_child(open_m)
			ring = Look.ring(self, Color(1.0, 0.82, 0.30), 1.25)
		Yard.thing(self, "supply chest", {"use": true, "good": true, "size": Vector3(1.2, 0.95, 0.9)})

	func open_chest() -> void:
		if opened:
			return
		opened = true
		Yard.did("chest")
		Yard.did("open")
		if _seen:
			if is_instance_valid(closed_m):
				closed_m.visible = false
			if is_instance_valid(open_m):
				open_m.visible = true
			if is_instance_valid(ring):
				ring.queue_free()
			Marks.burst(get_parent(), global_position + Vector3(0, 0.7, 0), "stars", 1.4, Color(1.0, 0.86, 0.3))
		Yard.forget(self)


# ---- Interactive Camp Whetstone Grindstone (hone weapon sharpness while cauldron simmers!) -------------------------
class CampWhetstone extends Node3D:
	var used := false
	var ring: Node3D
	var _seen := DisplayServer.get_name() != "headless"

	func _init(at: Vector3, yaw: float) -> void:
		position = at
		rotation.y = yaw
		name = "CampWhetstone"

	func _ready() -> void:
		add_to_group("interact")
		if _seen:
			add_child(Lib.make("fantasy_props_megakit/whetstone", 1.05))
			ring = Look.ring(self, Color(1.0, 0.82, 0.25), 1.2)
		Yard.thing(self, "whetstone", {"use": true, "good": true, "size": Vector3(1.1, 1.1, 1.0)})

	func sharpen() -> void:
		if used:
			return
		used = true
		Yard.did("prepare")
		if _seen:
			if is_instance_valid(ring):
				ring.queue_free()
			Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "sparks", 1.8, Color(1.0, 0.86, 0.28))
		Yard.forget(self)


# ---- Rideable Hunter's Horse ---------------------------------------------------------------------------------------
class HorseMount extends Node3D:
	var mounted := false
	var white_coat := false
	var model: Node3D
	var face := 0.0
	var _seen := DisplayServer.get_name() != "headless"
	var _cur_anim := ""

	func _init(at: Vector3, yaw: float, is_white := false) -> void:
		position = at
		face = yaw
		rotation.y = yaw
		white_coat = is_white
		name = "HunterHorse"

	func _ready() -> void:
		add_to_group("interact")
		if _seen:
			var hid := "ultimate_animated_animals/horse_white" if white_coat else "ultimate_animated_animals/horse"
			model = Lib.make(hid, 1.82)
			add_child(model)
			Lib.play(model, "idle")
			Look.ring(self, Color(0.95, 0.78, 0.35), 1.35)
		Yard.thing(self, "horse", {"use": true, "good": true, "size": Vector3(0.9, 1.8, 2.4)})

	func update_anim(speed: float, in_air: bool) -> void:
		if not _seen or model == null:
			return
		var want := "run" if (in_air or speed > 5.0) else ("walk" if speed > 0.6 else "idle")
		if want != _cur_anim:
			_cur_anim = want
			Lib.play(model, want, 0.14, clampf(speed / 5.5, 0.85, 2.0) if want == "run" else 1.0)


# ---- Iron Jaw Trap -------------------------------------------------------------------------------------------------
class JawTrap extends Node3D:
	var armed := false
	var sprung := false
	var arm_delay := 0.0
	var open_mesh: Node3D
	var closed_mesh: Node3D
	var ring: Node3D

	func _init(at: Vector3, start_armed := false) -> void:
		position = at
		armed = start_armed
		name = "JawTrap"

	func _ready() -> void:
		add_to_group("interact")
		if DisplayServer.get_name() != "headless":
			open_mesh = Lib.make("survival/beartrap_open", 0.42)
			closed_mesh = Lib.make("survival/beartrap_closed", 0.75)
			closed_mesh.visible = false
			add_child(open_mesh)
			add_child(closed_mesh)
			ring = Look.ring(self, Color(1.0, 0.65, 0.2) if armed else Color(0.75, 0.82, 0.9), 1.4)
		Yard.thing(self, "jaw trap", {"use": true, "size": Vector3(1.8, 0.5, 1.8)})

	func arm() -> void:
		if sprung:
			return
		armed = true
		Yard.did("prepare")
		if DisplayServer.get_name() != "headless":
			if is_instance_valid(ring):
				ring.queue_free()
			ring = Look.ring(self, Color(1.0, 0.45, 0.15), 1.8)
			Marks.burst(get_parent(), global_position + Vector3(0, 0.3, 0), "sparks", 0.9)

	func snap() -> void:
		sprung = true
		armed = false
		if DisplayServer.get_name() != "headless":
			if is_instance_valid(open_mesh):
				open_mesh.visible = false
			if is_instance_valid(closed_mesh):
				closed_mesh.visible = true
			if is_instance_valid(ring):
				ring.queue_free()
		Yard.forget(self)


# ---- Real RigidBody3D Perched Arena Trap Boulder -------------------------------------------------------------------
class TrapBoulder extends Node3D:
	var drop_pos := Vector3.ZERO
	var top_pos := Vector3.ZERO
	var beam_tip := Vector3.ZERO
	var winch_pos := Vector3.ZERO
	var state := "ready"    # ready, falling, fallen
	var rock_body: RigidBody3D
	var rope_node: MeshInstance3D
	var winch_node: StaticBody3D
	var target_ring: Node3D
	var beast_ref: Node3D
	var _seen := DisplayServer.get_name() != "headless"
	var _crushed := false

	func _init(cfg: Dictionary, beast: Node3D) -> void:
		drop_pos = cfg.drop
		top_pos = cfg.top
		beam_tip = cfg.get("beam_tip", top_pos + Vector3(0, 1.35, 0))
		winch_pos = cfg.winch
		beast_ref = beast
		name = "TrapBoulder"

	func _ready() -> void:
		add_to_group("interact")
		# Real Jolt RigidBody3D boulder: frozen while hung by rope, falls & rolls physically when cut!
		rock_body = RigidBody3D.new()
		rock_body.name = "HangingBoulder"
		rock_body.mass = 180.0
		rock_body.freeze = true
		rock_body.collision_layer = 8
		rock_body.collision_mask = 1 | 8
		rock_body.position = top_pos
		var sph := CollisionShape3D.new()
		var s := SphereShape3D.new()
		s.radius = 1.15
		sph.shape = s
		rock_body.add_child(sph)
		add_child(rock_body)
		if _seen:
			var r_mesh := Lib.make("nature/boulder_01", 2.35)
			r_mesh.position.y = -1.1
			rock_body.add_child(r_mesh)
			rope_node = MeshInstance3D.new()
			var cyl := CylinderMesh.new()
			cyl.top_radius = 0.08
			cyl.bottom_radius = 0.08
			cyl.height = maxf(0.4, beam_tip.y - top_pos.y + 0.5)
			rope_node.mesh = cyl
			var rm := StandardMaterial3D.new()
			rm.albedo_color = Color(0.58, 0.44, 0.26)
			rm.roughness = 0.95
			rope_node.material_override = rm
			rope_node.position = Vector3(top_pos.x, (top_pos.y + beam_tip.y) * 0.5, top_pos.z)
			add_child(rope_node)
			var marker := Node3D.new()
			marker.position = drop_pos
			add_child(marker)
			target_ring = Look.ring(marker, Color(0.95, 0.65, 0.25), 2.5)

		winch_node = StaticBody3D.new()
		winch_node.position = winch_pos
		winch_node.collision_layer = 8
		winch_node.collision_mask = 0
		var cs := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(1.2, 2.2, 1.2)
		cs.shape = box
		cs.position.y = 1.1
		winch_node.add_child(cs)
		add_child(winch_node)
		winch_node.set_script(preload("res://play/beast_valley/winch_proxy.gd"))
		winch_node.owner_boulder = self
		if _seen:
			var post := Lib.make("rpg_tools_bits/rope_bundle_b", 0.65)
			post.position.y = 0.85
			winch_node.add_child(post)
			var base_box := Lib.make("dungeon_remastered/barrel_small", 0.9)
			winch_node.add_child(base_box)
			Look.ring(winch_node, Color(1.0, 0.82, 0.2), 1.2)
		Yard.thing(winch_node, "boulder winch", {"use": true, "good": true, "size": Vector3(1.2, 2.0, 1.2)})

	func release() -> void:
		if state != "ready":
			return
		state = "falling"
		rock_body.freeze = false
		var roll_dir := (drop_pos - winch_pos)
		roll_dir.y = 0.0
		rock_body.apply_central_impulse(roll_dir.normalized() * 320.0 + Vector3(0, -400.0, 0))
		Yard.did("cut")
		Yard.did("topple")
		Yard.did("tool on obstacle")
		if is_instance_valid(rope_node):
			rope_node.queue_free()
		if _seen:
			Marks.burst(get_parent(), winch_pos + Vector3(0, 1.2, 0), "sparks", 1.3)
		Yard.forget(winch_node)

	func _physics_process(_d: float) -> void:
		if state != "falling" or _crushed:
			return
		if rock_body.global_position.y <= drop_pos.y + 2.2:
			_crushed = true
			state = "fallen"
			if is_instance_valid(target_ring):
				target_ring.queue_free()
			if _seen:
				Marks.burst(get_parent(), drop_pos + Vector3(0, 0.5, 0), "dust", 3.2)
				Look.shake(0.5, 0.5)
			if is_instance_valid(beast_ref) and not beast_ref.dead:
				var dist := Vector2(beast_ref.global_position.x - drop_pos.x, beast_ref.global_position.z - drop_pos.z).length()
				if dist < 8.2:
					beast_ref.boulder_hit(drop_pos)


# ---- Real RigidBody3D Loose World Props (Barrels, Crates, Rolling Stones, Trophy Shards) ---------------------------
class LooseProp extends RigidBody3D:
	var kind := "barrel"    # barrel, crate, stone, shard
	var _start := Vector3.ZERO
	var _reported := false
	var _tick := 0
	var _seen := DisplayServer.get_name() != "headless"

	func _init(k: String, at: Vector3, yaw := 0.0) -> void:
		kind = k
		position = at
		rotation.y = yaw
		name = "Loose_" + k

	func _ready() -> void:
		add_to_group("loose_prop")
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		can_sleep = true
		linear_damp = 0.55
		angular_damp = 0.75
		var cs := CollisionShape3D.new()
		if kind == "barrel":
			mass = 22.0
			var c := CylinderShape3D.new()
			c.radius = 0.42
			c.height = 1.0
			cs.shape = c
			cs.position.y = 0.5
			if _seen:
				add_child(Lib.make("containers_storage/wine_barrel_01", 1.0))
		elif kind == "crate":
			mass = 18.0
			var b := BoxShape3D.new()
			b.size = Vector3(0.85, 0.85, 0.85)
			cs.shape = b
			cs.position.y = 0.42
			if _seen:
				add_child(Lib.make("fantasy_props_megakit/crate_wooden", 0.88))
		elif kind == "stone":
			mass = 38.0
			var s := SphereShape3D.new()
			s.radius = 0.65
			cs.shape = s
			cs.position.y = 0.65
			if _seen:
				var m := Lib.make("nature/boulder_01", 1.3)
				add_child(m)
		else: # broken beast bone/horn trophy shard!
			mass = 12.0
			var s := SphereShape3D.new()
			s.radius = 0.34
			cs.shape = s
			cs.position.y = 0.34
			if _seen:
				add_child(Lib.make("halloween_bits/bone_b", 0.45))
		add_child(cs)
		_start = global_position

	func take_hit(_share: float, from = null, _why := "", push := 5.0) -> bool:
		sleeping = false
		var away: Vector3 = global_position - (from.global_position if from is Node3D else _start)
		away.y = 0.0
		if away.length() < 0.05:
			away = Vector3(1, 0, 0)
		apply_central_impulse(away.normalized() * mass * maxf(push, 5.5) + Vector3(0, mass * 3.5, 0))
		Yard.did("break" if kind in ["barrel", "crate"] else "roll a ball")
		if _seen:
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "dust", 0.8)
		return true

	func _physics_process(_d: float) -> void:
		_tick += 1
		if _tick % 6 != 0:
			return
		if not _reported and global_position.distance_squared_to(_start) > 0.36:
			_reported = true
			Yard.did("roll a ball" if kind == "stone" else "push")
			set_physics_process(false)


# ---- Living Valley Wildlife (Timber Wolves & Wild Prey) ------------------------------------------------------------
class Wildlife extends CharacterBody3D:
	var kind := "wolf"      # "wolf", "pig", "sheep"
	var land = null
	var hero: Node3D
	var beast: Node3D
	var all_wildlife := []
	var home := Vector3.ZERO
	var face := 0.0
	var hp := 2.0
	var dead := false
	var mode := "roam"      # roam, hunt_prey, chase, wind, lunge, rest, flee, dead
	var mode_t := 0.0
	var cool := 1.0
	var roam_pt := Vector3.ZERO
	var prey_target: Node3D
	var model: Node3D
	var _seen := DisplayServer.get_name() != "headless"
	var _cur_anim := ""
	var _tick := 0
	var _hit_done := false
	var _flee_from := Vector3.ZERO
	var _meat_dropped := false

	func _init(k: String, at: Vector3, land_ref, player: Node3D, boss: Node3D) -> void:
		kind = k
		position = at
		home = at
		roam_pt = at
		land = land_ref
		hero = player
		beast = boss
		hp = 32.0 if k == "wolf" else 18.0
		name = "Wild_" + k

	func _ready() -> void:
		collision_layer = 4
		collision_mask = 1
		add_to_group("fighter")
		if kind != "wolf":
			add_to_group("prey")
		var cs := CollisionShape3D.new()
		var cap := CapsuleShape3D.new()
		cap.radius = 0.45 if kind == "wolf" else 0.5
		cap.height = 1.0
		cs.shape = cap
		cs.position.y = 0.5
		add_child(cs)
		if _seen:
			var mid := "ultimate_animated_animals/wolf" if kind == "wolf" else ("ultimate_animated_animals/stag" if kind == "stag" else "ultimate_animated_animals/deer")
			var tall := 0.95 if kind == "wolf" else (1.58 if kind == "stag" else 1.32)
			model = Lib.make(mid, tall)
			add_child(model)
			Lib.play(model, "idle")
		if kind == "wolf":
			Yard.thing(self, "timber wolf", {"hurts": true, "size": Vector3(0.9, 1.0, 1.4)})
		else:
			Yard.thing(self, "wild " + kind, {"good": false, "size": Vector3(0.9, 1.4, 1.6)})

	func scare(from_pos: Vector3) -> void:
		if dead:
			return
		_flee_from = from_pos
		mode = "flee"
		mode_t = 0.0

	func take_hit(share: float, from = null, _why := "", _push := 3.0) -> bool:
		if dead:
			return false
		var dmg := share * 34.0
		hp -= dmg
		if _seen:
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5, 0), "blood", 0.8)
			Look.blink(self, Color.WHITE, 0.12)
		if hp <= 0.0:
			dead = true
			mode = "dead"
			mode_t = 0.0
			if _seen and model:
				Lib.play(model, "die", 0.1)
			Yard.forget(self)
			Yard.did("down a foe")
			if not _meat_dropped:
				_meat_dropped = true
				Yard.treat("hunted " + kind)
				if is_instance_valid(hero):
					hero.heal(0.14, "wild game meat")
					hero.wind = 1.0
			return true
		if kind != "wolf":
			_flee_from = from.global_position if from is Node3D else global_position
			mode = "flee"
			mode_t = 0.0
		else:
			mode = "chase"
			mode_t = 0.0
		return true

	func _physics_process(d: float) -> void:
		_tick += 1
		if dead:
			mode_t += d
			if mode_t > 6.0:
				queue_free()
			return
		var dist_h := global_position.distance_to(hero.global_position) if is_instance_valid(hero) else 999.0
		if dist_h > 36.0 and _tick % 6 != 0:
			return
		var dt := d * (6.0 if dist_h > 36.0 else 1.0)
		mode_t += dt
		cool -= dt

		if is_instance_valid(beast) and not beast.dead and global_position.distance_to(beast.global_position) < 16.0:
			scare(beast.global_position)

		if kind == "wolf":
			_step_wolf(dt, dist_h)
		else:
			_step_prey(dt, dist_h)
		rotation.y = face

	func _step_prey(d: float, dist_h: float) -> void:
		if mode == "flee":
			var away := global_position - _flee_from
			away.y = 0.0
			if away.length() > 0.1:
				_move_dir(away.normalized(), 5.8, d)
			if mode_t > 4.0:
				mode = "roam"
				mode_t = 0.0
		else:
			if dist_h < 7.0 and is_instance_valid(hero):
				scare(hero.global_position)
				return
			if mode_t > 4.5 or global_position.distance_to(roam_pt) < 1.2:
				mode_t = 0.0
				var ang := Yard.r.randf() * TAU
				roam_pt = home + Vector3(cos(ang), 0, sin(ang)) * Yard.r.randf_range(3.0, 10.0)
			if mode_t < 2.8:
				_move_dir((roam_pt - global_position).normalized(), 1.9, d)
			else:
				_anim("idle")

	func _step_wolf(d: float, dist_h: float) -> void:
		match mode:
			"flee":
				var away := global_position - _flee_from
				away.y = 0.0
				if away.length() > 0.1:
					_move_dir(away.normalized(), 7.4, d)
				if mode_t > 4.5:
					mode = "roam"
					mode_t = 0.0
			"roam":
				if dist_h < 14.0 and global_position.distance_to(home) < 22.0 and is_instance_valid(hero) and hero.mode != "dead":
					mode = "chase"
					mode_t = 0.0
					Yard.did("chased")
					return
				if _tick % 20 == 0:
					for w in all_wildlife:
						if is_instance_valid(w) and not w.dead and w.kind != "wolf" and global_position.distance_to(w.global_position) < 14.0:
							prey_target = w
							mode = "hunt_prey"
							mode_t = 0.0
							return
				if mode_t > 4.0 or global_position.distance_to(roam_pt) < 1.5:
					mode_t = 0.0
					var ang := Yard.r.randf() * TAU
					roam_pt = home + Vector3(cos(ang), 0, sin(ang)) * Yard.r.randf_range(4.0, 11.0)
				_move_dir((roam_pt - global_position).normalized(), 2.4, d)
			"hunt_prey":
				if not is_instance_valid(prey_target) or prey_target.dead or global_position.distance_to(home) > 26.0:
					mode = "roam"
					mode_t = 0.0
					return
				var to_p := prey_target.global_position - global_position
				if to_p.length() < 1.8:
					prey_target.take_hit(0.3, self)
					mode = "roam"
					mode_t = 0.0
				else:
					_move_dir(to_p.normalized(), 5.6, d)
			"chase":
				if not is_instance_valid(hero) or hero.mode == "dead" or dist_h > 22.0 or global_position.distance_to(home) > 28.0:
					mode = "roam"
					mode_t = 0.0
					return
				var to_h := hero.global_position - global_position
				if dist_h < 3.4 and cool <= 0.0:
					mode = "wind"
					mode_t = 0.0
					_hit_done = false
					if _seen and model:
						Marks.glow(model, Color(1.0, 0.5, 0.1), 0.7)
				else:
					_move_dir(to_h.normalized(), lerpf(4.8, 6.4, Yard.hard), d)
			"wind":
				if is_instance_valid(hero):
					var to_h := hero.global_position - global_position
					face = rotate_toward(face, atan2(-to_h.x, -to_h.z), 7.0 * d)
				_anim("idle")
				if mode_t >= lerpf(0.65, 0.42, Yard.hard):
					if _seen and model:
						Marks.glow(model, Color(), 0.0)
					mode = "lunge"
					mode_t = 0.0
			"lunge":
				var fwd := Vector3(-sin(face), 0.0, -cos(face))
				_move_dir(fwd, 9.2, d)
				_anim("attack1")
				if not _hit_done and is_instance_valid(hero) and dist_h < 1.65:
					_hit_done = true
					hero.take_hit(lerpf(0.07, 0.14, Yard.hard), self, "bitten by a timber wolf", 3.5)
				if mode_t >= 0.34:
					mode = "rest"
					mode_t = 0.0
					cool = lerpf(1.6, 0.9, Yard.hard)
			"rest":
				_anim("idle")
				if mode_t >= 0.7:
					mode = "chase"
					mode_t = 0.0

	func _move_dir(dir: Vector3, spd: float, d: float) -> void:
		var flat := Vector3(dir.x, 0.0, dir.z)
		if flat.length() < 0.01:
			_anim("idle")
			return
		flat = flat.normalized()
		face = rotate_toward(face, atan2(-flat.x, -flat.z), 6.5 * d)
		var nx := clampf(global_position.x + flat.x * spd * d, -72.0, 72.0)
		var nz := clampf(global_position.z + flat.z * spd * d, -72.0, 72.0)
		global_position = Vector3(nx, land.y(nx, nz), nz)
		_anim("run" if spd > 3.6 else "walk")

	func _anim(a: String) -> void:
		if not _seen or model == null:
			return
		if a != _cur_anim:
			_cur_anim = a
			Lib.play(model, a, 0.12)
