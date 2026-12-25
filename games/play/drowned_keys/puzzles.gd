extends Node3D
## All 5 dungeon puzzle types for Drowned Keys:
##   1. crate_plate    - Push 1-2 carved stone crates onto glowing floor plates
##   2. brazier_order  - Light 3-4 colored braziers in the order shown on the wall mural
##   3. mirror_beam    - Rotate 1-2 ornate brass mirrors to direct a sun-beam into a crystal
##   4. turn_statue    - Turn a guardian bronze statue to face the matching carved shrine wall
##   5. rhythm_tiles   - Step onto glowing floor rune tiles in sequence during their safe golden beat

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")

static var seen := DisplayServer.get_name() != "headless"


# ---- Base Puzzle Node ------------------------------------------------------------------------------------------------
class TemplePuzzle extends Node3D:
	signal solved_puzzle(puzzle)

	var kind := ""
	var room_id := -1
	var reward := ""
	var solved := false
	var game_ref: Node

	func finish() -> void:
		if solved:
			return
		solved = true
		Marks.burst(get_parent(), global_position + Vector3(0, 1.4, 0), "stars", 2.0, Color(0.35, 1.0, 0.65))
		Marks.wave(get_parent(), global_position + Vector3(0, 0.1, 0), 5.0, 0.55, Color(0.35, 1.0, 0.65), 0.5)
		solved_puzzle.emit(self)

	func get_want() -> Dictionary:
		return {}


# ---- 1. CRATES ON PLATES (Real RigidBody3D carved stone blocks sliding on recessed rails!) ----------------------------
class PushBlock extends RigidBody3D:
	var plate_pos := Vector3.ZERO
	var start_pos := Vector3.ZERO
	var axis := Vector3(1, 0, 0)
	var locked := false
	var did_push := false
	var block_size := 1.05

	func setup(at: Vector3, plate_: Vector3, col: Color) -> void:
		mass = 42.0
		gravity_scale = 0.0
		lock_rotation = true
		axis_lock_linear_y = true
		linear_damp = 2.0
		can_sleep = true
		var pm := PhysicsMaterial.new()
		pm.friction = 0.0
		pm.bounce = 0.0
		physics_material_override = pm
		collision_layer = 1 | 8
		collision_mask = 1 | 2 | 4 | 8
		position = at
		start_pos = at
		plate_pos = plate_
		var track := Vector3(plate_pos.x - start_pos.x, 0, plate_pos.z - start_pos.z)
		axis = Vector3(signf(track.x), 0, 0) if absf(track.x) >= absf(track.z) else Vector3(0, 0, signf(track.z))
		var cs := CollisionShape3D.new()
		cs.shape = BoxShape3D.new()
		cs.shape.size = Vector3(block_size, block_size, block_size)
		cs.position.y = block_size * 0.5
		add_child(cs)
		if Marks.seen:
			var m := Make.new()
			m.color = col
			m.box("stone", Vector3(0, block_size * 0.5, 0), Vector3(block_size, block_size, block_size), 0.06)
			m.color = Color("f7c531")
			m.ring("gold", Vector3(0, block_size + 0.01, 0), 0.34, 0.04, 16)
			for a in 4:
				var b := Basis(Vector3.UP, PI * 0.5 * a)
				m.box("gold", Transform3D(b, b * Vector3(0, block_size * 0.5, -block_size * 0.505)), Vector3(0.5, 0.14, 0.04), 0.01)
			add_child(m.node())

	func _physics_process(_d: float) -> void:
		if locked or sleeping:
			return
		# Keep block riding smoothly along its carved floor rail groove using pure velocity (clean Jolt integration!)
		var off := global_position - start_pos
		var t_pos := off.dot(axis)
		var t_max := (plate_pos - start_pos).dot(axis)
		var v_along := linear_velocity.dot(axis)
		if (t_pos < -0.25 and v_along < 0.0) or (t_pos > t_max + 0.25 and v_along > 0.0):
			v_along = 0.0
		var rail_pt := start_pos + axis * clampf(t_pos, -0.25, t_max + 0.25)
		var lat_err := Vector3(rail_pt.x - global_position.x, 0.0, rail_pt.z - global_position.z)
		if absf(v_along) > 0.12:
			if not did_push:
				did_push = true
				Yard.did("push")
			var target_v := clampf(v_along * 1.45, -3.2, 3.2)
			linear_velocity = axis * target_v + lat_err * 8.0
		else:
			linear_velocity = lat_err * 6.0
		var to_p := Vector2(plate_pos.x - global_position.x, plate_pos.z - global_position.z)
		if to_p.length() < 0.78:
			global_position.x = plate_pos.x
			global_position.z = plate_pos.z
			linear_velocity = Vector3.ZERO
			freeze = true
			locked = true
			Yard.did("weigh down")
			Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "stars", 1.2, Color(0.35, 1.0, 0.6))


class CratePlatePuzzle extends TemplePuzzle:
	var blocks := []
	var plates := []

	func build_puzzle(game_: Node, room: Dictionary, reward_: String, rng: RandomNumberGenerator) -> void:
		game_ref = game_
		kind = "crate_plate"
		room_id = room.id
		reward = reward_
		position = room.center

		var count := 2 if game_.hard >= 0.55 else 1
		var offsets := [
			[Vector3(-2.1, 0, -1.3), Vector3(1.9, 0, -1.3)],
			[Vector3(2.1, 0, 1.3), Vector3(-1.9, 0, 1.3)],
		]
		if rng.randf() < 0.5:
			offsets = [
				[Vector3(-1.5, 0, 2.0), Vector3(-1.5, 0, -1.8)],
				[Vector3(1.5, 0, -2.0), Vector3(1.5, 0, 1.8)],
			]

		for i in count:
			var bpos: Vector3 = room.center + offsets[i][0]
			var ppos: Vector3 = room.center + offsets[i][1]
			# Floor pressure plate + carved recessed stone track groove visual
			if Marks.seen:
				var pm := Make.new()
				pm.color = Color("5a626b")
				pm.box("stone", Vector3(0, 0.04, 0), Vector3(1.5, 0.08, 1.5), 0.02)
				pm.color = Color("35e8ff")
				pm.ring("glow", Vector3(0, 0.1, 0), 0.56, 0.05, 16)
				var pn := pm.node()
				pn.position = offsets[i][1]
				add_child(pn)
				plates.append(pn)
				# Carved rail groove connecting start to plate
				var gm := Make.new()
				gm.color = Color("3b424c")
				var mid_o: Vector3 = (offsets[i][0] + offsets[i][1]) * 0.5
				var span_o: Vector3 = (offsets[i][1] - offsets[i][0]).abs()
				gm.box("stone", Vector3(mid_o.x, 0.02, mid_o.z), Vector3(maxf(0.45, span_o.x + 0.5), 0.04, maxf(0.45, span_o.z + 0.5)), 0.01)
				add_child(gm.node())
			var blk := PushBlock.new()
			blk.setup(bpos, ppos, Color("728290") if i == 0 else Color("85735c"))
			get_parent().add_child(blk)
			blocks.append(blk)

	func _physics_process(_d: float) -> void:
		if solved:
			return
		if blocks.all(func(b): return b.locked):
			finish()

	func get_want() -> Dictionary:
		for b in blocks:
			if b.locked:
				continue
			var p: Vector3 = b.global_position
			var axis: Vector3 = b.axis
			var behind: Vector3 = p - axis * (b.block_size * 0.5 + 0.55)
			var me_pos: Vector3 = Yard.me.global_position
			var aligned := Vector2(me_pos.x - behind.x, me_pos.z - behind.z).length() < 0.85
			return {
				"what": "push block %d" % room_id,
				"verb": "push",
				"at": (p + axis * 0.35) if aligned else behind,
				"radius": 0.25,
				"far": func():
					if b.locked:
						return 0.0
					var to2: Vector3 = b.plate_pos - b.global_position
					var ax2: Vector3 = b.axis
					var beh2: Vector3 = b.global_position - ax2 * (b.block_size * 0.5 + 0.55)
					var a: Vector3 = Yard.me.global_position - beh2
					var past := maxf(0.0, a.dot(ax2))
					return 2.8 * Vector2(to2.x, to2.z).length() + minf(Vector2(a.x, a.z).length() + 1.2 * past, 7.0),
			}
		return {}


# ---- 2. BRAZIERS IN THE ORDER TOLD BY A WALL PICTURE -----------------------------------------------------------------
class PuzzleBrazier extends Node3D:
	signal lit_pressed(brazier)

	var idx := 0
	var color := Color.WHITE
	var lit := false
	var reach := 2.0
	var flame_node: Node3D

	func setup(i: int, col: Color, at: Vector3) -> void:
		idx = i
		color = col
		position = at
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		cs.shape = CylinderShape3D.new()
		cs.shape.radius = 0.45
		cs.shape.height = 1.15
		cs.position.y = 0.58
		sb.add_child(cs)
		add_child(sb)
		if Marks.seen:
			var m := Make.new()
			m.color = Color("5a5e66")
			m.turned("stone", Vector3.ZERO, [[0.46, 0], [0.28, 0.55], [0.5, 0.98], [0.42, 1.12]], 12)
			m.color = col
			m.ring("glow", Vector3(0, 0.62, 0), 0.36, 0.08, 16)
			m.ball("glow", Vector3(0, 1.06, 0), 0.16)
			add_child(m.node())

	func hint() -> String:
		return "Light Brazier" if not lit else "Lit"

	func use(_by: Node = null) -> bool:
		if lit:
			return false
		lit_pressed.emit(self)
		return true

	func set_lit(on: bool) -> void:
		lit = on
		if on:
			if Marks.seen and not is_instance_valid(flame_node):
				flame_node = Marks.flame(self, 1.1, color)
				if flame_node:
					flame_node.position.y = 1.05
		else:
			if is_instance_valid(flame_node):
				flame_node.queue_free()
				flame_node = null


class BrazierOrderPuzzle extends TemplePuzzle:
	const PALETTE := [
		["Ruby", Color("ff3b30")],
		["Sapphire", Color("30a8ff")],
		["Emerald", Color("32e868")],
		["Amber", Color("ffcc28")],
	]
	var braziers := []
	var order := []  # sequence of brazier indices to light!
	var step_idx := 0

	func build_puzzle(game_: Node, room: Dictionary, reward_: String, rng: RandomNumberGenerator) -> void:
		game_ref = game_
		kind = "brazier_order"
		room_id = room.id
		reward = reward_
		position = room.center

		var n := 4 if game_.hard >= 0.55 else 3
		for i in n:
			order.append(i)
		for i in range(n - 1, 0, -1):
			var j := rng.randi() % (i + 1)
			var t: int = order[i]
			order[i] = order[j]
			order[j] = t

		var rad := 2.7
		for i in n:
			var ang := TAU * i / n + PI * 0.25
			var pos := Vector3(cos(ang) * rad, 0, sin(ang) * rad)
			var bz := PuzzleBrazier.new()
			bz.setup(i, PALETTE[i][1], pos)
			bz.lit_pressed.connect(_on_light)
			add_child(bz)
			braziers.append(bz)

		# Large unmistakable Carved Wall Mural showing the exact left-to-right color order!
		if Marks.seen:
			_build_wall_mural(room, n)

	func _build_wall_mural(room: Dictionary, n: int) -> void:
		# Place mural slab prominently near the center-back of the room (facing toward center)
		var rect: Rect2i = room.world_rect
		var hw := rect.size.x * 2.0 - 0.55
		var hd := rect.size.y * 2.0 - 0.55
		# Pick a wall side without a doorway!
		var candidates := [
			[Vector3(0, 2.3, -hd), 0.0],
			[Vector3(0, 2.3, hd), PI],
			[Vector3(-hw, 2.3, 0), PI * 0.5],
			[Vector3(hw, 2.3, 0), -PI * 0.5],
		]
		var chosen: Array = candidates[0]
		for cand in candidates:
			var wp: Vector3 = global_position + cand[0]
			var clear := true
			for lid in room.links:
				if game_ref.plan.links[lid].world_pos.distance_to(wp) < 3.0:
					clear = false
					break
			if clear:
				chosen = cand
				break

		var mural := Node3D.new()
		mural.position = chosen[0]
		mural.rotation.y = chosen[1]
		var m := Make.new()
		var mw := 1.15 * n + 0.9
		m.color = Color("3a3f48")
		m.box("stone", Vector3(0, 0, 0), Vector3(mw, 1.35, 0.16), 0.04)
		m.color = Color("c89d42")
		m.box("gold", Vector3(0, 0.72, 0.02), Vector3(mw + 0.12, 0.1, 0.2), 0.02)
		m.box("gold", Vector3(0, -0.72, 0.02), Vector3(mw + 0.12, 0.1, 0.2), 0.02)
		# Draw glowing colored orbs + arrows from left to right in exact `order`!
		for k in n:
			var bx := (k - (n - 1) * 0.5) * 1.12
			m.color = PALETTE[order[k]][1]
			m.ball("glow", Vector3(bx, 0, 0.14), 0.28)
			if k < n - 1:
				m.color = Color("f7e49c")
				m.box("gold", Vector3(bx + 0.56, 0, 0.12), Vector3(0.32, 0.08, 0.06), 0.01)
		mural.add_child(m.node())
		var l := OmniLight3D.new()
		l.light_color = Color(1.0, 0.92, 0.7)
		l.light_energy = 1.6
		l.omni_range = 4.5
		l.position = Vector3(0, 0, 0.8)
		mural.add_child(l)
		add_child(mural)

	func lantern_flare(at: Vector3) -> void:
		if solved:
			return
		var best: PuzzleBrazier = null
		var bd := 3.6
		for bz in braziers:
			if not bz.lit:
				var d: float = bz.global_position.distance_to(at)
				if d < bd:
					bd = d
					best = bz
		if best:
			_on_light(best)

	func _on_light(bz: PuzzleBrazier) -> void:
		if solved:
			return
		if bz.idx == order[step_idx]:
			bz.set_lit(true)
			Yard.did("light")
			Marks.burst(get_parent(), bz.global_position + Vector3(0, 1.2, 0), "sparks", 1.1, bz.color)
			step_idx += 1
			if step_idx >= order.size():
				finish()
		else:
			# Wrong order! Puff smoke and reset all braziers cleanly
			Marks.burst(get_parent(), bz.global_position + Vector3(0, 1.2, 0), "smoke", 1.4)
			step_idx = 0
			for b in braziers:
				b.set_lit(false)

	func get_want() -> Dictionary:
		if solved or step_idx >= order.size():
			return {}
		var bz: PuzzleBrazier = braziers[order[step_idx]]
		var w := {
			"what": "brazier_%d_%d" % [room_id, step_idx],
			"verb": "light",
			"at": bz,
			"radius": 1.35,
			"far": func():
				var rem := order.size() - step_idx
				return maxf(0.0, Yard.me.global_position.distance_to(bz.global_position) - 1.3) + 4.5 * rem,
		}
		if Yard.me.global_position.distance_to(bz.global_position) < 2.1:
			w.press = "x"
		return w


# ---- 3. MIRRORS AND LIGHT BEAMS --------------------------------------------------------------------------------------
class MirrorPedestal extends Node3D:
	signal turned_mirror(mirror)

	var step_angle := 0  # 0..3 -> 0, 90, 180, 270 degrees (facing -z, +x, +z, -x)
	var target_angle := 0
	var reach := 2.1
	var head_node: Node3D
	var cool := 0.0

	func setup(at: Vector3, start_step: int, goal_step: int) -> void:
		position = at
		step_angle = start_step % 4
		target_angle = goal_step % 4
		add_to_group("use")
		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		cs.shape = CylinderShape3D.new()
		cs.shape.radius = 0.52
		cs.shape.height = 1.6
		cs.position.y = 0.8
		sb.add_child(cs)
		add_child(sb)
		if Marks.seen:
			var base := Make.new()
			base.color = Color("5d626c")
			base.turned("stone", Vector3.ZERO, [[0.58, 0], [0.46, 0.72], [0.52, 0.8]], 14)
			add_child(base.node())
			head_node = Node3D.new()
			head_node.position.y = 0.82
			var mm := Make.new()
			mm.color = Color("d8a832")
			mm.box("gold", Vector3(0, 0.58, 0), Vector3(0.92, 1.12, 0.12), 0.03)
			mm.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.58, -0.07)), 0.42, 0.05, 16)
			mm.color = Color("c8f4ff")
			mm.box("shiny", Vector3(0, 0.58, -0.07), Vector3(0.72, 0.92, 0.04), 0.01)
			mm.color = Color("ffe666")
			mm.ball("glow", Vector3(0, 0.58, -0.14), 0.15)
			head_node.add_child(mm.node())
			head_node.rotation.y = -step_angle * PI * 0.5
			add_child(head_node)

	func out_dir() -> Vector3:
		return [Vector3(0, 0, -1), Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(-1, 0, 0)][step_angle]

	func is_aligned() -> bool:
		return step_angle == target_angle

	func hint() -> String:
		return "Turn Mirror"

	func use(_by: Node = null) -> bool:
		if cool > 0.0:
			return false
		cool = 0.35
		step_angle = (step_angle + 1) % 4
		Yard.did("turn knob")
		if Marks.seen and head_node:
			var tw := create_tween()
			tw.tween_property(head_node, "rotation:y", head_node.rotation.y - PI * 0.5, 0.25)
		Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "sparks", 0.9, Color(1.0, 0.92, 0.4))
		turned_mirror.emit(self)
		return true

	func _physics_process(d: float) -> void:
		if cool > 0.0:
			cool -= d


class MirrorBeamPuzzle extends TemplePuzzle:
	var mirrors := []
	var beam_nodes := []
	var emitter_pos := Vector3.ZERO
	var receptor_pos := Vector3.ZERO
	var receptor_glow: MeshInstance3D

	func build_puzzle(game_: Node, room: Dictionary, reward_: String, rng: RandomNumberGenerator) -> void:
		game_ref = game_
		kind = "mirror_beam"
		room_id = room.id
		reward = reward_
		position = room.center

		# On easy: 1 rotating mirror; on medium/hard: 2 chained mirrors bouncing the sun-beam across the room!
		var two_mirrors: bool = game_.hard >= 0.5 and room.world_rect.size.x >= 3 and room.world_rect.size.y >= 3
		var q := rng.randi() % 4
		var dirs := [Vector3(0, 0, -1), Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(-1, 0, 0)]
		var d_in: Vector3 = dirs[q]

		if two_mirrors:
			var turn := 1 if rng.randf() < 0.5 else 3
			var g1 := (q + turn) % 4
			var g2 := (q + 2) % 4
			var d_mid: Vector3 = dirs[g1]
			var d_out: Vector3 = dirs[g2]
			var m1_pos := -d_mid * 1.9
			var m2_pos := d_mid * 1.9
			emitter_pos = m1_pos - d_in * 2.35 + Vector3(0, 1.35, 0)
			receptor_pos = m2_pos + d_out * 2.35 + Vector3(0, 1.35, 0)
			var mp1 := MirrorPedestal.new()
			mp1.setup(m1_pos, (g1 + rng.randi_range(1, 3)) % 4, g1)
			mp1.turned_mirror.connect(_update_beams)
			add_child(mp1)
			mirrors.append(mp1)
			var mp2 := MirrorPedestal.new()
			mp2.setup(m2_pos, (g2 + rng.randi_range(1, 3)) % 4, g2)
			mp2.turned_mirror.connect(_update_beams)
			add_child(mp2)
			mirrors.append(mp2)
		else:
			var goal_step := (q + (1 if rng.randf() < 0.5 else 3)) % 4
			var d_out: Vector3 = dirs[goal_step]
			emitter_pos = -d_in * 3.1 + Vector3(0, 1.35, 0)
			receptor_pos = d_out * 3.1 + Vector3(0, 1.35, 0)
			var mp := MirrorPedestal.new()
			mp.setup(Vector3.ZERO, (goal_step + rng.randi_range(1, 3)) % 4, goal_step)
			mp.turned_mirror.connect(_update_beams)
			add_child(mp)
			mirrors.append(mp)

		if Marks.seen:
			# Sun-Prism Emitter column
			var em := Make.new()
			em.color = Color("5a5e66")
			em.box("stone", Vector3(emitter_pos.x, 0.65, emitter_pos.z), Vector3(0.75, 1.3, 0.75), 0.05)
			em.color = Color("ffe055")
			em.ball("glow", emitter_pos, 0.28)
			add_child(em.node())

			# Sun-Crystal Receptor pedestal
			var rm := Make.new()
			rm.color = Color("5a5e66")
			rm.box("stone", Vector3(receptor_pos.x, 0.65, receptor_pos.z), Vector3(0.8, 1.3, 0.8), 0.05)
			rm.color = Color("35c8ff")
			rm.turned("glow", receptor_pos - Vector3(0, 0.1, 0), [[0, 0], [0.35, 0.35], [0, 0.75]], 6)
			receptor_glow = rm.node()
			add_child(receptor_glow)

			var el := OmniLight3D.new()
			el.light_color = Color(1.0, 0.9, 0.4)
			el.light_energy = 2.2
			el.omni_range = 6.5
			el.position = emitter_pos
			add_child(el)

		_update_beams(null)

	func _update_beams(_m) -> void:
		for bn in beam_nodes:
			if is_instance_valid(bn):
				bn.queue_free()
		beam_nodes.clear()
		var mp1: MirrorPedestal = mirrors[0]
		var p1 := Vector3(mp1.position.x, 1.35, mp1.position.z)
		if mirrors.size() == 2:
			var mp2: MirrorPedestal = mirrors[1]
			var p2 := Vector3(mp2.position.x, 1.35, mp2.position.z)
			var both_ok := mp1.is_aligned() and mp2.is_aligned()
			if Marks.seen:
				_add_beam(emitter_pos, p1, Color("ffe866"))
				if mp1.is_aligned():
					_add_beam(p1, p2, Color("52ff98") if both_ok else Color("ffe866"))
					_add_beam(p2, p2 + mp2.out_dir() * 2.35, Color("52ff98") if both_ok else Color("ffe866"))
				else:
					_add_beam(p1, p1 + mp1.out_dir() * 2.4, Color("ffe866"))
			if both_ok and not solved:
				finish()
		else:
			var out_end := p1 + mp1.out_dir() * 3.1
			if Marks.seen:
				_add_beam(emitter_pos, p1, Color("ffe866"))
				_add_beam(p1, out_end, Color("52ff98") if mp1.is_aligned() else Color("ffe866"))
			if mp1.is_aligned() and not solved:
				finish()

	func _add_beam(a: Vector3, b: Vector3, col: Color) -> void:
		var m := Make.new()
		m.color = col
		m.tube("glow", a, b, 0.085, 8)
		var n := m.node()
		add_child(n)
		beam_nodes.append(n)

	func get_want() -> Dictionary:
		if solved:
			return {}
		var target_m: MirrorPedestal = mirrors[0]
		for mp: MirrorPedestal in mirrors:
			if not mp.is_aligned():
				target_m = mp
				break
		var w := {
			"what": "mirror_%d" % room_id,
			"verb": "turn",
			"at": target_m,
			"radius": 1.45,
			"far": func():
				var turns := 0
				for mp: MirrorPedestal in mirrors:
					turns += (mp.target_angle - mp.step_angle + 4) % 4
				return maxf(0.0, Yard.me.global_position.distance_to(target_m.global_position) - 1.4) + 3.0 * turns,
		}
		if Yard.me.global_position.distance_to(target_m.global_position) < 2.2:
			w.press = "x"
		return w


# ---- 4. A STATUE TO TURN ---------------------------------------------------------------------------------------------
class TurnStatuePuzzle extends TemplePuzzle:
	var step_angle := 0
	var goal_angle := 0
	var statue_pivot: Node3D
	var cool := 0.0
	var reach := 2.3

	func build_puzzle(game_: Node, room: Dictionary, reward_: String, rng: RandomNumberGenerator) -> void:
		game_ref = game_
		kind = "turn_statue"
		room_id = room.id
		reward = reward_
		position = room.center
		goal_angle = rng.randi() % 4
		step_angle = (goal_angle + rng.randi_range(1, 3)) % 4
		add_to_group("use")

		var sb := StaticBody3D.new()
		var cs := CollisionShape3D.new()
		cs.shape = CylinderShape3D.new()
		cs.shape.radius = 0.72
		cs.shape.height = 2.0
		cs.position.y = 1.0
		sb.add_child(cs)
		add_child(sb)

		if Marks.seen:
			# Circular stone compass dais
			var dm := Make.new()
			dm.color = Color("5a6069")
			dm.turned("stone", Vector3.ZERO, [[1.05, 0], [0.95, 0.32], [0.0, 0.34]], 16)
			dm.color = Color("c89d42")
			dm.ring("gold", Vector3(0, 0.34, 0), 0.96, 0.04, 24)
			add_child(dm.node())

			# Rotating guardian bronze statue on dais
			statue_pivot = Node3D.new()
			statue_pivot.position.y = 0.34
			var picks := ["ultimate_modular_ruins/statue_fox", "ultimate_modular_ruins/statue_stag", "mixed_bag_1/idol_a", "mixed_bag_1/idol_b"]
			var st := Lib.make(picks[rng.randi() % picks.size()], 1.65)
			if st:
				statue_pivot.add_child(st)
			# Prominent glowing golden arrow/eye crest pointing along statue's facing (-Z)!
			var pm := Make.new()
			pm.color = Color("ffe055")
			pm.cut("glow", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 0.08, -0.78)), Make.arrow(0.32), 0.06, 0.01)
			pm.ball("glow", Vector3(0, 1.35, -0.42), 0.12)
			statue_pivot.add_child(pm.node())
			statue_pivot.rotation.y = -step_angle * PI * 0.5
			add_child(statue_pivot)

			# Matching Glowing Shrine Alcove Emblem on the goal wall direction!
			var dirs := [Vector3(0, 0, -1), Vector3(1, 0, 0), Vector3(0, 0, 1), Vector3(-1, 0, 0)]
			var gd: Vector3 = dirs[goal_angle]
			var sp := gd * 3.3 + Vector3(0, 1.5, 0)
			var sm := Make.new()
			sm.color = Color("f7c531")
			sm.ring("gold", Transform3D(Basis.looking_at(gd, Vector3.UP) * Basis(Vector3.RIGHT, PI * 0.5), sp), 0.62, 0.08, 20)
			sm.color = Color("35e8ff")
			sm.ball("glow", sp, 0.24)
			add_child(sm.node())
			var sl := OmniLight3D.new()
			sl.light_color = Color(0.3, 0.9, 1.0)
			sl.light_energy = 2.4
			sl.omni_range = 6.0
			sl.position = sp - gd * 0.5
			add_child(sl)

	func hint() -> String:
		return "Turn Guardian Statue" if not solved else "Aligned"

	func use(_by: Node = null) -> bool:
		if solved or cool > 0.0:
			return false
		cool = 0.35
		step_angle = (step_angle + 1) % 4
		Yard.did("turn knob")
		if Marks.seen and statue_pivot:
			var tw := create_tween()
			tw.tween_property(statue_pivot, "rotation:y", statue_pivot.rotation.y - PI * 0.5, 0.28)
		Marks.burst(get_parent(), global_position + Vector3(0, 0.6, 0), "dust", 1.0)
		if step_angle == goal_angle:
			remove_from_group("use")
			finish()
		return true

	func _physics_process(d: float) -> void:
		if cool > 0.0:
			cool -= d

	func get_want() -> Dictionary:
		if solved:
			return {}
		var w := {
			"what": "statue_%d" % room_id,
			"verb": "turn",
			"at": self,
			"radius": 1.6,
			"far": func():
				var turns := (goal_angle - step_angle + 4) % 4
				return maxf(0.0, Yard.me.global_position.distance_to(global_position) - 1.5) + 3.2 * turns,
		}
		if Yard.me.global_position.distance_to(global_position) < 2.3:
			w.press = "x"
		return w


# ---- 5. A RHYTHM OF TILES --------------------------------------------------------------------------------------------
class RhythmTilesPuzzle extends TemplePuzzle:
	var tiles := []  # [{pos, mesh, mat, locked, phase}]
	var seq := []
	var step_idx := 0
	var beat_t := 0.0
	var beat_period := 2.2
	var safe_share := 0.65  # 0..safe_share = golden safe beat! safe_share..1.0 = red zap pulse!
	var hurt_cool := 0.0

	func build_puzzle(game_: Node, room: Dictionary, reward_: String, rng: RandomNumberGenerator) -> void:
		game_ref = game_
		kind = "rhythm_tiles"
		room_id = room.id
		reward = reward_
		position = room.center
		beat_period = lerpf(2.4, 1.75, game_.hard)
		safe_share = lerpf(0.70, 0.55, game_.hard)

		var n := 4 if game_.hard >= 0.5 else 3
		for i in n:
			seq.append(i)
		for i in range(n - 1, 0, -1):
			var j := rng.randi() % (i + 1)
			var tmp: int = seq[i]
			seq[i] = seq[j]
			seq[j] = tmp

		var rad := 2.4
		for i in n:
			var ang := TAU * i / n + PI * 0.25
			var lp := Vector3(cos(ang) * rad, 0.04, sin(ang) * rad)
			var mat: StandardMaterial3D = null
			var mesh_n: MeshInstance3D = null
			if Marks.seen:
				mesh_n = MeshInstance3D.new()
				var bm := BoxMesh.new()
				bm.size = Vector3(1.5, 0.1, 1.5)
				mesh_n.mesh = bm
				mat = StandardMaterial3D.new()
				mat.albedo_color = Color("3a4250")
				mat.emission_enabled = true
				mat.emission = Color("283444")
				mat.emission_energy_multiplier = 0.8
				mesh_n.material_override = mat
				mesh_n.position = lp
				add_child(mesh_n)
			tiles.append({"local": lp, "world": global_position + lp, "mesh": mesh_n, "mat": mat, "locked": false, "idx": i})

	func is_safe_beat() -> bool:
		return fposmod(beat_t, beat_period) < beat_period * safe_share

	func _physics_process(d: float) -> void:
		if solved:
			return
		beat_t += d
		if hurt_cool > 0.0:
			hurt_cool -= d
		var safe_now := is_safe_beat()
		var target_i: int = seq[step_idx]

		# Update tile visuals cleanly
		if Marks.seen:
			for t in tiles:
				var m: StandardMaterial3D = t.mat
				if m == null:
					continue
				if t.locked:
					m.albedo_color = Color("32d878")
					m.emission = Color("32ff88")
					m.emission_energy_multiplier = 2.2
				elif t.idx == target_i:
					if safe_now:
						m.albedo_color = Color("f7c531")
						m.emission = Color("ffd844")
						m.emission_energy_multiplier = 2.6
					else:
						m.albedo_color = Color("d83028")
						m.emission = Color("ff3020")
						m.emission_energy_multiplier = 2.4
				else:
					m.albedo_color = Color("3e4858")
					m.emission = Color("223044")
					m.emission_energy_multiplier = 0.6

		if not is_instance_valid(Yard.me):
			return
		var mp := Yard.me.global_position
		var cur_tile: Dictionary = tiles[target_i]
		var dist := Vector2(mp.x - cur_tile.world.x, mp.z - cur_tile.world.z).length()
		if dist < 0.92 and absf(mp.y - cur_tile.world.y) < 1.0:
			if safe_now:
				cur_tile.locked = true
				Marks.burst(get_parent(), cur_tile.world + Vector3(0, 0.3, 0), "stars", 1.1, Color(0.35, 1.0, 0.65))
				step_idx += 1
				if step_idx >= seq.size():
					finish()
			elif hurt_cool <= 0.0:
				hurt_cool = 1.0
				Marks.burst(get_parent(), cur_tile.world + Vector3(0, 0.4, 0), "sparks", 1.2, Color(1.0, 0.2, 0.15))
				if Yard.me.has_method("take_hit"):
					Yard.me.take_hit(0.08, cur_tile.world, "shocked by a red rhythm tile", 4.5)

	func get_want() -> Dictionary:
		if solved or step_idx >= seq.size():
			return {}
		var cur_tile: Dictionary = tiles[seq[step_idx]]
		var safe_now := is_safe_beat()
		# When the tile is in its red pulse window, wait safely 1.6m away; on golden beat, step onto it!
		var wait_pt: Vector3 = cur_tile.world + (global_position - cur_tile.world).normalized() * 1.55
		var aim_pt: Vector3 = cur_tile.world if safe_now else wait_pt
		return {
			"what": "rhythm_%d_%d" % [room_id, step_idx],
			"verb": "step",
			"at": aim_pt,
			"radius": 0.45,
			"far": func():
				var rem := seq.size() - step_idx
				var t_w: Vector3 = tiles[seq[mini(step_idx, seq.size() - 1)]].world
				return Yard.me.global_position.distance_to(t_w if is_safe_beat() else wait_pt) + 4.0 * rem,
		}


static func make_puzzle(kind_: String, parent: Node, game_: Node, room: Dictionary, reward_: String, seed_val: int) -> TemplePuzzle:
	var rng := RandomNumberGenerator.new()
	rng.seed = seed_val
	var p: TemplePuzzle
	match kind_:
		"crate_plate": p = CratePlatePuzzle.new()
		"brazier_order": p = BrazierOrderPuzzle.new()
		"mirror_beam": p = MirrorBeamPuzzle.new()
		"turn_statue": p = TurnStatuePuzzle.new()
		_: p = RhythmTilesPuzzle.new()
	parent.add_child(p)
	p.build_puzzle(game_, room, reward_, rng)
	return p
