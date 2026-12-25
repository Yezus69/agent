extends RefCounted
## Families A, B, C, D (Locks 1..25 of 48) for Hundred Doors.
## Every builder returns a PuzzleCtrl with .door, .goal_hint, .want(hero), .tick(d, hero), .is_done().

const Mech := preload("res://play/hundred_doors/mechanisms.gd")
const House := preload("res://play/hundred_doors/house.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Items := preload("res://kit/items.gd")

const LOCKS_A := [
	# Family A: Keys & Searches (7)
	"key_sight", "key_high", "key_cat", "key_vase", "key_drawer", "key_cabinet", "steal_key",
	# Family B: Switches, Levers & Timing (6)
	"lever_single", "levers_order", "lever_weight", "timed_gate", "turn_wheel", "hazard_shutoff",
	# Family C: Weight, Crates & Physics (6)
	"plate_crate", "crate_corner", "plate_pair", "balance_scale", "roll_ball", "stack_climb",
	# Family D: Codes, Clues & Memory (6)
	"code_picture", "code_clock", "code_statues", "ringing_phone", "fuse_prev_room", "music_chimes",
]


class PuzzleCtrl extends RefCounted:
	var rm: House.RoomSpec
	var door: Mech.HouseDoor
	var goal_hint := "Find the way through the door"
	var kind := ""
	var want_fn: Callable
	var tick_fn: Callable
	var extra_done: Callable

	func is_done() -> bool:
		if extra_done.is_valid():
			return extra_done.call()
		return is_instance_valid(door) and door.can_pass()

	func want(hero: Node3D) -> Dictionary:
		if want_fn.is_valid():
			return want_fn.call(hero)
		return {"what": "exit " + str(rm.id), "verb": "open", "at": door, "radius": 1.2, "press": "x"}

	func tick(d: float, hero: Node3D) -> void:
		if tick_fn.is_valid():
			tick_fn.call(d, hero)


static func _blind() -> bool:
	return DisplayServer.get_name() == "headless"


static func _held_id(hero: Node3D) -> String:
	if not is_instance_valid(hero):
		return ""
	var h = hero.get("hands")
	var held = h.holds if h and "holds" in h else null
	if is_instance_valid(held) and held.has_meta("item_id"):
		return str(held.get_meta("item_id"))
	return ""


static func _drop_wrong_want(hero: Node3D, needed_id: String) -> Dictionary:
	var cur := _held_id(hero)
	if cur != "" and cur != needed_id:
		return {"what": "drop clutter", "verb": "drop", "at": hero, "radius": 2.0, "press": "b", "far": func(): return 50.0}
	return {}


## Smooth continuous want for fetching a CarryProp and delivering it to a target node.
static func carry_want(hero: Node3D, what_name: String, item: Node3D, target: Node3D, needed_id: String, hidden_flag := false) -> Dictionary:
	var drop := _drop_wrong_want(hero, needed_id)
	if drop:
		return drop
	var refs := {"hero": hero, "item": item, "target": target}
	if _held_id(hero) == needed_id:
		var d_t := hero.global_position.distance_to(target.global_position) if is_instance_valid(target) else 0.0
		return {
			"what": what_name, "verb": "use", "at": target, "radius": 1.15,
			"press": "x" if d_t < 1.75 else "",
			"far": func(): return refs.hero.global_position.distance_to(refs.target.global_position) if (is_instance_valid(refs.hero) and is_instance_valid(refs.target)) else 0.0,
		}
	if not is_instance_valid(item):
		return {"what": what_name, "verb": "use", "at": target, "radius": 1.15, "press": "x"}
	var d_i := hero.global_position.distance_to(item.global_position)
	return {
		"what": what_name, "verb": "take", "at": item, "radius": 0.9, "hidden": hidden_flag,
		"press": "x" if d_i < 1.65 else "",
		"far": func():
			if not is_instance_valid(refs.hero) or not is_instance_valid(refs.target):
				return 0.0
			if _held_id(refs.hero) == needed_id:
				return refs.hero.global_position.distance_to(refs.target.global_position)
			if not is_instance_valid(refs.item):
				return refs.hero.global_position.distance_to(refs.target.global_position)
			return refs.hero.global_position.distance_to(refs.item.global_position) + refs.item.global_position.distance_to(refs.target.global_position) + 2.0,
	}


static func door_yaw(rm: House.RoomSpec) -> float:
	# Door faces INTO the room (front -z points into room along -exit_dir, or +z faces into room)
	var ed: Vector2i = rm.exit_dir
	return atan2(float(ed.x), float(ed.y))


static func spawn_door(parent: Node3D, rm: House.RoomSpec, kind := "swing", opts := {}) -> Mech.HouseDoor:
	var d := Mech.HouseDoor.new()
	parent.add_child(d)
	var pos: Vector3 = rm.exit_pos + Vector3(rm.exit_dir.x, 0, rm.exit_dir.y) * 0.18
	opts["model_idx"] = rm.id
	d.setup(pos, door_yaw(rm), kind, opts)
	rm.door_node = d
	return d


static func _make_plaque(parent: Node3D, at: Vector3, yaw: float, title: String, big_text: String, col := Color(1.0, 0.95, 0.72)) -> Node3D:
	var n := Node3D.new()
	n.position = at
	n.rotation.y = yaw
	parent.add_child(n)
	if not _blind():
		var m := Make.new()
		m.color = Color("462d1b")
		m.box("wood", Vector3(0, 0, 0.03), Vector3(1.58, 1.12, 0.08), 0.025)
		m.color = Color("cfa03a")
		m.box("gold", Vector3(0, 0, 0.005), Vector3(1.42, 0.96, 0.04), 0.015)
		m.color = Color("1f2a38")
		m.box("paint", Vector3(0, 0, -0.015), Vector3(1.28, 0.82, 0.025), 0.006)
		n.add_child(m.node())
		Mech._make_label(n, title, Vector3(0, 0.25, -0.045), 0.14, Color("e8d2a0"), PI)
		Mech._make_label(n, big_text, Vector3(0, -0.07, -0.045), 0.34, Color("fff4c4") if col.get_luminance() < 0.35 else col, PI)
	return n


static func build_lock(game: Node3D, place, rm: House.RoomSpec, rooms: Array, r: RandomNumberGenerator) -> PuzzleCtrl:
	match rm.lock_kind:
		"key_sight": return _key_sight(game, rm, r)
		"key_high": return _key_high(game, place, rm, r)
		"key_cat": return _key_cat(game, rm, r)
		"key_vase": return _key_vase(game, rm, r)
		"key_drawer": return _key_drawer(game, rm, r)
		"key_cabinet": return _key_cabinet(game, rm, r)
		"steal_key": return _steal_key(game, rm, r)
		"lever_single": return _lever_single(game, rm, r)
		"levers_order": return _levers_order(game, rm, r)
		"lever_weight": return _lever_weight(game, rm, r)
		"timed_gate": return _timed_gate(game, rm, r)
		"turn_wheel": return _turn_wheel(game, rm, r)
		"hazard_shutoff": return _hazard_shutoff(game, rm, r)
		"plate_crate": return _plate_crate(game, rm, r)
		"crate_corner": return _crate_corner(game, place, rm, r)
		"plate_pair": return _plate_pair(game, rm, r)
		"balance_scale": return _balance_scale(game, rm, r)
		"roll_ball": return _roll_ball(game, place, rm, r)
		"stack_climb": return _stack_climb(game, place, rm, r)
		"code_picture": return _code_picture(game, rm, r)
		"code_clock": return _code_clock(game, rm, r)
		"code_statues": return _code_statues(game, rm, r)
		"ringing_phone": return _ringing_phone(game, rm, r)
		"fuse_prev_room": return _fuse_prev_room(game, rm, rooms, r)
		"music_chimes": return _music_chimes(game, rm, r)
	return null


# 1. KEY IN SIGHT
static func _key_sight(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "key_sight"
	pc.goal_hint = "Pick up the brass key and unlock the door"
	var kid := "brass_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Needs the brass key"})
	var ped_p: Vector3 = rm.pt(r.randf_range(-0.65, 0.65), r.randf_range(-0.35, 0.45), 0.0, 1.5)
	rm.reserve(ped_p, 1.5, 1.5)
	var ped := Lib.make("desk/simple_desk_free_958136ef", 0.76)
	ped.position = ped_p
	game.add_child(Lib.solid(ped, "box"))
	var key := Mech.CarryProp.new()
	game.add_child(key)
	key.setup(ped_p + Vector3(0, 0.80, 0), kid, "brass key", "ultimate_platformer/key", 0.36, {"sleep": true})
	var refs := {"key": key}
	pc.want_fn = func(hero: Node3D): return carry_want(hero, "unlock with brass key %d" % rm.id, refs.key, pc.door, kid)
	return pc


# 2. KEY HANGS HIGH (push step crate / climb stepped plinth & jump to grab high key!)
static func _key_high(game: Node3D, place, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "key_high"
	pc.goal_hint = "Climb up to reach the hanging key"
	var kid := "high_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Needs the high hanging key"})
	var side := -1.0 if r.randf() < 0.5 else 1.0
	var base: Vector3 = rm.pt(side * 0.55, 0.1, 0.0, 1.8)
	rm.reserve(base, 3.6, 3.6)
	# Stepped tall bookcase / stacked crates climbing to 1.8 m, with key hanging at 2.65 m!
	place.box(base - rm.fwd() * 1.1, Vector3(1.4, 0.9, 1.4), "wood *#7a5436")
	place.box(base, Vector3(1.5, 1.75, 1.5), "wood *#6a462c")
	# Hanging chandelier / chain from ceiling down to 2.55 m
	if not _blind():
		var ch := Make.new()
		ch.color = Color("b89038")
		ch.tube("gold", Vector3(base.x, rm.y + rm.ceil_h, base.z), Vector3(base.x, rm.y + 2.55, base.z), 0.03, 6)
		ch.ring("gold", Vector3(base.x, rm.y + 2.55, base.z), 0.35, 0.03, 14)
		game.add_child(ch.node())
	var state := {"got": false}
	var key := Items.key(game, base + Vector3(0, 2.35, 0), {"name": "gold key", "color": "gold", "shine": false, "high": 0.2, "reach": 1.15, "then": func(_by):
		state.got = true
		Items.give(kid, 1)
		Mech._sound(game, "*JINGLE!* Grabbed the hanging key!", Color(1.0, 0.92, 0.4), base + Vector3(0, 2.4, 0))
	})
	var s1 := "r%d_step1" % rm.id
	var s2 := "r%d_step2" % rm.id
	place.spot(s1, base - rm.fwd() * 1.1 + Vector3(0, 0.9, 0), 0.9)
	place.spot(s2, base + Vector3(0, 1.75, 0), 0.9)
	place.road(rm.spot_center, s1, "jump")
	place.road(s1, s2, "jump")
	var refs := {"key": key}
	pc.want_fn = func(hero: Node3D):
		if not state.got and is_instance_valid(refs.key) and not refs.key.done:
			return {"what": "grab hanging key %d" % rm.id, "verb": "take", "at": refs.key, "radius": 0.95}
		return {"what": "unlock high door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x" if hero.global_position.distance_to(pc.door.global_position) < 2.1 else ""}
	return pc


# 3. KEY CARRIED ROUND BY A CAT
static func _key_cat(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "key_cat"
	pc.goal_hint = "Catch the cat wearing the collar key"
	var kid := "cat_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Needs the cat's collar key"})
	var pts := [
		rm.pt(-0.6, -0.5, 0.0, 1.4), rm.pt(0.6, -0.5, 0.0, 1.4),
		rm.pt(0.6, 0.45, 0.0, 1.4), rm.pt(-0.6, 0.45, 0.0, 1.4),
	]
	var cat := Mech.CatCarrier.new()
	game.add_child(cat)
	cat.setup(pts)
	cat.key_taken.connect(func(): Items.give(kid, 1))
	pc.want_fn = func(hero: Node3D):
		if not cat.gave:
			var d := hero.global_position.distance_to(cat.global_position)
			return {"what": "take key from cat %d" % rm.id, "verb": "take", "at": cat, "radius": 1.0, "press": "x" if d < 2.0 else ""}
		return {"what": "unlock cat door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x" if hero.global_position.distance_to(pc.door.global_position) < 2.1 else ""}
	return pc


# 4. KEY LIES UNDER A VASE
static func _key_vase(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "key_vase"
	pc.goal_hint = "Break or move the vases to find the hidden key"
	var kid := "vase_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Check under the vases"})
	var n_vases := 4
	var lucky := r.randi() % n_vases
	var state := {"revealed": false, "key_node": null, "target_vase": null}
	var models := ["fantasy_props_megakit/vase_2", "modular_dungeon/vase", "fantasy_props_megakit/vase_4", "fantasy_props_megakit/vase_2"]
	for vi in n_vases:
		var u := -0.68 + 1.36 * float(vi) / float(n_vases - 1)
		var vp: Vector3 = rm.pt(u, r.randf_range(-0.2, 0.35), 0.0, 1.4)
		rm.reserve(vp, 1.3, 1.3)
		var vase := Mech.CarryProp.new()
		game.add_child(vase)
		vase.setup(vp, "vase_%d_%d" % [rm.id, vi], "ceramic vase", models[vi % models.size()], 0.62, {"breakable": true, "sleep": true})
		if vi == lucky:
			state.target_vase = vase
			# Reveal key either when vase is broken OR picked up / moved!
			var reveal := func():
				if state.revealed:
					return
				state.revealed = true
				Yard.did("find hidden")
				var kn := Items.key(game, vp + Vector3(0, 0.15, 0), {"name": "brass key", "color": "gold", "shine": false, "reach": 1.1, "then": func(_by): Items.give(kid, 1)})
				state.key_node = kn
				Mech._sound(game, "*CLINK!* A key lay beneath the vase!", Color(1.0, 0.92, 0.4), vp + Vector3(0, 0.5, 0))
			vase.broken.connect(func(_v): reveal.call())
			vase.set_meta("on_moved", reveal)
	pc.tick_fn = func(_d, _hero):
		if not state.revealed and is_instance_valid(state.target_vase):
			if state.target_vase.global_position.distance_to(state.target_vase.home_pos) > 0.65:
				var cb: Callable = state.target_vase.get_meta("on_moved")
				cb.call()
	pc.want_fn = func(hero: Node3D):
		if not state.revealed and is_instance_valid(state.target_vase):
			var d := hero.global_position.distance_to(state.target_vase.global_position)
			return {"what": "smash vase %d" % rm.id, "verb": "break", "at": state.target_vase, "radius": 1.0, "press": "b" if d < 1.85 else ""}
		if is_instance_valid(state.key_node) and not state.key_node.done:
			return {"what": "take vase key %d" % rm.id, "verb": "take", "at": state.key_node, "radius": 0.9}
		return {"what": "unlock vase door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x" if hero.global_position.distance_to(pc.door.global_position) < 2.1 else ""}
	return pc


# 5. SLIDING DRAWERS (key_drawer)
static func _key_drawer(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "key_drawer"
	pc.goal_hint = "Search the bureau drawers for the key"
	var kid := "drawer_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Search the drawers"})
	var spot: Dictionary = rm.free_wall_spot(r, 2.8, 1.0, true)
	rm.occupied.append(spot.box)
	var base: Vector3 = spot.pos
	var yaw: float = spot.yaw
	var rv := Vector3(cos(yaw), 0, -sin(yaw))
	var lucky := r.randi() % 3
	var state := {"drawers": [], "lucky": null, "spawned": false, "key_node": null}
	for i in 3:
		var dp := base + rv * ((i - 1) * 0.98) + Vector3(0, 0.55, 0)
		var dr := Mech.SlideDrawer.new()
		game.add_child(dr)
		dr.setup(dp, yaw, i, Color("7d5232"))
		state.drawers.append(dr)
		if i == lucky:
			dr.has_key = true
			state.lucky = dr
			dr.pulled_open.connect(func(_d):
				if not state.spawned:
					state.spawned = true
					Yard.did("find hidden")
					var kpos := dp - Vector3(sin(yaw), 0, cos(yaw)) * 0.42 + Vector3(0, 0.16, 0)
					state.key_node = Items.key(game, kpos, {"name": "brass key", "color": "gold", "shine": false, "reach": 1.15, "then": func(_by): Items.give(kid, 1)})
			)
	pc.want_fn = func(hero: Node3D):
		if not state.spawned:
			var dr: Mech.SlideDrawer = state.lucky
			var d := hero.global_position.distance_to(dr.global_position)
			return {"what": "open bureau drawer %d" % rm.id, "verb": "open", "at": dr, "radius": 1.0, "press": "x" if d < 2.0 else ""}
		if is_instance_valid(state.key_node) and not state.key_node.done:
			return {"what": "take drawer key %d" % rm.id, "verb": "take", "at": state.key_node, "radius": 0.95}
		return {"what": "unlock drawer door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x" if hero.global_position.distance_to(pc.door.global_position) < 2.1 else ""}
	return pc


# 6. HINGED CUPBOARDS (key_cabinet)
static func _key_cabinet(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "key_cabinet"
	pc.goal_hint = "Open the cupboards to find the hidden key"
	var kid := "cab_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Check inside the cupboards"})
	var lucky := r.randi() % 3
	var state := {"lucky": null, "spawned": false, "key_node": null}
	var cols := [Color("7d5434"), Color("4f6a5c"), Color("5a526e")]
	for i in 3:
		var sp: Dictionary = rm.free_wall_spot(r, 1.3, 0.85, true)
		rm.occupied.append(sp.box)
		var cb := Mech.SwingCupboard.new()
		game.add_child(cb)
		cb.setup(sp.pos, sp.yaw, "cupboard", cols[i])
		if i == lucky:
			state.lucky = cb
			cb.opened_door.connect(func(_c):
				if not state.spawned:
					state.spawned = true
					Yard.did("find hidden")
					var fwd_c := Vector3(-sin(sp.yaw), 0, -cos(sp.yaw))
					state.key_node = Items.key(game, sp.pos + fwd_c * 0.52 + Vector3(0, 0.72, 0), {"name": "brass key", "color": "gold", "shine": false, "reach": 1.2, "then": func(_by): Items.give(kid, 1)})
			)
	pc.want_fn = func(hero: Node3D):
		if not state.spawned:
			var cb: Mech.SwingCupboard = state.lucky
			var d := hero.global_position.distance_to(cb.global_position)
			return {"what": "open cupboard %d" % rm.id, "verb": "open", "at": cb, "radius": 1.1, "press": "x" if d < 2.1 else ""}
		if is_instance_valid(state.key_node) and not state.key_node.done:
			return {"what": "take cupboard key %d" % rm.id, "verb": "take", "at": state.key_node, "radius": 0.95}
		return {"what": "unlock cupboard door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x" if hero.global_position.distance_to(pc.door.global_position) < 2.1 else ""}
	return pc


# 7. STEAL KEY FROM DOZING GUARD (sneak with ZL!)
static func _steal_key(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "steal_key"
	pc.goal_hint = "Crouch & sneak [ZL] to steal the key from the dozing guard"
	var kid := "sleep_key_%d" % rm.id
	pc.door = spawn_door(game, rm, "swing", {"key_needed": kid, "hint_locked": "Needs the guard's key"})
	var gp: Vector3 = rm.pt(r.randf_range(-0.45, 0.45), 0.2, 0.0, 1.8)
	rm.reserve(gp, 2.6, 2.6)
	var guard := Mech.DozingGuard.new()
	game.add_child(guard)
	guard.setup(gp, door_yaw(rm) + PI)
	var chair := Lib.make("armchair/armchair_low_poly_f01f4881", 1.0)
	chair.position = gp + Vector3(0, 0, 0.12).rotated(Vector3.UP, door_yaw(rm) + PI)
	chair.rotation.y = door_yaw(rm) + PI
	game.add_child(chair)
	var kp := gp + rm.right_vec() * 1.15
	var key := Items.key(game, kp, {"name": "guard's key", "color": "gold", "shine": false, "reach": 1.05, "then": func(_by):
		Items.give(kid, 1)
		Yard.did("steal")
		Yard.did("sneak")
		Mech._sound(game, "*SHHH!* Quietly stole the key!", Color(0.55, 1.0, 0.72), kp + Vector3(0, 0.6, 0))
	})
	var refs := {"key": key}
	pc.want_fn = func(hero: Node3D):
		if is_instance_valid(refs.key) and not refs.key.done:
			var near_g := hero.global_position.distance_to(gp) < 3.6
			return {"what": "steal sleeping guard key %d" % rm.id, "verb": "sneak", "at": refs.key, "radius": 0.9, "press": "zl" if near_g else ""}
		return {"what": "unlock guard door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x" if hero.global_position.distance_to(pc.door.global_position) < 2.1 else ""}
	return pc


# 8. SINGLE LEVER
static func _lever_single(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "lever_single"
	pc.goal_hint = "Find and pull the iron lever to open the door"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Controlled by a lever"})
	var sp: Dictionary = rm.free_wall_spot(r, 1.2, 0.9, true)
	rm.occupied.append(sp.box)
	var lev := Mech.ActionProp.new()
	game.add_child(lev)
	lev.setup(sp.pos, sp.yaw, "Pull iron lever", {"kind": "lever", "color": Color("e03c32")})
	lev.triggered.connect(func(_by):
		Yard.did("lever")
		pc.door.unlock("*CLANK!* Lever opened the gate!")
	)
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(lev.global_position)
		return {"what": "pull lever %d" % rm.id, "verb": "use", "at": lev, "radius": 1.0, "press": "x" if d < 2.0 else ""}
	return pc


# 9. TWO LEVERS IN THE RIGHT ORDER
static func _levers_order(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "levers_order"
	pc.goal_hint = "Pull the colored levers in the order shown on the wall plaque"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Pull levers in order"})
	var names := ["RED", "BLUE", "GOLD"]
	var cols := [Color("e63946"), Color("3a86ff"), Color("ffb703")]
	var n := 3
	var ord := range(n)
	if r.randf() < 0.5:
		ord.reverse()
	var seq_text := " -> ".join(ord.map(func(i): return names[i]))
	var plaque_pos: Vector3 = rm.exit_pos - rm.fwd() * 0.28 + rm.right_vec() * 1.9 + Vector3(0, 1.65, 0)
	_make_plaque(game, plaque_pos, door_yaw(rm), "LEVER ORDER", seq_text, Color("2a2016"))
	var state := {"levers": [], "step": 0}
	for i in n:
		var u := -0.62 + 1.24 * float(i) / float(maxi(1, n - 1))
		var lp: Vector3 = rm.pt(u, r.randf_range(-0.35, 0.25), 0.0, 1.5)
		rm.reserve(lp, 1.4, 1.4)
		var lev := Mech.ActionProp.new()
		game.add_child(lev)
		lev.setup(lp, door_yaw(rm), "Pull %s lever" % names[i], {"kind": "lever", "color": cols[i], "reusable": true, "sign": names[i]})
		var idx_cap := i
		lev.triggered.connect(func(_by):
			if pc.door.can_pass():
				return
			Yard.did("lever")
			if idx_cap == ord[state.step]:
				state.step += 1
				Mech._sound(game, "*CLICK!* %s lever locked (%d/%d)" % [names[idx_cap], state.step, n], cols[idx_cap], lp + Vector3(0, 1.2, 0))
				if state.step >= n:
					Yard.did("riddle")
					pc.door.unlock("*CLANK!* Lever sequence solved!")
			else:
				state.step = 0
				for lv in state.levers:
					lv.reset_off()
				Mech._sound(game, "*BUZZ!* Wrong order — levers reset!", Color(1.0, 0.4, 0.35), lp + Vector3(0, 1.2, 0))
		)
		state.levers.append(lev)
	pc.want_fn = func(hero: Node3D):
		var cur_i: int = ord[mini(state.step, n - 1)]
		var lv: Mech.ActionProp = state.levers[cur_i]
		var d := hero.global_position.distance_to(lv.global_position)
		return {
			"what": "lever order %d step %d" % [rm.id, state.step], "verb": "use", "at": lv, "radius": 1.0,
			"press": "x" if d < 2.0 else "",
			"far": func(): return hero.global_position.distance_to(lv.global_position) + 5.0 * float(n - state.step),
		}
	return pc


# 10. LEVER HELD BY A WEIGHT
static func _lever_weight(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "lever_weight"
	pc.goal_hint = "Carry the heavy iron weight onto the spring-loaded floor lever"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Needs weight on the lever pedal"})
	var pl_p: Vector3 = rm.pt(0.55, 0.35, 0.0, 1.6)
	var wt_p: Vector3 = rm.pt(-0.6, -0.35, 0.0, 1.6)
	rm.reserve(pl_p, 2.0, 2.0)
	rm.reserve(wt_p, 1.5, 1.5)
	var wid := "iron_wt_%d" % rm.id
	var plate := Mech.WeightPlate.new()
	game.add_child(plate)
	plate.setup(pl_p, {"wide": 1.25, "stays": true, "item_id": wid})
	plate.state_changed.connect(func(on):
		if on:
			pc.door.unlock("*CLANK!* Weight holds the lever down!")
	)
	var wt := Mech.CarryProp.new()
	game.add_child(wt)
	wt.setup(wt_p, wid, "iron weight", "rpg_tools_bits/anvil", 0.46, {"heavy": true, "weight_group": true, "sleep": true})
	var _ur := r
	pc.want_fn = func(hero: Node3D): return carry_want(hero, "weigh lever %d" % rm.id, wt, plate, wid)
	return pc


# 11. TIMED GATE (shuts again after some seconds!)
static func _timed_gate(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "timed_gate"
	var secs := lerpf(9.0, 6.2, Yard.hard)
	pc.goal_hint = "Hit the timer switch and sprint through the gate before it shuts"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Timed gate — press the switch!"})
	var sw_p: Vector3 = rm.pt(r.randf_range(-0.65, 0.65), -0.52, 0.0, 1.5)
	rm.reserve(sw_p, 1.5, 1.5)
	var sw := Mech.ActionProp.new()
	game.add_child(sw)
	sw.setup(sw_p, door_yaw(rm), "Open timed gate", {"kind": "button", "color": Color("ff922b"), "reusable": true, "sign": "%.0fs" % secs})
	var state := {"crossed": false}
	sw.triggered.connect(func(_by):
		pc.door.open_timed(secs)
	)
	pc.tick_fn = func(_d: float, hero: Node3D):
		if not state.crossed and is_instance_valid(hero):
			var past := (hero.global_position - rm.exit_pos).dot(rm.fwd())
			if past > 0.35:
				state.crossed = true
				Yard.did("in time")
				pc.door.unlock("*CLICK!* Made it through in time!")
	pc.extra_done = func(): return state.crossed
	pc.want_fn = func(hero: Node3D):
		if pc.door.can_pass():
			var beyond := rm.exit_pos + rm.fwd() * 1.35
			return {"what": "dash through timed gate %d" % rm.id, "verb": "run", "at": beyond, "radius": 0.9, "press": "r"}
		var d := hero.global_position.distance_to(sw.global_position)
		return {"what": "press timed switch %d" % rm.id, "verb": "use", "at": sw, "radius": 1.0, "press": "x" if d < 2.0 else ""}
	return pc


# 12. WHEEL TO TURN FOR AS LONG AS IT TAKES
static func _turn_wheel(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "turn_wheel"
	pc.goal_hint = "Hold [X] to crank the bronze wheel until the gate latches open"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Crank the heavy wheel"})
	var sp: Dictionary = rm.free_wall_spot(r, 1.4, 1.0, true)
	rm.occupied.append(sp.box)
	var wh := Mech.HoldWheel.new()
	game.add_child(wh)
	wh.setup(sp.pos, sp.yaw, "Turn gate wheel", lerpf(3.6, 4.6, Yard.hard), false)
	wh.progressed.connect(func(f): pc.door.set_fraction(f))
	wh.completed.connect(func(): pc.door.unlock("*CLUNK!* Gate ratcheted open!"))
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(wh.global_position)
		return {
			"what": "crank wheel %d" % rm.id, "verb": "use", "at": wh, "radius": 1.0,
			"press": "x" if d < 2.0 else "",
			"far": func(): return hero.global_position.distance_to(wh.global_position) + (1.0 - wh.progress) * 8.0,
		}
	return pc


# 13. HAZARD SHUTOFF (steam jets / floor spikes guarding exit + shutoff valve)
static func _hazard_shutoff(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "hazard_shutoff"
	pc.goal_hint = "Dodge the steam hazard and throw the red shutoff switch"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Shut off the hazard valve"})
	var haz_pos: Vector3 = rm.exit_pos - rm.fwd() * 2.5
	rm.reserve(haz_pos, 3.0, 2.2)
	var spikes := Items.spikes(game, haz_pos, {"size": Vector2(2.6, 1.8), "on": 1.4, "off": 1.6, "hurts": 0.28 + Yard.hard * 0.14})
	var side := -1.0 if r.randf() < 0.5 else 1.0
	var sw_p: Vector3 = rm.pt(side * 0.65, 0.0, 0.0, 1.5)
	rm.reserve(sw_p, 1.5, 1.5)
	var sw := Mech.ActionProp.new()
	game.add_child(sw)
	sw.setup(sw_p, door_yaw(rm), "Throw safety shutoff", {"kind": "lever", "color": Color("e03c32"), "sign": "SHUTOFF"})
	sw.triggered.connect(func(_by):
		Yard.did("lever")
		if is_instance_valid(spikes):
			spikes.switch(false)
		pc.door.unlock("*HISSSS!* Hazard disabled & gate unlocked!")
	)
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(sw.global_position)
		return {"what": "shutoff hazard %d" % rm.id, "verb": "use", "at": sw, "radius": 1.0, "press": "x" if d < 2.0 else ""}
	return pc


# 14. PLATE THAT WANTS A CRATE PUSHED ON IT
static func _plate_crate(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "plate_crate"
	pc.goal_hint = "Push the wooden crate onto the floor pressure plate"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Push crate onto plate"})
	var pl_p: Vector3 = rm.pt(0.45, 0.35, 0.0, 1.7)
	var cr_p: Vector3 = rm.pt(-0.35, -0.25, 0.0, 1.7)
	rm.reserve(pl_p, 2.2, 2.2)
	rm.reserve(cr_p, 2.0, 2.0)
	var plate := Mech.WeightPlate.new()
	game.add_child(plate)
	plate.setup(pl_p, {"wide": 1.5, "stays": true})
	plate.state_changed.connect(func(on):
		if on:
			pc.door.unlock("*CLUNK!* Crate weighted the plate!")
	)
	var crate := Mech.PullCrate.new()
	game.add_child(crate)
	crate.setup(cr_p, 0.95, Color("a8713d"), "wood")
	crate.target_plate = plate
	pc.want_fn = func(hero: Node3D): return _crate_want(hero, crate, plate, "push crate %d" % rm.id)
	return pc


static func _crate_want(hero: Node3D, crate: Mech.PullCrate, plate: Node3D, what_name: String) -> Dictionary:
	var c_to_p := plate.global_position - crate.global_position
	var c_dist := Vector2(c_to_p.x, c_to_p.z).length()
	if crate.grabbed_by == hero:
		var dest := plate.global_position + Vector3(c_to_p.x, 0, c_to_p.z).normalized() * 0.9
		return {
			"what": what_name, "verb": "push", "at": dest, "radius": 0.4,
			"far": func(): return 2.2 * Vector2(plate.global_position.x - crate.global_position.x, plate.global_position.z - crate.global_position.z).length(),
		}
	var d_h := hero.global_position.distance_to(crate.global_position)
	return {
		"what": what_name, "verb": "push", "at": crate, "radius": 1.0,
		"press": "x" if d_h < 1.85 else "",
		"far": func():
			var cd := Vector2(plate.global_position.x - crate.global_position.x, plate.global_position.z - crate.global_position.z).length()
			if crate.grabbed_by == hero:
				return 2.2 * cd
			return 2.2 * cd + hero.global_position.distance_to(crate.global_position) + 1.5,
	}


# 15. CRATE PULLED ROUND A CORNER FIRST
static func _crate_corner(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "crate_corner"
	pc.goal_hint = "Grab [X] and pull the crate round the corner wall onto the plate"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Pull crate from the alcove onto the plate"})
	# Build an interior corner divider wall creating a side nook!
	var mid: Vector3 = rm.center()
	var rv: Vector3 = rm.right_vec()
	var f: Vector3 = rm.fwd()
	var wall_a := mid - rv * 0.6 - f * 2.2
	var wall_b := mid - rv * 0.6 + f * 1.4
	place.wall(wall_a, wall_b, 2.6, 0.35, {"right": "wood *#6c4a30", "left": "wood *#6c4a30", "trim": "wood *#483020", "top": true})
	rm.reserve(wall_a.lerp(wall_b, 0.5), 1.4, 4.2)

	var cr_p := mid - rv * 2.4 + f * 0.2
	var corner_wp := mid - rv * 2.2 - f * 3.1
	var corner_clear := mid + rv * 1.4 - f * 3.1
	var pl_p := mid + rv * 2.1 + f * 1.2
	rm.reserve(cr_p, 2.2, 2.2)
	rm.reserve(corner_wp, 2.2, 2.2)
	rm.reserve(corner_clear, 2.2, 2.2)
	rm.reserve(pl_p, 2.2, 2.2)

	var plate := Mech.WeightPlate.new()
	game.add_child(plate)
	plate.setup(pl_p, {"wide": 1.65, "stays": true})
	plate.state_changed.connect(func(on):
		if on:
			pc.door.unlock("*CLUNK!* Pulled the crate onto the plate!")
	)
	var crate := Mech.PullCrate.new()
	game.add_child(crate)
	crate.setup(cr_p, 0.86, Color("8a5a34"), "wood")
	crate.target_plate = plate

	# Spots around the divider wall so teacher navigates cleanly!
	var s_nook := "r%d_nook" % rm.id
	var s_turn := "r%d_turn" % rm.id
	var s_clear := "r%d_clear" % rm.id
	place.spot(s_nook, cr_p - f * 1.2, 1.2)
	place.spot(s_turn, corner_wp, 1.3)
	place.spot(s_clear, corner_clear, 1.3)
	place.road(rm.spot_entry, s_turn, "walk")
	place.road(s_turn, s_nook, "walk")
	place.road(s_turn, s_clear, "walk")
	place.road(s_clear, rm.spot_center, "walk")

	pc.want_fn = func(hero: Node3D):
		var c_rv := (crate.global_position - mid).dot(rv)
		var c_f := (crate.global_position - mid).dot(f)
		# Stage 1: pull crate out of nook to behind divider wall (c_f < -2.6)
		if c_rv < 0.2 and c_f > -2.55:
			if crate.grabbed_by == hero:
				return {
					"what": "pull crate round corner %d" % rm.id, "verb": "pull", "at": corner_wp - f * 0.9, "radius": 0.5,
					"far": func(): return 2.2 * crate.global_position.distance_to(corner_wp) + 12.0,
				}
			var dh := hero.global_position.distance_to(crate.global_position)
			return {
				"what": "pull crate round corner %d" % rm.id, "verb": "pull", "at": crate, "radius": 1.0,
				"press": "x" if dh < 1.95 else "",
				"far": func(): return 2.2 * crate.global_position.distance_to(corner_wp) + hero.global_position.distance_to(crate.global_position) + 13.5,
			}
		# Stage 2: pull crate sideways clear of the divider wall to right side (c_rv >= 0.3)
		if c_rv < 0.35:
			if crate.grabbed_by == hero:
				return {
					"what": "clear corner wall %d" % rm.id, "verb": "pull", "at": corner_clear + rv * 0.9, "radius": 0.5,
					"far": func(): return 2.2 * crate.global_position.distance_to(corner_clear) + 6.0,
				}
			var dh := hero.global_position.distance_to(crate.global_position)
			return {
				"what": "clear corner wall %d" % rm.id, "verb": "pull", "at": crate, "radius": 1.0,
				"press": "x" if dh < 1.95 else "",
				"far": func(): return 2.2 * crate.global_position.distance_to(corner_clear) + hero.global_position.distance_to(crate.global_position) + 7.5,
			}
		return _crate_want(hero, crate, plate, "push crate to plate %d" % rm.id)
	return pc


# 16. TWO PLATES: CRATE ON ONE + STAND ON THE OTHER
static func _plate_pair(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "plate_pair"
	pc.goal_hint = "Push the crate onto one plate, then step onto the second plate"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Hold both floor plates down"})
	var p1_pos: Vector3 = rm.pt(-0.55, 0.25, 0.0, 1.7)
	var p2_pos: Vector3 = rm.pt(0.55, 0.25, 0.0, 1.7)
	var cr_pos: Vector3 = rm.pt(-0.2, -0.45, 0.0, 1.7)
	rm.reserve(p1_pos, 2.0, 2.0)
	rm.reserve(p2_pos, 2.0, 2.0)
	rm.reserve(cr_pos, 1.8, 1.8)
	var p1 := Mech.WeightPlate.new()
	var p2 := Mech.WeightPlate.new()
	game.add_child(p1)
	game.add_child(p2)
	p1.setup(p1_pos, {"wide": 1.45, "stays": true})
	p2.setup(p2_pos, {"wide": 1.45, "stays": false, "player": true})
	var check := func(_on):
		if p1.is_down and p2.is_down:
			pc.door.unlock("*CLANK!* Both plates triggered!")
	p1.state_changed.connect(check)
	p2.state_changed.connect(check)
	var crate := Mech.PullCrate.new()
	game.add_child(crate)
	crate.setup(cr_pos, 0.92, Color("9a6538"), "wood")
	crate.target_plate = p1
	pc.want_fn = func(hero: Node3D):
		if not p1.is_down:
			return _crate_want(hero, crate, p1, "crate on plate A %d" % rm.id)
		return {"what": "stand on plate B %d" % rm.id, "verb": "step", "at": p2, "radius": 0.6}
	return pc


# 17. BALANCE SCALE (carry 3 iron weights onto the right pan!)
static func _balance_scale(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "balance_scale"
	pc.goal_hint = "Place three iron weights onto the balance scale to level it"
	pc.door = spawn_door(game, rm, "swing", {"hint_locked": "Balance the brass scale"})
	var sc_p: Vector3 = rm.pt(0.0, 0.45, 0.0, 1.8)
	rm.reserve(sc_p, 2.8, 2.0)
	var scale := Mech.BalanceScale.new()
	game.add_child(scale)
	scale.setup(sc_p, door_yaw(rm), 3.0)
	scale.balanced.connect(func(): pc.door.unlock("*CHIME!* Balance scale unlocked the door!"))
	var wts: Array = []
	var w_coords := [Vector2(-0.68, -0.42), Vector2(0.68, -0.42), Vector2(-0.62, 0.25)]
	for i in 3:
		var wp: Vector3 = rm.pt(w_coords[i].x, w_coords[i].y, 0.0, 1.6)
		rm.reserve(wp, 1.2, 1.2)
		var wt := Mech.CarryProp.new()
		game.add_child(wt)
		wt.setup(wp, "scale_weight", "iron weight", "rpg_tools_bits/anvil", 0.36, {"sleep": true})
		wts.append(wt)
	pc.want_fn = func(hero: Node3D):
		var step_i := int(scale.cur_weight)
		for wt in wts:
			if is_instance_valid(wt) and wt.is_in_group("carry"):
				return carry_want(hero, "weigh scale %d (%d)" % [rm.id, step_i], wt, scale, "scale_weight")
		return {"what": "finish scale %d" % rm.id, "verb": "use", "at": scale, "radius": 1.2, "press": "x"}
	return pc


# 18. ROLL A BALL DOWN A CHUTE INTO A SOCKET
static func _roll_ball(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "roll_ball"
	pc.goal_hint = "Push the heavy brass ball down the ramp into the floor dish"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Roll the ball into the socket"})
	var rv: Vector3 = rm.right_vec()
	var mid: Vector3 = rm.center()
	var start_p := mid - rv * 3.0
	var dish_p := mid + rv * 2.8
	rm.reserve(mid, 7.2, 2.4)
	# Gentle wooden ramp sloping down toward dish_p!
	place.box(start_p, Vector3(1.6, 0.65, 1.6), "wood *#7a5436")
	place.stairs(dish_p - rv * 0.9, start_p + rv * 0.8 + Vector3(0, 0.65, 0), 1.4, "wood *#8c623d")
	var dish := Mech.WeightPlate.new()
	game.add_child(dish)
	dish.setup(dish_p, {"wide": 1.35, "stays": true})
	dish.state_changed.connect(func(on):
		if on:
			Yard.did("roll a ball")
			pc.door.unlock("*CLUNK!* Brass ball dropped into the dish!")
	)
	var ball := RigidBody3D.new()
	ball.position = start_p + Vector3(0, 1.05, 0)
	ball.mass = 12.0
	ball.collision_layer = 8
	ball.collision_mask = 1 | 2 | 4 | 8
	ball.add_to_group("weight")
	ball.add_to_group("use")
	ball.add_to_group("usable")
	ball.set_meta("kilos", 120.0)
	var bm := Make.new()
	bm.color = Color("d8a832")
	bm.ball("gold", Vector3.ZERO, 0.38, 1.0, 14)
	ball.add_child(bm.node())
	var cs := CollisionShape3D.new()
	var sp := SphereShape3D.new()
	sp.radius = 0.38
	cs.shape = sp
	ball.add_child(cs)
	game.add_child(ball)
	Yard.thing(ball, "heavy brass ball", {"use": true, "size": Vector3(0.76, 0.76, 0.76)})
	# Give the ball a tiny helper script? No, we nudge it in tick when pushed or pressed with X!
	var nudged := {"done": false}
	pc.tick_fn = func(_d: float, hero: Node3D):
		if dish.is_down or not is_instance_valid(ball) or not is_instance_valid(hero):
			return
		var to_b := ball.global_position - hero.global_position
		if to_b.length() < 1.35:
			var roll_dir := Vector3(dish_p.x - ball.global_position.x, 0, dish_p.z - ball.global_position.z).normalized()
			if Input.is_action_just_pressed("x") or to_b.length() < 0.95:
				ball.sleeping = false
				ball.apply_central_impulse(roll_dir * 42.0)
				if not nudged.done:
					nudged.done = true
					Yard.did("roll a ball")
					Mech._sound(game, "*RUMBLE!* Rolling the brass ball!", Color(1.0, 0.88, 0.42), ball.global_position)
		if ball.global_position.distance_to(dish_p) < 1.1:
			dish.trigger_weighted()
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(ball.global_position)
		return {
			"what": "roll ball %d" % rm.id, "verb": "push", "at": ball, "radius": 0.9,
			"press": "x" if d < 1.55 else "",
			"far": func(): return hero.global_position.distance_to(ball.global_position) + 2.0 * ball.global_position.distance_to(dish_p),
		}
	return pc


# 19. STACK CRATES TO CLIMB TO UPPER LOFT LEVER (stack_climb)
static func _stack_climb(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "stack_climb"
	pc.goal_hint = "Push the crate to the loft steps, climb onto the balcony, and pull the latch"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Unlocked from the upper loft"})
	var f: Vector3 = rm.fwd()
	var rv: Vector3 = rm.right_vec()
	var loft_y: float = rm.y + rm.loft_h
	var gap_p: Vector3 = rm.exit_pos - f * 3.0 + rv * -1.8
	# Fixed first step crate (0.85 m) + pushable second crate (1.30 m) sliding straight sideways into slot!
	var slot_p := gap_p - f * 0.35
	var step1_p := slot_p - f * 1.75
	place.box(step1_p, Vector3(1.5, 0.85, 1.25), "wood *#7d5434")
	var slot_plate := Mech.WeightPlate.new()
	game.add_child(slot_plate)
	slot_plate.setup(slot_p, {"wide": 1.4, "stays": true})
	var cr_start: Vector3 = slot_p + rv * 3.0
	rm.reserve(step1_p, 2.4, 2.4)
	rm.reserve(slot_p, 2.6, 2.6)
	rm.reserve(cr_start, 2.6, 2.6)
	rm.reserve(cr_start.lerp(slot_p, 0.5), 3.4, 2.6)
	var crate := Mech.PullCrate.new()
	game.add_child(crate)
	crate.setup(cr_start, 1.30, Color("9a6538"), "wood")
	crate.target_plate = slot_plate
	slot_plate.state_changed.connect(func(on):
		if on:
			Yard.did("stack")
			Mech._sound(game, "*THUD!* Crate stacked — climb to the loft!", Color(0.65, 1.0, 0.65), slot_p + Vector3(0, 1.2, 0))
	)
	# Loft latch lever up on the balcony!
	var lev_p: Vector3 = rm.exit_pos - f * 1.2 + rv * 1.4 + Vector3(0, rm.loft_h, 0)
	var lev := Mech.ActionProp.new()
	game.add_child(lev)
	lev.setup(lev_p, door_yaw(rm), "Pull loft release", {"kind": "lever", "color": Color("40d860"), "sign": "DOOR"})
	lev.triggered.connect(func(_by):
		Yard.did("lever")
		pc.door.unlock("*CLANK!* Loft latch opened the door below!")
	)
	# Spots up the stacked crates to the loft!
	var s1 := "r%d_sc1" % rm.id
	var s2 := "r%d_sc2" % rm.id
	var s3 := "r%d_loft" % rm.id
	place.spot(s1, step1_p + Vector3(0, 0.85, 0), 0.9)
	place.spot(s2, slot_p + Vector3(0, 1.30, 0), 0.9)
	place.spot(s3, Vector3(gap_p.x, loft_y, gap_p.z) + f * 1.2, 1.2)
	place.road(rm.spot_center, s1, "jump")
	place.road(s1, s2, "jump", func(): return slot_plate.is_down)
	place.road(s2, s3, "jump", func(): return slot_plate.is_down)
	place.road(s3, rm.spot_center, "drop", Callable(), false)
	pc.want_fn = func(hero: Node3D):
		if not slot_plate.is_down:
			return _crate_want(hero, crate, slot_plate, "stack crate %d" % rm.id)
		var d := hero.global_position.distance_to(lev.global_position)
		return {"what": "pull loft lever %d" % rm.id, "verb": "use", "at": lev, "radius": 1.0, "press": "x" if d < 2.0 else ""}
	return pc


# 20. CODE READ FROM A PICTURE (3 brass dials + large framed painting showing code!)
static func _code_picture(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "code_picture"
	pc.goal_hint = "Read the 3-digit number painted in the picture, then set the door dials"
	pc.door = spawn_door(game, rm, "swing", {"hint_locked": "Set the 3 brass dials"})
	var code := [1 + r.randi() % 5, 1 + r.randi() % 5, 1 + r.randi() % 5]
	var code_str := "%d  %d  %d" % [code[0], code[1], code[2]]
	# Large ornate painted picture on a side wall!
	var sp: Dictionary = rm.free_wall_spot(r, 2.2, 0.5, true)
	rm.occupied.append(sp.box)
	var pic := _make_plaque(game, sp.pos + Vector3(0, 1.7, 0), sp.yaw, "NO. PAINTING", code_str, Color("8a221c"))
	return _setup_dial_puzzle(game, pc, rm, pic, code, ["1", "2", "3", "4", "5"], ["I", "II", "III"])


static func _setup_dial_puzzle(game: Node3D, pc: PuzzleCtrl, rm: House.RoomSpec, clue_node: Node3D, targets: Array, vals: Array, labels: Array) -> PuzzleCtrl:
	var dials: Array = []
	var state := {"seen": false}
	var base := rm.exit_pos - rm.fwd() * 0.45 + rm.right_vec() * 1.55
	var yaw := door_yaw(rm)
	for i in targets.size():
		var dp := base + rm.right_vec() * (float(i) * 0.58)
		var dl := Mech.DialWheel.new()
		game.add_child(dl)
		var dial_vals: Array = vals[i] if (vals.size() > 0 and vals[0] is Array) else vals
		var ti := dial_vals.find(str(targets[i]))
		if ti < 0:
			ti = int(targets[i]) % dial_vals.size()
		dl.setup(dp, yaw, dial_vals, ti, labels[i])
		dl.turned.connect(func(_d):
			if dials.all(func(x): return x.is_right()):
				Yard.did("code")
				Yard.did("riddle")
				pc.door.unlock("*CLICK!* Combination code accepted!")
		)
		dials.append(dl)
	pc.tick_fn = func(_d: float, hero: Node3D):
		if not state.seen and is_instance_valid(hero) and is_instance_valid(clue_node):
			if hero.global_position.distance_to(clue_node.global_position) < 3.4:
				state.seen = true
	pc.want_fn = func(hero: Node3D):
		if not state.seen and is_instance_valid(clue_node):
			return {"what": "inspect clue %d" % rm.id, "verb": "read", "at": clue_node, "radius": 2.4}
		for di in dials.size():
			var dl: Mech.DialWheel = dials[di]
			if not dl.is_right():
				var d := hero.global_position.distance_to(dl.global_position)
				return {
					"what": "dial %d lock %d" % [di, rm.id], "verb": "use", "at": dl, "radius": 0.95,
					"press": "x" if d < 1.95 else "",
					"far": func():
						var rem := 0
						for x in dials:
							rem += x.steps_left()
						return hero.global_position.distance_to(dl.global_position) + 1.8 * float(rem),
				}
		return {"what": "open code door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x"}
	return pc


# 21. CODE READ FROM THE CLOCK
static func _code_clock(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "code_clock"
	pc.goal_hint = "Check the time on the grandfather clock and set the door dials"
	pc.door = spawn_door(game, rm, "swing", {"hint_locked": "Set the clock time on the dials"})
	var hr: int = [2, 3, 4, 5, 6, 7, 8, 9][r.randi() % 8]
	var mn: String = ["00", "15", "30", "45"][r.randi() % 4]
	var sp: Dictionary = rm.free_wall_spot(r, 1.4, 0.9, true)
	rm.occupied.append(sp.box)
	var clk := Node3D.new()
	clk.position = sp.pos
	clk.rotation.y = sp.yaw
	game.add_child(clk)
	var cm := Make.new()
	cm.color = Color("5a3820")
	cm.box("wood", Vector3(0, 0.9, 0), Vector3(0.68, 1.8, 0.42), 0.03)
	clk.add_child(cm.node())
	var dial_face := Lib.make("clock/clock_f306098d", 0.65)
	dial_face.position = Vector3(0, 1.65, -0.18)
	clk.add_child(dial_face)
	Mech._make_label(clk, "%02d:%s" % [hr, mn], Vector3(0, 1.25, -0.24), 0.28, Color(1.0, 0.95, 0.62), PI)
	return _setup_dial_puzzle(game, pc, rm, clk, [str(hr), mn], [["2", "3", "4", "5", "6", "7", "8", "9"], ["00", "15", "30", "45"]], ["HR", "MIN"])


# 22. CODE READ FROM THE NUMBER OF STATUES
static func _code_statues(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "code_statues"
	pc.goal_hint = "Count the statues in the room and dial the count on the door lock"
	pc.door = spawn_door(game, rm, "swing", {"hint_locked": "Dial the number of statues"})
	var count := 2 + (r.randi() % 4)  # 2..5 statues
	var models := ["modular_dungeon/statue_horse", "statue/statue_1eda4781", "ultimatemodularscifi/props_statue"]
	var first_statue: Node3D = null
	for i in count:
		var sp: Dictionary = rm.free_wall_spot(r, 1.3, 1.1, true)
		rm.occupied.append(sp.box)
		var st := Lib.make(models[i % models.size()], 1.9)
		st.position = sp.pos
		st.rotation.y = sp.yaw
		var sb := Lib.solid(st, "box")
		game.add_child(sb)
		if first_statue == null:
			first_statue = sb
	_make_plaque(game, rm.exit_pos - rm.fwd() * 0.28 - rm.right_vec() * 1.8 + Vector3(0, 1.65, 0), door_yaw(rm), "COUNT", "STATUES = ?", Color("3c2818"))
	return _setup_dial_puzzle(game, pc, rm, first_statue, [str(count)], ["2", "3", "4", "5", "6"], ["COUNT"])


# 23. PHONE THAT RINGS AND TELLS
static func _ringing_phone(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "ringing_phone"
	pc.goal_hint = "Answer the ringing telephone to hear the door code"
	pc.door = spawn_door(game, rm, "swing", {"hint_locked": "Answer the ringing phone"})
	var code := [1 + r.randi() % 5, 1 + r.randi() % 5]
	var desk_p: Vector3 = rm.pt(r.randf_range(-0.6, 0.6), r.randf_range(-0.35, 0.25), 0.0, 1.6)
	rm.reserve(desk_p, 1.8, 1.4)
	var desk := Lib.make("desk/simple_desk_free_958136ef", 0.76)
	desk.position = desk_p
	game.add_child(Lib.solid(desk, "box"))
	var phone := Mech.ActionProp.new()
	game.add_child(phone)
	phone.setup(desk_p + Vector3(0, 0.78, 0), door_yaw(rm), "Answer ringing phone", {"kind": "model", "model": "telephone/phone_eb42c07e", "tall": 0.34, "rings": true, "reusable": true, "solid": false})
	var state := {"answered": false}
	var dials: Array = []
	var base := rm.exit_pos - rm.fwd() * 0.45 + rm.right_vec() * 1.55
	for i in 2:
		var dl := Mech.DialWheel.new()
		game.add_child(dl)
		dl.setup(base + rm.right_vec() * (float(i) * 0.6), door_yaw(rm), ["1", "2", "3", "4", "5"], code[i] - 1, ["A", "B"][i])
		dl.turned.connect(func(_d):
			if dials.all(func(x): return x.is_right()):
				Yard.did("code")
				pc.door.unlock("*CLICK!* Phone code opened the door!")
		)
		dials.append(dl)
	phone.triggered.connect(func(_by):
		state.answered = true
		Yard.did("talk")
		Mech._sound(game, "VOICE ON PHONE: \"Set the dials to %d - %d!\"" % [code[0], code[1]], Color(0.65, 0.96, 1.0), phone.global_position + Vector3(0, 0.5, 0))
	)
	pc.want_fn = func(hero: Node3D):
		if not state.answered:
			var d := hero.global_position.distance_to(phone.global_position)
			return {"what": "answer phone %d" % rm.id, "verb": "talk", "at": phone, "radius": 1.1, "press": "x" if d < 2.1 else ""}
		for di in dials.size():
			var dl: Mech.DialWheel = dials[di]
			if not dl.is_right():
				var d := hero.global_position.distance_to(dl.global_position)
				return {
					"what": "dial phone code %d %d" % [rm.id, di], "verb": "use", "at": dl, "radius": 0.95,
					"press": "x" if d < 1.95 else "",
					"far": func():
						var rem := 0
						for x in dials:
							rem += x.steps_left()
						return hero.global_position.distance_to(dl.global_position) + 1.8 * float(rem),
				}
		return {"what": "open phone door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x"}
	return pc


# 24. FUSE FROM THE ROOM BEFORE (cross-room memory & backtracking!)
static func _fuse_prev_room(game: Node3D, rm: House.RoomSpec, rooms: Array, _r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "fuse_prev_room"
	pc.goal_hint = "Go back to the previous room to fetch the spare copper fuse!"
	pc.door = spawn_door(game, rm, "bars", {"hint_locked": "Fuse box is empty — check the previous room!"})
	var fid := "spare_fuse_%d" % rm.id
	var box_p := rm.exit_pos - rm.fwd() * 0.45 + rm.right_vec() * 1.65
	var sock := Mech.ItemSocket.new()
	game.add_child(sock)
	sock.setup(box_p, door_yaw(rm), fid, "FUSE BOX", Color("ff6b35"), "socket")
	sock.filled.connect(func(_s, _i):
		Yard.did("come back with it")
		pc.door.unlock("*BZZT! CLICK!* Spare fuse restored power!")
	)
	# Place the spare copper fuse visibly in the PREVIOUS flat room (or same floor previous room!)
	var prev_rm = rooms[maxi(0, rm.id - 1)]
	if prev_rm.sunken > 0.0 and rm.id >= 2:
		prev_rm = rooms[rm.id - 2]
	var fuse_p: Vector3 = prev_rm.pt(0.55, 0.25, 0.0, 1.5)
	if prev_rm.sunken > 0.0:
		fuse_p = prev_rm.entry_pos + Vector3(prev_rm.entry_dir.x, 0, prev_rm.entry_dir.y) * 1.8 + prev_rm.right_vec() * 1.4
	prev_rm.reserve(fuse_p, 1.4, 1.4)
	# Small copper shelf pedestal so the player notices the spare fuse earlier!
	var shelf := Lib.make("fantasy_props_megakit/cabinet", 0.72)
	shelf.position = fuse_p
	game.add_child(Lib.solid(shelf, "box"))
	Mech._make_label(game, "SPARE FUSE", fuse_p + Vector3(0, 1.25, 0), 0.16, Color(1.0, 0.85, 0.45), 0.0, true)
	var fuse := Mech.CarryProp.new()
	game.add_child(fuse)
	fuse.setup(fuse_p + Vector3(0, 0.78, 0), fid, "spare copper fuse", "survival/battery_big", 0.36, {"sleep": true, "tint": Color("e07b39")})
	pc.want_fn = func(hero: Node3D): return carry_want(hero, "fetch spare fuse %d" % rm.id, fuse, sock, fid)
	return pc


# 25. PIANO / COLORED CHIMES IN ORDER
static func _music_chimes(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PuzzleCtrl:
	var pc := PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "music_chimes"
	pc.goal_hint = "Play the 3 colored chimes in the order shown on the music sheet"
	pc.door = spawn_door(game, rm, "swing", {"hint_locked": "Play the 3-note chime melody"})
	var names := ["GOLD", "BLUE", "RED"]
	var cols := [Color("ffd166"), Color("4cc9f0"), Color("ef476f")]
	var ord := [0, 1, 2]
	for i in range(2, 0, -1):
		var j := r.randi() % (i + 1)
		var t = ord[i]
		ord[i] = ord[j]
		ord[j] = t
	var sheet_txt := " - ".join(ord.map(func(i): return names[i]))
	var sheet_p := rm.exit_pos - rm.fwd() * 0.28 + rm.right_vec() * 1.85 + Vector3(0, 1.65, 0)
	_make_plaque(game, sheet_p, door_yaw(rm), "MELODY", sheet_txt, Color("3c2416"))
	var state := {"step": 0, "chimes": []}
	for i in 3:
		var cp: Vector3 = rm.pt(-0.5 + 0.5 * float(i), 0.1, 0.0, 1.5)
		rm.reserve(cp, 1.2, 1.2)
		var ch := Mech.ActionProp.new()
		game.add_child(ch)
		ch.setup(cp, door_yaw(rm), "Ring %s chime" % names[i], {"kind": "chime", "color": cols[i], "reusable": true, "hit_triggers": true, "sign": names[i]})
		var ci := i
		ch.triggered.connect(func(_by):
			if pc.door.can_pass():
				return
			if ci == ord[state.step]:
				state.step += 1
				Mech._sound(game, "♪ *DONG!* %s (%d/3)" % [names[ci], state.step], cols[ci], cp + Vector3(0, 1.2, 0))
				if state.step >= 3:
					Yard.did("riddle")
					pc.door.unlock("♫ *HARMONY!* Door unbolted!")
			else:
				state.step = 0
				Mech._sound(game, "*CLANG!* Wrong note — start over!", Color(1.0, 0.45, 0.4), cp + Vector3(0, 1.2, 0))
		)
		state.chimes.append(ch)
	pc.want_fn = func(hero: Node3D):
		var tgt: Mech.ActionProp = state.chimes[ord[mini(state.step, 2)]]
		var d := hero.global_position.distance_to(tgt.global_position)
		return {
			"what": "ring chime %d %d" % [rm.id, state.step], "verb": "use", "at": tgt, "radius": 1.0,
			"press": "x" if d < 2.0 else "",
			"far": func(): return hero.global_position.distance_to(tgt.global_position) + 4.5 * float(3 - state.step),
		}
	return pc
