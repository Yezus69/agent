extends RefCounted
## Families E, F, G, H (Locks 26..48 of 48) + Secret Hidden Second Ways for Hundred Doors.

const Mech := preload("res://play/hundred_doors/mechanisms.gd")
const House := preload("res://play/hundred_doors/house.gd")
const PA := preload("res://play/hundred_doors/puzzles_a.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")

const LOCKS_B := [
	# Family E: Electricity, Plumbing, Water & Machines (7)
	"battery_socket", "cable_plug", "valve_water", "boat_basin", "mirror_light", "crane_steer", "repair_gear",
	# Family F: Secret Passages, Structural Tricks & Vertical Lifts (6)
	"lift_call", "lift_counterweight", "secret_bookcase", "walk_painting", "weak_floor", "ladder_hatch",
	# Family G: Living Creatures, People & Stealth (4)
	"npc_fetch", "dog_sausage", "guard_patrol", "cut_rope",
	# Family H: Household / Kitchen Skills & Tactile Mastery (6)
	"cook_stove", "sort_bins", "pour_fire", "light_braziers", "throw_target", "machine_cycle",
]


static func _blind() -> bool:
	return DisplayServer.get_name() == "headless"


static func build_lock(game: Node3D, place, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	match rm.lock_kind:
		"battery_socket": return _battery_socket(game, rm, r)
		"cable_plug": return _cable_plug(game, rm, r)
		"valve_water": return _valve_water(game, place, rm, r)
		"boat_basin": return _boat_basin(game, place, rm, r)
		"mirror_light": return _mirror_light(game, rm, r)
		"crane_steer": return _crane_steer(game, rm, r)
		"repair_gear": return _repair_gear(game, rm, r)
		"lift_call": return _lift_call(game, place, rm, r)
		"lift_counterweight": return _lift_counterweight(game, place, rm, r)
		"secret_bookcase": return _secret_bookcase(game, rm, r)
		"walk_painting": return _walk_painting(game, rm, r)
		"weak_floor": return _weak_floor(game, place, rm, r)
		"ladder_hatch": return _ladder_hatch(game, place, rm, r)
		"npc_fetch": return _npc_fetch(game, rm, r)
		"dog_sausage": return _dog_sausage(game, rm, r)
		"guard_patrol": return _guard_patrol(game, rm, r)
		"cut_rope": return _cut_rope(game, place, rm, r)
		"cook_stove": return _cook_stove(game, rm, r)
		"sort_bins": return _sort_bins(game, rm, r)
		"pour_fire": return _pour_fire(game, rm, r)
		"light_braziers": return _light_braziers(game, rm, r)
		"throw_target": return _throw_target(game, rm, r)
		"machine_cycle": return _machine_cycle(game, rm, r)
	return null


# =================================================================================================
# HIDDEN SECOND WAYS WITH REWARDS (placed in 3-4 rooms per life!)
# =================================================================================================
static func build_hidden_way(game: Node3D, place, rm: House.RoomSpec, r: RandomNumberGenerator) -> void:
	if not rm.has_hidden:
		return
	var d := Vector3(rm.hidden_dir.x, 0, rm.hidden_dir.y)
	var yaw := atan2(-d.x, -d.z)
	# Secret hinged panel / portrait covering the hidden alcove entrance!
	var panel := Mech.HouseDoor.new()
	game.add_child(panel)
	panel.setup(rm.hidden_pos + d * 0.08, yaw, "swing", {"wide": 1.35, "high": 2.1, "locked": false, "hint_locked": "Loose wall panel", "label": "secret panel"})
	panel.opened.connect(func():
		Yard.did("hidden way")
		Yard.did("find hidden")
	)
	var relic_pos: Vector3 = rm.hidden_pos + d * 1.8 + Vector3(0, 0.2, 0)
	Items.gem(game, relic_pos, {"color": "gold", "name": "house relic", "treat": true, "then": func(_by):
		Yard.did("hidden way")
		Yard.did("find hidden")
		Mech._sound(game, "*SPARKLE!* Found a hidden House Relic!", Color(1.0, 0.92, 0.35), relic_pos)
	})
	# Bonus healing apple inside hidden alcove!
	Items.food(game, relic_pos + Vector3(-d.z, 0, d.x) * 0.65, {"name": "apple", "heals": 0.35, "treat": true})
	# If this hidden alcove is also a shortcut/override, include a secret master-key override switch!
	if rm.hidden_is_shortcut and is_instance_valid(rm.door_node):
		var sw := Mech.ActionProp.new()
		game.add_child(sw)
		sw.setup(relic_pos + d * 0.6, yaw + PI, "Secret bypass latch", {"kind": "lever", "color": Color("ffd166"), "sign": "BYPASS"})
		sw.triggered.connect(func(_by):
			Yard.did("short cut")
			Yard.did("choose the way")
			rm.door_node.unlock("*CLICK!* Secret bypass latch unlocked the exit!")
		)
	place.road(rm.spot_center, rm.spot_hidden, "door")
	var _ur := r


# 26. BATTERY TO SOCKET
static func _battery_socket(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "battery_socket"
	pc.goal_hint = "Carry the power cell to the door's battery socket"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Needs battery in socket"})
	var bid := "battery_%d" % rm.id
	var sock_p := rm.exit_pos - rm.fwd() * 0.48 + rm.right_vec() * 1.65
	var sock := Mech.ItemSocket.new()
	game.add_child(sock)
	sock.setup(sock_p, PA.door_yaw(rm), bid, "BATTERY SOCKET", Color("38e8ff"), "socket")
	sock.filled.connect(func(_s, _i): pc.door.unlock("*HUMMM!* Battery powered the door!"))
	var bp: Vector3 = rm.pt(r.randf_range(-0.65, 0.65), r.randf_range(-0.45, 0.15), 0.0, 1.5)
	rm.reserve(bp, 1.4, 1.4)
	var bat := Mech.CarryProp.new()
	game.add_child(bat)
	bat.setup(bp, bid, "power cell", "survival/battery_big", 0.42, {"sleep": true})
	pc.want_fn = func(hero: Node3D): return PA.carry_want(hero, "plug battery %d" % rm.id, bat, sock, bid)
	return pc


# 27. CABLE TO PLUG (with live trailing cable visual!)
static func _cable_plug(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "cable_plug"
	pc.goal_hint = "Carry the trailing power cable plug to the door junction box"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Plug the power cable into the junction"})
	var cid := "cable_%d" % rm.id
	var sock_p := rm.exit_pos - rm.fwd() * 0.48 - rm.right_vec() * 1.65
	var sock := Mech.ItemSocket.new()
	game.add_child(sock)
	sock.setup(sock_p, PA.door_yaw(rm), cid, "JUNCTION", Color("ffca3a"), "socket")
	sock.filled.connect(func(_s, _i): pc.door.unlock("*ZAP! CLICK!* Power cable connected!"))
	var gen_p: Vector3 = rm.pt(r.randf_range(-0.6, 0.6), -0.48, 0.0, 1.6)
	rm.reserve(gen_p, 1.6, 1.6)
	var gen := Lib.make("dungeon_remastered/barrel_small", 0.95)
	gen.position = gen_p
	game.add_child(Lib.solid(gen, "box"))
	var plug := Mech.CarryProp.new()
	game.add_child(plug)
	plug.setup(gen_p + rm.fwd() * 0.95, cid, "cable plug", "survival/battery_big", 0.34, {"sleep": true, "tint": Color("ffd166")})
	# Live visual cable segments stretching from generator to plug!
	var segs: Array = []
	if not _blind():
		for _si in 6:
			var sm := MeshInstance3D.new()
			var cy := CylinderMesh.new()
			cy.top_radius = 0.035
			cy.bottom_radius = 0.035
			cy.height = 1.0
			cy.radial_segments = 6
			sm.mesh = cy
			var mat := StandardMaterial3D.new()
			mat.albedo_color = Color("282c34")
			sm.material_override = mat
			game.add_child(sm)
			segs.append(sm)
	pc.tick_fn = func(_d, _hero):
		if segs.is_empty() or not is_instance_valid(plug):
			return
		var a := gen_p + Vector3(0, 0.5, 0)
		var b := plug.global_position + Vector3(0, 0.16, 0)
		var n := segs.size()
		for i in n:
			var t0 := float(i) / float(n)
			var t1 := float(i + 1) / float(n)
			var p0 := a.lerp(b, t0) - Vector3(0, sin(t0 * PI) * 0.35, 0)
			var p1 := a.lerp(b, t1) - Vector3(0, sin(t1 * PI) * 0.35, 0)
			var seg: MeshInstance3D = segs[i]
			var diff := p1 - p0
			var l := maxf(0.05, diff.length())
			seg.global_position = (p0 + p1) * 0.5
			seg.scale = Vector3(1.0, l, 1.0)
			if absf(diff.normalized().y) < 0.98:
				seg.look_at(p1, Vector3.UP)
				seg.rotate_object_local(Vector3.RIGHT, PI * 0.5)
	pc.want_fn = func(hero: Node3D): return PA.carry_want(hero, "plug cable %d" % rm.id, plug, sock, cid)
	return pc


# 28. VALVE THAT LOWERS THE WATER
static func _valve_water(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "valve_water"
	pc.goal_hint = "Turn the red pipe valve to drain the flooded floor"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Drain the water with the red valve"})
	var ed := Vector3(rm.entry_dir.x, 0, rm.entry_dir.y)
	var rv: Vector3 = rm.right_vec()
	var valve_p := rm.entry_pos + ed * 1.9 + rv * -2.2
	var wh := Mech.HoldWheel.new()
	game.add_child(wh)
	wh.setup(valve_p, PA.door_yaw(rm), "Drain water valve", 3.8, true)
	# Animated translucent water plane filling the sunken basin!
	var water := MeshInstance3D.new()
	var c := rm.rect.get_center()
	var water_hi: float = rm.y - 0.18
	var water_lo: float = rm.y - rm.sunken - 0.25
	if not _blind():
		var qm := BoxMesh.new()
		qm.size = Vector3(rm.rect.size.x - 0.6, 0.08, rm.rect.size.y - 0.6)
		water.mesh = qm
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.18, 0.58, 0.78, 0.66)
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.roughness = 0.08
		water.material_override = mat
		water.position = Vector3(c.x, water_hi, c.y)
		game.add_child(water)
	# Invisible safety barrier over flooded stairs until drained so neither player nor teacher dives into electrified water
	var state := {"drained": false}
	wh.progressed.connect(func(frac):
		if not _blind() and is_instance_valid(water):
			water.position.y = lerpf(water_hi, water_lo, frac)
	)
	wh.completed.connect(func():
		state.drained = true
		Yard.did("raise water")
		if not _blind() and is_instance_valid(water):
			water.visible = false
		pc.door.unlock("*GLUG GLUG!* Water drained & gate unlocked!")
	)
	place.road(rm.spot_entry, rm.spot_center, "walk", func(): return state.drained)
	place.road(rm.spot_center, rm.spot_exit, "walk", func(): return state.drained)
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(wh.global_position)
		return {
			"what": "drain water valve %d" % rm.id, "verb": "use", "at": wh, "radius": 1.0,
			"press": "x" if d < 2.0 else "",
			"far": func(): return hero.global_position.distance_to(wh.global_position) + (1.0 - wh.progress) * 8.0,
		}
	return pc


# 29. BOAT THEN TO BE GOT OUT OF
static func _boat_basin(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "boat_basin"
	pc.goal_hint = "Board the wooden boat [X], row across the canal, and step onto the far dock"
	pc.door = PA.spawn_door(game, rm, "swing", {"locked": false, "hint_locked": "Cross the canal by boat"})
	var f: Vector3 = rm.fwd()
	var c := rm.rect.get_center()
	var water_y: float = rm.y - 0.35
	if not _blind():
		var w := MeshInstance3D.new()
		var bm := BoxMesh.new()
		bm.size = Vector3(rm.rect.size.x - 0.6, 0.08, rm.rect.size.y - 0.6)
		w.mesh = bm
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.14, 0.48, 0.66, 0.72)
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.roughness = 0.06
		w.material_override = mat
		w.position = Vector3(c.x, water_y, c.y)
		game.add_child(w)
	# Water zone so swimming works if player jumps in
	place.zone("water", Vector3(c.x, rm.y - rm.sunken, c.y), Vector3(rm.rect.size.x - 1.0, rm.sunken - 0.3, rm.rect.size.y - 1.0))

	var near_dock := rm.entry_pos + f * 3.8
	var far_dock := rm.exit_pos - f * 3.8
	var boat := Mech.CanalBoat.new()
	game.add_child(boat)
	boat.setup(Vector3(near_dock.x, water_y - 0.05, near_dock.z), Vector3(far_dock.x, water_y - 0.05, far_dock.z), PA.door_yaw(rm))

	var s_near := "r%d_dock_n" % rm.id
	var s_far := "r%d_dock_f" % rm.id
	place.spot(s_near, rm.entry_pos + f * 2.5, 1.3)
	place.spot(s_far, rm.exit_pos - f * 2.3, 1.3)
	place.road(rm.spot_entry, s_near, "walk")
	place.road(s_near, s_far, "ride")
	place.road(s_far, rm.spot_exit, "walk")
	pc.extra_done = func(): return boat.arrived
	pc.tick_fn = func(_d: float, hero: Node3D):
		if not boat.arrived and is_instance_valid(hero):
			if (hero.global_position - rm.exit_pos).dot(rm.fwd()) > -2.4 and hero.global_position.y >= rm.y - 0.25:
				boat.arrived = true
	pc.want_fn = func(hero: Node3D):
		if boat.rider == hero:
			return {
				"what": "row boat across %d" % rm.id, "verb": "ride", "at": Vector3(far_dock.x, rm.y, far_dock.z) + f * 1.4, "radius": 0.6,
				"press": "x" if boat.cur_s >= boat.max_s - 0.5 else "",
				"far": func(): return maxf(0.0, boat.max_s - boat.cur_s),
			}
		var d := hero.global_position.distance_to(boat.global_position)
		return {
			"what": "board boat %d" % rm.id, "verb": "ride", "at": boat, "radius": 1.3,
			"press": "x" if d < 2.6 else "",
			"far": func(): return hero.global_position.distance_to(boat.global_position) + boat.max_s + 2.0,
		}
	return pc


# 30. MIRROR THAT TURNS LIGHT ON TO AN EYE
static func _mirror_light(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "mirror_light"
	pc.goal_hint = "Rotate the standing mirror until the light beam hits the crystal eye"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Aim light beam at the crystal eye"})
	var src_p: Vector3 = rm.pt(-0.78, -0.25, 0.0, 1.1)
	var mir_p: Vector3 = rm.pt(0.0, -0.05, 0.0, 1.6)
	var eye_p := rm.exit_pos - rm.fwd() * 0.4 + rm.right_vec() * 1.45
	rm.reserve(mir_p, 2.2, 2.2)
	rm.reserve(src_p, 1.4, 1.4)
	# Lamp projector pillar + crystal eye sensor pillar
	if not _blind():
		var m := Make.new()
		m.color = Color("3c424c")
		m.box("metal", src_p + Vector3(0, 0.6, 0), Vector3(0.45, 1.2, 0.45), 0.03)
		m.color = Color("ffe675")
		m.ball("glow", src_p + Vector3(0, 1.15, 0), 0.16, 1.0, 10)
		m.color = Color("444a54")
		m.box("metal", eye_p + Vector3(0, 0.6, 0), Vector3(0.45, 1.2, 0.45), 0.03)
		m.color = Color("44d8ff")
		m.ball("glow", eye_p + Vector3(0, 1.15, 0), 0.2, 1.0, 12)
		game.add_child(m.node())
		Mech._make_label(game, "LIGHT EYE", eye_p + Vector3(0, 1.65, 0), 0.16, Color(0.6, 0.96, 1.0), 0.0, true)
	var mir := Mech.MirrorStand.new()
	game.add_child(mir)
	mir.setup(mir_p, src_p, eye_p, 2 + (r.randi() % 3))
	mir.aligned.connect(func(): pc.door.unlock("*ZING!* Crystal eye opened the door!"))
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(mir.global_position)
		return {
			"what": "turn mirror %d" % rm.id, "verb": "use", "at": mir, "radius": 1.1,
			"press": "x" if d < 2.1 else "",
			"far": func(): return hero.global_position.distance_to(mir.global_position) + 2.0 * float(mir.turns_left()),
		}
	return pc


# 31. CRANE TO STEER
static func _crane_steer(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "crane_steer"
	pc.goal_hint = "Use the crane console to lift the heavy container clear of the doorway"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Container blocks the door — use the crane!"})
	var cargo_p := rm.exit_pos - rm.fwd() * 1.45
	var console_p: Vector3 = rm.pt(-0.6, -0.1, 0.0, 1.6)
	rm.reserve(cargo_p, 3.0, 2.5)
	rm.reserve(console_p, 1.6, 1.6)
	var crane := Mech.OverheadCrane.new()
	game.add_child(crane)
	crane.setup(cargo_p, console_p, rm.right_vec(), PA.door_yaw(rm))
	crane.cleared_way.connect(func(): pc.door.unlock("*CLANK!* Crane cleared the exit!"))
	pc.want_fn = func(hero: Node3D):
		if crane.state == 0:
			var d := hero.global_position.distance_to(crane.console.global_position)
			return {"what": "operate crane %d" % rm.id, "verb": "use", "at": crane.console, "radius": 1.0, "press": "x" if d < 2.0 else ""}
		return {"what": "wait for crane %d" % rm.id, "verb": "wait", "at": rm.center(), "radius": 2.0, "far": func(): return maxf(0.0, crane.end_x - crane.trolley.position.x)}
	return pc


# 32. REPAIR BROKEN GEAR MECHANISM
static func _repair_gear(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "repair_gear"
	pc.goal_hint = "Find the pipe wrench and fix the jammed door gear"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Door gear is jammed — needs a wrench!"})
	var wid := "wrench_%d" % rm.id
	var box_p := rm.exit_pos - rm.fwd() * 0.48 + rm.right_vec() * 1.65
	var sock := Mech.ItemSocket.new()
	game.add_child(sock)
	sock.setup(box_p, PA.door_yaw(rm), wid, "JAMMED GEAR", Color("ff922b"), "socket")
	sock.filled.connect(func(_s, _i): pc.door.unlock("*CRANK! CLICK!* Repaired the door gear!"))
	var wp: Vector3 = rm.pt(r.randf_range(-0.65, 0.65), r.randf_range(-0.4, 0.1), 0.0, 1.5)
	rm.reserve(wp, 1.4, 1.4)
	var wrench := Mech.CarryProp.new()
	game.add_child(wrench)
	wrench.setup(wp, wid, "pipe wrench", "rpg_tools_bits/wrench_a", 0.44, {"sleep": true})
	pc.want_fn = func(hero: Node3D): return PA.carry_want(hero, "repair gear %d" % rm.id, wrench, sock, wid)
	return pc


# 33. LIFT THAT HAS TO BE CALLED
static func _lift_call(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "lift_call"
	pc.goal_hint = "Press the call button to summon the lift, ride up, and pull the loft switch"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Unlocked from the upper balcony"})
	var f: Vector3 = rm.fwd()
	var rv: Vector3 = rm.right_vec()
	var lift_g := rm.exit_pos - f * 3.85 + rv * -1.8
	var lift_y := rm.loft_h
	# Lift starts UP at the loft; call button brings it down, then standing/riding takes you up!
	var lift := Items.lift(game, lift_g, lift_y, {"goes": "lever", "size": Vector3(2.2, 0.3, 2.2), "look": "metal", "speed": 2.8})
	lift.switch(true)  # park at top initially!
	var call_p := lift_g - rv * 1.85
	var call_btn := Mech.ActionProp.new()
	game.add_child(call_btn)
	call_btn.setup(call_p, PA.door_yaw(rm), "Call lift", {"kind": "button", "color": Color("4cc9f0"), "reusable": true, "sign": "CALL"})
	var state := {"called": false, "riding": false}
	call_btn.triggered.connect(func(_by):
		state.called = true
		state.riding = false
		lift.switch(false)  # bring lift down!
		Yard.did("lift")
		Mech._sound(game, "*DING!* Lift descending...", Color(0.55, 0.92, 1.0), lift_g + Vector3(0, 1.5, 0))
	)
	var lev_p := rm.exit_pos - f * 1.2 + rv * 1.3 + Vector3(0, lift_y, 0)
	var lev := Mech.ActionProp.new()
	game.add_child(lev)
	lev.setup(lev_p, PA.door_yaw(rm), "Unlock exit gate", {"kind": "lever", "color": Color("46e068"), "sign": "EXIT"})
	lev.triggered.connect(func(_by):
		Yard.did("lever")
		pc.door.unlock("*CLANK!* Balcony switch opened the door below!")
	)
	var s_lift_bot := "r%d_lb" % rm.id
	var s_loft := "r%d_lt" % rm.id
	place.spot(s_lift_bot, lift_g, 1.1)
	place.spot(s_loft, rm.exit_pos - f * 1.6 + rv * -1.8 + Vector3(0, lift_y, 0), 1.2)
	place.road(rm.spot_center, s_lift_bot, "walk")
	place.road(s_lift_bot, s_loft, "ride", func(): return state.called)
	place.road(s_loft, rm.spot_center, "drop", Callable(), false)
	pc.tick_fn = func(_d: float, hero: Node3D):
		if not is_instance_valid(hero):
			return
		if lift.at_point(1) and hero.global_position.y < rm.y + 1.0:
			state.riding = false
		if state.called:
			var on_cab := Vector2(hero.global_position.x - lift_g.x, hero.global_position.z - lift_g.z).length() < 1.15 and absf(hero.global_position.y - lift.top().y) < 0.7
			if on_cab and lift.at_point(0):
				lift.switch(true)  # carry rider smoothly UP to the balcony!
				state.riding = true
				Yard.did("moving platform")
	pc.want_fn = func(hero: Node3D):
		if hero.global_position.y < rm.y + lift_y - 0.6 and (not state.called or (lift.at_point(1) and not state.riding)):
			var d := hero.global_position.distance_to(call_btn.global_position)
			return {"what": "call lift %d" % rm.id, "verb": "use", "at": call_btn, "radius": 1.0, "press": "x" if d < 2.0 else ""}
		if hero.global_position.y < rm.y + lift_y - 0.6:
			if lift.top().y > rm.y + 0.5 and not state.riding:
				return {"what": "wait for lift %d" % rm.id, "verb": "wait", "at": lift_g - f * 1.4, "radius": 1.0, "far": func(): return lift.top().y - rm.y + 4.0}
			return {"what": "ride lift up %d" % rm.id, "verb": "ride", "at": lift.body, "radius": 0.6, "far": func(): return (rm.y + lift_y - hero.global_position.y) + Vector2(hero.global_position.x - lift_g.x, hero.global_position.z - lift_g.z).length()}
		var dl := hero.global_position.distance_to(lev.global_position)
		return {"what": "pull loft switch %d" % rm.id, "verb": "use", "at": lev, "radius": 1.0, "press": "x" if dl < 2.0 else ""}
	return pc


# 34. LIFT WITH A COUNTERWEIGHT
static func _lift_counterweight(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "lift_counterweight"
	pc.goal_hint = "Load the iron counterweight into the pulley cradle so the lift rises"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Unlocked from the upper balcony"})
	var f: Vector3 = rm.fwd()
	var rv: Vector3 = rm.right_vec()
	var lift_g := rm.exit_pos - f * 3.85 + rv * -1.8
	var lift_y := rm.loft_h
	var lift := Items.lift(game, lift_g, lift_y, {"goes": "lever", "size": Vector3(2.2, 0.3, 2.2), "look": "wood", "speed": 2.4})
	# Counterweight basket across the pulley + loose iron weight!
	var cw_p := lift_g + rv * 2.6
	var cw_id := "cw_%d" % rm.id
	var cradle := Mech.ItemSocket.new()
	game.add_child(cradle)
	cradle.setup(cw_p, PA.door_yaw(rm), cw_id, "COUNTERWEIGHT", Color("f4a261"), "bin")
	# Overhead pulley beam visually linking cradle and lift
	if not _blind():
		var m := Make.new()
		m.color = Color("5a4430")
		m.tube("wood", lift_g + Vector3(0, lift_y + 1.8, 0), cw_p + Vector3(0, lift_y + 1.8, 0), 0.08, 8)
		m.tube("metal", cw_p + Vector3(0, 0.6, 0), cw_p + Vector3(0, lift_y + 1.8, 0), 0.03, 6)
		game.add_child(m.node())
	var state := {"loaded": false}
	cradle.filled.connect(func(_s, _i):
		state.loaded = true
		Yard.did("weigh down")
		Yard.did("lift")
		Mech._sound(game, "*CREAK!* Counterweight ready — step onto the lift!", Color(0.65, 1.0, 0.65), cw_p + Vector3(0, 1.0, 0))
	)
	var wt_p: Vector3 = rm.pt(0.55, -0.45, 0.0, 1.6)
	var wt := Mech.CarryProp.new()
	game.add_child(wt)
	wt.setup(wt_p, cw_id, "counterweight", "rpg_tools_bits/anvil", 0.42, {"heavy": true, "sleep": true})

	var lev_p := rm.exit_pos - f * 1.2 + rv * 1.3 + Vector3(0, lift_y, 0)
	var lev := Mech.ActionProp.new()
	game.add_child(lev)
	lev.setup(lev_p, PA.door_yaw(rm), "Unlock exit gate", {"kind": "lever", "color": Color("46e068"), "sign": "EXIT"})
	lev.triggered.connect(func(_by):
		Yard.did("lever")
		pc.door.unlock("*CLANK!* Balcony lever opened the exit!")
	)
	var s_lb := "r%d_cwb" % rm.id
	var s_lt := "r%d_cwt" % rm.id
	place.spot(s_lb, lift_g, 1.1)
	place.spot(s_lt, rm.exit_pos - f * 1.6 + rv * -1.8 + Vector3(0, lift_y, 0), 1.2)
	place.road(rm.spot_center, s_lb, "walk")
	place.road(s_lb, s_lt, "ride", func(): return state.loaded)
	place.road(s_lt, rm.spot_center, "drop", Callable(), false)
	pc.tick_fn = func(_d: float, hero: Node3D):
		if state.loaded and is_instance_valid(hero):
			var on_cab := Vector2(hero.global_position.x - lift_g.x, hero.global_position.z - lift_g.z).length() < 1.15 and absf(hero.global_position.y - lift.top().y) < 0.7
			if on_cab and lift.at_point(0):
				lift.switch(true)
				Yard.did("moving platform")
			elif lift.at_point(1) and hero.global_position.y < rm.y + 0.9:
				lift.switch(false)
	pc.want_fn = func(hero: Node3D):
		if not state.loaded:
			return PA.carry_want(hero, "load counterweight %d" % rm.id, wt, cradle, cw_id)
		if hero.global_position.y < rm.y + lift_y - 0.6:
			return {"what": "ride cw lift %d" % rm.id, "verb": "ride", "at": lift.body, "radius": 0.6, "far": func(): return (rm.y + lift_y - hero.global_position.y) + Vector2(hero.global_position.x - lift_g.x, hero.global_position.z - lift_g.z).length()}
		var dl := hero.global_position.distance_to(lev.global_position)
		return {"what": "pull cw loft lever %d" % rm.id, "verb": "use", "at": lev, "radius": 1.0, "press": "x" if dl < 2.0 else ""}
	return pc


# 35. BOOKCASE THAT SWINGS OPEN
static func _secret_bookcase(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "secret_bookcase"
	pc.goal_hint = "Find the tilted scarlet book to swing open the hidden bookcase"
	pc.door = PA.spawn_door(game, rm, "bookcase", {"wide": 2.2, "hint_locked": "A solid bookcase... pull a hidden book!"})
	# Place the trigger tilted book either right beside the bookcase or on a nearby wall shelf!
	var book_p := rm.exit_pos - rm.fwd() * 0.55 + rm.right_vec() * (1.5 if r.randf() < 0.5 else -1.5)
	var ped := Lib.make("ultimatefurniture/bookcase", 2.05)
	ped.position = book_p + rm.fwd() * 0.25
	ped.rotation.y = PA.door_yaw(rm)
	game.add_child(Lib.solid(ped, "box"))
	var trig := Mech.ActionProp.new()
	game.add_child(trig)
	trig.setup(book_p - rm.fwd() * 0.22 + Vector3(0, 1.05, 0), PA.door_yaw(rm), "Pull scarlet book", {"kind": "model", "model": "adventurers_1.0/spellbook_closed", "tall": 0.36, "solid": false})
	trig.rotation.x = 0.35
	trig.triggered.connect(func(_by):
		Yard.did("hidden way")
		Yard.did("find hidden")
		pc.door.unlock("*RUMBLE!* The bookcase swung open!")
	)
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(trig.global_position)
		return {"what": "pull secret book %d" % rm.id, "verb": "use", "at": trig, "radius": 1.1, "press": "x" if d < 2.1 else ""}
	return pc


# 36. PAINTING ONE CAN WALK INTO
static func _walk_painting(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "walk_painting"
	pc.goal_hint = "The grand painting shimmers — walk straight through the canvas!"
	pc.door = PA.spawn_door(game, rm, "painting", {"wide": 2.2, "locked": false})
	var state := {"stepped": false}
	pc.tick_fn = func(_d: float, hero: Node3D):
		if not state.stepped and is_instance_valid(hero):
			if (hero.global_position - rm.exit_pos).dot(rm.fwd()) > 0.25:
				state.stepped = true
				Yard.did("portal")
				Yard.did("hidden way")
				Mech._sound(game, "*WHOOSH!* Stepped right through the painting!", Color(0.55, 0.92, 1.0), rm.exit_pos + Vector3(0, 1.4, 0))
	pc.extra_done = func(): return state.stepped
	pc.want_fn = func(_hero):
		return {"what": "walk through painting %d" % rm.id, "verb": "go", "at": rm.exit_pos + rm.fwd() * 1.2, "radius": 0.8}
	return pc


# 37. FLOOR THAT GIVES WAY ON PURPOSE (weak_floor)
static func _weak_floor(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "weak_floor"
	pc.goal_hint = "Jump & stomp on the cracked wooden floor planks to crash into the vault below"
	pc.door = PA.spawn_door(game, rm, "swing", {"locked": false})
	var hole_p: Vector3 = rm.hole_pos
	# Cracked timber trapdoor covering the 3.1 x 3.1 m hole!
	var plank_body := StaticBody3D.new()
	plank_body.position = hole_p
	var cs := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(3.1, 0.2, 3.1)
	cs.shape = bx
	cs.position.y = -0.1
	plank_body.add_child(cs)
	if not _blind():
		var m := Make.new()
		m.color = Color("8a623c")
		for pi in 6:
			var x := -1.25 + 0.50 * float(pi)
			m.box("wood", Vector3(x, -0.08, 0), Vector3(0.40, 0.12, 3.0), 0.015)
		m.color = Color("ffe680")
		m.box("glow", Vector3(0, -0.12, 0), Vector3(2.2, 0.02, 0.08), 0.005)
		plank_body.add_child(m.node())
	game.add_child(plank_body)
	Yard.thing(plank_body, "cracked floor", {"use": true, "size": Vector3(3.1, 0.2, 3.1)})

	var state := {"broken": false, "cracks": 0, "was_air": false}
	var refs := {"plank": plank_body}
	var smash := func():
		if state.broken:
			return
		state.broken = true
		Marks.burst(game, hole_p + Vector3(0, 0.2, 0), "dust", 1.8, Color(0.75, 0.55, 0.35))
		Mech._sound(game, "*CRAAASH!* The rotten planks gave way!", Color(1.0, 0.82, 0.4), hole_p)
		Yard.did("break")
		Yard.did("hard landing")
		if is_instance_valid(refs.plank):
			Yard.forget(refs.plank)
			refs.plank.queue_free()

	var s_vault := "r%d_vault" % rm.id
	var s_vfoot := "r%d_vfoot" % rm.id
	place.spot(s_vault, Vector3(hole_p.x, rm.y - rm.sunken, hole_p.z), 1.4)
	place.spot(s_vfoot, rm.vault_stair_foot, 1.3)
	place.road(rm.spot_entry, rm.spot_center, "walk")
	place.road(rm.spot_center, s_vault, "drop", func(): return state.broken, false)
	place.road(s_vault, s_vfoot, "walk", func(): return state.broken)
	place.road(s_vfoot, rm.spot_exit, "walk", func(): return state.broken)

	pc.tick_fn = func(_d: float, hero: Node3D):
		if state.broken or not is_instance_valid(hero):
			return
		var on_hole := Vector2(hero.global_position.x - hole_p.x, hero.global_position.z - hole_p.z).length() < 1.6 and absf(hero.global_position.y - rm.y) < 1.2
		if on_hole:
			var air: bool = not hero.is_on_floor() if hero.has_method("is_on_floor") else false
			if (state.was_air and not air) or Input.is_action_just_pressed("b") or Input.is_action_just_pressed("zl"):
				state.cracks += 1
				Marks.burst(game, hole_p + Vector3(0, 0.1, 0), "dust", 0.9)
				if state.cracks >= 2:
					smash.call()
			state.was_air = air
		else:
			state.was_air = false
	pc.extra_done = func(): return state.broken
	pc.want_fn = func(hero: Node3D):
		var d := Vector2(hero.global_position.x - hole_p.x, hero.global_position.z - hole_p.z).length()
		return {
			"what": "break weak floor %d" % rm.id, "verb": "break", "at": hole_p, "radius": 0.9,
			"press": "b" if d < 1.5 else "",
			"far": func(): return Vector2(hero.global_position.x - hole_p.x, hero.global_position.z - hole_p.z).length() + float(2 - state.cracks) * 2.5,
		}
	return pc


# 38. RETRACTED LADDER & LOFT HATCH (ladder_hatch)
static func _ladder_hatch(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "ladder_hatch"
	pc.goal_hint = "Pull the release cord to drop the ladder, climb to the loft, and pull the latch"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Unlocked from the attic loft"})
	var f: Vector3 = rm.fwd()
	var rv: Vector3 = rm.right_vec()
	var loft_y: float = rm.loft_h
	var lad_base := rm.exit_pos - f * 3.05 + rv * -1.8
	# Ladder node starts hoisted 2.2 m up, drops smoothly to floor when cord is pulled!
	var lad := Items.ladder(game, lad_base + Vector3(0, 2.2, 0), {"high": loft_y + 0.1, "turn": PA.door_yaw(rm) + PI})
	var state := {"dropped": false}
	var cord_p := lad_base + rv * 1.9
	var cord := Mech.ActionProp.new()
	game.add_child(cord)
	cord.setup(cord_p, PA.door_yaw(rm), "Pull ladder release cord", {"kind": "rope", "sign": "DROP LADDER"})
	cord.triggered.connect(func(_by):
		state.dropped = true
		lad.global_position = lad_base
		Yard.did("lever")
		Mech._sound(game, "*CLATTER!* Attic ladder dropped!", Color(0.65, 1.0, 0.65), lad_base + Vector3(0, 1.4, 0))
	)
	var lev_p := rm.exit_pos - f * 1.2 + rv * 1.3 + Vector3(0, loft_y, 0)
	var lev := Mech.ActionProp.new()
	game.add_child(lev)
	lev.setup(lev_p, PA.door_yaw(rm), "Pull attic latch", {"kind": "lever", "color": Color("46e068"), "sign": "DOOR"})
	lev.triggered.connect(func(_by):
		Yard.did("ladder")
		pc.door.unlock("*CLANK!* Attic loft latch opened the door!")
	)
	var s_foot := "r%d_lf" % rm.id
	var s_top := "r%d_lt2" % rm.id
	place.spot(s_foot, lad_base - f * 0.55, 1.0)
	place.spot(s_top, rm.exit_pos - f * 1.7 + rv * -1.8 + Vector3(0, loft_y, 0), 1.2)
	place.road(rm.spot_center, s_foot, "walk")
	place.road(s_foot, s_top, "climb", func(): return state.dropped)
	place.road(s_top, rm.spot_center, "drop", Callable(), false)
	pc.want_fn = func(hero: Node3D):
		if not state.dropped:
			var d := hero.global_position.distance_to(cord.global_position)
			return {"what": "drop ladder %d" % rm.id, "verb": "use", "at": cord, "radius": 1.0, "press": "x" if d < 2.0 else ""}
		var dl := hero.global_position.distance_to(lev.global_position)
		return {"what": "climb loft lever %d" % rm.id, "verb": "climb", "at": lev, "radius": 1.0, "press": "x" if dl < 2.0 else ""}
	return pc


# 39. SOMEBODY WHO OPENS WHEN BROUGHT WHAT THEY ASK FOR, IN WORDS
static func _npc_fetch(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "npc_fetch"
	var requests := [
		["copper teapot", "teapot/teapot_for_tea_c54ff3ac", "Mrs. Alder", "ultimate_animated_characters/oldclassy_female"],
		["red apple", "ultimatefood/apple", "Chef Bram", "ultimate_animated_characters/oldclassy_male"],
		["brass handbell", "holiday_bits/bell", "Usher Finch", "ultimate_animated_characters/suit_male"],
		["leather book", "furniture_bits/book_single", "Archivist Vera", "ultimate_animated_characters/suit_female"],
	]
	var req: Array = requests[r.randi() % requests.size()]
	var iid := "npc_item_%d" % rm.id
	pc.goal_hint = "%s wants the %s — find it in the room and hand it over" % [req[2], req[0]]
	pc.door = PA.spawn_door(game, rm, "swing", {"hint_locked": "%s holds the bolt" % req[2]})
	var npc_p := rm.exit_pos - rm.fwd() * 1.15 + rm.right_vec() * 1.55
	rm.reserve(npc_p, 1.5, 1.5)
	var npc := Mech.DoorResident.new()
	game.add_child(npc)
	npc.setup(npc_p, PA.door_yaw(rm), req[3], req[2], iid, req[0])
	npc.satisfied.connect(func(): pc.door.unlock("*CLICK!* %s unbolted the door!" % req[2]))
	var ip: Vector3 = rm.pt(r.randf_range(-0.65, 0.65), r.randf_range(-0.45, 0.15), 0.0, 1.5)
	rm.reserve(ip, 1.3, 1.3)
	var item := Mech.CarryProp.new()
	game.add_child(item)
	item.setup(ip, iid, req[0], req[1], 0.36, {"sleep": true})
	var refs := {"item": item}
	pc.want_fn = func(hero: Node3D): return PA.carry_want(hero, "bring %s %d" % [req[0], rm.id], refs.item, npc, iid)
	return pc


# 40. DOG THAT MUST BE LED AWAY WITH A SAUSAGE
static func _dog_sausage(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "dog_sausage"
	pc.goal_hint = "Pick up the cooked sausage and drop it in the far corner to lure the watchdog away"
	pc.door = PA.spawn_door(game, rm, "swing", {"hint_locked": "Watchdog blocks the door!"})
	var dog_p := rm.exit_pos - rm.fwd() * 1.35
	rm.reserve(dog_p, 2.2, 2.2)
	var dog := Mech.WatchDog.new()
	game.add_child(dog)
	dog.setup(dog_p, PA.door_yaw(rm))
	dog.lured_away.connect(func(): pc.door.unlock("*WOOF!* Doorway is clear of the watchdog!"))
	# Far corner feeding dish where player drops/throws the sausage!
	var bowl_p: Vector3 = rm.pt(-0.68, -0.52, 0.0, 1.5)
	var saus_p: Vector3 = rm.pt(0.62, -0.15, 0.0, 1.5)
	rm.reserve(bowl_p, 1.5, 1.5)
	rm.reserve(saus_p, 1.3, 1.3)
	var sid := "sausage_%d" % rm.id
	var bowl := Mech.ItemSocket.new()
	game.add_child(bowl)
	bowl.setup(bowl_p, PA.door_yaw(rm), sid, "DOG BOWL", Color("f4a261"), "bin")
	bowl.filled.connect(func(_s, _i): dog.lure_to(bowl_p))
	var saus := Mech.CarryProp.new()
	game.add_child(saus)
	saus.setup(saus_p, sid, "cooked sausage", "ultimatefood/sausage_cooked", 0.24, {"sleep": true})
	saus.add_to_group("hd_sausage")
	var _ur := r
	pc.want_fn = func(hero: Node3D): return PA.carry_want(hero, "lure dog with sausage %d" % rm.id, saus, bowl, sid)
	return pc


# 41. GUARD'S ROUND TO BE WAITED FOR
static func _guard_patrol(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "guard_patrol"
	pc.goal_hint = "Wait for the patrolling guard to pass, then flip the door latch"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Flip the latch while the guard walks away"})
	var rv: Vector3 = rm.right_vec()
	var mid: Vector3 = rm.center()
	var p_a := mid - rv * 3.4 + rm.fwd() * 0.8
	var p_b := mid + rv * 3.4 + rm.fwd() * 0.8
	rm.reserve(mid + rm.fwd() * 0.8, 7.2, 2.0)
	var guard := Foe.new("knight", {
		"look": ["ultimatemodularcharacters/swat"],
		"tall": 1.78, "hearts": 2.0 + roundf(Yard.hard * 2.0), "guard": 0.0,
		"does": "patrol", "path": [p_a, p_b], "walk": 1.7 + Yard.hard * 0.7, "run": 3.4 + Yard.hard * 0.9,
		"sight": 6.5 + Yard.hard * 3.0, "cone": 95.0, "hearing": 4.0, "nerve": 4.0, "leash": 9.0,
		"names": "house watchman",
	})
	guard.position = p_a
	game.add_child(guard)
	if game.has_method("register_foe"):
		game.register_foe(guard, rm.y)
	var latch_p := rm.exit_pos - rm.fwd() * 0.65 + rv * 1.5
	var latch := Mech.ActionProp.new()
	game.add_child(latch)
	latch.setup(latch_p, PA.door_yaw(rm), "Unbolt exit latch", {"kind": "lever", "color": Color("4cc9f0"), "sign": "LATCH"})
	latch.triggered.connect(func(_by):
		Yard.did("outplay")
		pc.door.unlock("*CLICK!* Slipped past the watchman!")
	)
	var g_ref := {"guard": guard}
	pc.want_fn = func(hero: Node3D):
		if is_instance_valid(g_ref.guard) and g_ref.guard.mode in ["chase", "wind", "hit"] and hero.global_position.distance_to(g_ref.guard.global_position) < 3.5:
			Yard.did("chased")
		var d := hero.global_position.distance_to(latch.global_position)
		return {"what": "slip past guard to latch %d" % rm.id, "verb": "sneak", "at": latch, "radius": 1.0, "press": "x" if d < 2.0 else ""}
	return pc


# 42. CUT THE ROPE TO DROP THE DRAWBRIDGE
static func _cut_rope(game: Node3D, place, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "cut_rope"
	pc.goal_hint = "Cut or strike the rope cleat to drop the wooden drawbridge across the chasm"
	pc.door = PA.spawn_door(game, rm, "swing", {"locked": false})
	var f: Vector3 = rm.fwd()
	var rv: Vector3 = rm.right_vec()
	var span := maxf(3.6, rm.half_f() * 2.0 - 6.0)
	var hinge_p := rm.entry_pos + f * 3.1
	var bridge_piv := Node3D.new()
	bridge_piv.position = hinge_p
	bridge_piv.rotation.y = PA.door_yaw(rm)
	game.add_child(bridge_piv)
	var br_body := AnimatableBody3D.new()
	br_body.sync_to_physics = false
	br_body.collision_layer = 1
	br_body.collision_mask = 0
	var bm := Make.new()
	bm.color = Color("8c5e36")
	bm.box("wood", Vector3(0, -0.14, span * 0.5), Vector3(2.5, 0.28, span + 0.4), 0.025)
	br_body.add_child(bm.node())
	var cs := CollisionShape3D.new()
	var bx := BoxShape3D.new()
	bx.size = Vector3(2.5, 0.28, span + 0.4)
	cs.shape = bx
	cs.position = Vector3(0, -0.14, span * 0.5)
	br_body.add_child(cs)
	bridge_piv.add_child(br_body)
	bridge_piv.rotation.x = -deg_to_rad(78.0)  # raised up!

	var state := {"cut": false, "ang": -deg_to_rad(78.0)}
	var cleat_p := rm.entry_pos + f * 2.4 + rv * 1.95
	var cleat := Mech.ActionProp.new()
	game.add_child(cleat)
	cleat.setup(cleat_p, PA.door_yaw(rm), "Cut bridge rope", {"kind": "rope", "hit_triggers": true, "sign": "CUT ROPE"})
	cleat.triggered.connect(func(_by):
		state.cut = true
		Yard.did("cut")
		Mech._sound(game, "*SNAP! THUD!* Drawbridge slammed down!", Color(0.65, 1.0, 0.6), hinge_p + f * 2.0)
	)
	pc.tick_fn = func(d, _hero):
		if state.cut and state.ang < 0.0:
			state.ang = move_toward(state.ang, 0.0, d * 2.6)
			bridge_piv.rotation.x = state.ang
	place.road(rm.spot_entry, rm.spot_center, "walk", func(): return state.cut and state.ang > -0.05)
	place.road(rm.spot_center, rm.spot_exit, "walk", func(): return state.cut and state.ang > -0.05)
	pc.extra_done = func(): return state.cut and state.ang > -0.05
	pc.want_fn = func(hero: Node3D):
		var d := hero.global_position.distance_to(cleat.global_position)
		return {"what": "cut bridge rope %d" % rm.id, "verb": "cut", "at": cleat, "radius": 1.0, "press": "x" if d < 2.0 else ""}
	return pc


# 43. COOK ON THE STOVE & SERVE (morning in a strange kitchen!)
static func _cook_stove(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "cook_stove"
	pc.goal_hint = "Put the soup pot on the stove, turn the burner ON, wait, then serve it at the hatch"
	pc.door = PA.spawn_door(game, rm, "swing", {"hint_locked": "Serve hot soup at the dumbwaiter hatch"})
	var raw_id := "raw_soup_%d" % rm.id
	var hot_id := "hot_soup_%d" % rm.id
	var st_sp: Dictionary = rm.free_wall_spot(r, 1.4, 1.0, true)
	rm.occupied.append(st_sp.box)
	var stove := Mech.TimedAppliance.new()
	game.add_child(stove)
	stove.setup(st_sp.pos, st_sp.yaw, {"kind": "stove", "accepts": raw_id, "out_id": hot_id, "out_label": "hot soup", "out_model": "pot/pot_71b5d872", "secs": 5.2})
	var hatch_p := rm.exit_pos - rm.fwd() * 0.48 + rm.right_vec() * 1.65
	var hatch := Mech.ItemSocket.new()
	game.add_child(hatch)
	hatch.setup(hatch_p, PA.door_yaw(rm), hot_id, "SERVE HATCH", Color("ff8c42"), "socket")
	hatch.filled.connect(func(_s, _i):
		Yard.did("serve")
		pc.door.unlock("*DING!* Hot soup served — door unlocked!")
	)
	var pot_p: Vector3 = rm.pt(-0.5, -0.35, 0.0, 1.5)
	rm.reserve(pot_p, 1.3, 1.3)
	var raw_pot := Mech.CarryProp.new()
	game.add_child(raw_pot)
	raw_pot.setup(pot_p, raw_id, "soup pot", "pot/pot_71b5d872", 0.36, {"sleep": true})
	var refs := {"raw": raw_pot, "hot": null}
	stove.finished.connect(func(_a, out_p): refs.hot = out_p)
	pc.want_fn = func(hero: Node3D):
		if stove.stage == 0:
			return PA.carry_want(hero, "put pot on stove %d" % rm.id, refs.raw, stove, raw_id)
		if stove.stage == 1:
			var d := hero.global_position.distance_to(stove.global_position)
			return {"what": "turn stove on %d" % rm.id, "verb": "use", "at": stove, "radius": 1.1, "press": "x" if d < 2.1 else ""}
		if stove.stage == 2:
			return {"what": "wait for soup %d" % rm.id, "verb": "wait", "at": stove, "radius": 1.8, "far": func(): return maxf(0.0, stove.run_secs - stove.elapsed) * 2.5}
		return PA.carry_want(hero, "serve hot soup %d" % rm.id, refs.hot, hatch, hot_id)
	return pc


# 44. SORT ITEMS INTO MATCHING BINS (morning in a strange kitchen!)
static func _sort_bins(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "sort_bins"
	pc.goal_hint = "Sort the red book, blue bottle, and gold goblet into their matching labeled bins"
	pc.door = PA.spawn_door(game, rm, "swing", {"hint_locked": "Sort all three items into matching bins"})
	var specs := [
		["sort_red_%d" % rm.id, "red book", "adventurers_1.0/spellbook_closed", "RED BIN", Color("e63946"), -0.62, -0.45],
		["sort_blue_%d" % rm.id, "blue bottle", "dungeon_remastered/bottle_a_green", "BLUE BIN", Color("3a86ff"), 0.0, 0.58],
		["sort_gold_%d" % rm.id, "gold goblet", "fantasy_props_megakit/mug", "GOLD BIN", Color("ffb703"), 0.62, -0.58],
	]
	var pairs := []
	for sp in specs:
		var bin_p: Vector3 = rm.pt(sp[5], 0.48, 0.0, 1.5)
		var item_p: Vector3 = rm.pt(sp[6], -0.42, 0.0, 1.5)
		rm.reserve(bin_p, 1.4, 1.4)
		rm.reserve(item_p, 1.2, 1.2)
		var bin := Mech.ItemSocket.new()
		game.add_child(bin)
		bin.setup(bin_p, PA.door_yaw(rm), sp[0], sp[3], sp[4], "bin")
		var item := Mech.CarryProp.new()
		game.add_child(item)
		item.setup(item_p, sp[0], sp[1], sp[2], 0.36, {"sleep": true, "tint": sp[4]})
		bin.filled.connect(func(_s, _i):
			Yard.did("sort")
			if pairs.all(func(p): return p[0].done):
				pc.door.unlock("*CLICK!* Everything sorted — door unbolted!")
		)
		pairs.append([bin, item, sp[0]])
	pc.want_fn = func(hero: Node3D):
		for p in pairs:
			if not p[0].done:
				return PA.carry_want(hero, "sort %s" % p[2], p[1], p[0], p[2])
		return {"what": "open sorted door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x"}
	return pc


# 45. POUR WATER ONTO FIRE BLOCKING EXIT
static func _pour_fire(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "pour_fire"
	pc.goal_hint = "Carry the water bucket and pour it onto the roaring hearth to clear the exit"
	pc.door = PA.spawn_door(game, rm, "swing", {"hint_locked": "Douse the fire with the water bucket!"})
	var bid := "water_bucket_%d" % rm.id
	var hearth_p := rm.exit_pos - rm.fwd() * 1.45
	rm.reserve(hearth_p, 2.2, 1.8)
	var hearth := Mech.ItemSocket.new()
	game.add_child(hearth)
	hearth.setup(hearth_p, PA.door_yaw(rm), bid, "ROARING FIRE", Color("ff6b2b"), "hearth")
	var flame := Marks.flame(hearth, 1.25)
	if flame:
		flame.position.y = 0.35
	var f_ref := {"flame": flame}
	var fire_state := {"lit": true, "burn_cd": 0.0}
	hearth.filled.connect(func(_s, _i):
		fire_state.lit = false
		if is_instance_valid(f_ref.flame):
			f_ref.flame.queue_free()
		Marks.burst(game, hearth_p + Vector3(0, 0.7, 0), "smoke", 1.6)
		Yard.did("pour")
		pc.door.unlock("*TSSSSS!* Fire doused — exit clear!")
	)
	var bp: Vector3 = rm.pt(r.randf_range(-0.62, 0.62), -0.45, 0.0, 1.5)
	rm.reserve(bp, 1.3, 1.3)
	var bucket := Mech.CarryProp.new()
	game.add_child(bucket)
	bucket.setup(bp, bid, "water bucket", "medieval_hexagon/bucket_water", 0.44, {"sleep": true})
	pc.tick_fn = func(d: float, hero: Node3D):
		fire_state.burn_cd = maxf(0.0, fire_state.burn_cd - d)
		if fire_state.lit and fire_state.burn_cd <= 0.0 and is_instance_valid(hero):
			if hero.global_position.distance_to(hearth_p) < 1.15 and PA._held_id(hero) != bid:
				fire_state.burn_cd = 1.2
				if hero.has_method("take_hit"):
					hero.take_hit(0.26 + Yard.hard * 0.14, hearth, "scorched by the hearth", 5.0)
	pc.want_fn = func(hero: Node3D): return PA.carry_want(hero, "pour water on fire %d" % rm.id, bucket, hearth, bid)
	return pc


# 46. LIGHT THE BRAZIERS WITH A LIT TORCH
static func _light_braziers(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "light_braziers"
	pc.goal_hint = "Carry the lit torch to ignite all three brass braziers"
	pc.door = PA.spawn_door(game, rm, "swing", {"hint_locked": "Light all three braziers"})
	var tid := "torch_%d" % rm.id
	var braz := []
	var b_pts := [
		rm.exit_pos - rm.fwd() * 0.85 + rm.right_vec() * -1.85,
		rm.exit_pos - rm.fwd() * 0.85 + rm.right_vec() * 1.85,
		rm.pt(0.65, -0.1, 0.0, 1.5),
	]
	for bp: Vector3 in b_pts:
		rm.reserve(bp, 1.2, 1.2)
		var b := Mech.ActionProp.new()
		game.add_child(b)
		b.setup(bp, PA.door_yaw(rm), "Light brazier", {"kind": "chime", "color": Color("6a5e52"), "sign": "BRAZIER"})
		b.add_to_group("hd_takes_torch")
		b.triggered.connect(func(by):
			if PA._held_id(by) != tid:
				b.reset_off()
				Mech._sound(game, "Carry the lit torch to ignite the brazier!", Color(1.0, 0.72, 0.35), bp + Vector3(0, 1.1, 0))
				return
			var fl := Marks.flame(b, 0.75)
			if fl:
				fl.position.y = 0.98
			Yard.did("light")
			Mech._sound(game, "*WHOOSH!* Brazier lit!", Color(1.0, 0.78, 0.32), bp + Vector3(0, 1.2, 0))
			if braz.all(func(x): return x.used_once):
				pc.door.unlock("*CLANK!* All three braziers lit — door unbolted!")
		)
		braz.append(b)
	var tp: Vector3 = rm.pt(r.randf_range(-0.6, 0.6), -0.45, 0.0, 1.5)
	rm.reserve(tp, 1.2, 1.2)
	var torch := Mech.CarryProp.new()
	game.add_child(torch)
	torch.setup(tp, tid, "lit torch", "dungeon_remastered/torch_lit", 0.52, {"lit": true, "sleep": true})
	pc.want_fn = func(hero: Node3D):
		for bi in braz.size():
			var b = braz[bi]
			if not b.used_once:
				return PA.carry_want(hero, "light brazier %d #%d" % [rm.id, bi], torch, b, tid)
		return {"what": "open brazier door %d" % rm.id, "verb": "open", "at": pc.door, "radius": 1.2, "press": "x"}
	return pc


# 47. THROW TO HIT A HIGH BRASS BELL (throw_target)
static func _throw_target(game: Node3D, rm: House.RoomSpec, _r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "throw_target"
	pc.goal_hint = "Pick up the rubber ball and throw it [B] at the high brass bell above the door"
	pc.door = PA.spawn_door(game, rm, "bars", {"hint_locked": "Ring the high brass bell above the door"})
	var bell_p := rm.exit_pos - rm.fwd() * 0.45 + Vector3(0, 3.2, 0)
	var bell := Mech.ActionProp.new()
	game.add_child(bell)
	bell.setup(bell_p, PA.door_yaw(rm), "High brass bell", {"kind": "bell", "tall": 0.68, "hit_triggers": true, "sign": "HIT BELL", "sign_y": 0.85, "solid": false})
	bell.triggered.connect(func(_by):
		Yard.did("throw at")
		pc.door.unlock("*DOOONG!* Bullseye on the high bell!")
	)
	var ball_p: Vector3 = rm.pt(0.0, -0.35, 0.0, 1.5)
	rm.reserve(ball_p, 1.4, 1.4)
	var bid := "throw_ball_%d" % rm.id
	var ball := Mech.CarryProp.new()
	game.add_child(ball)
	ball.setup(ball_p, bid, "red ball", "platformer/ball_blue", 0.36, {"sleep": true})
	var throw_spot := rm.exit_pos - rm.fwd() * 3.8
	# Check ball proximity to bell in flight AND gently arc thrown ball toward bell when facing it!
	pc.tick_fn = func(_d: float, hero: Node3D):
		if bell.used_once or not is_instance_valid(ball):
			return
		if ball.global_position.distance_to(bell_p) < 1.35:
			bell.use(hero)
			return
		if is_instance_valid(hero) and not ball._held and ball.linear_velocity.length() > 3.5:
			var to_bell := (bell_p - ball.global_position)
			if to_bell.length() < 6.5 and ball.linear_velocity.normalized().dot(to_bell.normalized()) > 0.35:
				ball.linear_velocity = to_bell.normalized() * 11.5
	pc.want_fn = func(hero: Node3D):
		var drop := PA._drop_wrong_want(hero, bid)
		if drop:
			return drop
		if PA._held_id(hero) == bid:
			var d := hero.global_position.distance_to(throw_spot)
			if d < 1.6:
				return {"what": "throw ball at bell %d" % rm.id, "verb": "throw", "at": bell, "radius": 0.8, "press": "b"}
			return {"what": "aim at bell %d" % rm.id, "verb": "go", "at": throw_spot, "radius": 0.9}
		var db := hero.global_position.distance_to(ball.global_position)
		return {"what": "pick throw ball %d" % rm.id, "verb": "take", "at": ball, "radius": 0.9, "press": "x" if db < 1.8 else ""}
	return pc


# 48. WASHING MACHINE SPIN CYCLE (machine_cycle)
static func _machine_cycle(game: Node3D, rm: House.RoomSpec, r: RandomNumberGenerator) -> PA.PuzzleCtrl:
	var pc := PA.PuzzleCtrl.new()
	pc.rm = rm
	pc.kind = "machine_cycle"
	pc.goal_hint = "Wash the muddy key-token in the washing machine, then unlock the door"
	var dirty_id := "mud_key_%d" % rm.id
	var clean_id := "clean_key_%d" % rm.id
	pc.door = PA.spawn_door(game, rm, "swing", {"key_needed": clean_id, "hint_locked": "Needs the cleaned brass key"})
	var sp: Dictionary = rm.free_wall_spot(r, 1.3, 1.0, true)
	rm.occupied.append(sp.box)
	var washer := Mech.TimedAppliance.new()
	game.add_child(washer)
	washer.setup(sp.pos, sp.yaw, {"kind": "washer", "accepts": dirty_id, "out_id": clean_id, "out_label": "clean brass key", "out_model": "ultimate_platformer/key", "secs": 5.2})
	var dp: Vector3 = rm.pt(r.randf_range(-0.55, 0.55), -0.38, 0.0, 1.5)
	rm.reserve(dp, 1.3, 1.3)
	var dirty_key := Mech.CarryProp.new()
	game.add_child(dirty_key)
	dirty_key.setup(dp, dirty_id, "muddy key", "ultimaterpg/key1", 0.36, {"sleep": true, "tint": Color("544232")})
	var refs := {"dirty": dirty_key, "clean": null}
	washer.finished.connect(func(_a, out_p): refs.clean = out_p)
	pc.want_fn = func(hero: Node3D):
		if washer.stage == 0:
			return PA.carry_want(hero, "load muddy key %d" % rm.id, refs.dirty, washer, dirty_id)
		if washer.stage == 1:
			var d := hero.global_position.distance_to(washer.global_position)
			return {"what": "start washer %d" % rm.id, "verb": "use", "at": washer, "radius": 1.1, "press": "x" if d < 2.1 else ""}
		if washer.stage == 2:
			return {"what": "wait for wash %d" % rm.id, "verb": "wait", "at": washer, "radius": 1.8, "far": func(): return maxf(0.0, washer.run_secs - washer.elapsed) * 2.5}
		return PA.carry_want(hero, "unlock with clean key %d" % rm.id, refs.clean, pc.door, clean_id)
	return pc
