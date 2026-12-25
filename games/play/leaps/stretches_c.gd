extends RefCounted

const Items := preload("res://kit/items.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Scenery := preload("res://play/leaps/scenery.gd")
const Gadgets := preload("res://play/leaps/gadgets.gd")

const KINDS := [
	"vanishing_rhythm", "zipline_ravine", "crusher_gallery", "firebar_rotunda",
	"saw_viaduct", "spike_cadence", "fire_jet_bridge", "boulder_chute",
	"pressure_plate_crate", "key_and_return", "sluice_valve_climb", "dual_route_split",
	"timed_switch_dash", "domino_bridge", "beacon_torch_carry", "sorting_pedestals",
	"guardian_bridge",
]


static func build(kind: String, ctx: Dictionary) -> void:
	match kind:
		"vanishing_rhythm": _vanishing_rhythm(ctx)
		"zipline_ravine": _zipline_ravine(ctx)
		"crusher_gallery": _crusher_gallery(ctx)
		"firebar_rotunda": _firebar_rotunda(ctx)
		"saw_viaduct": _saw_viaduct(ctx)
		"spike_cadence": _spike_cadence(ctx)
		"fire_jet_bridge": _fire_jet_bridge(ctx)
		"boulder_chute": _boulder_chute(ctx)
		"pressure_plate_crate": _pressure_plate_crate(ctx)
		"key_and_return": _key_and_return(ctx)
		"sluice_valve_climb": _sluice_valve_climb(ctx)
		"dual_route_split": _dual_route_split(ctx)
		"timed_switch_dash": _timed_switch_dash(ctx)
		"domino_bridge": _domino_bridge(ctx)
		"beacon_torch_carry": _beacon_torch_carry(ctx)
		"sorting_pedestals": _sorting_pedestals(ctx)
		"guardian_bridge": _guardian_bridge(ctx)


static func _spot(ctx: Dictionary, name_: String, at: Vector3, rad := 1.4) -> String:
	ctx.spots.append([name_, at, rad])
	return name_


static func _road(ctx: Dictionary, a: String, b: String, how := "walk", open := Callable(), both := true) -> void:
	ctx.roads.append([a, b, how, open, both])


static func _vanishing_rhythm(ctx: Dictionary) -> void:
	ctx.title = "Phased Crystals"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var t_on: float = lerpf(3.0, 2.1, ctx.hard)
	var t_off: float = lerpf(1.3, 1.7, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	var z := -3.2
	var cols := ["cyan", "gold", "purple", "cyan", "gold"]
	for i in 5:
		z -= 3.55
		var x := m * sin(float(i) * 1.2) * 1.4
		Items.vanish(ctx.root, Vector3(x, 0.0, z), {
			"size": Vector3(2.5, 0.42, 2.5), "on": t_on, "off": t_off,
			"shift": float(i % 2) * 0.35, "color": cols[i], "known": false,
		})
		var sn := _spot(ctx, "vn%d" % i, Vector3(x, 0.0, z), 1.4)
		_road(ctx, prev, sn, "jump")
		prev = sn
	var end_z := z - 4.2
	Scenery.deck(p, Vector3(0, 0.1, end_z), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 0.1, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _zipline_ravine(ctx: Dictionary) -> void:
	ctx.title = "Ravine Zipline"
	ctx.kill_y = -8.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.2, 0.8, 5.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Climb stairs up to launch tower (y = 4.6)
	p.stairs(Vector3(0, 0, -3.2), Vector3(0, 4.6, -10.2), 2.8, realm.floor, {"solid": true, "side": realm.wall})
	Scenery.deck(p, Vector3(0, 4.6, -12.6), Vector3(5.2, 0.85, 5.0), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "tow", Vector3(0, 4.6, -11.5), 1.6)
	_road(ctx, "s0", "tow", "walk")
	# Far landing pier down across the gorge
	var land_pos := Vector3(0, 0.6, -34.0)
	Scenery.deck(p, land_pos, Vector3(6.6, 0.9, 6.8), realm, ctx.kill_y)
	var zip_at := Vector3(0, 4.6, -14.2)
	var st := {"rode": false}
	var zp := Items.zip(ctx.root, zip_at, {
		"to": ctx.origin + land_pos + Vector3(0, 0.4, 2.2), "high": 2.4, "speed": 11.5, "known": false,
		"then": func(_by):
			if not st.rode:
				st.rode = true
				var sub: float = ctx.share * 0.30
				ctx.paid += sub
				Yard.gain(sub, "rode the ravine zipline")
	})
	ctx.things.append([zp, "zipline", {"use": true, "size": Vector3(1.2, 2.6, 1.2)}])
	_spot(ctx, "zip", zip_at + Vector3(0, 0, 0.7), 1.4)
	_spot(ctx, "land", land_pos + Vector3(0, 0, 1.6), 2.0)
	ctx.goal_pos = land_pos + Vector3(0, 0, -1.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "tow", "zip", "walk")
	_road(ctx, "zip", "land", "ride")
	_road(ctx, "land", "goal", "walk")
	ctx.want_fn = func(c: Dictionary, h: Node3D) -> Dictionary:
		var lz: float = h.global_position.z - c.origin.z
		if lz > -22.0 and zp.by == null:
			var wp: Vector3 = c.origin + zip_at
			var w := {"what": "grab_zipline", "verb": "ride", "at": wp, "radius": 0.55}
			if h.global_position.distance_to(wp) < 1.9:
				w.press = "x"
			return w
		return {}
	ctx.span_z = 40.0


static func _crusher_gallery(ctx: Dictionary) -> void:
	ctx.title = "Crusher Hall"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var span := 24.0
	Scenery.deck(p, Vector3(0, 0, -span * 0.5 + 1.5), Vector3(5.2, 0.85, span + 3.0), realm, ctx.kill_y)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.5, 0, -11.5), Vector3(0.5, 4.6, 20.0), realm.wall)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	var prev := "s0"
	var zs := [-5.6, -11.6, -17.6]
	for i in zs.size():
		var gz: float = zs[i]
		var cr := Items.crusher(ctx.root, Vector3(0, 0, gz), {
			"size": Vector3(3.6, 1.6, 2.2), "up": 3.1,
			"rise": lerpf(1.9, 1.3, ctx.hard), "off": lerpf(1.4, 0.9, ctx.hard), "on": 0.7,
			"shift": float(i) * 0.33, "known": false,
		})
		ctx.things.append([cr, "crusher", {"hurts": true, "size": Vector3(3.6, 1.6, 2.2)}])
		var sn := _spot(ctx, "cr%d" % i, Vector3(0, 0, gz - 2.8), 1.4)
		_road(ctx, prev, sn, "walk")
		prev = sn
	ctx.goal_pos = Vector3(0, 0, -22.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 28.0


static func _firebar_rotunda(ctx: Dictionary) -> void:
	ctx.title = "Sweeping Rotundas"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var spd: float = lerpf(1.1, 1.85, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	var z := -3.2
	for i in 2:
		z -= 6.2
		Scenery.deck(p, Vector3(0, 0, z), Vector3(6.4, 0.8, 6.4), realm, ctx.kill_y, realm.accent if i == 0 else realm.floor)
		var b := Items.bar(ctx.root, Vector3(0, 0, z), {
			"kind": "fire" if i == 0 else "log", "long": 3.0,
			"speed": spd * (1.0 if i == 0 else -1.0), "arms": 1 if ctx.hard < 0.6 else 2,
			"high": 0.62, "known": false,
		})
		ctx.things.append([b, "sweep bar", {"hurts": true, "size": Vector3(6.0, 0.8, 6.0)}])
		var sa := _spot(ctx, "fb%da" % i, Vector3(0, 0, z + 2.4), 1.4)
		var sb := _spot(ctx, "fb%db" % i, Vector3(ctx.mirror * 1.9, 0, z), 1.4)
		var sc := _spot(ctx, "fb%dc" % i, Vector3(0, 0, z - 2.4), 1.4)
		_road(ctx, prev, sa, "jump")
		_road(ctx, sa, sb, "walk")
		_road(ctx, sb, sc, "walk")
		prev = sc
		z -= 4.2
	var end_z := z - 3.6
	Scenery.deck(p, Vector3(0, 0.1, end_z), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(0, 0.1, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _saw_viaduct(ctx: Dictionary) -> void:
	ctx.title = "Sawblade Trestle"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var spd: float = lerpf(2.0, 3.3, ctx.hard)
	var span := 24.0
	Scenery.deck(p, Vector3(0, 0, -span * 0.5 + 1.5), Vector3(4.6, 0.8, span + 3.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	var prev := "s0"
	var zs := [-5.5, -11.5, -17.5]
	for i in zs.size():
		var gz: float = zs[i]
		var sw := Items.saw(ctx.root, Vector3(0, 0.05, gz), {
			"track": [Vector3(-1.9, 0, 0), Vector3(1.9, 0, 0)], "radius": 0.72,
			"speed": spd, "shift": float(i) * 0.35, "known": false,
		})
		ctx.things.append([sw, "sawblade", {"hurts": true, "size": Vector3(1.5, 1.0, 0.4)}])
		var sn := _spot(ctx, "sw%d" % i, Vector3(0, 0, gz - 2.6), 1.5)
		_road(ctx, prev, sn, "jump")
		prev = sn
	ctx.goal_pos = Vector3(0, 0, -22.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 28.0


static func _spike_cadence(ctx: Dictionary) -> void:
	ctx.title = "Spike Causeway"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var span := 23.0
	Scenery.deck(p, Vector3(0, 0, -span * 0.5 + 1.5), Vector3(4.8, 0.8, span + 3.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	var prev := "s0"
	var zs := [-5.0, -9.5, -14.0, -18.5]
	for i in zs.size():
		var gz: float = zs[i]
		var sk := Items.spikes(ctx.root, Vector3(0, 0.0, gz), {
			"size": Vector2(4.2, 2.4), "on": lerpf(1.1, 1.5, ctx.hard), "off": lerpf(2.2, 1.5, ctx.hard),
			"warn": 0.55, "shift": float(i) * 0.25, "known": false,
		})
		ctx.things.append([sk, "spikes", {"hurts": true, "size": Vector3(4.2, 0.7, 2.4)}])
		var sn := _spot(ctx, "sp%d" % i, Vector3(0, 0, gz - 2.1), 1.4)
		_road(ctx, prev, sn, "walk")
		prev = sn
	ctx.goal_pos = Vector3(0, 0, -21.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 27.0


static func _fire_jet_bridge(ctx: Dictionary) -> void:
	ctx.title = "Brazier Jets"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var span := 24.0
	Scenery.deck(p, Vector3(0, 0, -span * 0.5 + 1.5), Vector3(4.4, 0.8, span + 3.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	var prev := "s0"
	var zs := [-5.5, -10.5, -15.5, -19.5]
	for i in zs.size():
		var gz: float = zs[i]
		var side: float = m * (1.0 if i % 2 == 0 else -1.0)
		p.box(Vector3(side * 2.35, 0, gz), Vector3(0.55, 1.6, 0.85), realm.wall)
		var jt := Items.jet(ctx.root, Vector3(side * 2.05, 0.75, gz), {
			"long": 3.8, "turn": PI * 0.5 * side,
			"on": lerpf(1.1, 1.6, ctx.hard), "off": lerpf(2.1, 1.5, ctx.hard), "warn": 0.5,
			"shift": float(i) * 0.28, "known": false,
		})
		ctx.things.append([jt, "flame jet", {"hurts": true, "size": Vector3(3.8, 0.8, 0.8)}])
		var sn := _spot(ctx, "fj%d" % i, Vector3(-side * 0.8, 0, gz - 2.0), 1.4)
		_road(ctx, prev, sn, "walk")
		prev = sn
	ctx.goal_pos = Vector3(0, 0, -22.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 28.0


static func _boulder_chute(ctx: Dictionary) -> void:
	ctx.title = "Barrel Ramp"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(6.4, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Wide gentle uphill ramp (rise 3.6 m over 18 m = ~11 deg) with side safety alcoves!
	var r_start := Vector3(0, 0, -3.2)
	var r_end := Vector3(0, 3.6, -21.2)
	p.stairs(r_start, r_end, 5.2, realm.floor, {"solid": true, "side": realm.wall})
	for sx in [-1.0, 1.0]:
		p.beam(r_start + Vector3(sx * 2.8, 0.55, 0), r_end + Vector3(sx * 2.8, 0.55, 0), 0.4, 1.1, realm.trim, true)
	Scenery.deck(p, r_end + Vector3(0, 0, -2.8), Vector3(6.0, 0.9, 5.6), realm, ctx.kill_y, realm.accent)
	# Real loose rolling RigidBody3D barrels tumbling down the ramp!
	var chute := Gadgets.RollingBarrelChute.new()
	var pts := [
		Vector3(-1.3, 4.2, -20.0),
		Vector3(1.3, 3.1, -14.2),
		Vector3(0.0, 2.0, -8.8),
	]
	chute.setup(pts, -2.0, Color("9a6234"), Vector3(0, -0.2, 1.0), ctx.loose)
	ctx.root.add_child(chute)
	_spot(ctx, "b1", Vector3(m * 1.4, 1.2, -9.2), 1.6)
	_spot(ctx, "b2", Vector3(-m * 1.4, 2.4, -15.2), 1.6)
	_spot(ctx, "b3", Vector3(0, 3.6, -21.2), 1.6)
	ctx.goal_pos = r_end + Vector3(0, 0, -3.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "b1", "walk")
	_road(ctx, "b1", "b2", "walk")
	_road(ctx, "b2", "b3", "walk")
	_road(ctx, "b3", "goal", "walk")
	ctx.span_z = 28.0


static func _pressure_plate_crate(ctx: Dictionary) -> void:
	ctx.title = "Counterweight Gate"
	ctx.sub_phrase = "plate"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	# Main courtyard + walled exit gate
	Scenery.deck(p, Vector3(0, 0, -5.0), Vector3(9.4, 0.85, 12.6), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Wall with locked gate at z = -11.2
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 3.1, 0, -11.2), Vector3(3.2, 3.6, 0.7), realm.wall)
	var gt := Items.gate(ctx.root, Vector3(0, 0, -11.2), {"wide": 2.8, "high": 3.0, "shut": true, "known": false})
	ctx.things.append([gt, "locked gate", {"use": true, "size": Vector3(2.8, 3.0, 0.4)}])
	# Loose RigidBody3D crate + glowing floor plate on opposite side
	var crate_pos := Vector3(-m * 2.6, 0.05, -4.6)
	var plate_pos := Vector3(m * 2.4, 0.0, -7.8)
	var cr := Gadgets.make_loose_crate(ctx.root, crate_pos, 0.96, Color("c48442"), "weight_crate", 26.0)
	ctx.loose.append(cr)
	ctx.things.append([cr, "heavy crate", {"use": true, "size": Vector3(1, 1, 1)}])
	var sock := Gadgets.StackSocket.new()
	sock.position = plate_pos
	sock.setup("weight_crate", "weigh down", Color("ff9e38"), 0.0, 1.35)
	ctx.root.add_child(sock)
	var st := {"open": false}
	sock.placed.connect(func(_item):
		st.open = true
		gt.open(Yard.me)
		Yard.did("open")
		var sub: float = ctx.share * 0.40
		ctx.paid += sub
		Yard.gain(sub, "weighed down the gate plate"))
	# Beyond gate: finish deck
	Scenery.deck(p, Vector3(0, 0, -15.6), Vector3(6.4, 0.85, 8.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "cr_p", crate_pos, 1.5)
	_spot(ctx, "pl_p", plate_pos, 1.5)
	_spot(ctx, "gt_a", Vector3(0, 0, -9.6), 1.5)
	_spot(ctx, "gt_b", Vector3(0, 0, -13.0), 1.5)
	ctx.goal_pos = Vector3(0, 0, -17.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "cr_p", "walk")
	_road(ctx, "cr_p", "pl_p", "walk")
	_road(ctx, "s0", "gt_a", "walk")
	_road(ctx, "pl_p", "gt_a", "walk")
	_road(ctx, "gt_a", "gt_b", "door", func(): return st.open)
	_road(ctx, "gt_b", "goal", "walk")
	ctx.want_fn = func(_c: Dictionary, h: Node3D) -> Dictionary:
		if st.open:
			return {}
		if h.hands and h.hands.holds == cr:
			var pw := sock.global_position
			var w := {"what": "place_weight_crate", "verb": "place", "at": pw, "radius": 1.3}
			if h.global_position.distance_to(pw) < 1.82:
				w.press = "x"
			return w
		var cp := cr.global_position
		var w := {"what": "take_weight_crate", "verb": "take", "at": cp, "radius": 1.3}
		if h.global_position.distance_to(cp) < 1.9:
			w.press = "x"
		return w
	ctx.span_z = 24.0


static func _key_and_return(ctx: Dictionary) -> void:
	ctx.title = "Key & Return"
	ctx.sub_phrase = "key"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var key_words := ["crimson", "amber", "cobalt", "jade", "ruby", "brass", "ivory", "copper", "topaz", "silver", "coral", "onyx", "violet", "pearl", "garnet", "ochre", "bronze", "indigo", "slate", "quartz", "scarlet", "azure", "gilded", "saffron"]
	var key_name := "%s key" % key_words[ctx.idx % key_words.size()]
	# Central hub facing the locked gate right ahead (player sees the locked gate immediately!)
	Scenery.deck(p, Vector3(0, 0, -2.5), Vector3(6.4, 0.85, 8.2), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.6), 1.6)
	_spot(ctx, "hub", Vector3(0, 0, -3.5), 1.6)
	_road(ctx, "s0", "hub", "walk")
	# Tall locked gatehouse straight ahead at z = -6.6 (must unlock, cannot vault over!)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.5, 0, -6.6), Vector3(2.4, 5.4, 0.8), realm.wall)
	p.box(Vector3(0, 2.8, -6.6), Vector3(7.4, 2.6, 0.8), realm.wall)
	Items.sign(ctx.root, Vector3(m * 1.8, 0, -4.6), "Key across the wing", {"short": "KEY", "points": "right" if m > 0 else "left", "known": false})
	var st := {"got_key": false, "unlocked": false}
	var dr := Items.door(ctx.root, Vector3(0, 0, -6.6), {
		"key": key_name, "wide": 2.4, "high": 2.8, "known": false,
		"then": func(_by):
			st.unlocked = true
			Yard.did("unlock")
			Yard.did("come back with it")
			var sub: float = ctx.share * 0.25
			ctx.paid += sub
			Yard.gain(sub, "returned and unlocked gate")
	})
	ctx.things.append([dr, "locked door", {"use": true, "size": Vector3(2.4, 2.8, 0.4)}])
	# Side obstacle wing out to the key terrace!
	var gap := minf(3.6, ctx.leap_1 * 0.65)
	var w1 := Vector3(m * (3.2 + gap + 1.8), 0.3, -3.5)
	var w2 := Vector3(m * (3.2 + gap + 1.8 + 4.4 + gap), 0.8, -3.5)
	Scenery.deck(p, w1, Vector3(3.6, 0.75, 3.6), realm, ctx.kill_y, realm.trim)
	Scenery.deck(p, w2, Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y, realm.accent)
	var k_item := Items.key(ctx.root, w2 + Vector3(0, 0.1, 0), {
		"name": key_name, "color": "red", "known": false,
		"then": func(_by):
			st.got_key = true
			var sub: float = ctx.share * 0.35
			ctx.paid += sub
			Yard.gain(sub, "fetched the gate key")
	})
	ctx.things.append([k_item, "passkey", {"good": true, "size": Vector3(0.6, 0.9, 0.6)}])
	# Finish courtyard behind the locked door
	Scenery.deck(p, Vector3(0, 0, -11.2), Vector3(6.2, 0.85, 8.6), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "k1", w1, 1.5)
	_spot(ctx, "k2", w2, 1.6)
	_spot(ctx, "da", Vector3(0, 0, -5.2), 1.4)
	_spot(ctx, "db", Vector3(0, 0, -8.2), 1.4)
	ctx.goal_pos = Vector3(0, 0, -13.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "hub", "k1", "jump")
	_road(ctx, "k1", "k2", "jump")
	_road(ctx, "hub", "da", "walk")
	_road(ctx, "da", "db", "door", func(): return st.got_key or st.unlocked)
	_road(ctx, "db", "goal", "walk")
	ctx.want_fn = func(c: Dictionary, h: Node3D) -> Dictionary:
		if not st.got_key:
			return {"what": "fetch_key", "verb": "take", "at": c.origin + w2, "radius": 1.0}
		if not st.unlocked:
			var dp: Vector3 = c.origin + Vector3(0, 0, -6.6)
			var w := {"what": "unlock_gate", "verb": "unlock", "at": dp, "radius": 1.5}
			if h.global_position.distance_to(dp) < 2.2:
				w.press = "x"
			return w
		return {}
	ctx.span_z = 22.0


static func _sluice_valve_climb(ctx: Dictionary) -> void:
	ctx.title = "Sluice Well"
	ctx.sub_phrase = "valve"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	# Enclosed dry stone well (high balcony at y = 5.0 m unreachable until flooded!)
	var cw := 11.0
	var cd := 13.0
	var cz := -4.8
	var top_y := 5.0
	p.box(Vector3(0, -1.0, cz), Vector3(cw, 1.0, cd), realm.floor)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * (cw * 0.5 + 0.4), 0, cz), Vector3(0.8, top_y + 1.2, cd + 1.0), realm.wall)
	p.box(Vector3(0, 0, cz + cd * 0.5 + 0.4), Vector3(cw + 1.6, 3.0, 0.8), realm.wall)
	p.box(Vector3(0, 0, cz - cd * 0.5 - 0.4), Vector3(cw + 1.6, top_y, 0.8), realm.wall)
	ctx.start_pos = Vector3(0, 0.15, 0.2)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Water starts very shallow (0.3 m) and floods up to 4.9 m when the brass sluice wheel is turned!
	var rw := Gadgets.RisingWater.new()
	rw.position = Vector3(0, 0, cz)
	rw.setup(Vector2(cw - 0.2, cd - 0.2), 0.0, 0.25, top_y - 0.1, "valve", 2.2, realm.water_color)
	ctx.root.add_child(rw)
	# Valve pedestal on a low side stone step
	var v_pos := Vector3(m * 3.2, 0.6, -5.0)
	Scenery.deck(p, v_pos, Vector3(2.8, 0.6, 2.8), realm, ctx.kill_y, realm.trim, false)
	var valve := Gadgets.SluiceValve.new()
	valve.position = v_pos
	valve.setup()
	ctx.root.add_child(valve)
	ctx.things.append([valve, "sluice wheel", {"use": true, "size": Vector3(0.9, 1.2, 0.9)}])
	var st := {"flooded": false}
	valve.turned_on.connect(func():
		st.flooded = true
		rw.flood()
		var sub: float = ctx.share * 0.40
		ctx.paid += sub
		Yard.gain(sub, "turned sluice wheel to flood well"))
	# High exit terrace at the back edge of the well (y = top_y) with wide easy climb-out step
	Scenery.deck(p, Vector3(0, top_y, -14.4), Vector3(8.0, 0.9, 6.4), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "vlv", v_pos + Vector3(-m * 0.9, 0, 0), 1.5)
	_spot(ctx, "swim_up", Vector3(0, top_y - 0.4, -10.2), 2.0)
	_spot(ctx, "edge", Vector3(0, top_y, -11.6), 1.8)
	ctx.goal_pos = Vector3(0, top_y, -15.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "vlv", "walk")
	_road(ctx, "vlv", "swim_up", "swim", func(): return st.flooded)
	_road(ctx, "swim_up", "edge", "swim", func(): return st.flooded and rw.cur_h > top_y - 1.2)
	_road(ctx, "edge", "goal", "walk")
	ctx.want_fn = func(_c: Dictionary, h: Node3D) -> Dictionary:
		if not st.flooded:
			var vp := valve.global_position
			var w := {"what": "turn_sluice_wheel", "verb": "turn", "at": vp, "radius": 1.3}
			if h.global_position.distance_to(vp) < 2.0:
				w.press = "x"
			return w
		return {}
	ctx.span_z = 22.0


static func _dual_route_split(ctx: Dictionary) -> void:
	ctx.title = "Twin Paths"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var chose := {"done": false}
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(6.4, 0.8, 5.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Route A (Left / high expressway): spring pad -> high narrow beam -> drop onto finish!
	var a1 := Vector3(-m * 4.2, 0.0, -5.6)
	Scenery.deck(p, a1, Vector3(3.2, 0.7, 3.2), realm, ctx.kill_y, realm.accent)
	var a2 := Vector3(-m * 4.2, 3.4, -12.6)
	Scenery.deck(p, a2, Vector3(3.0, 0.7, 3.2), realm, ctx.kill_y, realm.trim)
	Items.spring(ctx.root, a1, {"to": ctx.origin + a2 + Vector3(0, 0.3, 0.5), "up": 2.4, "known": false})
	p.beam(a2 + Vector3(0, -0.2, -1.4), Vector3(-m * 1.4, 3.2, -21.2), 0.78, 0.4, realm.wood, true)
	# Route B (Right / sturdy lower road): wide stairs -> moving bridge -> climb up to finish!
	var b1 := Vector3(m * 4.6, 0.0, -7.2)
	Scenery.deck(p, b1, Vector3(3.8, 0.75, 5.8), realm, ctx.kill_y)
	p.bridge(Vector3(m * 2.2, 0, -3.5), Vector3(m * 4.6, 0, -4.4), 2.4, "wood", realm.wood, 6.0)
	p.stairs(Vector3(m * 4.6, 0.0, -10.1), Vector3(m * 4.6, 2.2, -16.8), 2.8, realm.floor, {"solid": true, "side": realm.wall})
	Scenery.deck(p, Vector3(m * 4.6, 2.2, -18.8), Vector3(3.8, 0.75, 4.0), realm, ctx.kill_y, realm.trim)
	p.bridge(Vector3(m * 3.4, 2.2, -20.6), Vector3(m * 1.8, 2.2, -22.2), 2.4, "wood", realm.wood, 6.0)
	# Converging finish plaza
	Scenery.deck(p, Vector3(0, 2.2, -24.8), Vector3(7.2, 0.9, 6.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "a1", a1, 1.3)
	_spot(ctx, "a2", a2, 1.5)
	_spot(ctx, "b1", b1, 1.6)
	_spot(ctx, "b2", Vector3(m * 4.6, 2.2, -18.8), 1.6)
	ctx.goal_pos = Vector3(0, 2.2, -25.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "a1", "jump")
	_road(ctx, "a1", "a2", "jump")
	_road(ctx, "a2", "goal", "walk")
	_road(ctx, "s0", "b1", "walk")
	_road(ctx, "b1", "b2", "walk")
	_road(ctx, "b2", "goal", "walk")
	ctx.tick_fn = func(_d: float, h: Node3D):
		if not chose.done:
			var lp: Vector3 = h.global_position - ctx.origin
			if lp.z < -8.0:
				chose.done = true
				Yard.did("choose the way")
				if lp.y > 2.5:
					Yard.did("short cut")
	ctx.span_z = 32.0


static func _timed_switch_dash(ctx: Dictionary) -> void:
	ctx.title = "Clockwork Gate"
	ctx.sub_phrase = "timed"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var secs: float = lerpf(11.0, 7.2, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -1.6), Vector3(5.6, 0.8, 6.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Stepping stones to the timed gate
	Scenery.deck(p, Vector3(-m * 1.4, 0.2, -7.8), Vector3(3.4, 0.7, 3.6), realm, ctx.kill_y, realm.trim)
	Scenery.deck(p, Vector3(m * 1.4, 0.4, -13.4), Vector3(3.4, 0.7, 3.6), realm, ctx.kill_y, realm.accent)
	# Far fortress wall + timed gate at z = -19.2
	Scenery.deck(p, Vector3(0, 0.4, -22.2), Vector3(6.8, 0.85, 8.8), realm, ctx.kill_y)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.5, 0.4, -19.2), Vector3(2.2, 3.6, 0.7), realm.wall)
	var gt := Items.gate(ctx.root, Vector3(0, 0.4, -19.2), {"wide": 2.8, "high": 3.0, "shut": true, "known": false})
	var st := {"open": false, "left": 0.0, "passed": false}
	var btn := Items.step(ctx.root, Vector3(0, 0.0, -3.4), {
		"name": "timer plate", "back": secs, "known": false,
		"then": func(_by):
			st.open = true
			st.left = secs
			gt.open(Yard.me)
			Yard.did("timed switch")
	})
	btn.changed.connect(func(on: bool):
		st.open = on
		if not on and not st.passed:
			gt.close())
	ctx.things.append([btn, "timer switch", {"use": true, "size": Vector3(1.4, 0.3, 1.4)}])
	_spot(ctx, "bt", Vector3(0, 0, -3.4), 1.4)
	_spot(ctx, "st1", Vector3(-m * 1.4, 0.2, -7.8), 1.5)
	_spot(ctx, "st2", Vector3(m * 1.4, 0.4, -13.4), 1.5)
	_spot(ctx, "ga", Vector3(0, 0.4, -18.2), 1.4)
	_spot(ctx, "gb", Vector3(0, 0.4, -20.8), 1.4)
	ctx.goal_pos = Vector3(0, 0.4, -24.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "bt", "walk")
	_road(ctx, "bt", "st1", "jump")
	_road(ctx, "st1", "st2", "jump")
	_road(ctx, "st2", "ga", "jump")
	_road(ctx, "ga", "gb", "door", func(): return st.open or st.passed)
	_road(ctx, "gb", "goal", "walk")
	ctx.tick_fn = func(d: float, h: Node3D):
		if st.open:
			st.left = maxf(0.0, st.left - d)
		if not st.passed and (h.global_position.z - ctx.origin.z) < -20.0:
			st.passed = true
			Yard.did("in time")
	ctx.want_fn = func(c: Dictionary, _h: Node3D) -> Dictionary:
		if not st.open and not st.passed:
			return {"what": "press_timed_switch", "verb": "step on", "at": c.origin + Vector3(0, 0, -3.4), "radius": 0.9}
		return {}
	ctx.span_z = 30.0


static func _domino_bridge(ctx: Dictionary) -> void:
	ctx.title = "Fallen Obelisk"
	ctx.sub_phrase = "topple"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	Scenery.deck(p, Vector3(0, 0, -1.6), Vector3(5.6, 0.85, 6.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Wide 5.0 m chasm ahead — far ledge sits slightly lower so toppled obelisk bridges cleanly!
	var far_z := -12.6
	Scenery.deck(p, Vector3(0, -0.35, far_z), Vector3(6.0, 0.9, 6.2), realm, ctx.kill_y, realm.accent)
	# Tall loose RigidBody3D obelisk standing at the brink (z = -4.3)
	var pil := Gadgets.DominoPillar.new()
	pil.position = Vector3(0, 0.02, -4.3)
	pil.setup(5.8, 2.0, 0.72, Color("a89c88"), Vector3(0, 0, -1))
	ctx.root.add_child(pil)
	ctx.loose.append(pil)
	ctx.things.append([pil, "stone obelisk", {"use": true, "size": Vector3(2.0, 5.8, 0.72)}])
	# Catch shelf below far edge so the fallen pillar lies level & solid!
	p.box(Vector3(0, -1.2, -9.6), Vector3(2.8, 0.45, 1.2), realm.trim)
	var st := {"fallen": false}
	pil.toppled_down.connect(func():
		st.fallen = true
		var sub: float = ctx.share * 0.40
		ctx.paid += sub
		Yard.gain(sub, "toppled the obelisk bridge"))
	_spot(ctx, "push_pt", Vector3(0, 0, -3.1), 1.4)
	_spot(ctx, "br_mid", Vector3(0, 0.25, -7.2), 1.5)
	_spot(ctx, "far", Vector3(0, -0.35, -10.5), 1.6)
	ctx.goal_pos = Vector3(0, -0.35, -13.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "push_pt", "walk")
	_road(ctx, "push_pt", "br_mid", "walk", func(): return st.fallen)
	_road(ctx, "br_mid", "far", "walk", func(): return st.fallen)
	_road(ctx, "far", "goal", "walk")
	ctx.want_fn = func(c: Dictionary, _h: Node3D) -> Dictionary:
		if not st.fallen:
			return {"what": "topple_obelisk", "verb": "push", "at": c.origin + Vector3(0, 0, -4.5), "radius": 0.6}
		return {}
	ctx.span_z = 22.0


static func _beacon_torch_carry(ctx: Dictionary) -> void:
	ctx.title = "Signal Flame"
	ctx.sub_phrase = "torch"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -1.8), Vector3(6.8, 0.85, 6.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Campfire + burnable carryable torch on the starting terrace
	var camp := Items.fire(ctx.root, Vector3(-m * 2.1, 0, -2.6), {"kind": "camp fire", "lit": true, "known": false})
	var torch := Items.thing(ctx.root, "torch", Vector3(m * 2.0, 0, -2.2), {"burns": true, "state": "lit", "color": "orange", "known": false})
	ctx.things.append([torch, "lit torch", {"use": true, "good": true, "size": Vector3(0.4, 0.8, 0.4)}])
	# Stepping islands across chasm to the unlit brazier & exit gate
	Scenery.deck(p, Vector3(0, 0.2, -8.2), Vector3(3.6, 0.75, 3.6), realm, ctx.kill_y, realm.trim)
	Scenery.deck(p, Vector3(0, 0.3, -14.8), Vector3(6.8, 0.85, 6.6), realm, ctx.kill_y)
	# Gate behind the brazier blocking finish platform
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.5, 0.3, -18.0), Vector3(2.2, 3.6, 0.7), realm.wall)
	var gt := Items.gate(ctx.root, Vector3(0, 0.3, -18.0), {"wide": 2.6, "high": 2.8, "shut": true, "known": false})
	var st := {"lit": false}
	var braz := Items.fire(ctx.root, Vector3(m * 1.4, 0.3, -15.4), {
		"kind": "brazier", "lit": false, "free": false, "opens": gt, "known": false,
		"then": func(_by):
			st.lit = true
			Yard.did("light")
			var sub: float = ctx.share * 0.40
			ctx.paid += sub
			Yard.gain(sub, "lit the signal brazier")
	})
	ctx.things.append([braz, "unlit brazier", {"use": true, "size": Vector3(0.9, 1.1, 0.9)}])
	Scenery.deck(p, Vector3(0, 0.3, -22.2), Vector3(5.8, 0.85, 7.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "tr", Vector3(m * 2.0, 0, -2.2), 1.4)
	_spot(ctx, "mid", Vector3(0, 0.2, -8.2), 1.5)
	_spot(ctx, "brz", Vector3(m * 1.4, 0.3, -14.2), 1.5)
	_spot(ctx, "ga", Vector3(0, 0.3, -16.8), 1.4)
	_spot(ctx, "gb", Vector3(0, 0.3, -19.5), 1.4)
	ctx.goal_pos = Vector3(0, 0.3, -23.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "tr", "walk")
	_road(ctx, "s0", "mid", "jump")
	_road(ctx, "tr", "mid", "jump")
	_road(ctx, "mid", "brz", "jump")
	_road(ctx, "brz", "ga", "walk")
	_road(ctx, "ga", "gb", "door", func(): return st.lit)
	_road(ctx, "gb", "goal", "walk")
	ctx.want_fn = func(_c: Dictionary, h: Node3D) -> Dictionary:
		if st.lit:
			return {}
		if h.hands and h.hands.holds == torch:
			var bp := braz.global_position
			var w := {"what": "light_brazier", "verb": "light", "at": bp, "radius": 1.6}
			if h.global_position.distance_to(bp) < 2.2:
				w.press = "x"
			return w
		var tp := torch.global_position
		var w := {"what": "take_lit_torch", "verb": "take", "at": tp, "radius": 1.3}
		if h.global_position.distance_to(tp) < 1.9:
			w.press = "x"
		return w
	ctx.span_z = 29.0


static func _sorting_pedestals(ctx: Dictionary) -> void:
	ctx.title = "Sun & Moon Plinths"
	ctx.sub_phrase = "sort"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -5.2), Vector3(10.0, 0.85, 13.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Wall & exit gate at z = -11.6
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 3.2, 0, -11.6), Vector3(3.6, 3.6, 0.7), realm.wall)
	var gt := Items.gate(ctx.root, Vector3(0, 0, -11.6), {"wide": 2.8, "high": 3.0, "shut": true, "known": false})
	# Two distinct real loose RigidBody3D tokens (Sun gold, Moon cyan) placed on opposite sides from their matching pedestals!
	var sun_t := Gadgets.make_loose_token(ctx.root, Vector3(-m * 3.2, 0.05, -3.4), Color("ffcf38"), "sun", "sun_token")
	var moon_t := Gadgets.make_loose_token(ctx.root, Vector3(m * 3.2, 0.05, -3.4), Color("48c8ff"), "moon", "moon_token")
	ctx.loose.append_array([sun_t, moon_t])
	ctx.things.append([sun_t, "sun block", {"use": true, "good": true, "size": Vector3(0.7, 0.7, 0.7)}])
	ctx.things.append([moon_t, "moon block", {"use": true, "good": true, "size": Vector3(0.7, 0.7, 0.7)}])
	# Crossed matching pedestals (so player must recognize color/symbol and sort each to its match!)
	var sun_s := Gadgets.StackSocket.new()
	sun_s.position = Vector3(m * 2.8, 0.0, -8.8)
	sun_s.setup("sun_token", "sort", Color("ffcf38"), 0.0, 1.15)
	ctx.root.add_child(sun_s)
	var moon_s := Gadgets.StackSocket.new()
	moon_s.position = Vector3(-m * 2.8, 0.0, -8.8)
	moon_s.setup("moon_token", "sort", Color("48c8ff"), 0.0, 1.15)
	ctx.root.add_child(moon_s)
	var st := {"sun": false, "moon": false, "open": false}
	var on_placed := func(which: String):
		st[which] = true
		var sub: float = ctx.share * 0.25
		ctx.paid += sub
		Yard.gain(sub, "sorted " + which + " block")
		if st.sun and st.moon and not st.open:
			st.open = true
			gt.open(Yard.me)
			Yard.did("open")
	sun_s.placed.connect(func(_item): on_placed.call("sun"))
	moon_s.placed.connect(func(_item): on_placed.call("moon"))
	Scenery.deck(p, Vector3(0, 0, -16.2), Vector3(6.2, 0.85, 8.4), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "mid", Vector3(0, 0, -5.6), 2.0)
	_spot(ctx, "ga", Vector3(0, 0, -10.0), 1.5)
	_spot(ctx, "gb", Vector3(0, 0, -13.4), 1.5)
	ctx.goal_pos = Vector3(0, 0, -17.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "mid", "walk")
	_road(ctx, "mid", "ga", "walk")
	_road(ctx, "ga", "gb", "door", func(): return st.open)
	_road(ctx, "gb", "goal", "walk")
	ctx.want_fn = func(_c: Dictionary, h: Node3D) -> Dictionary:
		if st.open:
			return {}
		var tok: RigidBody3D = sun_t if not st.sun else moon_t
		var sock: Node3D = sun_s if not st.sun else moon_s
		var lbl: String = "sun" if not st.sun else "moon"
		if h.hands and h.hands.holds == tok:
			var sp_w := sock.global_position
			var w := {"what": "place_" + lbl, "verb": "sort", "at": sp_w, "radius": 1.3}
			if h.global_position.distance_to(sp_w) < 1.82:
				w.press = "x"
			return w
		var tp := tok.global_position
		var w := {"what": "take_" + lbl, "verb": "take", "at": tp, "radius": 1.3}
		if h.global_position.distance_to(tp) < 1.9:
			w.press = "x"
		return w
	ctx.span_z = 24.0


static func _guardian_bridge(ctx: Dictionary) -> void:
	ctx.title = "Wardens' Bridge"
	ctx.sub_phrase = "guardian"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var span := 24.0
	Scenery.deck(p, Vector3(0, 0, -span * 0.5 + 1.5), Vector3(5.4, 0.85, span + 3.0), realm, ctx.kill_y)
	# Decorative bridge battlements along edges
	for sx in [-1.0, 1.0]:
		p.battlement(Vector3(sx * 2.55, 0, -2.5), Vector3(sx * 2.55, 0, -20.5), realm.wall, 0.35)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	_spot(ctx, "b1", Vector3(0, 0, -8.0), 1.8)
	_spot(ctx, "b2", Vector3(0, 0, -15.5), 1.8)
	ctx.goal_pos = Vector3(0, 0, -22.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "b1", "walk")
	_road(ctx, "b1", "b2", "walk")
	_road(ctx, "b2", "goal", "walk")
	seed(ctx.look_seed + 101)
	var kinds := ["slime", "goblin", "skeleton"]
	var fk1: String = kinds[ctx.r.randi() % kinds.size()]
	var f1 := Foe.new(fk1, {"does": "patrol", "path": [ctx.origin + Vector3(-1.4, 0, -8.5), ctx.origin + Vector3(1.4, 0, -8.5)], "hearts": 2.0, "sight": 11.0})
	f1.position = Vector3(0, 0.1, -8.5)
	ctx.root.add_child(f1)
	if ctx.hard > 0.35:
		var fk2: String = kinds[(ctx.r.randi() + 1) % kinds.size()]
		var f2 := Foe.new(fk2, {"does": "patrol", "path": [ctx.origin + Vector3(1.4, 0, -15.5), ctx.origin + Vector3(-1.4, 0, -15.5)], "hearts": 2.0, "sight": 11.0})
		f2.position = Vector3(0, 0.1, -15.5)
		ctx.root.add_child(f2)
	ctx.span_z = 28.0
