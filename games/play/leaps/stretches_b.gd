extends RefCounted

const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Scenery := preload("res://play/leaps/scenery.gd")
const Gadgets := preload("res://play/leaps/gadgets.gd")

const KINDS := [
	"tower_spiral", "crumbling_floor", "rolling_drums", "rhythm_gates",
	"low_tunnels", "tightrope_crossing", "cannon_leap", "curving_slide",
	"water_currents", "bubble_vents", "call_the_lift", "crate_stairs",
	"cabin_wheel", "swinging_hammers", "rising_water", "drifting_floes",
	"pole_chain", "rooftop_gaps", "giants_staircase",
]


static func build(kind: String, ctx: Dictionary) -> void:
	match kind:
		"tower_spiral": _tower_spiral(ctx)
		"crumbling_floor": _crumbling_floor(ctx)
		"rolling_drums": _rolling_drums(ctx)
		"rhythm_gates": _rhythm_gates(ctx)
		"low_tunnels": _low_tunnels(ctx)
		"tightrope_crossing": _tightrope_crossing(ctx)
		"cannon_leap": _cannon_leap(ctx)
		"curving_slide": _curving_slide(ctx)
		"water_currents": _water_currents(ctx)
		"bubble_vents": _bubble_vents(ctx)
		"call_the_lift": _call_the_lift(ctx)
		"crate_stairs": _crate_stairs(ctx)
		"cabin_wheel": _cabin_wheel(ctx)
		"swinging_hammers": _swinging_hammers(ctx)
		"rising_water": _rising_water(ctx)
		"drifting_floes": _drifting_floes(ctx)
		"pole_chain": _pole_chain(ctx)
		"rooftop_gaps": _rooftop_gaps(ctx)
		"giants_staircase": _giants_staircase(ctx)


static func _spot(ctx: Dictionary, name_: String, at: Vector3, rad := 1.4) -> String:
	ctx.spots.append([name_, at, rad])
	return name_


static func _road(ctx: Dictionary, a: String, b: String, how := "walk", open := Callable(), both := true) -> void:
	ctx.roads.append([a, b, how, open, both])


static func _tower_spiral(ctx: Dictionary) -> void:
	ctx.title = "Spire Spiral"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var mid := Vector3(0, 0, -9.2)
	var up := lerpf(6.2, 7.8, ctx.hard)
	var near_r := 2.6
	var far_r := 4.8
	Scenery.deck(p, Vector3(0, 0, -1.2), Vector3(5.0, 0.8, 6.2), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Central stone tower shaft rising into the sky
	p.turned(mid - Vector3(0, 6.0, 0), [[near_r + 0.3, 0.0], [near_r, 6.0], [near_r, 6.0 + up], [near_r + 0.25, 6.0 + up + 0.4]], realm.wall, 16, true)
	# External spiral stairs wrapping 1 full turn around the tower (starts at angle 0 = +z toward player!)
	var turns := m * 1.0
	p.spiral(mid, up, near_r, far_r, realm.floor, 0.0, turns, {"side": realm.trim})
	# Spots every 1/8 turn along the spiral mid-radius
	var r_mid := (near_r + far_r) * 0.5
	var prev := "s0"
	for i in 9:
		var f := float(i) / 8.0
		var ang := TAU * turns * f
		var sp_pos := mid + Vector3(sin(ang) * r_mid, f * up + 0.1, cos(ang) * r_mid)
		var sn := _spot(ctx, "sp%d" % i, sp_pos, 1.4)
		_road(ctx, prev, sn, "walk")
		prev = sn
		if i % 2 == 1:
			Items.coin(ctx.root, sp_pos + Vector3(0, 0.45, 0), {"known": false})
	# Crown parapet on top of the tower + connecting landing from end of spiral (at angle 0 = +z)
	p.slice(mid + Vector3(0, up, 0), 0.0, near_r + 0.4, 0.0, TAU, realm.accent, 0.4)
	Scenery.deck(p, mid + Vector3(0, up, r_mid - 0.3), Vector3(2.8, 0.5, 2.8), realm, ctx.kill_y, realm.trim, false)
	ctx.goal_pos = mid + Vector3(0, up, 0.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 22.0


static func _crumbling_floor(ctx: Dictionary) -> void:
	ctx.title = "Shattered Causeway"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var holds := lerpf(0.88, 0.50, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	var z := -3.2
	var x := 0.0
	for i in 7:
		z -= 3.15
		if i == 3:
			# Solid midpoint refuge stone
			Scenery.deck(p, Vector3(x, 0, z), Vector3(3.6, 0.75, 3.2), realm, ctx.kill_y, realm.accent)
		else:
			x += m * (0.95 if i < 3 else -0.95)
			Items.falling(ctx.root, Vector3(x, 0, z), {
				"size": Vector3(2.5, 0.4, 2.5), "holds": holds, "again": 3.0,
				"look": realm.platform_look, "color": realm.platform_color, "known": false,
			})
		var sn := _spot(ctx, "cf%d" % i, Vector3(x, 0, z), 1.4)
		_road(ctx, prev, sn, "jump")
		prev = sn
		if i % 2 == 0:
			Items.coin(ctx.root, Vector3(x, 0.45, z), {"known": false})
	var end_z := z - 4.2
	Scenery.deck(p, Vector3(x, 0, end_z), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(x, 0, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _rolling_drums(ctx: Dictionary) -> void:
	ctx.title = "Timber Rollers"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var spd := lerpf(0.75, 1.35, ctx.hard)
	var rad := 1.45
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.0, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	var z := -3.2
	for i in 3:
		z -= rad + 1.5
		var dir := 1.0 if i % 2 == 0 else -1.0
		Items.wheel(ctx.root, Vector3(0, -rad + 0.15, z), {
			"kind": "drum", "radius": rad, "long": 4.4, "speed": dir * spd,
			"look": "wood", "color": "orange", "known": false,
		})
		var sn := _spot(ctx, "dr%d" % i, Vector3(0, 0.15, z), 1.4)
		_road(ctx, prev, sn, "jump")
		prev = sn
		Items.coin(ctx.root, Vector3(0, 0.75, z), {"known": false})
		z -= rad + 0.5
	var end_z := z - 3.6
	Scenery.deck(p, Vector3(0, 0.1, end_z), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 0.1, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _rhythm_gates(ctx: Dictionary) -> void:
	ctx.title = "Portcullis Beat"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var t_open := lerpf(2.6, 1.85, ctx.hard)
	var t_shut := lerpf(1.6, 2.0, ctx.hard)
	var corridor_len := 26.0
	Scenery.deck(p, Vector3(0, 0, -corridor_len * 0.5 + 1.5), Vector3(4.6, 0.85, corridor_len + 4.0), realm, ctx.kill_y)
	# Side parapet walls so you must pass through the gates
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.15, 0, -11.5), Vector3(0.45, 3.3, 21.0), realm.wall)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	var prev := "s0"
	var gate_zs := [-5.5, -12.0, -18.5]
	for i in gate_zs.size():
		var gz: float = gate_zs[i]
		var g := Gadgets.RhythmGate.new()
		g.position = Vector3(0, 0, gz)
		g.setup(3.6, 3.0, t_open, t_shut, float(i) * 0.31)
		ctx.root.add_child(g)
		var sa := _spot(ctx, "g%da" % i, Vector3(0, 0, gz + 2.0), 1.2)
		var sb := _spot(ctx, "g%db" % i, Vector3(0, 0, gz - 2.2), 1.2)
		_road(ctx, prev, sa, "walk")
		_road(ctx, sa, sb, "walk")
		prev = sb
	ctx.goal_pos = Vector3(0, 0, -23.5)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 30.0


static func _low_tunnels(ctx: Dictionary) -> void:
	ctx.title = "Crawl Vaults"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var h_tall: float = ctx.hero_cfg.tall
	var clear_h := h_tall * 0.78  # Crouched height is 0.55*tall, standing is 1.0*tall!
	var len_all := 25.0
	Scenery.deck(p, Vector3(0, 0, -len_all * 0.5 + 1.5), Vector3(5.0, 0.8, len_all + 3.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	# Tunnel 1: z = -3.5 to -9.0
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.1, 0, -6.25), Vector3(0.8, clear_h + 1.8, 5.5), realm.wall)
	p.box(Vector3(0, clear_h, -6.25), Vector3(5.0, 1.8, 5.5), realm.wall)
	p.box(Vector3(0, clear_h - 0.08, -3.5), Vector3(3.6, 0.22, 0.25), realm.accent, 0.0, "", false)
	# Mid courtyard with low laser to duck under!
	Items.laser(ctx.root, Vector3(0, 0, -12.5), {"wide": 3.8, "heights": [h_tall * 0.72], "rhythm": true, "on": 1.6, "off": 1.8, "known": false})
	# Tunnel 2: z = -15.5 to -20.5
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 2.1, 0, -18.0), Vector3(0.8, clear_h + 1.8, 5.0), realm.wall)
	p.box(Vector3(0, clear_h, -18.0), Vector3(5.0, 1.8, 5.0), realm.wall)
	p.box(Vector3(0, clear_h - 0.08, -15.5), Vector3(3.6, 0.22, 0.25), realm.accent, 0.0, "", false)
	_spot(ctx, "t1a", Vector3(0, 0, -2.5), 1.3)
	_spot(ctx, "t1b", Vector3(0, 0, -10.2), 1.3)
	_spot(ctx, "t2a", Vector3(0, 0, -14.5), 1.3)
	_spot(ctx, "t2b", Vector3(0, 0, -21.5), 1.3)
	_road(ctx, "s0", "t1a", "walk")
	_road(ctx, "t1a", "t1b", "walk")
	_road(ctx, "t1b", "t2a", "walk")
	_road(ctx, "t2a", "t2b", "walk")
	ctx.goal_pos = Vector3(0, 0, -23.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "t2b", "goal", "walk")
	ctx.span_z = 28.0


static func _tightrope_crossing(ctx: Dictionary) -> void:
	ctx.title = "High Wire"
	ctx.allow_first = false
	ctx.kill_y = -8.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var rope_w := lerpf(0.46, 0.36, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Tension posts at start, mid tower, finish
	var mid_p := Vector3(m * 2.2, 0.4, -12.6)
	var end_p := Vector3(0.0, 0.8, -24.6)
	# Rope 1: start -> mid tower
	p.beam(Vector3(0, -0.06, -3.0), mid_p - Vector3(0, 0.06, -1.4), rope_w, 0.14, "wood *#c8a05a", true)
	Scenery.deck(p, mid_p, Vector3(3.0, 0.7, 3.0), realm, ctx.kill_y, realm.accent)
	# Rope 2: mid tower -> finish
	p.beam(mid_p - Vector3(0, 0.06, 1.4), end_p - Vector3(0, 0.06, -2.4), rope_w, 0.14, "wood *#c8a05a", true)
	Scenery.deck(p, end_p, Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y)
	_spot(ctx, "r0", Vector3(0, 0, -2.8), 1.2)
	_spot(ctx, "r1", Vector3(0, 0, -3.0).lerp(mid_p, 0.5), 1.0)
	_spot(ctx, "rm", mid_p, 1.4)
	_spot(ctx, "r2", mid_p.lerp(end_p, 0.5), 1.0)
	ctx.goal_pos = end_p + Vector3(0, 0, -0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "r0", "walk")
	_road(ctx, "r0", "r1", "walk")
	_road(ctx, "r1", "rm", "walk")
	_road(ctx, "rm", "r2", "walk")
	_road(ctx, "r2", "goal", "walk")
	Items.coins(ctx.root, [Vector3(0, 0.45, -3.0).lerp(mid_p + Vector3(0, 0.45, 0), 0.5), mid_p.lerp(end_p, 0.5) + Vector3(0, 0.45, 0)], {"known": false})
	ctx.span_z = 30.0


static func _cannon_leap(ctx: Dictionary) -> void:
	ctx.title = "Siege Cannon"
	ctx.kill_y = -8.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(5.0, 0.8, 5.2), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Hop across a small gap to the cannon bastion
	var c_deck := Vector3(m * 1.4, 0.5, -8.2)
	Scenery.deck(p, c_deck, Vector3(5.2, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "cd", c_deck + Vector3(0, 0, 1.4), 1.5)
	_road(ctx, "s0", "cd", "jump")
	var far_deck := Vector3(-m * 1.5, 4.2, -26.5)
	Scenery.deck(p, far_deck, Vector3(7.4, 0.9, 7.6), realm, ctx.kill_y)
	var cannon_pos := c_deck + Vector3(0, 0, -0.6)
	var st := {"fired": false}
	var can := Items.cannon(ctx.root, cannon_pos, {
		"to": ctx.origin + far_deck + Vector3(0, 0.5, 1.4), "up": 3.4, "fuse": 0.35, "known": false,
		"then": func(_by):
			if not st.fired:
				st.fired = true
				var sub: float = ctx.share * 0.30
				ctx.paid += sub
				Yard.gain(sub, "blasted from the siege cannon")
	})
	ctx.things.append([can, "cannon", {"use": true, "size": Vector3(1.5, 1.6, 1.5)}])
	_spot(ctx, "can", cannon_pos + Vector3(0, 0, 1.1), 1.5)
	_road(ctx, "cd", "can", "walk")
	_spot(ctx, "land", far_deck + Vector3(0, 0, 1.2), 2.0)
	_road(ctx, "can", "land", "ride")
	ctx.goal_pos = far_deck + Vector3(0, 0, -2.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "land", "goal", "walk")
	ctx.want_fn = func(c: Dictionary, h: Node3D) -> Dictionary:
		var lz: float = h.global_position.z - c.origin.z
		if lz > -18.0 and can.by == null:
			var cp: Vector3 = c.origin + cannon_pos
			var w := {"what": "climb_cannon", "verb": "use", "at": cp, "radius": 0.55}
			if h.global_position.distance_to(cp) < 1.85:
				w.press = "x"
			return w
		return {}
	ctx.span_z = 34.0


static func _curving_slide(ctx: Dictionary) -> void:
	ctx.title = "Winding Chute"
	ctx.kill_y = -13.0
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -0.6), Vector3(5.0, 0.8, 4.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Smooth 12-segment banked S-curve downhill chute from z = -2.8 down to z = -28, y = 0 -> -6.8
	var segs := 12
	var chute_w := lerpf(4.4, 3.4, ctx.hard)
	var pts := []
	for i in segs + 1:
		var f := float(i) / float(segs)
		var x := m * sin(f * TAU * 0.85) * 4.2
		var y := -f * 6.8
		var z := -2.8 - f * 25.2
		pts.append(Vector3(x, y, z))
	var prev := "s0"
	for i in segs:
		var a: Vector3 = pts[i]
		var b: Vector3 = pts[i + 1]
		var d := (b - a).normalized()
		var side := Vector3(-d.z, 0, d.x).normalized() * (chute_w * 0.5)
		var dn := Vector3(0, -0.35, 0)
		var c := [a - side, a + side, b + side, b - side]
		p.quad(realm.accent if i % 2 == 0 else "tiles *#8ed8ff", c[0], c[1], c[2], c[3])
		var f_sh := ConvexPolygonShape3D.new()
		f_sh.points = PackedVector3Array([c[0], c[1], c[2], c[3], c[0] + dn, c[1] + dn, c[2] + dn, c[3] + dn])
		p.shape(f_sh, Transform3D())
		# Low raised bumper curbs on both sides so steering is exhilarating and fair!
		for e: float in [-1.0, 1.0]:
			var ra: Vector3 = a + side * e
			var rb: Vector3 = b + side * e
			p.beam(ra + Vector3(0, 0.35, 0), rb + Vector3(0, 0.35, 0), 0.32, 0.72, realm.trim, true)
		if i % 2 == 1:
			var sn := _spot(ctx, "sl%d" % i, b + Vector3(0, 0.1, 0), 1.8)
			_road(ctx, prev, sn, "walk")
			prev = sn
			Items.coin(ctx.root, b + Vector3(0, 0.55, 0), {"known": false})
	var end_p: Vector3 = pts[-1] + Vector3(0, -0.2, -3.4)
	Scenery.deck(p, end_p, Vector3(6.8, 0.9, 6.6), realm, ctx.kill_y, realm.floor)
	ctx.goal_pos = end_p + Vector3(0, 0, -1.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.8)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 36.0


static func _water_currents(ctx: Dictionary) -> void:
	ctx.title = "Canal Rapids"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var push_s := lerpf(2.2, 3.6, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.4, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Flooded stone canal from z = -3.2 to -21.2 (water surface at y = -0.3, floor at y = -2.6)
	var cz := -12.2
	var clen := 18.0
	p.box(Vector3(0, -3.2, cz), Vector3(11.6, 0.6, clen + 1.0), realm.wall)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 5.6, -2.6, cz), Vector3(0.8, 3.8, clen + 1.0), realm.wall)
	var rw := Gadgets.RisingWater.new()
	rw.position = Vector3(0, 0, cz)
	rw.setup(Vector2(10.6, clen), -2.6, 2.35, 2.35, "valve", 1.0, realm.water_color, Vector3(m * push_s, 0, push_s * 0.45))
	ctx.root.add_child(rw)
	# Mid-canal stone piers & low climb-out steps
	Scenery.deck(p, Vector3(-m * 2.2, 0.1, -9.2), Vector3(2.8, 2.7, 2.8), realm, ctx.kill_y, realm.trim, false)
	Scenery.deck(p, Vector3(m * 1.8, 0.1, -15.2), Vector3(2.8, 2.7, 2.8), realm, ctx.kill_y, realm.trim, false)
	# Exit stairs out of the water onto the far pier
	p.stairs(Vector3(0, -1.2, -19.2), Vector3(0, 0.2, -21.6), 4.2, realm.floor, {"solid": true, "side": realm.wall})
	Scenery.deck(p, Vector3(0, 0.2, -24.2), Vector3(5.6, 0.8, 5.4), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "w1", Vector3(-m * 2.2, 0.1, -9.2), 1.8)
	_spot(ctx, "w2", Vector3(m * 1.8, 0.1, -15.2), 1.8)
	_spot(ctx, "w3", Vector3(0, 0.2, -21.6), 1.8)
	ctx.goal_pos = Vector3(0, 0.2, -25.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "w1", "swim")
	_road(ctx, "w1", "w2", "swim")
	_road(ctx, "w2", "w3", "swim")
	_road(ctx, "w3", "goal", "walk")
	ctx.span_z = 30.0


static func _bubble_vents(ctx: Dictionary) -> void:
	ctx.title = "Bubble Grotto"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -1.2), Vector3(5.6, 0.8, 5.6), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Bubble vent 1: lifts from y=0 -> y=4.0
	var b1 := Gadgets.BubbleColumn.new()
	b1.position = Vector3(0, 0.0, -5.2)
	b1.setup(1.75, 5.6, 10.5, Color("76ecff"))
	ctx.root.add_child(b1)
	Scenery.deck(p, Vector3(0, 0.0, -5.2), Vector3(3.4, 0.6, 3.4), realm, ctx.kill_y, realm.trim)
	Scenery.deck(p, Vector3(m * 2.4, 4.0, -10.2), Vector3(5.2, 0.8, 5.0), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "bv1", Vector3(0, 0.0, -5.2), 1.4)
	_spot(ctx, "bl1", Vector3(m * 2.4, 4.0, -9.8), 1.6)
	_road(ctx, "s0", "bv1", "walk")
	_road(ctx, "bv1", "bl1", "ride")
	# Bubble vent 2: lifts from y=4.0 -> y=8.2
	var b2 := Gadgets.BubbleColumn.new()
	b2.position = Vector3(m * 2.4, 4.0, -14.2)
	b2.setup(1.75, 5.8, 10.8, Color("8cf8ff"))
	ctx.root.add_child(b2)
	Scenery.deck(p, Vector3(m * 2.4, 4.0, -14.2), Vector3(3.4, 0.6, 3.4), realm, ctx.kill_y, realm.trim)
	Scenery.deck(p, Vector3(0, 8.2, -19.8), Vector3(5.8, 0.85, 5.6), realm, ctx.kill_y)
	_spot(ctx, "bv2", Vector3(m * 2.4, 4.0, -14.2), 1.4)
	ctx.goal_pos = Vector3(0, 8.2, -20.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "bl1", "bv2", "walk")
	_road(ctx, "bv2", "goal", "ride")
	ctx.span_z = 26.0


static func _call_the_lift(ctx: Dictionary) -> void:
	ctx.title = "Summon the Hoist"
	ctx.sub_phrase = "lift"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var top_y := lerpf(5.4, 6.6, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -2.2), Vector3(6.8, 0.8, 8.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	# Short timber bridge to the side pier holding the call lever!
	var lev_deck := Vector3(m * 4.8, 0.0, -3.4)
	Scenery.deck(p, lev_deck, Vector3(3.8, 0.75, 3.8), realm, ctx.kill_y, realm.accent)
	p.bridge(Vector3(m * 3.1, 0, -3.4), Vector3(m * 3.4, 0, -3.4), 2.4, "wood", realm.wood, 4.0)
	# Solid elevator shaft floor below the hoist so slipping in never kills you (walk straight back up!)
	p.box(Vector3(0, -1.0, -8.2), Vector3(4.8, 0.6, 4.6), realm.wall)
	p.stairs(Vector3(0, -0.4, -6.7), Vector3(0, 0.0, -5.8), 3.4, realm.trim)
	# High summit bastion ahead
	Scenery.deck(p, Vector3(0, top_y, -13.6), Vector3(6.6, 0.9, 6.8), realm, ctx.kill_y)
	p.box(Vector3(0, -1.0, -13.6), Vector3(5.8, top_y + 0.5, 5.8), realm.wall)
	# Custom rock-solid called hoist between y=0 and y=top_y at z=-8.2
	var lift_state := {"called": false, "y": top_y, "dir": 0.0, "aboard_t": 0.0}
	var lift_body := AnimatableBody3D.new()
	lift_body.sync_to_physics = false
	lift_body.collision_layer = 1
	lift_body.collision_mask = 0
	lift_body.position = Vector3(0, top_y, -8.2)
	var lcs := CollisionShape3D.new()
	var lbx := BoxShape3D.new()
	lbx.size = Vector3(3.2, 0.4, 3.2)
	lcs.shape = lbx
	lcs.position.y = -0.2
	lift_body.add_child(lcs)
	if DisplayServer.get_name() != "headless":
		var lm := preload("res://kit/items_make.gd").new()
		lm.color = Color("7b8696")
		lm.box("metal", Vector3(0, -0.2, 0), Vector3(3.2, 0.4, 3.2), 0.04)
		lm.color = Color("f6c844")
		for sx in [-1.0, 1.0]:
			lm.box("paint", Vector3(sx * 1.48, 0.02, 0), Vector3(0.14, 0.04, 3.0), 0.005)
		lift_body.add_child(lm.node())
		for sx in [-1.0, 1.0]:
			p.beam(Vector3(sx * 1.75, -0.5, -8.2), Vector3(sx * 1.75, top_y + 1.2, -8.2), 0.14, 0.14, realm.trim, false)
	ctx.root.add_child(lift_body)
	var lev := Items.lever(ctx.root, lev_deck + Vector3(0, 0, -0.2), {
		"name": "lift crank", "known": false,
		"then": func(_by):
			if not lift_state.called:
				lift_state.called = true
				lift_state.dir = -1.0
				Yard.did("lift")
				var sub: float = ctx.share * 0.30
				ctx.paid += sub
				Yard.gain(sub, "called the lift")
	})
	ctx.things.append([lev, "lift crank", {"use": true, "size": Vector3(0.7, 1.1, 0.7)}])
	_spot(ctx, "lv", lev_deck, 1.5)
	_spot(ctx, "wait", Vector3(0, 0, -5.0), 1.5)
	_spot(ctx, "hoist", Vector3(0, 0, -8.2), 1.5)
	_spot(ctx, "top", Vector3(0, top_y, -11.0), 1.6)
	ctx.goal_pos = Vector3(0, top_y, -15.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "lv", "walk")
	_road(ctx, "lv", "wait", "walk")
	_road(ctx, "s0", "wait", "walk")
	_road(ctx, "wait", "hoist", "walk", func(): return lift_state.y < 0.8)
	_road(ctx, "hoist", "top", "ride", func(): return lift_state.called)
	_road(ctx, "top", "goal", "walk")
	ctx.tick_fn = func(d: float, h: Node3D):
		if not lift_state.called:
			return
		var on_lift := false
		var lp := lift_body.to_local(h.global_position)
		if absf(lp.x) < 1.8 and absf(lp.z) < 1.8 and lp.y > -0.3 and lp.y < 0.7:
			on_lift = true
		if lift_state.dir < 0.0:
			lift_state.y = move_toward(lift_state.y, 0.0, 7.5 * d)
			if lift_state.y <= 0.05 and on_lift:
				lift_state.aboard_t += d
				if lift_state.aboard_t > 0.2:
					lift_state.dir = 1.0
					lift_state.aboard_t = 0.0
		elif lift_state.dir > 0.0:
			lift_state.y = move_toward(lift_state.y, top_y, 5.2 * d)
			if lift_state.y >= top_y - 0.05 and not on_lift and (h.global_position.y - ctx.origin.y) < 1.5:
				lift_state.dir = -1.0
		lift_body.position.y = lift_state.y
	ctx.want_fn = func(c: Dictionary, h: Node3D) -> Dictionary:
		if not lift_state.called:
			var lp: Vector3 = c.origin + lev_deck + Vector3(0, 0, -0.2)
			var w := {"what": "pull_lift_crank", "verb": "pull", "at": lp, "radius": 1.3}
			if h.global_position.distance_to(lp) < 1.85:
				w.press = "x"
			return w
		if (h.global_position.y - c.origin.y) < top_y - 0.9:
			if lift_state.dir < 0.0 and lift_state.y > 0.7:
				return {"what": "wait_for_lift", "verb": "go", "at": c.origin + Vector3(0, 0, -5.0), "radius": 0.9}
			return {"what": "ride_lift", "verb": "ride", "at": lift_body, "radius": 0.9,
				"far": func(): return h.global_position.distance_to(lift_body.global_position) + (top_y - lift_state.y) * 1.4}
		return {}
	ctx.span_z = 22.0


static func _crate_stairs(ctx: Dictionary) -> void:
	ctx.title = "Crate Steps"
	ctx.sub_phrase = "crate_stack"
	ctx.allow_first = false
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var wall_y := 3.55
	# Courtyard floor
	Scenery.deck(p, Vector3(0, 0, -4.5), Vector3(9.0, 0.85, 11.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# High sheer terrace ahead (3.55 m tall — needs stacked crates to climb!)
	p.box(Vector3(0, 0, -13.2), Vector3(9.0, wall_y, 6.4), realm.wall)
	Scenery.deck(p, Vector3(0, wall_y, -13.2), Vector3(9.2, 0.45, 6.6), realm, ctx.kill_y, realm.accent, false)
	# Two loose real RigidBody3D crates in the courtyard
	var c1 := Gadgets.make_loose_crate(ctx.root, Vector3(-m * 2.4, 0.05, -3.5), 0.96, Color("c48442"), "step_crate", 22.0)
	var c2 := Gadgets.make_loose_crate(ctx.root, Vector3(m * 2.4, 0.05, -5.2), 0.96, Color("d49852"), "step_crate", 22.0)
	ctx.loose.append_array([c1, c2])
	ctx.things.append([c1, "crate", {"use": true, "size": Vector3(1, 1, 1)}])
	ctx.things.append([c2, "crate", {"use": true, "size": Vector3(1, 1, 1)}])
	# Socket 1 at wall base (y = 0) and Socket 2 directly stacked on top (y = 0.96) + stone step shoulder!
	var sock1 := Gadgets.StackSocket.new()
	sock1.position = Vector3(0, 0.0, -9.45)
	sock1.setup("step_crate", "put down", Color("ffcf48"), 0.0, 1.15)
	ctx.root.add_child(sock1)
	var sock2 := Gadgets.StackSocket.new()
	sock2.position = Vector3(0, 0.96, -9.45)
	sock2.setup("step_crate", "stack", Color("52e5ff"), 0.0, 1.1)
	sock2.visible = false
	sock2.remove_from_group("usable")
	ctx.root.add_child(sock2)
	var st := {"n": 0}
	sock1.placed.connect(func(_item):
		st.n = 1
		sock2.visible = true
		sock2.add_to_group("usable")
		var sub: float = ctx.share * 0.25
		ctx.paid += sub
		Yard.gain(sub, "placed first step crate"))
	sock2.placed.connect(func(_item):
		st.n = 2
		var sub: float = ctx.share * 0.25
		ctx.paid += sub
		Yard.gain(sub, "stacked crate steps"))
	_spot(ctx, "mid", Vector3(0, 0, -5.0), 1.8)
	_spot(ctx, "wall", Vector3(0, 0, -8.0), 1.6)
	_spot(ctx, "step_top", Vector3(0, 1.95, -9.45), 1.2)
	_spot(ctx, "high", Vector3(0, wall_y, -11.0), 1.6)
	ctx.goal_pos = Vector3(0, wall_y, -14.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "mid", "walk")
	_road(ctx, "mid", "wall", "walk")
	_road(ctx, "wall", "step_top", "jump", func(): return st.n >= 2)
	_road(ctx, "step_top", "high", "jump", func(): return st.n >= 2)
	_road(ctx, "high", "goal", "walk")
	ctx.want_fn = func(c: Dictionary, h: Node3D) -> Dictionary:
		if st.n >= 2:
			return {}
		var active_sock: Node3D = sock1 if st.n == 0 else sock2
		var target_crate: RigidBody3D = null
		for cr in [c1, c2]:
			if cr.is_in_group("carry") or (h.hands and h.hands.holds == cr):
				target_crate = cr
				break
		if target_crate == null:
			return {}
		if h.hands and h.hands.holds == target_crate:
			var sp_w := active_sock.global_position
			var w := {"what": "stack_crate_%d" % st.n, "verb": "place", "at": sp_w, "radius": 1.3}
			if h.global_position.distance_to(sp_w) < 1.82:
				w.press = "x"
			return w
		var cp := target_crate.global_position
		var w := {"what": "pick_crate_%d" % st.n, "verb": "take", "at": cp, "radius": 1.3}
		if h.global_position.distance_to(cp) < 1.9:
			w.press = "x"
		return w
	ctx.span_z = 22.0


static func _cabin_wheel(ctx: Dictionary) -> void:
	ctx.title = "Millwheel Ascent"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var rad := 4.0
	var spd := lerpf(0.45, 0.72, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -1.2), Vector3(5.0, 0.8, 5.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	_spot(ctx, "s0e", Vector3(0, 0, -3.4), 1.3)
	_road(ctx, "s0", "s0e", "walk")
	# Vertical Ferris wheel centered at z = -8.2, y = rad (rotated 90 deg so cabins sweep in YZ plane!)
	Items.wheel(ctx.root, Vector3(0, rad - 0.1, -8.2), {
		"kind": "seats", "radius": rad, "n": 6, "speed": spd, "turn": PI * 0.5,
		"size": Vector3(2.3, 0.28, 2.5), "look": realm.platform_look, "color": realm.platform_color, "known": false,
	})
	# Upper viaduct at y = 2 * rad - 0.5
	var top_y := rad * 2.0 - 0.6
	Scenery.deck(p, Vector3(0, top_y, -15.6), Vector3(5.8, 0.85, 6.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "wh_lo", Vector3(0, 0.2, -5.0), 1.6)
	_spot(ctx, "wh_hi", Vector3(0, top_y, -12.8), 1.6)
	ctx.goal_pos = Vector3(0, top_y, -17.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0e", "wh_lo", "jump")
	_road(ctx, "wh_lo", "wh_hi", "ride")
	_road(ctx, "wh_hi", "goal", "walk")
	ctx.span_z = 24.0


static func _swinging_hammers(ctx: Dictionary) -> void:
	ctx.title = "Hammer Causeway"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var spd := lerpf(1.45, 2.25, ctx.hard)
	var span := 24.0
	Scenery.deck(p, Vector3(0, 0, -span * 0.5 + 1.5), Vector3(4.0, 0.8, span + 3.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	var prev := "s0"
	var zs := [-5.5, -10.5, -15.5, -20.0]
	var n := 3 if ctx.hard < 0.45 else 4
	for i in n:
		var gz: float = zs[i]
		var hm := Gadgets.PendulumHammer.new()
		hm.position = Vector3(0, 0, gz)
		hm.setup(5.6, 4.5, spd, float(i) * 1.4, 5.2, Color("5a6270"))
		ctx.root.add_child(hm)
		ctx.things.append([hm.head, "swinging hammer", {"hurts": true, "size": Vector3(1.5, 0.9, 0.9)}])
		var sn := _spot(ctx, "hm%d" % i, Vector3(0, 0, gz - 2.2), 1.4)
		_road(ctx, prev, sn, "walk")
		prev = sn
	ctx.goal_pos = Vector3(0, 0, -23.0)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 28.0


static func _rising_water(ctx: Dictionary) -> void:
	ctx.title = "Tidal Cistern"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	# Enclosed terraced cistern where water oscillates/rises cleanly so you climb & swim upward!
	var cw := 13.0
	var cd := 18.0
	var cz := -7.5
	p.box(Vector3(0, -1.0, cz), Vector3(cw, 1.0, cd), realm.wall)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * (cw * 0.5 + 0.4), 0, cz), Vector3(0.8, 8.0, cd + 1.0), realm.wall)
	p.box(Vector3(0, 0, cz + cd * 0.5 + 0.4), Vector3(cw + 1.6, 4.0, 0.8), realm.wall)
	p.box(Vector3(0, 0, cz - cd * 0.5 - 0.4), Vector3(cw + 1.6, 8.0, 0.8), realm.wall)
	var rw := Gadgets.RisingWater.new()
	rw.position = Vector3(0, 0, cz)
	rw.setup(Vector2(cw - 0.2, cd - 0.2), 0.0, 0.6, 5.8, "surge", lerpf(0.65, 1.05, ctx.hard), realm.water_color)
	ctx.root.add_child(rw)
	ctx.start_pos = Vector3(0, 0.15, 0.0)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	# Terraced dry stone ledges climbing up the cistern walls
	var t1 := Vector3(m * 3.8, 1.6, -4.5)
	var t2 := Vector3(-m * 3.8, 3.6, -9.0)
	var t3 := Vector3(m * 3.6, 5.6, -13.2)
	var top := Vector3(0.0, 7.2, -18.6)
	Scenery.deck(p, t1, Vector3(4.2, 1.6, 4.2), realm, ctx.kill_y, realm.floor, false)
	Scenery.deck(p, t2, Vector3(4.2, 3.6, 4.2), realm, ctx.kill_y, realm.accent, false)
	Scenery.deck(p, t3, Vector3(4.2, 5.6, 4.2), realm, ctx.kill_y, realm.floor, false)
	Scenery.deck(p, top, Vector3(7.0, 1.0, 6.2), realm, ctx.kill_y, realm.accent)
	# Short ladders/stairs on each step so you can climb ahead of the flood OR swim up with it!
	p.stairs(Vector3(m * 2.2, 0.0, -1.5), t1 + Vector3(-m * 0.5, 0, 2.0), 2.2, realm.trim)
	p.bridge(t1 + Vector3(-m * 1.8, 0, -1.2), t2 + Vector3(m * 1.8, 0, 1.2), 2.0, "wood", realm.wood, 4.0)
	p.stairs(t2 + Vector3(m * 1.6, 0, -2.0), t3 + Vector3(-m * 1.6, 0, 1.8), 2.2, realm.trim)
	p.stairs(t3 + Vector3(-m * 1.2, 0, -2.0), top + Vector3(0, 0, 2.8), 2.4, realm.floor)
	_spot(ctx, "rt1", t1, 1.6)
	_spot(ctx, "rt2", t2, 1.6)
	_spot(ctx, "rt3", t3, 1.6)
	ctx.goal_pos = top + Vector3(0, 0, -1.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "s0", "rt1", "walk")
	_road(ctx, "rt1", "rt2", "walk")
	_road(ctx, "rt2", "rt3", "walk")
	_road(ctx, "rt3", "goal", "walk")
	ctx.reset_fn = func(): rw.reset_water()
	ctx.span_z = 26.0


static func _drifting_floes(ctx: Dictionary) -> void:
	ctx.title = "Drifting Ice Floes"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var spd := lerpf(0.95, 1.6, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.2, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Animated chilly channel beneath the floes
	var rw := Gadgets.RisingWater.new()
	rw.position = Vector3(0, 0, -13.5)
	rw.setup(Vector2(20.0, 21.0), -2.8, 2.55, 2.55, "valve", 1.0, realm.water_color, Vector3(1.6 * ctx.mirror, 0, 0))
	ctx.root.add_child(rw)
	var prev := "s0"
	var z := -3.2
	for i in 4:
		z -= 4.2
		var floe := Gadgets.DriftFloe.new()
		floe.position = Vector3(0, 0.05, z)
		var dir := 1.0 if i % 2 == 0 else -1.0
		floe.setup(Vector3(3.1, 0.42, 2.9), Vector3(dir * 2.5, 0, 0), spd, float(i) * 1.3, Color("d8f2ff"), "stone")
		ctx.root.add_child(floe)
		var sn := _spot(ctx, "fl%d" % i, Vector3(0, 0.1, z), 1.6)
		_road(ctx, prev, sn, "jump")
		prev = sn
	var end_z := z - 4.8
	Scenery.deck(p, Vector3(0, 0.1, end_z), Vector3(5.6, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 0.1, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _pole_chain(ctx: Dictionary) -> void:
	ctx.title = "Totem Poles"
	ctx.allow_first = false
	ctx.kill_y = -8.0
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var step_z := minf(4.6, ctx.leap_1 * 0.78)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.0, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	var z := -3.0
	var y := 0.0
	for i in 3:
		z -= step_z
		var x := m * (1.2 if i == 1 else 0.0)
		var pole_h := 3.6 + float(i) * 0.9
		# Climbable pole with a solid perch cap on top so you climb up, mantle onto the cap, and leap to the next pole!
		Items.pole(ctx.root, Vector3(x, y - 0.8, z), {"high": pole_h, "known": false})
		var top_y := y - 0.8 + pole_h
		p.turned(Vector3(x, top_y - 0.35, z), [[0.92, 0.0], [0.95, 0.35]], realm.trim, 12, true)
		var sb := _spot(ctx, "pb%d" % i, Vector3(x, y + 0.5, z + 0.6), 1.2)
		var st := _spot(ctx, "pt%d" % i, Vector3(x, top_y, z), 1.1)
		_road(ctx, prev, sb, "jump")
		_road(ctx, sb, st, "climb")
		prev = st
		y = top_y - 1.2
		Items.coin(ctx.root, Vector3(x, top_y + 0.55, z), {"known": false})
	var end_y := y + 1.0
	var end_z := z - step_z - 1.8
	Scenery.deck(p, Vector3(0, end_y, end_z), Vector3(5.6, 0.85, 5.4), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, end_y, end_z - 0.9)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _rooftop_gaps(ctx: Dictionary) -> void:
	ctx.title = "Gable Skyline"
	ctx.kill_y = -8.0
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var gap := clampf(ctx.leap_1 * 0.66, 2.8, 4.2)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.0, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	var z := -3.2
	var x := 0.0
	for i in 3:
		z -= gap
		x = m * (1.8 if i == 1 else 0.0)
		var hw := 5.6
		var hd := 6.0
		var y_eave := float(i) * 0.6 - 0.4
		var cz := z - hd * 0.5
		# Full building body down to vista + pitched roof on top!
		p.box(Vector3(x, ctx.kill_y - 4.0, cz), Vector3(hw, (y_eave - (ctx.kill_y - 4.0)), hd), realm.wall)
		p.roof(Rect2(x - hw * 0.5, cz - hd * 0.5, hw, hd), y_eave, "gable", realm.roof, realm.wall, 0.35, 0.32, 0.2)
		var ridge_y := y_eave + (hw * 0.5) * 0.32 + 0.2
		# Decorative brick chimney on the side
		p.box(Vector3(x + m * (hw * 0.3), y_eave + 0.2, cz - 1.2), Vector3(0.85, 2.1, 0.85), realm.trim)
		var s_in := _spot(ctx, "rf%da" % i, Vector3(x, ridge_y, z - 1.2), 1.6)
		var s_out := _spot(ctx, "rf%db" % i, Vector3(x, ridge_y, z - hd + 1.2), 1.6)
		_road(ctx, prev, s_in, "jump")
		_road(ctx, s_in, s_out, "walk")
		prev = s_out
		Items.coin(ctx.root, Vector3(x, ridge_y + 0.5, cz), {"known": false})
		z -= hd
	var end_z := z - gap - 2.6
	Scenery.deck(p, Vector3(0, 1.4, end_z), Vector3(5.6, 0.85, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 1.4, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _giants_staircase(ctx: Dictionary) -> void:
	ctx.title = "Titan's Steps"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var step_h := clampf(ctx.hero_cfg.jump * 0.92, 1.55, 2.05)
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(6.4, 0.8, 5.6), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	var prev := "s0"
	var z := -3.8
	var y := 0.0
	for i in 4:
		y += step_h
		var d_step := 3.6
		var w_step := 6.4 - float(i) * 0.3
		var cz := z - d_step * 0.5
		p.box(Vector3(0, 0, cz), Vector3(w_step, y, d_step), realm.wall)
		Scenery.deck(p, Vector3(0, y, cz), Vector3(w_step + 0.2, 0.4, d_step + 0.2), realm, ctx.kill_y, realm.accent if i % 2 == 1 else realm.floor, false)
		var sn := _spot(ctx, "gs%d" % i, Vector3(0, y, cz), 1.6)
		_road(ctx, prev, sn, "jump")
		prev = sn
		Items.coin(ctx.root, Vector3(0, y + 0.5, cz), {"known": false})
		z -= d_step
	Scenery.deck(p, Vector3(0, y, z - 2.8), Vector3(5.8, 0.9, 5.6), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, y, z - 3.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = absf(z) + 12.0
