extends RefCounted

const Items := preload("res://kit/items.gd")
const Rope := preload("res://kit/hero_rope.gd")
const Scenery := preload("res://play/leaps/scenery.gd")
const Gadgets := preload("res://play/leaps/gadgets.gd")

const KINDS := [
	"runup_gaps", "railless_stairs", "moving_platforms", "sinking_platforms",
	"turning_discs", "seesaw_bridge", "trampoline_chain", "ladder_ascent",
	"vine_wall", "swinging_ropes", "ledge_shuffle", "wall_kick_shaft",
	"narrow_beams", "slippery_ice", "quicksand_basin", "crosswind_ridge",
	"conveyor_gauntlet", "steep_slope",
]


static func build(kind: String, ctx: Dictionary) -> void:
	match kind:
		"runup_gaps": _runup_gaps(ctx)
		"railless_stairs": _railless_stairs(ctx)
		"moving_platforms": _moving_platforms(ctx)
		"sinking_platforms": _sinking_platforms(ctx)
		"turning_discs": _turning_discs(ctx)
		"seesaw_bridge": _seesaw_bridge(ctx)
		"trampoline_chain": _trampoline_chain(ctx)
		"ladder_ascent": _ladder_ascent(ctx)
		"vine_wall": _vine_wall(ctx)
		"swinging_ropes": _swinging_ropes(ctx)
		"ledge_shuffle": _ledge_shuffle(ctx)
		"wall_kick_shaft": _wall_kick_shaft(ctx)
		"narrow_beams": _narrow_beams(ctx)
		"slippery_ice": _slippery_ice(ctx)
		"quicksand_basin": _quicksand_basin(ctx)
		"crosswind_ridge": _crosswind_ridge(ctx)
		"conveyor_gauntlet": _conveyor_gauntlet(ctx)
		"steep_slope": _steep_slope(ctx)


static func _spot(ctx: Dictionary, name_: String, at: Vector3, rad := 1.4) -> String:
	ctx.spots.append([name_, at, rad])
	return name_


static func _road(ctx: Dictionary, a: String, b: String, how := "walk", open := Callable(), both := true) -> void:
	ctx.roads.append([a, b, how, open, both])


static func _coin_arc(ctx: Dictionary, a: Vector3, b: Vector3, lift := 1.4, n := 3) -> void:
	for i in range(1, n + 1):
		var f := float(i) / float(n + 1)
		var p := a.lerp(b, f) + Vector3(0, sin(f * PI) * lift + 0.35, 0)
		Items.coin(ctx.root, p, {"known": false})


static func _runup_gaps(ctx: Dictionary) -> void:
	ctx.title = "Run-Up Spans"
	ctx.kill_y = -7.5
	var p = ctx.place
	var r: RandomNumberGenerator = ctx.r
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var gap_base := clampf(ctx.leap_1 * lerpf(0.72, 0.90, ctx.hard), 3.4, ctx.leap * 0.68)
	var count := 3 if ctx.hard < 0.5 else 4
	Scenery.deck(p, Vector3(0, 0, -2.0), Vector3(4.6, 0.8, 8.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	_spot(ctx, "s0e", Vector3(0, 0, -5.2), 1.5)
	_road(ctx, "s0", "s0e", "walk")
	var prev := "s0e"
	var z := -6.0
	var x := 0.0
	var y := 0.0
	for i in count:
		var g := gap_base * r.randf_range(0.92, 1.06)
		var dy := r.randf_range(-0.35, 0.45)
		var dx := m * r.randf_range(-1.1, 1.5) if i > 0 else 0.0
		var plat_len := r.randf_range(5.2, 6.4) if i < count - 1 else 6.0
		var plat_w := lerpf(3.8, 2.8, ctx.hard)
		var prev_edge := Vector3(x, y, z)
		z -= g
		x += dx
		y += dy
		var mid_z := z - plat_len * 0.5
		Scenery.deck(p, Vector3(x, y, mid_z), Vector3(plat_w, 0.75, plat_len), realm, ctx.kill_y, realm.accent if i % 2 == 1 else "")
		_coin_arc(ctx, prev_edge, Vector3(x, y, z - 0.5), 1.5, 3)
		var sn_in := _spot(ctx, "p%da" % i, Vector3(x, y, z - 0.9), 1.5)
		_road(ctx, prev, sn_in, "jump")
		if i < count - 1:
			var sn_out := _spot(ctx, "p%db" % i, Vector3(x, y, z - plat_len + 0.9), 1.5)
			_road(ctx, sn_in, sn_out, "walk")
			prev = sn_out
			z -= plat_len
		else:
			var g_pos := Vector3(x, y, mid_z - 1.2)
			_road(ctx, sn_in, _spot(ctx, "goal", g_pos, 1.7), "walk")
			ctx.goal_pos = g_pos
			z -= plat_len
	ctx.span_z = absf(z) + 10.0


static func _railless_stairs(ctx: Dictionary) -> void:
	ctx.title = "Open Sky-Stairs"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var w := lerpf(2.6, 1.85, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 5.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	# Flight 1: forward (-z)
	var f1_foot := Vector3(0, 0, -3.5)
	var f1_head := Vector3(0, 2.6, -9.8)
	p.stairs(f1_foot, f1_head, w, realm.floor, {"solid": false, "side": realm.wall})
	Scenery.deck(p, f1_head + Vector3(0, 0, -1.7), Vector3(3.6, 0.65, 3.4), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "f1a", f1_foot + Vector3(0, 0, 0.5), 1.4)
	_spot(ctx, "f1b", f1_head + Vector3(0, 0, -1.6), 1.5)
	_road(ctx, "s0", "f1a", "walk")
	_road(ctx, "f1a", "f1b", "walk")
	# Flight 2: sideways (+m*x)
	var f2_foot := f1_head + Vector3(m * 1.8, 0, -1.7)
	var f2_head := f2_foot + Vector3(m * 6.2, 2.8, 0)
	p.stairs(f2_foot, f2_head, w, realm.floor, {"solid": false, "side": realm.wall})
	Scenery.deck(p, f2_head + Vector3(m * 1.7, 0, 0), Vector3(3.4, 0.65, 3.6), realm, ctx.kill_y)
	_spot(ctx, "f2b", f2_head + Vector3(m * 1.6, 0, 0), 1.5)
	_road(ctx, "f1b", "f2b", "walk")
	# Flight 3: forward (-z) to high summit
	var f3_foot := f2_head + Vector3(m * 1.7, 0, -1.8)
	var f3_head := f3_foot + Vector3(0, 3.0, -6.8)
	p.stairs(f3_foot, f3_head, w, realm.floor, {"solid": false, "side": realm.wall})
	Scenery.deck(p, f3_head + Vector3(0, 0, -2.6), Vector3(5.2, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = f3_head + Vector3(0, 0, -3.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "f2b", "goal", "walk")
	Items.coins(ctx.root, [f1_foot.lerp(f1_head, 0.5) + Vector3(0, 0.6, 0), f2_foot.lerp(f2_head, 0.5) + Vector3(0, 0.6, 0), f3_foot.lerp(f3_head, 0.5) + Vector3(0, 0.6, 0)], {"known": false})
	ctx.span_z = 26.0


static func _moving_platforms(ctx: Dictionary) -> void:
	ctx.title = "Ferry Crossing"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var spd := lerpf(2.8, 3.9, ctx.hard)
	var sz := Vector3(lerpf(3.2, 2.5, ctx.hard), 0.4, lerpf(3.2, 2.5, ctx.hard))
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(5.0, 0.8, 5.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	_spot(ctx, "s0e", Vector3(0, 0, -2.8), 1.4)
	_road(ctx, "s0", "s0e", "walk")
	# Platform 1: forward shuttle
	Items.platform(ctx.root, Vector3(0, 0, -5.2), {
		"track": [Vector3.ZERO, Vector3(0, 0.6, -5.4)], "speed": spd, "wait": 0.65,
		"size": sz, "look": realm.platform_look, "color": realm.platform_color, "known": false,
	})
	Scenery.deck(p, Vector3(0, 0.6, -13.6), Vector3(4.2, 0.7, 3.8), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "m1", Vector3(0, 0.6, -13.2), 1.6)
	_road(ctx, "s0e", "m1", "ride")
	# Platform 2: lateral cross-ferry
	Items.platform(ctx.root, Vector3(0, 0.6, -18.0), {
		"track": [Vector3(-m * 2.6, 0, 0), Vector3(m * 2.6, 0.8, -3.2)], "speed": spd * 0.95, "wait": 0.6,
		"shift": 0.25, "size": sz, "look": realm.platform_look, "color": realm.platform_color, "known": false,
	})
	Scenery.deck(p, Vector3(m * 2.6, 1.4, -24.4), Vector3(5.4, 0.8, 5.4), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(m * 2.6, 1.4, -25.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "m1", "goal", "ride")
	ctx.span_z = 30.0


static func _sinking_platforms(ctx: Dictionary) -> void:
	ctx.title = "Sinking Stepping-Stones"
	ctx.kill_y = -7.5
	ctx.water_below = true
	var p = ctx.place
	var r: RandomNumberGenerator = ctx.r
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var pads := []
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	var prev := "s0"
	var z := -3.2
	var x := 0.0
	var n := 4 if ctx.hard < 0.5 else 5
	var step_z := minf(4.4, ctx.leap_1 * 0.72)
	var sink_rate := lerpf(1.15, 2.1, ctx.hard)
	for i in n:
		z -= step_z
		x = m * sin(float(i + 1) * 1.15) * 1.7
		var pad := Gadgets.SinkerPad.new()
		pad.position = Vector3(x, 0.0, z)
		pad.setup(Vector3(2.6, 0.45, 2.6), sink_rate, realm.platform_look, realm.beacon_color.darkened(0.25))
		ctx.root.add_child(pad)
		pads.append(pad)
		var sp := _spot(ctx, "sk%d" % i, Vector3(x, 0.0, z), 1.4)
		_road(ctx, prev, sp, "jump")
		prev = sp
		if i % 2 == 0:
			Items.coin(ctx.root, Vector3(x, 0.55, z), {"known": false})
	var end_z := z - step_z - 1.6
	Scenery.deck(p, Vector3(x * 0.5, 0.2, end_z), Vector3(5.2, 0.8, 5.0), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(x * 0.5, 0.2, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.reset_fn = func():
		for pad in pads:
			pad.reset_pad()
	ctx.span_z = absf(end_z) + 10.0


static func _turning_discs(ctx: Dictionary) -> void:
	ctx.title = "Spinning Turntables"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var spd := lerpf(0.75, 1.45, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	var prev := "s0"
	var z := -3.2
	for i in 3:
		var rad := 2.75 if i != 1 else 3.05
		z -= rad + 1.5
		var dx := m * (1.2 if i == 1 else 0.0)
		var dir := 1.0 if i % 2 == 0 else -1.0
		Items.wheel(ctx.root, Vector3(dx, 0.0, z), {
			"kind": "disc", "radius": rad, "speed": dir * spd,
			"look": realm.platform_look, "color": realm.platform_color, "known": false,
		})
		var sp := _spot(ctx, "d%d" % i, Vector3(dx, 0.0, z), 1.8)
		_road(ctx, prev, sp, "jump")
		prev = sp
		Items.coin(ctx.root, Vector3(dx, 0.55, z), {"known": false})
		z -= rad
	var end_z := z - 3.6
	Scenery.deck(p, Vector3(0, 0.2, end_z), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 0.2, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _seesaw_bridge(ctx: Dictionary) -> void:
	ctx.title = "Balance Beams"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.0), 1.6)
	# Seesaw tilts along its local X axis, so turn PI/2 puts the beam along Z!
	Items.seesaw(ctx.root, Vector3(0, -0.78, -7.2), {"long": 6.6, "wide": 2.1, "high": 0.82, "turn": PI * 0.5, "stiff": lerpf(1.4, 0.85, ctx.hard), "look": realm.platform_look, "known": false})
	_spot(ctx, "sw1", Vector3(0, 0.1, -7.2), 1.4)
	_road(ctx, "s0", "sw1", "walk")
	Scenery.deck(p, Vector3(0, 0.4, -12.8), Vector3(4.2, 0.7, 3.6), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "mid", Vector3(0, 0.4, -12.8), 1.6)
	_road(ctx, "sw1", "mid", "jump")
	Items.seesaw(ctx.root, Vector3(m * 0.8, -0.25, -19.2), {"long": 6.6, "wide": 2.0, "high": 0.82, "turn": PI * 0.5, "stiff": lerpf(1.3, 0.8, ctx.hard), "look": realm.platform_look, "known": false})
	_spot(ctx, "sw2", Vector3(m * 0.8, 0.65, -19.2), 1.4)
	_road(ctx, "mid", "sw2", "jump")
	Scenery.deck(p, Vector3(m * 0.8, 1.0, -25.8), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(m * 0.8, 1.0, -26.5)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "sw2", "goal", "jump")
	ctx.span_z = 32.0


static func _trampoline_chain(ctx: Dictionary) -> void:
	ctx.title = "Spring Vaults"
	ctx.kill_y = -8.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var pts := [
		Vector3(0, 0, -1.0),
		Vector3(m * 3.5, 3.2, -11.5),
		Vector3(-m * 2.8, 6.2, -21.5),
		Vector3(0.0, 4.5, -32.0),
	]
	Scenery.deck(p, pts[0], Vector3(5.0, 0.8, 5.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var prev := "s0"
	for i in range(pts.size() - 1):
		var sp_at: Vector3 = pts[i] + Vector3(0, 0, -1.6)
		var next_at: Vector3 = pts[i + 1]
		Items.spring(ctx.root, sp_at, {"to": ctx.origin + next_at + Vector3(0, 0.3, 0.8), "up": 3.8, "known": false})
		var sp_name := _spot(ctx, "sp%d" % i, sp_at, 1.0)
		_road(ctx, prev, sp_name, "walk")
		var is_last := (i == pts.size() - 2)
		var sz := Vector3(5.6, 0.9, 5.6) if is_last else Vector3(4.6, 0.8, 4.8)
		Scenery.deck(p, next_at, sz, realm, ctx.kill_y, realm.accent if i % 2 == 0 else "")
		_coin_arc(ctx, sp_at, next_at, 4.0, 3)
		var land_name := _spot(ctx, "l%d" % i, next_at + Vector3(0, 0, 0.6), 1.6)
		_road(ctx, sp_name, land_name, "jump")
		prev = land_name
	ctx.goal_pos = pts[-1] + Vector3(0, 0, -1.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 38.0


static func _ladder_ascent(ctx: Dictionary) -> void:
	ctx.title = "Timber Scaffolds"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -1.2), Vector3(5.4, 0.8, 6.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.4), 1.6)
	# Tier 1 wall & ladder
	p.box(Vector3(0, 0, -6.2), Vector3(7.6, 3.6, 4.0), realm.wall)
	Scenery.deck(p, Vector3(0, 3.6, -6.2), Vector3(7.8, 0.4, 4.2), realm, ctx.kill_y, realm.floor, false)
	p.ladder(Vector3(m * 1.4, 0.0, -4.2), 3.6, Vector3(0, 0, 1), realm.wood)
	if realm.is_night:
		ctx.lamp_spots.append([Vector3(m * 1.4 - 1.1, 1.4, -3.7), "torch", 1.5])
		ctx.lamp_spots.append([Vector3(-m * 1.8 + 1.1, 5.0, -7.7), "torch", 1.5])
	_spot(ctx, "l1f", Vector3(m * 1.4, 0.0, -3.5), 1.2)
	_spot(ctx, "l1t", Vector3(m * 1.4, 3.6, -5.2), 1.4)
	_road(ctx, "s0", "l1f", "walk")
	_road(ctx, "l1f", "l1t", "climb")
	# Walk across balcony to ladder 2
	_spot(ctx, "l2f", Vector3(-m * 1.8, 3.6, -7.2), 1.3)
	_road(ctx, "l1t", "l2f", "walk")
	# Tier 2 wall & ladder
	p.box(Vector3(0, 3.6, -10.8), Vector3(7.6, 4.0, 5.2), realm.wall)
	Scenery.deck(p, Vector3(0, 7.6, -10.8), Vector3(7.8, 0.45, 5.4), realm, ctx.kill_y, realm.accent, false)
	p.ladder(Vector3(-m * 1.8, 3.6, -8.2), 4.0, Vector3(0, 0, 1), realm.wood)
	_spot(ctx, "l2t", Vector3(-m * 1.8, 7.6, -9.4), 1.4)
	_road(ctx, "l2f", "l2t", "climb")
	# Final bridge to beacon tower
	p.bridge(Vector3(0, 7.6, -13.4), Vector3(0, 7.6, -18.8), 2.4, "wood", realm.wood, 8.0)
	Scenery.deck(p, Vector3(0, 7.6, -21.2), Vector3(5.4, 0.8, 5.0), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(0, 7.6, -21.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "l2t", "goal", "walk")
	ctx.span_z = 26.0


static func _vine_wall(ctx: Dictionary) -> void:
	ctx.title = "Hanging Vines"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(5.6, 0.8, 5.6), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Cliff wall 1
	p.box(Vector3(0, -1.0, -5.8), Vector3(9.0, 5.0, 4.0), realm.wall)
	Scenery.deck(p, Vector3(0, 4.0, -5.8), Vector3(9.2, 0.4, 4.2), realm, ctx.kill_y, realm.floor, false)
	Items.vine(ctx.root, Vector3(0, 0.0, -3.72), {"high": 4.0, "wide": 1.8, "known": false})
	if realm.is_night:
		ctx.lamp_spots.append([Vector3(-1.4, 1.4, -3.4), "torch", 1.5])
		ctx.lamp_spots.append([Vector3(m * 3.8 + 1.4, 5.4, -11.4), "torch", 1.5])
	_spot(ctx, "v1f", Vector3(0, 0.0, -3.1), 1.2)
	_spot(ctx, "v1t", Vector3(0, 4.0, -4.8), 1.4)
	_road(ctx, "s0", "v1f", "walk")
	_road(ctx, "v1f", "v1t", "climb")
	# Side hop ledge to Cliff wall 2
	Scenery.deck(p, Vector3(m * 3.8, 4.2, -9.8), Vector3(4.0, 0.7, 4.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "mid", Vector3(m * 3.8, 4.2, -9.8), 1.5)
	_road(ctx, "v1t", "mid", "jump")
	p.box(Vector3(m * 3.8, 3.0, -14.4), Vector3(7.0, 5.2, 5.0), realm.wall)
	Scenery.deck(p, Vector3(m * 3.8, 8.2, -14.4), Vector3(7.2, 0.45, 5.2), realm, ctx.kill_y, realm.floor, false)
	Items.vine(ctx.root, Vector3(m * 3.8, 4.2, -11.82), {"high": 4.0, "wide": 1.8, "known": false})
	_spot(ctx, "v2f", Vector3(m * 3.8, 4.2, -11.2), 1.2)
	_spot(ctx, "v2t", Vector3(m * 3.8, 8.2, -13.0), 1.4)
	_road(ctx, "mid", "v2f", "walk")
	_road(ctx, "v2f", "v2t", "climb")
	ctx.goal_pos = Vector3(m * 3.8, 8.2, -15.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "v2t", "goal", "walk")
	ctx.span_z = 22.0


static func _swinging_ropes(ctx: Dictionary) -> void:
	ctx.title = "Pendulum Gorge"
	ctx.allow_first = false
	ctx.kill_y = -8.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(5.0, 0.8, 5.4), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	_spot(ctx, "s0e", Vector3(0, 0, -3.2), 1.3)
	_road(ctx, "s0", "s0e", "walk")
	# Gantry 1 + Rope 1
	var r1_z := -6.8
	var r_len := 4.0
	var r_top := 5.2
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 3.4, -4.0, r1_z), Vector3(0.7, r_top + 4.4, 0.7), realm.pillar)
	p.beam(Vector3(-3.6, r_top, r1_z), Vector3(3.6, r_top, r1_z), 0.45, 0.45, realm.wood, false)
	var rope1 := Rope.new(r_len)
	rope1.position = Vector3(0, r_top, r1_z)
	ctx.root.add_child(rope1)
	# Mid landing
	Scenery.deck(p, Vector3(0, 0.0, -12.6), Vector3(4.8, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "m1a", Vector3(0, 0.0, -10.8), 1.5)
	_spot(ctx, "m1b", Vector3(0, 0.0, -14.6), 1.4)
	_road(ctx, "s0e", "m1a", "jump")
	_road(ctx, "m1a", "m1b", "walk")
	# Gantry 2 + Rope 2
	var r2_z := -18.2
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 3.4, -4.0, r2_z), Vector3(0.7, r_top + 4.4, 0.7), realm.pillar)
	p.beam(Vector3(-3.6, r_top, r2_z), Vector3(3.6, r_top, r2_z), 0.45, 0.45, realm.wood, false)
	var rope2 := Rope.new(r_len)
	rope2.position = Vector3(0, r_top, r2_z)
	ctx.root.add_child(rope2)
	# Far landing
	Scenery.deck(p, Vector3(0, 0.0, -24.4), Vector3(5.6, 0.8, 5.8), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(0, 0.0, -25.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "m1b", "goal", "jump")
	ctx.span_z = 30.0


static func _ledge_shuffle(ctx: Dictionary) -> void:
	ctx.title = "Cliff Cornice"
	ctx.allow_first = false
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var h_tall: float = ctx.hero_cfg.tall
	Scenery.deck(p, Vector3(0, 0, -1.0), Vector3(5.0, 0.8, 5.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Sheer cliff wall along side x = m * 2.2 running from z = -3 to z = -19
	var wx := m * 2.2
	p.box(Vector3(wx + m * 1.6, -5.0, -11.0), Vector3(3.2, 12.0, 17.0), realm.wall)
	# Step onto high cornice ledge (requires jumping & grabbing ledge at y = 1.6, shuffling across floorless gap!)
	var ly := 1.6
	var ledge_w := 0.72
	var ledge_x := wx - m * (ledge_w * 0.5)
	p.box(Vector3(ledge_x, ly - 0.5, -10.8), Vector3(ledge_w, 0.5, 13.6), realm.trim)
	# Low stone overhang above the middle of the cornice so you grab/crouch-shimmy along it!
	p.box(Vector3(ledge_x - m * 0.1, ly + h_tall * 0.68, -10.8), Vector3(ledge_w + 0.5, 1.8, 6.2), realm.wall)
	_spot(ctx, "e1", Vector3(ledge_x - m * 0.9, 0.0, -3.0), 1.3)
	_spot(ctx, "c1", Vector3(ledge_x, ly, -4.8), 1.0)
	_spot(ctx, "c2", Vector3(ledge_x, ly, -10.8), 1.0)
	_spot(ctx, "c3", Vector3(ledge_x, ly, -16.8), 1.0)
	_road(ctx, "s0", "e1", "walk")
	_road(ctx, "e1", "c1", "climb")
	_road(ctx, "c1", "c2", "walk")
	_road(ctx, "c2", "c3", "walk")
	# Far landing
	Scenery.deck(p, Vector3(0, ly, -20.4), Vector3(5.6, 0.8, 5.4), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, ly, -21.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "c3", "goal", "walk")
	Items.coins(ctx.root, [Vector3(ledge_x, ly + 0.4, -7.5), Vector3(ledge_x, ly + 0.4, -10.8), Vector3(ledge_x, ly + 0.4, -14.0)], {"known": false})
	ctx.span_z = 26.0


static func _wall_kick_shaft(ctx: Dictionary) -> void:
	ctx.title = "Wall-Kick Chimney"
	ctx.allow_first = false
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var gap := 2.45
	var top_y := lerpf(6.0, 7.8, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -2.5), Vector3(5.0, 0.8, 9.0), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.8), 1.6)
	# Two facing chimney walls with high-contrast kick bands
	var cz := -5.4
	if realm.is_night:
		ctx.lamp_spots.append([Vector3(0.0, 2.2, cz + 0.8), "lantern", 1.6])
		ctx.lamp_spots.append([Vector3(0.0, 5.2, cz + 0.8), "lantern", 1.6])
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * (gap * 0.5 + 0.9), 0.0, cz), Vector3(1.8, top_y, 4.4), realm.wall)
		if p.seen:
			for k in 3:
				p.box(Vector3(sx * (gap * 0.5 + 0.02), 1.6 + k * 2.0, cz), Vector3(0.08, 0.35, 3.8), realm.accent, 0.0, "", false)
	# Back wall closing the chimney cleanly
	p.box(Vector3(0, 0.0, cz - 2.6), Vector3(gap + 3.6, top_y, 0.8), realm.wall)
	# Stepped helper kick ledges inside the chimney on opposite walls so both rhythmic wall-kicks & ledge-hops work cleanly!
	var step_h := top_y / 3.0
	p.box(Vector3(-gap * 0.5 + 0.38, step_h - 0.35, cz), Vector3(0.76, 0.35, 2.2), realm.trim)
	p.box(Vector3(gap * 0.5 - 0.38, step_h * 2.0 - 0.35, cz), Vector3(0.76, 0.35, 2.2), realm.trim)
	_spot(ctx, "in", Vector3(0, 0, cz), 1.3)
	_spot(ctx, "k1", Vector3(-gap * 0.5 + 0.45, step_h, cz), 1.1)
	_spot(ctx, "k2", Vector3(gap * 0.5 - 0.45, step_h * 2.0, cz), 1.1)
	_road(ctx, "s0", "in", "walk")
	_road(ctx, "in", "k1", "jump")
	_road(ctx, "k1", "k2", "jump")
	# Upper parapet terrace
	Scenery.deck(p, Vector3(0, top_y, cz - 5.4), Vector3(6.4, 0.8, 6.2), realm, ctx.kill_y, realm.accent)
	_spot(ctx, "top", Vector3(0, top_y, cz - 3.0), 1.6)
	_road(ctx, "k2", "top", "jump")
	ctx.goal_pos = Vector3(0, top_y, cz - 6.6)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "top", "goal", "walk")
	ctx.span_z = 20.0


static func _narrow_beams(ctx: Dictionary) -> void:
	ctx.title = "High Girders"
	ctx.kill_y = -8.0
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var bw := lerpf(0.72, 0.48, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(4.8, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var pts := [
		Vector3(0, 0, -3.2),
		Vector3(0, 0, -10.8),
		Vector3(m * 6.8, 0.3, -10.8),
		Vector3(m * 6.8, 0.6, -18.8),
		Vector3(m * 1.2, 0.6, -18.8),
		Vector3(m * 1.2, 0.6, -24.0),
	]
	var prev := "s0"
	for i in range(pts.size() - 1):
		var a: Vector3 = pts[i]
		var b: Vector3 = pts[i + 1]
		p.beam(a - Vector3(0, 0.22, 0), b - Vector3(0, 0.22, 0), bw, 0.44, realm.wood, true)
		if i > 0 and i < pts.size() - 2:
			Scenery.deck(p, a, Vector3(1.9, 0.55, 1.9), realm, ctx.kill_y, realm.trim)
		var sp := _spot(ctx, "b%d" % i, b, 1.1)
		_road(ctx, prev, sp, "walk")
		prev = sp
		Items.coin(ctx.root, a.lerp(b, 0.5) + Vector3(0, 0.45, 0), {"known": false})
	Scenery.deck(p, pts[-1] + Vector3(0, 0, -2.2), Vector3(5.2, 0.8, 4.8), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = pts[-1] + Vector3(0, 0, -2.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = 30.0


static func _slippery_ice(ctx: Dictionary) -> void:
	ctx.title = "Glacier Rink"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var ice_mat := "tiles *#9be0ff"
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.0, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Sweeping S-shaped ice track with ice zones + low outer bumpers
	Scenery.deck(p, Vector3(0, 0, -7.8), Vector3(4.2, 0.7, 9.4), realm, ctx.kill_y, ice_mat)
	p.zone("ice", Vector3(0, -0.1, -7.8), Vector3(4.4, 1.6, 9.6))
	p.box(Vector3(-m * 2.1, 0, -11.5), Vector3(0.4, 0.9, 3.2), realm.trim)
	_spot(ctx, "i1", Vector3(0, 0, -11.0), 1.6)
	_road(ctx, "s0", "i1", "walk")
	# Turn sideways on ice
	Scenery.deck(p, Vector3(m * 4.5, 0, -11.5), Vector3(6.8, 0.7, 3.8), realm, ctx.kill_y, ice_mat)
	p.zone("ice", Vector3(m * 4.5, -0.1, -11.5), Vector3(7.0, 1.6, 4.0))
	p.box(Vector3(m * 8.0, 0, -11.5), Vector3(0.4, 0.9, 3.8), realm.trim)
	_spot(ctx, "i2", Vector3(m * 6.5, 0, -11.5), 1.6)
	_road(ctx, "i1", "i2", "walk")
	# Jump gap onto final icy straightaway
	var gap := clampf(ctx.leap_1 * 0.62, 2.8, 4.0)
	var z2 := -13.4 - gap
	Scenery.deck(p, Vector3(m * 6.5, 0, z2 - 4.4), Vector3(4.0, 0.7, 8.8), realm, ctx.kill_y, ice_mat)
	p.zone("ice", Vector3(m * 6.5, -0.1, z2 - 4.4), Vector3(4.2, 1.6, 8.8))
	_spot(ctx, "i3", Vector3(m * 6.5, 0, z2 - 1.2), 1.5)
	_road(ctx, "i2", "i3", "jump")
	Scenery.deck(p, Vector3(m * 6.5, 0, z2 - 11.2), Vector3(5.6, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(m * 6.5, 0, z2 - 11.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "i3", "goal", "walk")
	ctx.span_z = 32.0


static func _quicksand_basin(ctx: Dictionary) -> void:
	ctx.title = "Swallowing Sands"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.4, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Wide quicksand pit enclosed by low canyon rims
	var q_len := 18.0
	var q_mid := -3.2 - q_len * 0.5
	var qs := Gadgets.QuicksandBed.new()
	qs.position = Vector3(0, -0.15, q_mid)
	qs.setup(Vector3(10.0, 2.2, q_len), lerpf(0.65, 1.2, ctx.hard))
	ctx.root.add_child(qs)
	for sx in [-1.0, 1.0]:
		p.box(Vector3(sx * 5.4, -2.4, q_mid), Vector3(1.0, 3.4, q_len + 1.0), realm.wall)
	# 4 rocky hummocks protruding from the quicksand
	var rocks := [
		Vector3(-m * 1.6, 0.25, -6.5),
		Vector3(m * 1.8, 0.35, -10.5),
		Vector3(-m * 1.4, 0.30, -14.8),
		Vector3(m * 1.2, 0.40, -18.6),
	]
	var prev := "s0"
	for i in rocks.size():
		var rp: Vector3 = rocks[i]
		p.turned(rp - Vector3(0, 2.4, 0), [[1.7, 0.0], [1.45, 2.1], [1.25, 2.4]], realm.pillar, 8, true)
		var sp := _spot(ctx, "qr%d" % i, rp, 1.3)
		_road(ctx, prev, sp, "jump")
		prev = sp
		Items.coin(ctx.root, rp + Vector3(0, 0.45, 0), {"known": false})
	Scenery.deck(p, Vector3(0, 0.2, -3.2 - q_len - 2.6), Vector3(5.6, 0.8, 5.4), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 0.2, -3.2 - q_len - 3.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "jump")
	ctx.span_z = 30.0


static func _crosswind_ridge(ctx: Dictionary) -> void:
	ctx.title = "Gale Ridge"
	ctx.kill_y = -8.0
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	var force := lerpf(3.4, 5.4, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.0, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	var z := -3.2
	var prev := "s0"
	for i in 3:
		var dir := m * (1.0 if i % 2 == 0 else -1.0)
		var seg_len := 6.8
		var seg_w := lerpf(3.2, 2.4, ctx.hard)
		var cz := z - seg_len * 0.5
		Scenery.deck(p, Vector3(0, 0, cz), Vector3(seg_w, 0.7, seg_len), realm, ctx.kill_y, realm.floor if i % 2 == 0 else realm.accent)
		var push_v := Vector3(dir * force, 0, 0)
		p.zone("wind", Vector3(0, 0.0, cz), Vector3(seg_w + 1.0, 3.2, seg_len - 0.8), {"push": push_v})
		var rib := Gadgets.WindRibbon.new()
		rib.position = Vector3(0, 0.0, cz)
		rib.setup(Vector3(seg_w + 2.4, 2.6, seg_len - 0.8), push_v)
		ctx.root.add_child(rib)
		# Rest alcove with stone windbreak wall between gusts
		z -= seg_len
		var sp := _spot(ctx, "w%d" % i, Vector3(0, 0, z - 1.2), 1.5)
		_road(ctx, prev, sp, "walk")
		prev = sp
		if i < 2:
			Scenery.deck(p, Vector3(0, 0, z - 1.4), Vector3(4.2, 0.75, 2.8), realm, ctx.kill_y, realm.trim)
			p.box(Vector3(-dir * 1.9, 0, z - 1.4), Vector3(0.45, 2.2, 2.4), realm.wall)
			z -= 2.8
	Scenery.deck(p, Vector3(0, 0, z - 2.6), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y, realm.accent)
	ctx.goal_pos = Vector3(0, 0, z - 3.2)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, prev, "goal", "walk")
	ctx.span_z = absf(z) + 10.0


static func _conveyor_gauntlet(ctx: Dictionary) -> void:
	ctx.title = "Factory Belts"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var spd := lerpf(2.2, 3.6, ctx.hard)
	Scenery.deck(p, Vector3(0, 0, -0.8), Vector3(5.0, 0.8, 4.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Belt 1: headwind pushing you back (+z)
	Items.belt(ctx.root, Vector3(0, 0, -6.6), {"size": Vector3(2.8, 0.45, 6.6), "speed": -spd, "color": "orange", "known": false})
	_spot(ctx, "c1", Vector3(0, 0, -10.8), 1.5)
	_road(ctx, "s0", "c1", "walk")
	Scenery.deck(p, Vector3(0, 0, -11.6), Vector3(4.4, 0.75, 3.6), realm, ctx.kill_y, realm.accent)
	# Loose crate on mid-deck to dodge or push!
	var cr := Gadgets.make_loose_crate(ctx.root, Vector3(0.5 * ctx.mirror, 0.05, -11.6), 0.9, Color("c48a4a"), "debris", 22.0)
	ctx.loose.append(cr)
	# Belt 2: tailwind boosting you forward (-z) into a clean jump!
	Items.belt(ctx.root, Vector3(0, 0, -16.8), {"size": Vector3(2.8, 0.45, 6.4), "speed": spd * 1.15, "color": "cyan", "known": false})
	_spot(ctx, "c2", Vector3(0, 0, -19.6), 1.4)
	_road(ctx, "c1", "c2", "walk")
	var gap := clampf(ctx.leap_1 * 0.72, 3.0, 4.5)
	var end_z := -20.0 - gap - 2.6
	Scenery.deck(p, Vector3(0, 0.2, end_z), Vector3(5.4, 0.8, 5.2), realm, ctx.kill_y)
	ctx.goal_pos = Vector3(0, 0.2, end_z - 0.8)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "c2", "goal", "jump")
	ctx.span_z = absf(end_z) + 10.0


static func _steep_slope(ctx: Dictionary) -> void:
	ctx.title = "Slippery Glacis"
	ctx.kill_y = -7.5
	var p = ctx.place
	var realm: Dictionary = ctx.realm
	var m: float = ctx.mirror
	Scenery.deck(p, Vector3(0, 0, -1.2), Vector3(7.4, 0.8, 5.8), realm, ctx.kill_y)
	_spot(ctx, "s0", Vector3(0, 0, 0.2), 1.6)
	# Center steep 56-degree slope that throws anyone trying to walk straight up backward!
	var slope_h := 5.2
	var slope_z := 3.5
	var sl_pts := PackedVector3Array([
		Vector3(-2.4, 0, -4.1), Vector3(2.4, 0, -4.1),
		Vector3(2.4, slope_h, -4.1 - slope_z), Vector3(-2.4, slope_h, -4.1 - slope_z),
		Vector3(-2.4, 0, -4.1 - slope_z), Vector3(2.4, 0, -4.1 - slope_z),
	])
	var sh := ConvexPolygonShape3D.new()
	sh.points = sl_pts
	p.shape(sh, Transform3D())
	if p.seen:
		p.quad("tiles *#a4d8f0", sl_pts[0], sl_pts[1], sl_pts[2], sl_pts[3])
		p.quad(realm.wall, sl_pts[1], sl_pts[5], sl_pts[2], sl_pts[2])
		p.quad(realm.wall, sl_pts[4], sl_pts[0], sl_pts[3], sl_pts[3])
	# Flanking stepped rock ledges + side spring so the player reads the slope and takes the flanking climb!
	var sx := m * 3.4
	Scenery.deck(p, Vector3(sx, 0.8, -5.2), Vector3(2.6, 0.6, 2.6), realm, ctx.kill_y, realm.trim)
	Scenery.deck(p, Vector3(sx, 2.2, -8.0), Vector3(2.6, 0.6, 2.8), realm, ctx.kill_y, realm.accent)
	Items.spring(ctx.root, Vector3(sx, 2.2, -8.2), {"to": ctx.origin + Vector3(0, slope_h + 0.3, -10.0), "up": 2.4, "known": false})
	_spot(ctx, "fl1", Vector3(sx, 0.8, -5.2), 1.3)
	_spot(ctx, "fl2", Vector3(sx, 2.2, -8.2), 1.0)
	_road(ctx, "s0", "fl1", "jump")
	_road(ctx, "fl1", "fl2", "jump")
	# High upper crest beyond the steep ramp
	Scenery.deck(p, Vector3(0, slope_h, -11.4), Vector3(7.4, 0.9, 7.6), realm, ctx.kill_y)
	_spot(ctx, "crest", Vector3(0, slope_h, -9.8), 1.6)
	_road(ctx, "fl2", "crest", "jump")
	ctx.goal_pos = Vector3(0, slope_h, -13.4)
	_spot(ctx, "goal", ctx.goal_pos, 1.7)
	_road(ctx, "crest", "goal", "walk")
	ctx.span_z = 22.0
