extends RefCounted
## The fortress in the sea: a yard with gates, and from every gate a way over the water to one arena. Laid out by chance.
## Every arm is built in its own frame: the gate at the origin, outward is -z.

const Place := preload("res://kit/place.gd")
const Ring := preload("res://play/iron_ring/ring.gd")
const Bars := preload("res://play/iron_ring/bars.gd")
const Arc := preload("res://play/iron_ring/arc.gd")

const STONE := [  # warm: how many of the lights in game.gd go with it, the reddest last
	{"wall": "castle brick 01", "trim": "castle wall varriation", "floor": "cobblestone floor 08", "step": "medieval blocks 03", "tile": "large square pattern 01", "rock": "rock face 03", "warm": 4},
	{"wall": "sandstone blocks 05", "trim": "stone wall diff", "floor": "medieval blocks 05", "step": "medieval blocks 03", "tile": "pavement 02", "rock": "rock 06 yellow cliff", "warm": 4},
	{"wall": "castle wall varriation", "trim": "broken wall", "floor": "herringbone concrete tile 03", "step": "large floor tiles 02", "tile": "large square pattern 01", "rock": "dark rock", "warm": 6},
	{"wall": "rustic stone wall 02", "trim": "castle brick 02 red", "floor": "mossy cobblestone", "step": "medieval blocks 03", "tile": "large floor tiles 02", "rock": "rock face 03", "warm": 5},
]
const WOOD := ["weathered brown planks", "brown planks 07", "brown planks 04", "wood planks 3"]
const ROOFS := ["clay roof tiles 02", "roof slates 03", "roof 09 ceramic", "grey roof 01"]
const CLOTHS := ["b3211c", "1f56a8", "20804a", "7a2a86", "d09a20", "d8d2c4"]

var g: Node3D
var r: RandomNumberGenerator
var p: Node3D
var w := {}
var post: Material  # wood with its boards upright
var cloth := ["a31d1a", "c08a1c"]
var sea := -6.5
var r_look := 0.4  # how the monument stands
var big := 14.0  # from the middle of the yard to its corners
var n := 5
var angles := []
var gates := []  # Transform3D of every gate
var slots := []  # Transform3D between the gates, against the wall
var slot_wide := []
var rings := []
var hall_box := AABB()
var hall := {}


func build(game: Node3D, chance: RandomNumberGenerator, places: Array) -> void:
	g = game
	r = chance
	n = places.size()
	p = Place.new()
	g.add_child(p)
	p.start(r, {"style": "painted"})
	w = STONE[r.randi() % STONE.size()].duplicate()
	w.wood = WOOD[r.randi() % WOOD.size()]
	w.roof = ROOFS[r.randi() % ROOFS.size()]
	post = upright(w.wood)
	w.sand = ["sand 01", "coast sand 01", "red sand", "gravelly sand"][r.randi() % 4]
	var c := CLOTHS.duplicate()
	cloth = [c.pop_at(r.randi() % c.size()), c.pop_at(r.randi() % c.size())]
	big = r.randf_range(13.2, 15.2) if n > 4 else r.randf_range(11.8, 13.6)
	_yard()
	for k in n:
		p.frame = gates[k]
		rings.append(call("_" + places[k], k))
		p.frame = Transform3D()
	for o in rings:
		if o.place != "hall":
			p.frame = o.global_transform
			_sign(o.round_ * 0.52 if o.round_ > 0.0 else minf(o.half.x, o.half.y) * 0.62)
			p.frame = Transform3D()
	_sea()


## The same wood with its boards upright.
func upright(words: String) -> Material:
	var k := "upright " + words
	if not p._mats.has(k):
		var m: StandardMaterial3D = p.surface(words).duplicate()
		if p.seen and m.albedo_texture:
			var im: Image = m.albedo_texture.get_image()
			if im.is_compressed():
				im.decompress()
			im.clear_mipmaps()
			im.rotate_90(CLOCKWISE)
			im.generate_mipmaps()
			m.albedo_texture = ImageTexture.create_from_image(im)
			m.normal_enabled = false
			m.ao_enabled = false
		p.give(k, m)
	return p.surface(k)


## The same stone after hours of rain: darker, and the sky lies in it.
func wet(words: String) -> Material:
	var k := "wet " + words
	if not p._mats.has(k):
		var m: StandardMaterial3D = p.surface(words).duplicate()
		m.albedo_color = Color(0.56, 0.58, 0.63)
		m.metallic = 0.0
		m.metallic_texture = null
		m.metallic_specular = 0.6
		m.roughness_texture = null
		m.roughness = 0.22
		m.normal_scale = 0.5
		p.give(k, m)
	return p.surface(k)


func pick(a: Array):
	return a[r.randi() % a.size()]


# ---- pieces ------------------------------------------------------------------------------------------------------------------
## A floor of one stone and sides of another.
func slab(at: Vector3, size: Vector3, top: String, side: String) -> void:
	p.box(at, size, side, 0.0, "t", true)
	p.box(at, size, top, 0.0, "blrfk", false)


## A piece of way over the water along -z, with walls to both sides, on a pier.
func deck(z0: float, z1: float, y: float, wide: float, x := 0.0, rails := "lr") -> void:
	slab(Vector3(x, y - 0.55, (z0 + z1) / 2), Vector3(wide, 0.55, absf(z1 - z0)), w.floor, w.wall)
	for e in [[-1.0, "l"], [1.0, "r"]]:
		if e[1] in rails:
			p.railing([Vector3(x + e[0] * (wide / 2 - 0.13), y, z0), Vector3(x + e[0] * (wide / 2 - 0.13), y, z1)], w.wall, "wall", 1.15)
	pier(Vector3(x, y - 0.55, (z0 + z1) / 2), wide * 0.72, minf(absf(z1 - z0) * 0.6, 2.0))


func pier(top: Vector3, wide: float, deep: float) -> void:
	var low := sea - 2.0
	if top.y - low < 0.6:
		return
	p.box(Vector3(top.x, low, top.z), Vector3(wide, top.y - low, deep), w.wall, 0.0, "b", false)
	p.box(Vector3(top.x, top.y - 0.35, top.z), Vector3(wide + 0.3, 0.35, deep + 0.3), w.trim, 0.0, "", false)
	p.box(Vector3(top.x, low, top.z), Vector3(wide + 0.7, sea - low + 0.5, deep + 0.7), w.trim, 0.0, "b", false)


func flight(foot: Vector3, head: Vector3, wide: float, pillars := true) -> void:
	p.stairs(foot, head, wide, w.step, {"solid": false, "side": w.wall, "rail": "both", "kind": "wall", "rails": w.wall})
	if pillars:
		var m := (foot + head) / 2
		pier(m - Vector3(0, 0.45, 0), wide * 0.7, 0.9)


## Rock from the edge of something down into the sea. mid: in the frame; wide: its radius up there.
func cliff(mid: Vector3, wide, top: float, out := 2.4, sides := 34) -> void:
	if not p.seen:
		return
	var low := sea - 2.5
	var rows := maxi(3, ceili((top - low) / 1.7))
	var q: RandomNumberGenerator = p.q
	var at := []
	var lobes := [q.randf() * TAU, q.randf() * TAU, q.randf() * TAU]
	for j in rows + 1:
		var t := float(j) / rows
		var line := []
		for i in sides:
			var a := TAU * i / sides
			var far: float = wide.call(a) if wide is Callable else wide
			var bump := 0.55 * sin(3.0 * a + lobes[0]) + 0.4 * sin(7.0 * a + lobes[1]) + 0.35 * q.randf_range(-1, 1)
			far += out * (0.15 + 0.85 * pow(t, 0.8)) * float(j > 0) + bump * (0.25 + t) * float(j > 0) * 0.7 + 0.5 * sin(9.0 * t + lobes[2] + 2.0 * a) * float(j > 0)
			line.append(mid + Vector3(sin(a) * far, lerpf(top, low, t) - mid.y + (0.35 * q.randf_range(-1, 1) if j > 0 else 0.0), cos(a) * far))
		at.append(line)
	for j in rows:
		for i in sides:
			var e := (i + 1) % sides
			var dark := lerpf(1.0, 0.62, float(j) / rows)
			p.quad(w.rock, at[j + 1][i], at[j + 1][e], at[j][e], at[j][i], dark * 0.92, dark)


## A banner on a wall. at: its upper edge, out: away from the wall.
func banner(at: Vector3, out: Vector3, wide := 0.9, high := 2.2, colour := "") -> void:
	if not p.seen:
		return
	var c: String = colour if colour else cloth[0]
	var side := out.cross(Vector3.UP).normalized() * -1.0
	var s: String = "fabric rough linen *#" + c
	var t: String = "fabric rough linen *#" + cloth[1]
	var o := at + out * 0.07
	var h := side * wide / 2
	var rows := 5
	for i in rows:
		var y0 := -high * i / rows
		var y1 := -high * (i + 1) / rows
		var b0 := out * 0.05 * sin(i * 1.7)
		var b1 := out * 0.05 * sin((i + 1) * 1.7)
		if i < rows - 1:
			p.quad(s, o - h + Vector3(0, y1, 0) + b1, o + h + Vector3(0, y1, 0) + b1, o + h + Vector3(0, y0, 0) + b0, o - h + Vector3(0, y0, 0) + b0, 0.85, 0.9)
		else:  # two tails
			p.tri(s, o - h + Vector3(0, y0, 0) + b0, o - h * 0.5 + Vector3(0, y1, 0) + b1, o + Vector3(0, y0, 0) + b0)
			p.tri(s, o + Vector3(0, y0, 0) + b0, o + h * 0.5 + Vector3(0, y1, 0) + b1, o + h + Vector3(0, y0, 0) + b0)
	var f := out * 0.02
	var m := o + Vector3(0, -0.36 * high, 0) + f + out * 0.05
	for k in 14:  # a ring on it
		var a := TAU * k / 14
		var b := TAU * (k + 1) / 14
		var va := side * cos(a) + Vector3.UP * sin(a)
		var vb := side * cos(b) + Vector3.UP * sin(b)
		p.quad(t, m + va * wide * 0.2, m + va * wide * 0.32, m + vb * wide * 0.32, m + vb * wide * 0.2)
	p.beam(o - h * 1.15 + Vector3(0, 0.03, 0), o + h * 1.15 + Vector3(0, 0.03, 0), 0.06, 0.06, w.wood)


## A pole with a long flag.
func flag(at: Vector3, high := 4.5, colour := "") -> void:
	p.turned(at, [[0.07, 0.0], [0.045, high]], post, 6, false)
	if not p.seen:
		return
	var c: String = "fabric rough linen *#" + (colour if colour else cloth[p.q.randi() % 2])
	var way := Vector3(sin(p.q.randf() * TAU), 0, cos(p.q.randf() * TAU)).normalized()
	var last := at + Vector3(0, high - 0.1, 0)
	for i in 5:
		var next := last + way * 0.36 + Vector3(0, -0.05 * i, 0) + way.cross(Vector3.UP) * 0.12 * sin(i * 1.9)
		var h0 := Vector3(0, -0.85 + 0.13 * i, 0)
		var h1 := Vector3(0, -0.85 + 0.13 * (i + 1), 0)
		p.quad(c, last + h0, next + h1, next, last)
		p.quad(c, next + h1, last + h0, last, next)
		last = next


func brazier(at: Vector3, light := true) -> void:
	p.turned(at, [[0.26, 0.0], [0.09, 0.12], [0.07, 0.75], [0.3, 0.95], [0.36, 1.12]], "rusty metal", 8, true, false)
	p.flame(at + Vector3(0, 1.0, 0), 0.8)
	p.flame(at + Vector3(0.1, 0.95, 0.08), 0.55)
	if light:
		p.lamp(at + Vector3(0, 1.7, 0), Color(1.0, 0.66, 0.34), 2.8, 9.0)


func _ring(place: String, mid: Vector3, k: int) -> Ring:
	var o := Ring.new()
	o.place = place
	o.name = "Ring" + place
	g.add_child(o)
	o.global_transform = p.frame * Transform3D(Basis(), mid)
	o.outside = gates[k] * Vector3(0, 0.05, 2.6)
	return o


## Bars that come down when a duel begins. at: middle of the opening on the floor.
func _bars(o: Ring, at: Vector3, wide: float, high := 2.7, yaw := 0.0) -> void:
	var b := Bars.new()
	g.add_child(b)
	b.set_up(p.frame * Transform3D(Basis(Vector3.UP, yaw), at), wide, high, p.surface("rusty metal 02"))
	o.door = b


## An arch the bars hang in.
func _arch(at: Vector3, wide: float, high: float) -> void:
	for e in [-1.0, 1.0]:
		p.box(at + Vector3(e * (wide / 2 + 0.3), 0, 0), Vector3(0.6, high + 0.3, 0.8), w.trim, 0.0, "b")
		p.torch(at + Vector3(e * (wide / 2 + 0.3), high * 0.62, 0.42), Vector3(0, 0, 1), Color(1.0, 0.66, 0.34), e > 0)
	p.box(at + Vector3(0, high, 0), Vector3(wide + 1.6, 0.75, 1.0), w.trim)
	p.box(at + Vector3(0, high + 0.75, 0), Vector3(wide + 0.6, 0.4, 0.7), w.wall)


# ---- the yard --------------------------------------------------------------------------------------------------------------------
static func dir(a: float) -> Vector3:
	return Vector3(-sin(a), 0, -cos(a))


func _yard() -> void:
	var a0 := r.randf() * TAU
	for k in n:
		angles.append(a0 + TAU * k / n + r.randf_range(-0.09, 0.09))
	var open := asin(3.1 / big)
	var corners := []
	for k in n:
		corners.append(dir(angles[k] - open) * big)
		corners.append(dir(angles[k] + open) * big)
	var m := corners.size()
	for i in m:
		p.tri(w.floor, Vector3.ZERO, corners[i], corners[(i + 1) % m])
	var disc := CylinderShape3D.new()
	disc.radius = big + 0.4
	disc.height = 1.0
	p.shape(disc, Transform3D(Basis(), Vector3(0, -0.5, 0)))
	for k in n:
		# the gate
		var a: Vector3 = corners[2 * k]
		var b: Vector3 = corners[2 * k + 1]
		var mid := (a + b) / 2
		var f := Transform3D(Basis(Vector3.UP, angles[k]), mid)
		gates.append(f)
		var long := a.distance_to(b)
		p.wall(b, a, 5.0, 0.9, {"right": w.wall, "left": w.wall, "trim": w.trim, "top": true}, [{"at": long / 2, "wide": 3.3, "high": 3.6, "arch": true}])
		p.battlement(b + Vector3(0, 5.0, 0), a + Vector3(0, 5.0, 0), w.trim, 0.9)
		p.frame = f
		for e in [-1.0, 1.0]:
			p.torch(Vector3(e * 2.15, 2.1, 0.45), Vector3(0, 0, 1), Color(1.0, 0.66, 0.34), e > 0)
			p.turned(Vector3(e * 3.15, -0.3, 0.0), [[0.95, 0.0], [0.85, 0.5], [0.85, 5.6], [1.05, 5.9], [1.05, 6.9]], w.wall, 10, true)
			p.turned(Vector3(e * 3.15, 6.6, 0.0), [[1.25, 0.0], [0.05, 1.9]], w.roof, 10, false, false)
		p.frame = Transform3D()
		# the wall to the next gate, and the place before it
		a = b
		b = corners[(2 * k + 2) % m]
		mid = (a + b) / 2
		long = a.distance_to(b)
		p.wall(b, a, 3.4, 0.7, {"right": w.wall, "left": w.wall, "trim": w.trim, "top": true, "ends": false})
		p.battlement(b + Vector3(0, 3.4, 0), a + Vector3(0, 3.4, 0), w.trim, 0.7)
		var turn := atan2(-mid.x, -mid.z)
		slots.append(Transform3D(Basis(Vector3.UP, atan2((a - b).z * -1.0, (a - b).x)), mid))
		if (slots[-1].basis * Vector3(0, 0, 1)).dot(-mid) < 0:
			slots[-1].basis = slots[-1].basis.rotated(Vector3.UP, PI)
		slot_wide.append(long)
		turn = turn
	var edge := func(a: float) -> float:  # a as the cliff counts: 0 is +z
		var d := Vector3(sin(a), 0, cos(a))
		var best := big
		for i in m:
			var u: Vector3 = corners[i]
			var v: Vector3 = corners[(i + 1) % m]
			var cut = Geometry2D.segment_intersects_segment(Vector2.ZERO, Vector2(d.x, d.z) * big * 1.5, Vector2(u.x, u.z), Vector2(v.x, v.z))
			if cut != null:
				best = cut.length()
		return best + 0.45
	cliff(Vector3.ZERO, edge, 0.0, 2.6, 60)


## Everything of the yard that is not used: a statue in the middle, plants, clutter, torches on the walls.
func clutter() -> void:
	p.frame = Transform3D()
	_sides()
	# the middle: a broken iron ring of stone on steps
	for k in 3:
		p.turned(Vector3(0, 0.2 * k, 0), [[2.1 - 0.42 * k, 0.0], [2.1 - 0.42 * k, 0.2]], w.step, 14, true)
	p.turned(Vector3(0, 0.6, 0), [[0.62, 0.0], [0.62, 0.12], [0.45, 0.25], [0.42, 1.0], [0.6, 1.15], [0.6, 1.3]], w.step, 12, true)
	for k in 4:
		var a := TAU * (k + 0.5) / 4
		if k % 2 == 0:
			brazier(Vector3(sin(a), 0, cos(a)) * 2.75)
	if not p.seen:
		return
	var luck := r.state  # the kit draws from the deciding chance for every prop: what only the drawn game has must not use it up
	var q: RandomNumberGenerator = p.q
	var big_ring := MeshInstance3D.new()
	big_ring.mesh = Arc.arc(-PI / 2 + 0.62, PI * 1.5 - 0.62 - 0.5, 1.1, 0.17)
	big_ring.material_override = iron(Color("6f6a66"))
	big_ring.transform = Transform3D(Basis(Vector3.UP, r_look) * Basis(Vector3.RIGHT, -PI / 2), Vector3(0, 3.08, 0))
	g.add_child(big_ring)
	# ways of smooth stone from the gates to the middle, and round it
	for i in 24:  # only quads: a body here would be in the drawn game alone
		var va := Vector3(sin(TAU * i / 24), 0, cos(TAU * i / 24))
		var vb := Vector3(sin(TAU * (i + 1) / 24), 0, cos(TAU * (i + 1) / 24))
		var lift := Vector3.UP * 0.013
		p.quad(w.tile, va * 2.05 + lift, va * 3.5 + lift, vb * 3.5 + lift, vb * 2.05 + lift)
	for k in n:
		var d := dir(angles[k])
		var side := d.cross(Vector3.UP)
		var near := d * 3.35
		var far := d * (big * cos(asin(3.1 / big)) - 0.35)
		var up := Vector3.UP * 0.012
		p.quad(w.tile, near - side * 1.1 + up, near + side * 1.1 + up, far + side * 1.1 + up, far - side * 1.1 + up)
		for e in [-1.0, 1.0]:  # a kerb
			var i: Vector3 = side * e * 1.1 + up * 1.4
			var o: Vector3 = side * e * 1.3 + up * 1.4
			if e < 0:
				p.quad(w.wall, near + o, near + i, far + i, far + o, 0.62, 0.62)
			else:
				p.quad(w.wall, near + i, near + o, far + o, far + i, 0.62, 0.62)
	_bunting()
	for k in n:  # grass where the wall meets the stones
		p.frame = slots[k]
		var many := int(slot_wide[k] * 1.6)
		for i in many:
			var x: float = q.randf_range(-0.5, 0.5) * slot_wide[k]
			p.prop("stylized_nature_megakit/grass_common_short", Vector3(x, -0.02, q.randf_range(0.36, 0.6)), q.randf() * TAU, snappedf(q.randf_range(0.18, 0.42), 0.08), "none")
	for k in n:
		p.frame = gates[k]
		for e in [-1.0, 1.0]:
			banner(Vector3(e * 2.4, 4.75, 0.45), Vector3(0, 0, 1), 0.8, 1.9, cloth[k % 2])
		p.frame = slots[k]
		for e in [-1.0, 1.0]:
			p.prop(["fern_1", "plant_1"][q.randi() % 2], Vector3(e * (slot_wide[k] / 2 - 0.9), 0, 0.8), q.randf() * TAU, 0.0, "none")
	p.frame = Transform3D()
	r.state = luck


## What stands about between the houses and the gates: straw, sacks, targets, a well.
func _sides() -> void:
	var big_ones := ["hay", "well", "target", "wagon", "sacks", "hay", "ladder", "sacks"]
	var a := r.randi() % big_ones.size()
	for k in n:
		p.frame = slots[k]
		var free: float = slot_wide[k] / 2 - 4.9
		for e in [-1.0, 1.0]:
			a += 1
			var x: float = e * (slot_wide[k] / 2 - free / 2 - 0.2)
			var what: String = big_ones[a % big_ones.size()] if free > 1.7 else ["sacks", "wheel", "straw"][a % 3]
			match what:
				"hay":
					for q in [[-0.05, 0.0, 0.75, 0.05], [0.1, 0.0, 1.85, -0.12], [0.0, 0.82, 1.2, 0.35]]:
						p.prop("hay_bale/hay_bale_stylized_c42b6d15", Vector3(x + q[0], q[1], q[2]), q[3], 0.82, "box")
					p.prop("hay_bale/hay_pile_61912c1e", Vector3(x - e * 0.9, -0.05, 2.7), 0.4, 0.4, "none")
				"well":
					p.prop("well/the_well_7a3a42bd", Vector3(x, 0, 1.6), 0.3, 2.3, "box")
					p.prop("fantasy_props_megakit/bucket_wooden_1", Vector3(x + 0.95, 0, 1.9), 0.3, 0.0, "none")
				"target":
					p.prop("target_dummy/target_261daa44", Vector3(x, 0, 1.2), PI * 0.5, 1.9, "box")
					p.prop("hay_bale/hay_bale_stylized_c42b6d15", Vector3(x, 0, 0.62), 0.0, 0.8, "none")
				"wagon":
					p.prop("medieval_village_megakit/prop_wagon", Vector3(x, 0, 2.3), PI if e > 0 else 0.0, 0.0, "box")
					p.prop("hay_bale/hay_pile_61912c1e", Vector3(x, 0.62, 2.2), 0.7, 0.7, "none")
				"ladder":
					p.prop("ladder/stylized_ladder_0c4c3245", Vector3(x, 0, 0.62), PI / 2, 3.0, "none")
					p.prop("fantasy_props_megakit/crate_wooden", Vector3(x + 0.95, 0, 0.95), 0.2)
					p.prop("fantasy_props_megakit/barrel", Vector3(x - 0.9, 0, 0.95), 0.2)
				"sacks":
					for q in [[-0.4, 0.75, 0.2, 0.75], [0.3, 0.7, -0.3, 0.68], [-0.05, 1.15, 0.8, 0.6]]:
						p.prop("sack/flour_b8760056", Vector3(x + q[0], 0, q[1]), q[2], q[3], "none")
					p.block(Vector3(x, 0, 0.85), Vector3(1.3, 0.7, 0.8))
				"wheel":
					p.prop("wheel/wagon_wheel_522bf736", Vector3(x, 0, 0.55), 0.0, 1.05, "none")
				"straw":
					p.prop("hay_bale/hay_pile_61912c1e", Vector3(x, 0, 0.8), 0.4, 0.75, "none")
					p.block(Vector3(x, 0, 0.8), Vector3(0.9, 0.6, 0.9))
	p.frame = Transform3D()


## Lines with small flags from gate to gate, high over the yard.
func _bunting() -> void:
	for k in n:
		var a: Vector3 = gates[k] * Vector3(3.1, 6.3, 0.9)
		var b: Vector3 = gates[(k + 1) % n] * Vector3(-3.1, 6.3, 0.9)
		if a.distance_to(b) > a.distance_to(gates[(k + 1) % n] * Vector3(3.1, 6.3, 0.9)):
			b = gates[(k + 1) % n] * Vector3(3.1, 6.3, 0.9)
			a = gates[k] * Vector3(-3.1, 6.3, 0.9)
		var top := Vector3(0, 4.35, 0)
		_line(a, top, 1.1, k)
		_line(a, b, 1.3, k + 1)


func _line(a: Vector3, b: Vector3, sag: float, c: int) -> void:
	var parts := maxi(4, int(a.distance_to(b) / 0.62))
	var last := a
	var side := (b - a).cross(Vector3.UP).normalized()
	for i in parts:
		var t := (i + 1.0) / parts
		var at := a.lerp(b, t) - Vector3.UP * sag * 4.0 * t * (1.0 - t)
		p.beam(last, at, 0.025, 0.025, "leather brown")
		var s: String = "fabric cotton jersey *#" + [cloth[0], cloth[1], "e8e2d2"][(i + c) % 3]
		var m := (last + at) / 2
		var u := (at - last) * 0.36
		var tip := m - Vector3.UP * 0.46 + side * 0.1 * sin(i * 2.3 + c)
		p.tri(s, m - u, m + u, tip)
		p.tri(s, m + u, m - u, tip)
		last = at


## The sign of the tournament on the floor of a ring, worn by many feet: a ring with a piece missing.
func _sign(far: float) -> void:
	if not p.seen:
		return
	if not p._mats.has("chalk"):
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.95, 0.9, 0.78, 0.5)
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.roughness = 1.0
		p.give("chalk", m)
	var q: RandomNumberGenerator = p.q
	var from := q.randf() * TAU
	for i in 40:
		if i % 40 > 33 or q.randf() < 0.07:
			continue
		var a := from + TAU * i / 40
		var b := from + TAU * (i + 1) / 40
		var va := Vector3(sin(a), 0, cos(a))
		var vb := Vector3(sin(b), 0, cos(b))
		var up := Vector3.UP * 0.02
		p.quad("chalk", va * (far - 0.13) + up, va * (far + 0.09) + up, vb * (far + 0.09) + up, vb * (far - 0.13) + up)


## Iron that does not mirror the sky.
func iron(tint := Color("7d7874")) -> StandardMaterial3D:
	var m: StandardMaterial3D = p.surface("rusty metal 02").duplicate()
	m.metallic = 0.3
	m.metallic_texture = null
	m.roughness_texture = null
	m.orm_texture = null if "orm_texture" in m else null
	m.roughness = 0.6
	m.albedo_color = tint
	return m


# ---- the pit ---------------------------------------------------------------------------------------------------------------------------
func _pit(k: int) -> Ring:
	var far := r.randf_range(7.2, 8.4)
	var deep := r.randf_range(2.7, 3.4)
	var run := deep / 0.52
	var wide := 3.4
	deck(0.4, -2.4, 0.0, wide)
	flight(Vector3(0, -deep, -2.4 - run), Vector3(0, 0, -2.4), wide)
	var z := -2.4 - run
	var mid := Vector3(0, -deep, z - 4.7 - far)
	slab(Vector3(0, -deep - 0.5, z - 2.5), Vector3(wide + 0.6, 0.5, 5.4), w.step, w.wall)
	var o := _ring("pit", mid, k)
	o.round_ = far
	o.walled = true
	o.spikes = true
	o.sand = true
	# floor
	p.slice(mid, 0.0, far + 0.5, 0.0, TAU, w.sand, 0.5)
	var disc := CylinderShape3D.new()
	disc.radius = far + 0.6
	disc.height = 0.9
	p.shape(disc, Transform3D(Basis(), mid - Vector3(0, 0.45, 0)))
	# steps for the crowd
	var gap := 2.05 / far
	for j in 3:
		var near := far + 0.4 + 1.3 * j
		var high := 2.2 + 0.55 * j
		p.slice(mid + Vector3(0, high, 0), near, near + 1.3, gap, TAU - gap, w.step if j % 2 else w.trim, high + 0.6)
		var seats := int(TAU * near / (2.6 if j else 3.4))
		for i in seats:
			var a := gap + 0.12 + (TAU - 2 * gap - 0.24) * (i + 0.5 * (j % 2)) / seats
			if r.randf() < 0.42:
				o.seats.append(p.frame * (mid + Vector3(sin(a) * (near + 0.62), high, cos(a) * (near + 0.62))))
	for e in [-1.0, 1.0]:  # walls beside the way in
		p.box(mid + Vector3(e * 2.05, 0, far + 2.4), Vector3(0.45, 3.0, 4.6), w.wall, 0.0, "b")
	# a palisade with stakes
	var boards := int(TAU * far / 0.95)
	for i in boards:
		var a := TAU * (i + 0.5) / boards
		if absf(wrapf(a, -PI, PI)) < gap * 0.92:
			continue
		var v := Vector3(sin(a), 0, cos(a))
		var high: float = 2.35 + (p.q.randf_range(-0.12, 0.2) if p.seen else 0.0)
		p.box(mid + v * (far + 0.18), Vector3(TAU * far / boards * 0.98, high, 0.3), post, a, "bk", false)
		p.block(mid + v * (far + 0.22), Vector3(TAU * far / boards * 1.1, 2.4, 0.4), a)
		if i % 3 == 0:
			p.beam(mid + v * (far + 0.1) + Vector3(0, 0.75, 0), mid + v * (far - 0.36) + Vector3(0, 1.0, 0), 0.1, 0.1, "rusty metal")
	for i in 7:
		var a := TAU * (i + 0.5) / 7 + 0.05
		if absf(wrapf(a, -PI, PI)) > gap * 1.8:
			var v := Vector3(sin(a), 0, cos(a))
			flag(mid + v * (far + 4.1) + Vector3(0, 3.2, 0), 3.4)
			p.torch(mid + v * (far + 0.02) + Vector3(0, 1.75, 0), -v, Color(1.0, 0.66, 0.34), i % 2 == 0)
	cliff(mid, far + 4.5, mid.y + 0.4, 1.6, 40)
	_arch(mid + Vector3(0, 0, far + 0.25), 3.0, 2.9)
	_bars(o, mid + Vector3(0, 0, far + 0.25), 3.0, 2.8)
	p.spot("%d a" % k, Vector3(0, 0, -1.4), 1.2)
	p.spot("%d b" % k, Vector3(0, -deep, z - 0.8), 1.2)
	p.spot("%d in" % k, mid + Vector3(0, 0, far - 1.6), 1.2)
	p.road("%d gate" % k, "%d a" % k)
	p.road("%d a" % k, "%d b" % k)
	p.road("%d b" % k, "%d in" % k, "walk", func(): return o.door.is_open())
	return o


# ---- the roof in the rain -----------------------------------------------------------------------------------------------------------------
func _roof(k: int) -> Ring:
	var up := r.randf_range(4.4, 6.2)
	var h := Vector2(r.randf_range(5.0, 6.2), r.randf_range(5.0, 6.2))
	var e := 1.0 if r.randf() < 0.5 else -1.0
	var run := up / 2 / 0.56
	var wide := 3.0
	deck(0.4, -2.2, 0.0, wide + 0.3)
	var z := -2.2 - run
	flight(Vector3(0, 0, -2.2), Vector3(0, up / 2, z), wide)
	var turn := Vector3(0, up / 2, z - 1.6)  # the landing where it turns
	slab(turn - Vector3(0, 0.5, 0), Vector3(3.2, 0.5, 3.2), w.floor, w.wall)
	pier(turn - Vector3(0, 0.5, 0), 2.6, 2.6)
	p.railing([turn + Vector3(-1.5 * e, 0, 1.6), turn + Vector3(-1.5 * e, 0, -1.5), turn + Vector3(1.6 * e, 0, -1.5)], w.wall, "wall", 1.15)
	var x := e * (1.6 + run)
	flight(turn + Vector3(e * 1.6, 0, 0), Vector3(x, up, turn.z), wide)
	var top := Vector3(x + e * 1.6, up, turn.z)
	slab(top - Vector3(0, 0.5, 0), Vector3(3.2, 0.5, 3.2), w.floor, w.wall)
	pier(top - Vector3(0, 0.5, 0), 2.6, 2.6)
	p.railing([top + Vector3(-1.6 * e, 0, 1.5), top + Vector3(1.5 * e, 0, 1.5), top + Vector3(1.5 * e, 0, -1.6)], w.wall, "wall", 1.15)
	var shift := e * r.randf_range(-1.5, 1.5)
	var mid := Vector3(top.x + shift, up, top.z - 1.6 - h.y)
	var o := _ring("roof", mid, k)
	o.half = h
	# the tower
	var low := sea - 2.0
	p.box(Vector3(mid.x, low, mid.z), Vector3(2 * h.x, up - low, 2 * h.y), w.wall, 0.0, "tb", true)
	p.box(Vector3(mid.x, up - 0.7, mid.z), Vector3(2 * h.x + 0.5, 0.45, 2 * h.y + 0.5), w.trim, 0.0, "", false)
	p.quad(wet(w.tile), mid + Vector3(-h.x, 0, h.y), mid + Vector3(h.x, 0, h.y), mid + Vector3(h.x, 0, -h.y), mid + Vector3(-h.x, 0, -h.y))
	for y in [up - 2.6, up - 5.6]:  # windows with light behind them
		if y < sea + 1.5:
			continue
		for i in 3:
			var t := (i - 1) * h.x * 0.6
			for s in [-1.0, 1.0]:
				if s > 0 and absf(mid.x + t - top.x) < 2.2:
					continue
				p.box(Vector3(mid.x + t, y, mid.z + s * h.y), Vector3(0.75, 1.25, 0.16), w.trim, 0.0, "", false)
				p.box(Vector3(mid.x + t, y + 0.12, mid.z + s * (h.y + 0.03)), Vector3(0.48, 1.0, 0.14), p.glow(Color(1.0, 0.72, 0.35), 1.6), 0.0, "", false)
				p.box(Vector3(mid.x + s * h.x, y, mid.z + (i - 1) * h.y * 0.6), Vector3(0.16, 1.25, 0.75), w.trim, 0.0, "", false)
				p.box(Vector3(mid.x + s * (h.x + 0.03), y + 0.12, mid.z + (i - 1) * h.y * 0.6), Vector3(0.14, 1.0, 0.48), p.glow(Color(1.0, 0.72, 0.35), 1.6), 0.0, "", false)
	# the battlement with holes in it
	var c := [mid + Vector3(-h.x, 0, h.y), mid + Vector3(h.x, 0, h.y), mid + Vector3(h.x, 0, -h.y), mid + Vector3(-h.x, 0, -h.y)]
	for i in 4:
		var a: Vector3 = c[i]
		var b: Vector3 = c[(i + 1) % 4]
		var long := a.distance_to(b)
		var hole := 2.8
		var at := r.randf_range(0.34, 0.66) * long
		if i == 0:
			at = top.x - a.x
			hole = 3.0
		var u := (b - a) / long
		var inn := u.cross(Vector3.UP) * -0.24
		if at - hole / 2 > 0.3:
			p.battlement(a + inn, a + u * (at - hole / 2) + inn, w.trim)
		if long - at - hole / 2 > 0.3:
			p.battlement(a + u * (at + hole / 2) + inn, b + inn, w.trim)
	# two higher turrets for those who watch
	for s in [-1.0, 1.0]:
		var t := mid + Vector3(s * (h.x + 1.1), 0, -h.y - 1.1)
		p.turned(Vector3(t.x, low, t.z), [[2.3, 0.0], [2.1, 4.0], [2.1, up - low + 0.6], [2.45, up - low + 1.0], [2.45, up - low + 1.6]], w.wall, 14, true)
		for i in 9:
			var a := TAU * i / 9
			p.box(t + Vector3(sin(a) * 2.28, 1.6, cos(a) * 2.28), Vector3(0.8, 0.55, 0.32), w.trim, a, "b", false)
		for i in 4:
			var a := atan2(-t.x + mid.x, -t.z + mid.z) + (i - 1.5) * 0.62
			o.seats.append(p.frame * (t + Vector3(sin(a) * 1.35, 1.6, cos(a) * 1.35)))
		flag(t + Vector3(s * 0.9, 1.6, -0.9), 4.0)
	brazier(mid + Vector3(-h.x + 0.95, 0, h.y - 0.95) if e > 0 else mid + Vector3(h.x - 0.95, 0, h.y - 0.95))
	p.box(mid + Vector3(e * (h.x - 1.3), 0, -h.y + 1.2), Vector3(1.5, 0.14, 1.5), w.wood, 0.1)
	cliff(Vector3(mid.x, 0, mid.z), maxf(h.x, h.y) * 1.2, sea + 1.2, 1.8, 26)
	_arch(top + Vector3(0, 0, -1.6), 2.6, 2.8)
	_bars(o, top + Vector3(0, 0, -1.6), 2.6, 2.7)
	p.spot("%d a" % k, Vector3(0, 0, -1.2), 1.1)
	p.spot("%d b" % k, turn, 1.0)
	p.spot("%d c" % k, top, 1.0)
	p.spot("%d in" % k, Vector3(top.x, up, mid.z + h.y - 1.7), 1.2)
	p.road("%d gate" % k, "%d a" % k)
	p.road("%d a" % k, "%d b" % k)
	p.road("%d b" % k, "%d c" % k)
	p.road("%d c" % k, "%d in" % k, "walk", func(): return o.door.is_open())
	return o


# ---- the broken bridge ------------------------------------------------------------------------------------------------------------------------
func _bridge(k: int) -> Ring:
	var long := r.randf_range(15.0, 19.0)
	var wide := r.randf_range(4.6, 5.6)
	var y := r.randf_range(-1.6, 1.6)
	var z := -2.2
	deck(0.4, -2.2, 0.0, 3.4)
	if absf(y) > 0.4:
		var run := absf(y) / 0.5
		if y > 0:
			flight(Vector3(0, 0, z), Vector3(0, y, z - run), 3.4, false)
		else:
			flight(Vector3(0, y, z - run), Vector3(0, 0, z), 3.4, false)
		z -= run
	else:
		y = 0.0
	deck(z, z - 1.6, y, 3.4)
	z -= 1.6
	var mid := Vector3(0, y, z - long / 2)
	var o := _ring("bridge", mid, k)
	o.half = Vector2(wide / 2, long / 2)
	slab(mid - Vector3(0, 0.6, 0), Vector3(wide, 0.6, long), w.floor, w.wall)
	# arches below
	var spans := 2 if long < 17 else 3
	for i in spans:
		var z0 := z - long * i / spans
		var z1 := z - long * (i + 1) / spans
		var steps := 10
		for j in steps:
			var t0 := float(j) / steps
			var t1 := float(j + 1) / steps
			var d0 := 4.2 * (1.0 - sqrt(maxf(0.0, 1.0 - pow(2 * t0 - 1, 2) * 0.98)))
			var d1 := 4.2 * (1.0 - sqrt(maxf(0.0, 1.0 - pow(2 * t1 - 1, 2) * 0.98)))
			var u := y - 0.6
			for s in [-1.0, 1.0]:
				var x: float = s * wide / 2
				var a := Vector3(x, u - d0, lerpf(z0, z1, t0))
				var b := Vector3(x, u - d1, lerpf(z0, z1, t1))
				var c := Vector3(x, u, lerpf(z0, z1, t1))
				var e := Vector3(x, u, lerpf(z0, z1, t0))
				if s > 0:
					p.quad(w.wall, a, b, c, e)
				else:
					p.quad(w.wall, b, a, e, c)
			p.quad(w.wall, Vector3(-wide / 2, u - d0, lerpf(z0, z1, t0)), Vector3(-wide / 2, u - d1, lerpf(z0, z1, t1)), Vector3(wide / 2, u - d1, lerpf(z0, z1, t1)), Vector3(wide / 2, u - d0, lerpf(z0, z1, t0)), 0.7, 0.7)
		if i > 0:
			pier(Vector3(0, y - 0.6 - 3.6, z0), wide + 0.2, 1.5)
			p.box(Vector3(0, sea - 2, z0), Vector3(wide, y - 0.6 - sea + 2, 0.5), w.wall, 0.0, "tb", false)
	# what is left of its walls
	var parts := int(long / 1.65)
	for s in [-1.0, 1.0]:
		for i in parts:
			var at := Vector3(s * (wide / 2 - 0.2), y, z - long * (i + 0.5) / parts)
			var luck := r.randf()
			if i == 0 or i == parts - 1:
				luck = 0.0
			if luck < 0.4:
				p.box(at, Vector3(0.38, 0.95, long / parts), w.trim, 0.0, "b")
				p.box(at + Vector3(0, 0.95, 0), Vector3(0.52, 0.14, long / parts), w.step, 0.0, "", false)
			elif luck < 0.62:
				p.box(at, Vector3(0.36, 0.3, long / parts * 0.8), w.trim, 0.06, "b", false)
	# the tower at its end
	var end := z - long
	p.wall(Vector3(-4.0, y, end - 0.6), Vector3(4.0, y, end - 0.6), 5.4, 1.2, {"right": w.wall, "left": w.wall, "trim": w.trim, "top": true}, [{"at": 4.0, "wide": 2.6, "high": 3.2, "arch": true}])
	p.box(Vector3(0, sea - 2, end - 3.2), Vector3(8.0, y - sea + 2, 6.4), w.wall, 0.0, "b")
	p.box(Vector3(0, y, end - 3.6), Vector3(8.0, 5.4, 4.8), w.wall, 0.0, "b")
	p.battlement(Vector3(-4.0, y + 5.4, end - 0.25), Vector3(4.0, y + 5.4, end - 0.25), w.trim)
	banner(Vector3(-2.6, y + 4.9, end + 0.02), Vector3(0, 0, 1), 1.0, 2.6)
	banner(Vector3(2.6, y + 4.9, end + 0.02), Vector3(0, 0, 1), 1.0, 2.6)
	for i in 5:
		o.seats.append(p.frame * Vector3(-3.0 + 1.5 * i, y + 5.4, end - 1.1))
	for s in [-1.0, 1.0]:  # round bastions beside its head
		var t := Vector3(s * (wide / 2 + 3.4), sea - 2, z - 0.4)
		p.turned(t, [[2.6, 0.0], [2.2, 3.0], [2.2, y - sea + 2.9], [2.5, y - sea + 3.2], [2.5, y - sea + 3.8]], w.wall, 14, true)
		for i in 9:
			var a := TAU * i / 9
			p.box(Vector3(t.x, y + 1.8, t.z) + Vector3(sin(a) * 2.3, 0, cos(a) * 2.3), Vector3(0.75, 0.5, 0.3), w.trim, a, "b", false)
		for i in 4:
			var a := atan2(mid.x - t.x, mid.z - t.z) + (i - 1.5) * 0.6
			o.seats.append(p.frame * (Vector3(t.x, y + 1.8, t.z) + Vector3(sin(a) * 1.4, 0, cos(a) * 1.4)))
		flag(Vector3(t.x + s, y + 1.8, t.z), 4.2)
	_arch(Vector3(0, y, z + 0.3), 2.8, 2.9)
	_bars(o, Vector3(0, y, z + 0.3), 2.8, 2.8)
	p.spot("%d a" % k, Vector3(0, 0, -1.4), 1.2)
	p.spot("%d b" % k, Vector3(0, y, z + 1.2), 1.0)
	p.spot("%d in" % k, Vector3(0, y, z - 1.6), 1.2)
	p.road("%d gate" % k, "%d a" % k)
	p.road("%d a" % k, "%d b" % k)
	p.road("%d b" % k, "%d in" % k, "walk", func(): return o.door.is_open())
	return o


# ---- the ship ---------------------------------------------------------------------------------------------------------------------------------------
func _ship(k: int) -> Ring:
	var quay := sea + 2.1
	var run := -quay / 0.54
	deck(0.4, -2.0, 0.0, 3.4)
	flight(Vector3(0, quay, -2.0 - run), Vector3(0, 0, -2.0), 3.2)
	var z := -2.0 - run
	# the quay
	p.box(Vector3(0, quay - 0.3, z - 1.9), Vector3(17.0, 0.3, 4.2), w.wood, 0.0, "")
	for i in 7:
		for s in [0.1, -3.7]:
			p.turned(Vector3(-7.8 + 2.6 * i, sea - 2.0, z + s), [[0.2, 0.0], [0.18, quay - sea + (3.0 if s < 0 and i % 2 == 0 else 1.9)]], post, 7, false)
	p.railing([Vector3(-8.4, quay, z + 0.12), Vector3(-1.7, quay, z + 0.12)], w.wood, "planks", 1.1)
	p.railing([Vector3(1.7, quay, z + 0.12), Vector3(8.4, quay, z + 0.12)], w.wood, "planks", 1.1)
	var e := 1.0 if r.randf() < 0.5 else -1.0  # which way her bow points
	var hw := r.randf_range(2.9, 3.3)
	var hl := r.randf_range(6.0, 7.0)
	var shift := r.randf_range(-2.0, 2.0)
	var y := quay + 0.55
	var mid := Vector3(shift, y, z - 4.0 - 1.3 - hw)
	var o := _ring("ship", mid, k)
	o.half = Vector2(hl, hw)
	var board := Vector3(0, 0, 0)
	board = Vector3(0, y, mid.z + hw)
	p.railing([Vector3(-8.4, quay, z - 3.95), Vector3(-1.5, quay, z - 3.95)], w.wood, "rope", 1.0)
	p.railing([Vector3(1.5, quay, z - 3.95), Vector3(8.4, quay, z - 3.95)], w.wood, "rope", 1.0)
	p.stairs(Vector3(0, quay, z - 3.6), Vector3(0, y, mid.z + hw - 0.1), 2.2, w.wood, {"solid": false})
	_hull(mid, hl, hw, e, board.x - mid.x)
	for i in 5:
		o.seats.append(p.frame * Vector3(-7.4 + 1.5 * i if i < 3 else 2.2 + 1.6 * (i - 2), quay, z - 2.6))
	for i in 4:
		o.seats.append(p.frame * (mid + Vector3(-e * (hl + 1.1 + 0.5 * (i % 2)), 1.35, (i - 1.5) * 1.15)))
	for i in 2:
		o.seats.append(p.frame * (mid + Vector3(e * (hl + 1.0), 1.05, (i - 0.5) * 1.5)))
	_bars(o, board + Vector3(0, 0, -0.12), 2.2, 1.35)
	p.spot("%d a" % k, Vector3(0, 0, -1.2), 1.2)
	p.spot("%d b" % k, Vector3(0, quay, z - 1.4), 1.2)
	p.spot("%d c" % k, board + Vector3(0, 0, -1.5), 1.1)
	p.road("%d gate" % k, "%d a" % k)
	p.road("%d a" % k, "%d b" % k)
	p.road("%d b" % k, "%d c" % k, "walk", func(): return o.door.is_open())
	p.spot("%d in" % k, Vector3(0, y, mid.z), 1.2)
	p.road("%d c" % k, "%d in" % k)
	return o


## The ship herself: hull from ribs, two raised decks, masts, sails, ropes. x runs along her, e is the side of the bow.
func _hull(mid: Vector3, hl: float, hw: float, e: float, way_in: float) -> void:
	var was: Transform3D = p.frame
	p.frame = was * Transform3D(Basis(), mid)
	var ribs := [[-hl - 4.0, hw * 0.62, 2.3], [-hl - 3.0, hw * 0.78, 2.15], [-hl, hw * 0.96, 0.95], [-hl * 0.5, hw, 0.95], [0.0, hw, 0.95], [hl * 0.5, hw, 0.95], [hl, hw * 0.92, 0.95], [hl + 2.0, hw * 0.66, 1.75], [hl + 3.8, hw * 0.34, 2.0], [hl + 5.2, 0.05, 2.3]]
	var rail: String = w.wood
	var hull := "wood shutter" if r.randf() < 0.5 else "brown planks 05"
	# where the side is open: over there one falls, here one comes in
	var holes := [[way_in, 1.0]]  # [x, side (+z is the quay)]
	holes.append([r.randf_range(-0.6, -0.2) * hl, -1.0])
	holes.append([r.randf_range(0.25, 0.65) * hl, -1.0])
	var far_x := way_in + (4.2 if way_in < 0 else -4.2)
	if absf(far_x) < hl - 1.2:
		holes.append([far_x, 1.0])
	for i in ribs.size() - 1:
		var a: Array = ribs[i]
		var b: Array = ribs[i + 1]
		for s in [-1.0, 1.0]:
			var pt := func(q: Array, wide: float, y: float) -> Vector3: return Vector3(q[0] * e, y, s * q[1] * wide)
			var rows := [[0.35, -2.9], [0.86, -1.7], [1.03, -0.6], [1.0, 0.0]]
			for j in rows.size() - 1:
				_two(hull if j else hull, pt.call(a, rows[j][0], rows[j][1]), pt.call(b, rows[j][0], rows[j][1]), pt.call(b, rows[j + 1][0], rows[j + 1][1]), pt.call(a, rows[j + 1][0], rows[j + 1][1]), 0.6 + 0.12 * j)
			# the side above the deck, in short pieces so that there can be gaps
			var parts := maxi(1, roundi((b[0] - a[0]) / 0.6))
			for m in parts:
				var t0 := float(m) / parts
				var t1 := float(m + 1) / parts
				var x0 := lerpf(a[0], b[0], t0) * e
				var x1 := lerpf(a[0], b[0], t1) * e
				var open := false
				for q in holes:
					if q[1] == s and absf((x0 + x1) / 2 - q[0]) < 1.15 and absf(x0) < hl:
						open = true
				if open:
					continue
				var u0 := Vector3(x0, 0, s * lerpf(a[1], b[1], t0))
				var u1 := Vector3(x1, 0, s * lerpf(a[1], b[1], t1))
				var h0 := lerpf(a[2], b[2], t0)
				var h1 := lerpf(a[2], b[2], t1)
				_two(hull, u0, u1, u1 + Vector3(0, h1, 0), u0 + Vector3(0, h0, 0), 0.9)
				p.beam(u0 + Vector3(0, h0, 0), u1 + Vector3(0, h1, 0), 0.24, 0.12, rail)
				if absf(x0) <= hl + 0.1:
					p.block(Vector3((x0 + x1) / 2, 0, (u0.z + u1.z) / 2), Vector3(absf(x1 - x0) + 0.05, 1.05, 0.16))
	# decks
	var top: String = ["wood planks", "weathered brown planks", "brown planks 07 *#a89c88"][r.randi() % 3]
	p.box(Vector3(0, -0.3, 0), Vector3(2 * hl, 0.3, 2 * hw), top, 0.0, "blrfk")
	for q in [[-1.0, 4.0, 1.3], [1.0, 5.0, 1.0]]:  # behind and before
		var x0: float = q[0] * hl
		var x1: float = q[0] * (hl + q[1])
		var n0 := hw * 0.95
		var n1 := hw * (0.62 if q[0] < 0 else 0.1)
		var y: float = q[2]
		_up(top, Vector3(x0 * e, y, -n0), Vector3(x0 * e, y, n0), Vector3(x1 * e, y, n1), Vector3(x1 * e, y, -n1))
		_two(hull, Vector3(x0 * e, 0, -n0), Vector3(x0 * e, 0, n0), Vector3(x0 * e, y, n0), Vector3(x0 * e, y, -n0), 0.8)
		p.block(Vector3((x0 + x1) / 2 * e, -0.3, 0), Vector3(absf(x1 - x0), y + 0.3, 2 * n0))
		p.railing([Vector3((x0 + q[0] * 0.15) * e, y, -n0 + 0.2), Vector3((x0 + q[0] * 0.15) * e, y, n0 - 0.2)], w.wood, "bars", 0.9)
	# masts with sails
	var canvas: String = "fabric cotton jersey *#" + ["f0e4cc", "e8d6b8", "d8c8b0"][r.randi() % 3]
	var stripe: String = "fabric rough linen *#" + cloth[0]
	for q in [[-hl - 0.9, 10.5, 2.9], [hl + 0.6, 8.8, 2.4]]:
		var x: float = q[0] * e
		p.turned(Vector3(x, 0.0, 0), [[0.24, 0.0], [0.2, q[1] * 0.6], [0.1, q[1]]], post, 9, true)
		var y1: float = q[1] - 1.0
		var y0: float = q[1] - 5.4
		var half: float = q[2]
		p.beam(Vector3(x, y1, -half - 0.3), Vector3(x, y1, half + 0.3), 0.14, 0.14, w.wood)
		p.beam(Vector3(x, y0, -half - 0.5), Vector3(x, y0, half + 0.5), 0.14, 0.14, w.wood)
		for i in 6:  # the sail is full of wind
			for j in 4:
				var z0 := lerpf(-half, half, i / 6.0)
				var z1 := lerpf(-half, half, (i + 1) / 6.0)
				var v0 := lerpf(y0, y1, j / 4.0)
				var v1 := lerpf(y0, y1, (j + 1) / 4.0)
				var full := func(zz: float, yy: float) -> Vector3:
					var c := (1.0 - pow(zz / half, 2) * 0.7) * sin(PI * clampf((yy - y0) / (y1 - y0), 0.02, 0.98))
					return Vector3(x + e * (0.18 + 1.05 * c), yy, zz)
				_two(stripe if i % 2 == 0 and r.randf() < 2.0 and int(hw * 100) % 2 == 0 else canvas, full.call(z0, v0), full.call(z1, v0), full.call(z1, v1), full.call(z0, v1), 0.95)
		for s in [-1.0, 1.0]:
			for i in 3:
				p.beam(Vector3(x, q[1] * 0.72, 0), Vector3(x + (i - 1) * 0.8, 1.0, s * hw * 0.93), 0.035, 0.035, "dark wood")
		if q[0] < 0:
			flag(Vector3(x, q[1] - 0.1, 0), 1.6)
	p.beam(Vector3((hl + 4.6) * e, 2.2, 0), Vector3((hl + 8.0) * e, 3.6, 0), 0.2, 0.2, w.wood)
	p.beam(Vector3((hl + 7.8) * e, 3.5, 0), Vector3((hl + 0.6) * e, 8.4, 0), 0.035, 0.035, "dark wood")
	p.prop("ship_wheel/ship_helm_019353da", Vector3(-(hl + 2.6) * e, 1.3, 0), PI / 2 * -e, 1.1, "none")
	p.box(Vector3(0.3 * hl * e, 0.0, 0.1), Vector3(1.7, 0.07, 1.4), "metal grate rusty", 0.0, "b", false)
	for s in [-1.0, 1.0]:
		p.prop("fantasy_props_megakit/rope_2", Vector3(s * (hl - 0.8), 0.0, -s * (hw - 0.8)), s, 0.0, "none")
	p.lamp(Vector3(-(hl + 3.6) * e, 3.2, 0), Color(1.0, 0.75, 0.4), 2.0, 8.0)
	p.turned(Vector3(-(hl + 3.7) * e, 2.2, 0), [[0.05, 0.0], [0.05, 0.6], [0.18, 0.65], [0.2, 1.0], [0.05, 1.15]], p.glow(Color(1.0, 0.75, 0.4), 2.0), 6, false)
	p.frame = was


func _two(s, a: Vector3, b: Vector3, c: Vector3, d: Vector3, light := 1.0) -> void:  # seen from both sides
	p.quad(s, a, b, c, d, light * 0.9, light)
	p.quad(s, b, a, d, c, light * 0.9, light)


func _up(s, a: Vector3, b: Vector3, c: Vector3, d: Vector3) -> void:  # a floor, whichever way round its corners are given
	if (b - a).cross(d - a).y > 0:
		p.quad(s, a, b, c, d)
	else:
		p.quad(s, d, c, b, a)


# ---- the great hall --------------------------------------------------------------------------------------------------------------------------------------
func _hall(k: int) -> Ring:
	var up := r.randf_range(1.6, 2.6)
	var run := up / 0.46
	var wide := 13.4
	var long := r.randf_range(19.0, 21.5)
	var high := 7.2
	deck(0.4, -1.8, 0.0, 4.4)
	p.stairs(Vector3(0, 0, -1.8), Vector3(0, up, -1.8 - run), 4.6, w.step, {"solid": true, "side": w.wall, "rail": "both", "kind": "wall", "rails": w.wall})
	p.box(Vector3(0, sea - 2, -1.8 - run / 2), Vector3(4.6, -sea + 2, run), w.wall, 0.0, "tb", false)
	var z := -1.8 - run
	slab(Vector3(0, up - 1.2, z - 2.4), Vector3(12.0, 1.2, 4.8), w.floor, w.wall)
	p.box(Vector3(0, sea - 2, z - 2.4), Vector3(11.4, up - sea + 0.8, 4.4), w.wall, 0.0, "tb", false)
	for s in [-1.0, 1.0]:
		p.railing([Vector3(s * 2.35, up, z), Vector3(s * 5.87, up, z), Vector3(s * 5.87, up, z - 4.8)], w.wall, "wall", 1.15)
		brazier(Vector3(s * 3.4, up, z - 0.9))
		p.box(Vector3(s * 3.6, up, z - 3.3), Vector3(1.1, 0.85, 1.9), w.step, 0.0, "b")
		p.prop("statue/lion_statue_765d8da8", Vector3(s * 3.6, up + 0.85, z - 3.3), PI / 2, 1.05, "none")
	var front := z - 4.8
	var f := Vector3(0, up, front)
	# walls, floor, roof
	var inner: String = "plastered stone wall" if r.randf() < 0.5 else w.wall
	var look := {"right": w.wall, "left": inner, "trim": w.trim, "skirt": 0.0}
	var hw := wide / 2
	p.wall(f + Vector3(hw, 0, 0), f + Vector3(-hw, 0, 0), high, 0.7, {"right": inner, "left": w.wall, "trim": w.trim}, [{"at": hw, "wide": 3.4, "high": 4.4, "arch": true}])
	p.wall(f + Vector3(-hw, 0, -long), f + Vector3(hw, 0, -long), high, 0.7, {"right": inner, "left": w.wall, "trim": w.trim}, [{"at": hw, "wide": 2.4, "high": 5.6, "sill": 3.2, "arch": true}])
	var wins := []
	for i in 4:
		wins.append({"at": long * (i + 0.5) / 4, "wide": 1.1, "high": 5.9, "sill": 3.6, "arch": true})
	p.wall(f + Vector3(-hw, 0, 0), f + Vector3(-hw, 0, -long), high, 0.7, {"right": inner, "left": w.wall, "trim": w.trim}, wins)
	p.wall(f + Vector3(hw, 0, -long), f + Vector3(hw, 0, 0), high, 0.7, {"right": inner, "left": w.wall, "trim": w.trim}, wins)
	slab(Vector3(0, up - 1.0, front - long / 2), Vector3(wide, 1.0, long), "large square pattern 01" if r.randf() < 0.5 else "marble tiles *#aa9f8e", w.wall)
	p.box(Vector3(0, sea - 2, front - long / 2), Vector3(wide + 0.6, up - sea + 1.2, long + 0.6), w.wall, 0.0, "tb", false)
	p.roof(Rect2(-hw, front - long, wide, long), up + high, "gable", w.roof, w.wood, 0.6, 0.75)
	cliff(Vector3(0, 0, front - long / 2 + 1.0), func(a: float): return lerpf(hw + 1.2, long / 2 + 1.6, absf(cos(a))), up - 1.4, 2.6, 40)
	# buttresses outside
	for s in [-1.0, 1.0]:
		for i in 5:
			p.box(Vector3(s * (hw + 0.6), sea - 1, front - long * i / 4), Vector3(0.9, up + high - 0.8 - sea + 1, 0.9), w.trim, 0.0, "b", false)
	# pillars, rail and beams
	var ring_mid := Vector3(0, up, front - 1.2 - 7.4)
	var o := _ring("hall", ring_mid, k)
	o.half = Vector2(4.45, 7.2)
	o.walled = true
	var posts := 5
	for s in [-1.0, 1.0]:
		var last := Vector3.ZERO
		for i in posts:
			var at := Vector3(s * 4.75, up, front - 1.4 - 14.4 * i / (posts - 1))
			p.pillar(at, high, 0.75, w.trim, 10)
			p.beam(at + Vector3(-s * 0.1, high - 0.3, 0), Vector3(0, up + high + 1.9, at.z), 0.24, 0.34, w.wood)
			if i > 0:
				p.railing([last + Vector3(0, 0, -0.4), at + Vector3(0, 0, 0.4)], w.wood, "bars", 1.05)
				var m := (last + at) / 2
				o.seats.append(p.frame * (m + Vector3(s * 0.75, 0, 0.7)))
				o.seats.append(p.frame * (m + Vector3(s * 0.95, 0, -0.75)))
				if i % 2:
					o.seats.append(p.frame * (m + Vector3(s * 1.4, 0, 0.0)))
				p.torch(Vector3(s * (hw - 0.36), up + 2.3, m.z), Vector3(-s, 0, 0), Color(1.0, 0.66, 0.34), i % 2 == 0)
				banner(Vector3(s * (hw - 0.36), up + 6.6, at.z), Vector3(-s, 0, 0), 1.1, 3.0, cloth[i % 2])
			last = at
	for i in posts:
		p.beam(Vector3(-hw + 0.3, up + high - 0.15, front - 1.4 - 14.4 * i / (posts - 1)), Vector3(hw - 0.3, up + high - 0.15, front - 1.4 - 14.4 * i / (posts - 1)), 0.3, 0.36, w.wood)
	# the carpet and the seat of the champion
	p.rug(Vector3(0, up, front - 8.6), Vector2(2.6, 14.6), Color(cloth[0]))
	var back := front - 1.2 - 14.8
	for i in 3:
		slab(Vector3(0, up, back - 0.45 * i - (long - 16.6) / 2), Vector3(wide - 1.2 - 0.9 * i, 0.18 * (i + 1), long - 16.6 - 0.9 * i), w.trim, w.trim)
	p.prop("throne", Vector3(0, up + 0.54, front - long + 1.5), PI, 2.5, "box")
	for s in [-1.0, 1.0]:
		brazier(Vector3(s * 2.4, up + 0.54, front - long + 1.6))
		banner(Vector3(s * 3.6, up + 6.4, front - long + 0.36), Vector3(0, 0, 1), 1.6, 3.6, cloth[1])
	for i in 2:
		var at := Vector3(0, up + high - 2.6, front - 5.0 - 7.4 * i)
		p.prop("fantasy_props_megakit/chandelier", at, 0.0, 0.0, "none")
		p.beam(at + Vector3(0, 1.4, 0), at + Vector3(0, 2.7, 0), 0.05, 0.05, "rusty metal")
		p.lamp(at + Vector3(0, 0.2, 0), Color(1.0, 0.76, 0.46), 3.4, 12.0, i == 0)
	hall = {"door": p.frame * Vector3(0, up, front), "basis": p.frame.basis, "wide": 3.4, "high": 4.4, "before": p.frame * Vector3(0, up, front + 1.8), "seat": p.frame * (ring_mid + Vector3(0, 0, -5.4))}
	var half := maxf(wide, long) / 2
	var c: Vector3 = p.frame * Vector3(0, up, front - long / 2)
	hall_box = AABB(c - Vector3(half, 0.5, half) * 0.82, Vector3(half * 2, high + 4.0, half * 2) * Vector3(0.82, 1, 0.82))
	p.spot("%d a" % k, Vector3(0, 0, -1.2), 1.2)
	p.spot("%d b" % k, Vector3(0, up, z - 1.6), 1.4)
	p.spot("%d door" % k, Vector3(0, up, front + 1.5), 1.2)
	p.spot("%d in" % k, Vector3(0, up, front - 3.0), 1.4)
	p.road("%d gate" % k, "%d a" % k)
	p.road("%d a" % k, "%d b" % k)
	p.road("%d b" % k, "%d door" % k)
	p.road("%d door" % k, "%d in" % k, "door", func(): return g.hall_open)
	return o


# ---- water and what stands in it -----------------------------------------------------------------------------------------------------------------------------
func _sea() -> void:
	if not p.seen:
		return
	var m := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(700, 700)
	plane.subdivide_width = 60
	plane.subdivide_depth = 60
	m.mesh = plane
	var s := ShaderMaterial.new()
	s.shader = preload("res://kit/place_water.gdshader")
	s.set_shader_parameter("deep", Color(0.02, 0.13, 0.2))
	s.set_shader_parameter("shallow", Color(0.08, 0.36, 0.4))
	s.set_shader_parameter("waves", 1.6)
	s.set_shader_parameter("clear", 4.0)
	m.material_override = s
	m.position.y = sea
	g.add_child(m)
	var q: RandomNumberGenerator = p.q
	for i in 12:  # rocks far and near
		var a := TAU * i / 12 + q.randf_range(-0.2, 0.2)
		var best := 9.0
		for k in n:
			best = minf(best, absf(wrapf(a - angles[k], -PI, PI)))
		var far := q.randf_range(70, 150) if best < 0.42 else q.randf_range(38, 90)
		var at := dir(a) * far
		var wide := q.randf_range(2.0, 6.0) * (1.0 if far < 60 else 2.4)
		cliff(at, wide, sea + q.randf_range(1.5, 6.0) * (1.0 if far < 60 else 2.2), wide * 0.6, 14)
		p.turned(Vector3(at.x, sea + 1.0, at.z), [[wide, 0.0], [wide * 0.4, 0.4]], w.rock, 14, false)
