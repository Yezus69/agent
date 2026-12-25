extends RefCounted
## THE ISLAND: another one every time. Everything lies around the camp beach: the wreck off the shore, a river from the foot of the wolf hill,
## the jungle, the crag with the cave, the hill with its fallen lookout, and far out the reef with one gap.

const Place := preload("res://kit/place.gd")
const Marks := preload("res://kit/marks.gd")
const Make := preload("res://play/wreck_island/make.gd")
const N := "stylized_nature_megakit/"
const U := "ultimate_stylized_nature/"

## Three countries. trees: [model, height, how its logs look]; under: low plants; ground: see Land.LOOKS
const LANDS := {
	"palm": {"name": "a palm island", "trees": [N + "commontree_1", N + "commontree_2", N + "commontree_3", N + "commontree_5", U + "normaltree_1", U + "normaltree_2"], "tall": Vector2(7.0, 10.5),
		"under": [N + "fern_1", N + "plant_1_big", N + "plant_1", N + "bush_common_flowers", U + "bush", U + "plant_2"], "flowers": [N + "flower_3_group", U + "flower_5_clump", U + "flower_3_clump"], "palms": 1.0,
		"ground": {"flat": "leafy grass", "path": "brown mud dry", "path_tint": Color(1.05, 1.0, 0.9), "shore": "coast sand", "top": "snow", "root": Color(0.07, 0.17, 0.03), "tip": Color(0.42, 0.62, 0.16), "tint": Color(0.82, 1.08, 0.62), "tint2": Color(1.05, 1.02, 0.6)}},
	"autumn": {"name": "an island in autumn", "trees": [U + "mapletree_1", U + "mapletree_3", U + "mapletree_4", U + "mapletree_5", N + "twistedtree_3", U + "birchtree_3", U + "birchtree_1"], "tall": Vector2(7.0, 10.0),
		"under": [N + "fern_1", N + "bush_common", N + "mushroom_common", U + "bush_small", N + "grass_wispy_tall"], "flowers": [N + "flower_4_group", U + "flower_2_clump", N + "mushroom_common"], "palms": 0.45,
		"ground": {"flat": "forest floor leaves", "steep_tint": Color(1.0, 0.94, 0.84), "path": "brown mud dry", "path_tint": Color(1.05, 1.0, 0.9), "shore": "coast sand", "top": "snow", "root": Color(0.22, 0.13, 0.03), "tip": Color(0.78, 0.52, 0.14), "tint": Color(1.0, 0.94, 0.78), "tint2": Color(1.08, 0.86, 0.6)}},
	"north": {"name": "a cold northern island", "trees": [N + "pine_1", N + "pine_2", N + "pine_3", N + "pine_4", N + "pine_5", U + "birchtree_2"], "tall": Vector2(8.0, 12.0),
		"under": [N + "fern_1", U + "plant_1", U + "bush_small_flowers", N + "clover_2", N + "bush_common_flowers"], "flowers": [U + "flower_1_clump", U + "flower_4_clump", N + "clover_1"], "palms": 0.0,
		"ground": {"flat": "grass ground", "path": "gravel", "shore": "sandy gravel", "top": "snow", "root": Color(0.07, 0.15, 0.07), "tip": Color(0.36, 0.52, 0.27), "tint": Color(0.75, 0.98, 0.78), "tint2": Color(0.98, 1.0, 0.8)}},
}
const ROCKS := [N + "rock_medium_1", N + "rock_medium_2", N + "rock_medium_3"]

var g: Node3D  # the game
var p  # the Place
var land
var rock
var r: RandomNumberGenerator
var kind := "palm"
var look := {}
var wide := 50.0  # metres from the middle to the shore
var base := 0.0  # the way from the middle to the camp beach
var side := 1.0
var at := {}  # the places by name
var trees := []  # {at, id, tall, palm}
var gap := 0.0  # the way to the gap in the reef
var reef := 88.0  # how far out the reef lies
var reefs := []  # Vector3 with the radius in y: rocks a raft can hit
var inside := AABB()  # of the cave
var _line := FastNoiseLite.new()
var _hills := FastNoiseLite.new()


static func dir(a: float) -> Vector3:
	return Vector3(sin(a), 0, cos(a))


static func flat(v: Vector3) -> Vector2:
	return Vector2(v.x, v.z)


func e(id: String) -> Dictionary:
	return Lib._one(id)


func edge(a: float) -> float:  # where the shore is in this direction
	return wide + 7.0 * _line.get_noise_2d(sin(a) * 1.1, cos(a) * 1.1) + 2.2 * _line.get_noise_2d(sin(a) * 4.0 + 9.0, cos(a) * 4.0)


func _height(x: float, z: float) -> float:
	var d := Vector2(x, z).length()
	var k := edge(atan2(x, z)) - d
	if k < 0.0:
		var out := -k
		return -1.7 * smoothstep(0.0, 13.0, out) - 3.6 * smoothstep(9.0, 30.0, out) + 0.5 * _hills.get_noise_2d(x * 2.0, z * 2.0) * smoothstep(4.0, 14.0, out)
	var h := 0.95 * smoothstep(0.0, 10.0, k) + 0.12 * minf(k, 3.0)
	var up := smoothstep(9.0, 24.0, k)
	return h + up * (1.1 + 2.6 * (_hills.get_noise_2d(x, z) + 0.35))


func build(game: Node3D, chance: RandomNumberGenerator) -> void:
	g = game
	r = chance
	kind = ["palm", "autumn", "north", "palm"][r.randi() % 4]
	look = LANDS[kind]
	_line.seed = r.randi() % 100000
	_line.frequency = 0.7
	_hills.seed = r.randi() % 100000
	_hills.frequency = 0.035
	_hills.fractal_octaves = 3
	wide = r.randf_range(46.0, 52.0)
	base = r.randf() * TAU
	side = 1.0 if r.randf() < 0.5 else -1.0
	p = Place.new()
	p.name = "Place"
	g.add_child(p)
	p.start(r, {"style": "painted"})
	land = p.Land.new(p, {"wide": 200.0, "deep": 200.0, "step": 2.5, "height": _height})
	_places()
	_shape()
	var stone: String = ["rock boulder dry", "rock 08"][_line.seed % 2]
	land.raise(look.ground.merged({"steep": stone}))
	_shore()
	_cave()
	_ruin()
	_reef()
	_woods()
	p.done(false)  # no roads for the teacher: route() knows the ways


## Is this point under the stone of the crag?
func in_rock(v: Vector3) -> bool:
	return Vector2(v.x - at.crag.x, v.z - at.crag.z).length() < 13.0 and v.y < at.crag.y + 3.5


## How deep in the stone of the crag a point lies; below 0 is air.
func stone(v: Vector3) -> float:
	var q: Vector3 = (v - rock.a) / rock.step
	var i := floori(q.x)
	var j := floori(q.y)
	var k := floori(q.z)
	if i < 0 or j < 0 or k < 0 or i > rock.sx - 2 or j > rock.sy - 2 or k > rock.sz - 2:
		return -1.0
	q -= Vector3(i, j, k)
	var id: int = (k * rock.sy + j) * rock.sx + i
	var up: int = rock.sx
	var on_: int = rock.sx * rock.sy
	var f: PackedFloat32Array = rock.f
	var one := lerpf(lerpf(f[id], f[id + 1], q.x), lerpf(f[id + up], f[id + up + 1], q.x), q.y)
	var two := lerpf(lerpf(f[id + on_], f[id + on_ + 1], q.x), lerpf(f[id + on_ + up], f[id + on_ + up + 1], q.x), q.y)
	return lerpf(one, two, q.z)


func on(v: Vector3, up := 0.0) -> Vector3:
	return land.on(v.x, v.z, up)


func _places() -> void:
	var home := edge(base)
	at.camp = dir(base) * (home - 10.0)
	at.site = dir(base) * (home - 4.4)
	var a := base + side * r.randf_range(0.36, 0.46)
	at.wreck = dir(a) * (edge(a) + r.randf_range(8.5, 11.0))
	at.clearing = dir(base + side * 0.12) * r.randf_range(19.0, 22.0)
	a = base + side * r.randf_range(1.15, 1.45)
	at.crag = dir(a) * r.randf_range(22.0, 25.0)
	a = base - side * r.randf_range(1.25, 1.6)
	at.hill = dir(a) * r.randf_range(23.0, 26.0)
	at.spring = dir(base - side * 0.42) * r.randf_range(15.0, 18.0)
	a = base - side * r.randf_range(0.6, 0.72)
	at.mouth = dir(a) * (edge(a) + 7.0)
	gap = base + r.randf_range(-0.42, 0.42)
	reef = wide + 36.0


func _shape() -> void:
	land.level(at.camp.x, at.camp.z, 6.5, 1.15, 7.0)
	land.level(at.site.x, at.site.z, 2.5, 0.62, 4.0)
	land.level(at.wreck.x, at.wreck.z, 3.5, 0.5, 6.0)  # the bank the wreck sits on
	land.level(at.clearing.x, at.clearing.z, 5.0, NAN, 7.0)
	var low: float = maxf(land.level(at.crag.x, at.crag.z, 15.5, 2.3, 7.0), 2.0)
	at.crag.y = low
	land.level(at.hill.x, at.hill.z, 8.0, 10.0, 14.0)
	at.hill.y = 10.0
	# ways
	var u: Vector3 = (at.clearing - at.crag) * Vector3(1, 0, 1)
	at.door = at.crag + u.normalized() * 17.5
	land.path([flat(at.camp), flat(at.camp.lerp(at.clearing, 0.5) + dir(base + PI / 2) * r.randf_range(-3, 3)), flat(at.clearing)], "camp", "clearing", 2.4)
	land.path([flat(at.clearing), flat(at.clearing.lerp(at.door, 0.55) + dir(base) * r.randf_range(-2.5, 2.5)), flat(at.door)], "clearing", "cave door", 2.2)
	# up the hill in a bend
	var from: Vector3 = (at.clearing - at.hill) * Vector3(1, 0, 1)
	var a0 := atan2(from.x, from.z)
	var turn := -side * r.randf_range(1.7, 2.3)
	var line := [flat(at.clearing), flat(at.clearing.lerp(at.hill + dir(a0) * 23.0, 0.6))]
	for i in 7:
		var t := i / 6.0
		line.append(flat(at.hill + dir(a0 + turn * t) * lerpf(22.0, 7.0, pow(t, 0.85))))
	at.gate = Vector3(line[-1].x, 10.0, line[-1].y)
	land.path(line, "clearing", "hill gate", 2.4, 0.42)
	var bank: Vector3 = at.spring.lerp(at.mouth, 0.45)
	land.river([flat(at.spring), flat(at.spring.lerp(at.mouth, 0.33) + dir(base + PI / 2) * r.randf_range(-3, 3)), flat(at.spring.lerp(at.mouth, 0.7) + dir(base + PI / 2) * r.randf_range(-2, 2)), flat(at.mouth)], 5.0, 1.0)
	at.bank = bank
	land.sea(0.0)
	land.claim(at.camp.x, at.camp.z, 7.5)
	land.claim(at.site.x, at.site.z, 5.0)
	land.claim(at.wreck.x, at.wreck.z, 9.0)
	land.claim(at.crag.x, at.crag.z, 17.5)
	land.claim(at.hill.x, at.hill.z, 9.5)
	land.claim(at.clearing.x, at.clearing.z, 4.0)


func _shore() -> void:  # sand reaches higher than the kit thinks
	if not p.seen:
		return
	for n in p.get_children():
		if n is MeshInstance3D and n.mesh and n.mesh.get_surface_count() and n.mesh.surface_get_material(0) is ShaderMaterial:
			var m: ShaderMaterial = n.mesh.surface_get_material(0)
			if m.shader.resource_path.ends_with("place_ground.gdshader"):
				m.set_shader_parameter("shore", 0.95)
				g.grounds.append(m)
			elif m.shader.resource_path.ends_with("place_water.gdshader"):
				m.shader = preload("res://play/wreck_island/water.gdshader")
				g.seas.append(m)
				if kind == "north":
					m.set_shader_parameter("deep", Color("0c2c3e"))
					m.set_shader_parameter("shallow", Color("3b7480"))
				else:
					m.set_shader_parameter("deep", Color("06435c"))
					m.set_shader_parameter("shallow", Color("2fa6a0"))


# ---- the cave -----------------------------------------------------------------------------------------------------------
func _cave() -> void:
	var c: Vector3 = at.crag
	var h := c.y
	rock = p.Rock.new(p, Vector3(c.x - 19, h - 2, c.z - 19), Vector3(c.x + 19, h + 11, c.z + 19), 1.0)
	var g2 := FastNoiseLite.new()
	g2.seed = r.randi() % 100000
	g2.frequency = 0.09
	var id := 0
	for k in rock.sz:
		for j in rock.sy:
			for i in rock.sx:
				var q: Vector3 = rock.a + Vector3(i, j, k)
				var d := Vector2(q.x - c.x, q.z - c.z).length()
				if d > 17.8:
					rock.f[id] = -2.0
				else:
					var rim := 14.6 + 2.4 * g2.get_noise_2d(q.x, q.z)
					var t := clampf(d / rim, 0.0, 1.0)
					var top := 8.8 * sqrt(1.0 - t * t * t * t) + 1.8 * g2.get_noise_2d(q.x * 2.0 + 50.0, q.z * 2.0)
					rock.f[id] = clampf(minf(top - (q.y - h), rim - d) + 1.1 * g2.get_noise_3d(q.x * 2.2, q.y * 2.6, q.z * 2.2), -2.0, 2.0)
				id += 1
	var inn: Vector3 = (c - at.door)
	inn = Vector3(inn.x, 0, inn.z).normalized()
	var out := Vector3(-inn.z, 0, inn.x) * (1.0 if r.randf() < 0.5 else -1.0)
	var y := h + 0.16
	var m: Vector3 = c - inn * 18.0
	m.y = y
	var bend := c - inn * 10.5 + out * r.randf_range(-2.0, 2.0)
	bend.y = y
	var hall := c - inn * 3.6 + out * r.randf_range(-1.0, 1.0)
	hall.y = y
	var left := c + inn * r.randf_range(3.6, 4.8) + out * 7.6
	left.y = y
	var right := c + inn * r.randf_range(4.0, 5.2) - out * 7.4
	right.y = y
	rock.tunnel([m, bend, hall], 1.85)
	rock.room(hall, 4.3, 4.4)
	rock.tunnel([hall, left], 1.6)
	rock.room(left, 3.5, 3.5)
	rock.tunnel([hall, right], 1.6)
	rock.room(right, 3.4, 3.4)
	var keep: Dictionary = land.look
	rock.raise(land.material({"flat": "gray rocks", "steep": land.look.steep, "path": "gravel", "shore": "gravel", "top": "gravel", "tint": Color(0.8, 0.8, 0.78), "tint2": Color(0.66, 0.7, 0.72), "steep_tint": Color(0.86, 0.87, 0.87)}))
	land.look = keep
	at.hall = hall
	at.bend = bend
	at.chambers = [left, right]
	at.web = hall.lerp(bend, 0.62)
	at.web_way = (bend - hall).normalized()
	at.tar = left if r.randf() < 0.5 else right
	at.nook = right if at.tar == left else left
	inside = AABB(Vector3(c.x - 12.5, h - 0.5, c.z - 12.5), Vector3(25, 5.0, 25))
	# what lies in it
	for i in 26:
		var q: Vector3 = [hall, left, right][i % 3]
		var a := r.randf() * TAU
		var far := r.randf_range(2.2, 3.1)
		p.prop(e(ROCKS[i % 3]), q + dir(a) * far - Vector3(0, 0.12, 0), r.randf() * TAU, r.randf_range(0.25, 0.8), "none")
	for i in 5:
		var a := r.randf() * TAU
		p.prop(e(N + "mushroom_common"), at.nook + dir(a) * r.randf_range(1.6, 2.7), r.randf() * TAU, r.randf_range(0.35, 0.6), "none")
	p.prop(e("pirate_kit/environment_largebones"), hall - inn * 0.4 + out * 2.9, r.randf() * TAU, 0.8, "none")
	# big stones and green around the crag
	for i in 15:
		var a := r.randf() * TAU
		var q := c + dir(a) * r.randf_range(15.2, 17.2)
		if q.distance_to(Vector3(at.door.x, q.y, at.door.z)) > 5.0:
			p.prop(e(ROCKS[r.randi() % 3]), on(q, -0.3), r.randf() * TAU, r.randf_range(1.0, 2.8), "box")
	for q in [m + inn * 1.2 + out * 3.2, m + inn * 1.4 - out * 3.3]:  # two stones that show the door
		p.prop(e(U + "rock_4"), on(q, -0.2), r.randf() * TAU, r.randf_range(2.8, 3.8), "box")


## A ladder or strong vines at a wall; its front is -z. The kit's body climbs whatever is solid and of the group "climb".
func _ladder(foot: Vector3, high: float, yaw: float) -> void:
	var b := StaticBody3D.new()
	b.collision_layer = 1
	b.collision_mask = 0
	b.add_to_group("climb")
	b.position = foot
	b.rotation.y = yaw
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(0.95, high, 0.1)
	c.position.y = high / 2
	b.add_child(c)
	g.add_child(b)
	if not Make.seen:
		return
	if kind == "palm":
		var green := Make.paint(g, "", Color("4f7a34"))
		var leaf := Make.paint(g, "", Color("6aa53c"))
		for k in 6:
			var x := (k - 2.5) * 0.17
			var from := Vector3(x, 0.0, 0.0)
			for n in range(1, 9):
				var to := Vector3(x + 0.08 * sin(n * 2.1 + k), high * n / 8.0, 0.03 * cos(n * 1.7 + k))
				var s := Make.part(b, Make.pole(high / 8.0 + 0.03, 0.026, 6), green, (from + to) / 2)
				s.basis = Basis(Quaternion(Vector3.UP, (to - from).normalized()))
				var l := Make.part(b, Make.pole(0.02, 0.1, 6, 0.6), leaf, to + Vector3(0.05 * sin(n * 5.0 + k), 0, -0.04), Vector3(1.2, n * 1.3 + k, 0.3))
				l.scale = Vector3(1.0, 1.0, 0.6)
				from = to
	else:
		var wood := Make.paint(g, "weathered brown planks", Color(1.0, 0.9, 0.78), Vector3(1, 2, 1))
		for x in [-0.42, 0.42]:
			Make.part(b, Make.pole(high + 0.5, 0.05, 8), wood, Vector3(x, high / 2 + 0.25, 0))
		for n in int(high / 0.3):
			Make.part(b, Make.pole(0.94, 0.032, 7), wood, Vector3(0, 0.2 + n * 0.3, -0.02), Vector3(0, 0, PI / 2))


# ---- the fallen lookout on the wolf hill ----------------------------------------------------------------------------------
func _ruin() -> void:
	var c: Vector3 = at.hill
	var in_: Vector3 = (c - at.gate) * Vector3(1, 0, 1)
	in_ = in_.normalized()
	var yaw := atan2(-in_.x, -in_.z)  # its front looks to the gate
	var out := Vector3(cos(yaw), 0, -sin(yaw))
	var front := -in_
	var mid := c + in_ * 2.6
	var up := r.randf_range(2.3, 2.9)
	var w := 6.4
	at.ladder = r.randf() < 0.45
	at.across = out
	at.front = front
	var stone: String = ["mossy stone wall", "rock wall", "sandstone blocks wall"][r.randi() % 3]
	p.box(mid - Vector3(0, 0.6, 0), Vector3(w, up + 0.5, w), stone, yaw)
	var rim := 0.02 if at.ladder else 0.3
	p.box(mid + Vector3(0, up - 0.12, 0), Vector3(w + rim, 0.12, w + rim), "mossy cobblestone", yaw)
	var foot := mid + front * (w / 2 + 3.0) + out * 1.4
	var head := mid + front * (w / 2) + out * 1.4 + Vector3(0, up, 0)
	if at.ladder:
		var l := on(mid + front * (w / 2 + 0.12) + out * 1.4)
		_ladder(l, head.y - l.y + 0.02, yaw)
		at.climb = [on(l + front * 0.6), head - front * 0.9]
	else:
		p.stairs(foot, head, 2.0, "mossy cobblestone", {"solid": true, "side": stone})
		at.climb = [on(foot + front * 0.5), foot.lerp(head, 0.5), head - front * 0.6]
	# what is left of its walls
	for i in 11:
		var s := i % 4
		var along: Vector3 = [out, in_, -out, -in_][s]
		var face: Vector3 = [in_, -out, -in_, out][s]
		var t := r.randf_range(-0.42, 0.42) * w
		if s == 2:  # the front stays open where the stairs come up
			if i < 9:
				continue
			t = r.randf_range(0.18, 0.4) * w
		var q := mid + face * (w / 2 - 0.25) + along * t + Vector3(0, up, 0)
		p.box(q, Vector3(r.randf_range(0.9, 1.8), r.randf_range(0.35, 1.3), 0.5), stone, atan2(-face.x, -face.z))
	for s in [-1, 1]:  # two pillars that carried the roof
		var q: Vector3 = mid + in_ * (w / 2 - 0.55) + out * (s * (w / 2 - 0.55)) + Vector3(0, up, 0)
		var tall := r.randf_range(1.9, 3.6)
		p.box(q, Vector3(0.95, 0.22, 0.95), stone, yaw)
		p.box(q + Vector3(0, 0.22, 0), Vector3(0.68, tall, 0.68), stone, yaw)
		if tall > 2.6:
			p.box(q + Vector3(0, 0.22 + tall, 0), Vector3(1.0, 0.24, 1.0), stone, yaw)
	for i in 9:
		var a := r.randf() * TAU
		if absf(wrapf(a - atan2(front.x, front.z), -PI, PI)) < 0.65:  # not in front of the way up
			a += PI
		p.box(on(mid + dir(a) * r.randf_range(4.6, 6.6), -0.12), Vector3(r.randf_range(0.5, 1.1), r.randf_range(0.58, 0.85), r.randf_range(0.4, 0.8)), stone, r.randf() * TAU)
	for i in 14:
		var a := r.randf() * TAU
		if absf(wrapf(a - atan2(front.x, front.z), -PI, PI)) < 0.5:
			a += PI
		p.prop(e(N + "fern_1") if i % 2 else e(U + "bush_small"), on(mid + dir(a) * r.randf_range(4.6, 7.6), -0.05), a, r.randf_range(0.45, 0.8), "none")
	p.prop(e("pirate_kit/environment_largebones"), on(c - out * 4.6 + front * 1.5), r.randf() * TAU, 0.9, "none")
	at.lookout = mid + Vector3(0, up, 0)
	at.ruin_yaw = yaw
	at.den = c - out * 4.0
	at.flag = mid + in_ * (w / 2 - 0.9) + Vector3(0, up, 0)


# ---- the reef -------------------------------------------------------------------------------------------------------------
func _reef() -> void:
	var half := lerpf(5.6, 3.6, Yard.hard)  # metres from the middle of the gap to the first rock
	var n := 88
	for i in n:
		var a := gap + TAU * i / n
		var off := absf(wrapf(a - gap, -PI, PI)) * reef
		var tall := r.randf_range(6.4, 8.6)
		var q := dir(a) * (reef + r.randf_range(-1.2, 1.2))
		if off < half + 3.0:
			continue
		var size: Vector3 = p.size_of(e(ROCKS[i % 3]), tall)
		if off < half + 9.0:
			q = dir(a) * reef
		p.prop(e(ROCKS[i % 3]), Vector3(q.x, -6.0, q.z), r.randf() * TAU, tall, "none")
		reefs.append(Vector3(q.x, 0.36 * maxf(size.x, size.z), q.z))
	for i in 9:  # single rocks on the way out
		var a := gap + r.randf_range(-0.7, 0.7)
		var q := dir(a) * r.randf_range(wide + 18.0, reef - 9.0)
		if absf(wrapf(a - gap, -PI, PI)) < 0.12 and Yard.hard < 0.5 or q.distance_to(at.wreck) < 14.0:
			continue
		p.prop(e(ROCKS[i % 3]), Vector3(q.x, -5.2, q.z), r.randf() * TAU, 6.2, "none")
		reefs.append(Vector3(q.x, 2.6, q.z))
	at.gap = dir(gap) * reef
	at.free = dir(gap) * (reef + 11.0)
	at.posts = [dir(gap + (half + 1.0) / reef) * reef, dir(gap - (half + 1.0) / reef) * reef]
	at.half = half


# ---- the ways: for the goal on the screen and for the teacher ------------------------------------------------------------------------
const CELL := 1.3
var _n := 0
var _half := 0
var _worth := PackedFloat32Array()  # what a metre costs there: 1 dry level ground, more on slopes and in water, 99 shut
var _net: AStarGrid2D
var _hole := []  # the ways of the cave: door, bend, hall, left and right chamber
const _UP := [-1, 0, 1, 2, 2]  # which of them comes before each
var _asked := []


## Once everything stands: where can one walk?
func chart(space: PhysicsDirectSpaceState3D) -> void:
	_half = ceili((wide + 18.0) / CELL)
	_n = 2 * _half + 1
	var high := PackedFloat32Array()
	high.resize(_n * _n)
	for j in _n:
		for i in _n:
			high[j * _n + i] = land.y((i - _half) * CELL, (j - _half) * CELL)
	var ball := SphereShape3D.new()
	ball.radius = 0.42
	var ask := PhysicsShapeQueryParameters3D.new()
	ask.shape = ball
	ask.collision_mask = 9
	_worth.resize(_n * _n)
	_worth.fill(99.0)
	for j in range(1, _n - 1):
		for i in range(1, _n - 1):
			var id := j * _n + i
			var h := high[id]
			var s := Vector2(high[id + 1] - high[id - 1], high[id + _n] - high[id - _n]).length() / (2.0 * CELL)
			var c := 2.4 if h < -0.9 else 1.4 if h < -0.35 else 1.0
			if s > 1.0:
				continue
			if s > 0.45:
				c += 4.0 * (s - 0.45)
			if s > 0.35 and h > -0.3:
				var most := _bank((i - _half) * CELL, (j - _half) * CELL)
				if most > 0.9:
					c += 6.0 if most < 1.0 else 24.0  # a bank one slips down from: better go round it
			if h > -3.0:
				ask.transform.origin = Vector3((i - _half) * CELL, maxf(h, -0.7) + 0.8, (j - _half) * CELL)
				if stone(ask.transform.origin) > -0.3:  # inside the stone the ball touches nothing
					continue
				if space.intersect_shape(ask, 3).any(func(o): return o.collider is StaticBody3D):
					continue
			_worth[id] = c
	_net = AStarGrid2D.new()
	_net.region = Rect2i(0, 0, _n, _n)
	_net.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_ONLY_IF_NO_OBSTACLES
	_net.default_compute_heuristic = AStarGrid2D.HEURISTIC_OCTILE
	_net.default_estimate_heuristic = AStarGrid2D.HEURISTIC_OCTILE
	_net.update()
	var close := _worth.duplicate()
	for id in _n * _n:
		var c := close[id]
		if c > 50.0:
			_net.set_point_solid(Vector2i(id % _n, id / _n))
			continue
		if close[id - 1] > 50.0 or close[id + 1] > 50.0 or close[id - _n] > 50.0 or close[id + _n] > 50.0:
			c += 0.5
			_worth[id] = c
		if c != 1.0:
			_net.set_point_weight_scale(Vector2i(id % _n, id / _n), c)
	_hole = [at.door, at.bend, at.hall] + at.chambers
	_chart_sea()


## The steepest place in and around a cell of the chart.
func _bank(x: float, z: float) -> float:
	var most := 0.0
	for q in [Vector2(x, z), Vector2(x + 0.45, z), Vector2(x - 0.45, z), Vector2(x, z + 0.45), Vector2(x, z - 0.45)]:
		var y: float = land.y(q.x, q.y)
		most = maxf(most, Vector2(land.y(q.x + 0.2, q.y) - y, land.y(q.x, q.y + 0.2) - y).length() * 5.0)
	return most


# ---- the same at sea, for the raft ---------------------------------------------------------------------------------------------
const SEA := 2.0
var _sea: AStarGrid2D
var _rocks := []  # those near the way out
var _sailed := []


func _chart_sea() -> void:
	var n := ceili((reef + 18.0) / SEA)
	_sea = AStarGrid2D.new()
	_sea.region = Rect2i(-n, -n, 2 * n + 1, 2 * n + 1)
	_sea.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_AT_LEAST_ONE_WALKABLE
	_sea.default_compute_heuristic = AStarGrid2D.HEURISTIC_OCTILE
	_sea.default_estimate_heuristic = AStarGrid2D.HEURISTIC_OCTILE
	_sea.update()
	for z in range(-n, n + 1):
		for x in range(-n, n + 1):
			var q := Vector2(x, z) * SEA
			var a := atan2(q.x, q.y)
			var shut := absf(wrapf(a - gap, -PI, PI)) > 1.3
			if not shut:
				var out := q.length() - edge(a)
				shut = out < 2.0 or out < 16.0 and land.y(q.x, q.y) > -0.95
			if shut:
				_sea.set_point_solid(Vector2i(x, z))
	_rocks = reefs.filter(func(s): return absf(wrapf(atan2(s.x, s.z) - gap, -PI, PI)) < 1.4)
	var way := dir(gap)
	for s: Vector3 in _rocks:
		var c := Vector2i(roundi(s.x / SEA), roundi(s.z / SEA))
		var wide_ := ceili((s.y + 4.5) / SEA)
		for z in range(c.y - wide_, c.y + wide_ + 1):
			for x in range(c.x - wide_, c.x + wide_ + 1):
				var id := Vector2i(x, z)
				if not _sea.is_in_boundsv(id):
					continue
				var free := Vector2(x * SEA - s.x, z * SEA - s.z).length() - s.y
				var along := x * SEA * way.x + z * SEA * way.z
				var beside := absf(x * SEA * way.z - z * SEA * way.x)
				if free < 2.0 and not (beside < 1.7 and along > reef - 5.0):
					_sea.set_point_solid(id)
				elif free < 4.5:
					_sea.set_point_weight_scale(id, maxf(_sea.get_point_weight_scale(id), lerpf(4.0, 1.0, clampf((free - 2.0) / 2.5, 0.0, 1.0))))


func _berth(p: Vector3) -> Vector2i:  # the nearest free water
	var c := Vector2i(roundi(p.x / SEA), roundi(p.z / SEA))
	for far in 6:
		var best := Vector2i.MAX
		var least := 1e9
		for z in range(c.y - far, c.y + far + 1):
			for x in range(c.x - far, c.x + far + 1):
				var id := Vector2i(x, z)
				var d := Vector2(x * SEA - p.x, z * SEA - p.z).length_squared()
				if d < least and _sea.is_in_boundsv(id) and not _sea.is_point_solid(id):
					least = d
					best = id
		if least < 1e8:
			return best
	return c


func _sees(p: Vector3, q: Vector3, clear: float) -> bool:
	var u := (q - p) * Vector3(1, 0, 1)
	var long := maxf(u.length(), 0.01)
	u /= long
	for s: Vector3 in _rocks:
		var o := Vector3(s.x - p.x, 0, s.z - p.z)
		var along := o.dot(u)
		if along <= 0.0 or along > long + s.y + clear:
			continue
		if (o - u * minf(along, long)).length() < s.y + clear:
			return false
	return true


## The way over the water, around the rocks: [where to steer now, metres left].
func sail_route(p: Vector3, to: Vector3) -> Array:
	if _sailed and _sailed[0].distance_squared_to(p) < 0.0004:
		return _sailed[1]
	var way := _sea.get_id_path(_berth(p), _berth(to))
	var got := [to, p.distance_to(to)]
	if way.size() > 2:
		var k := 1
		for i in range(mini(way.size() - 1, 14), 1, -1):
			if _sees(p, Vector3(way[i].x * SEA, 0, way[i].y * SEA), 2.3):
				k = i
				break
		var next := Vector3(way[k].x * SEA, 0, way[k].y * SEA)
		var left := p.distance_to(next)
		for i in range(k + 1, way.size()):
			left += SEA * Vector2(way[i] - way[i - 1]).length()
		got = [next, left]
	_sailed = [p, got]
	return got


# ---- on land -------------------------------------------------------------------------------------------------------------------------
## The way from a to b: [the next point to go to, metres left]. The crag is walked around; the cave and the lookout have their ways in.
func route(a: Vector3, b: Vector3) -> Array:
	if _net == null:
		return [b, _len(a, b)]
	if _asked and _asked[0] == a and _asked[1] == b:
		return _asked[2]
	var o := _route(a, b)
	_asked = [a, b, o]
	return o


func _route(a: Vector3, b: Vector3) -> Array:
	var i := _in_hole(a)
	var j := _in_hole(b)
	if i and j:
		return _under(a, i, b, j)
	if j:
		var w := _open(a, at.door)
		var u := _under(at.door, [1, at.door], b, j)
		return [w[0] if w[1] > 1.3 else u[0], w[1] + u[1]]
	if i:
		var u := _under(a, i, at.door, [1, at.door])
		var w := _open(at.door, b)
		return [u[0] if u[1] > 1.3 else w[0], u[1] + w[1]]
	var ta := _on_top(a)
	var tb := _on_top(b)
	var s: Array = at.climb
	if tb and not ta and at.ladder:  # straight at it from the front: from the side one only gets hold of its edge
		var beside: float = absf((a - s[0]).dot(at.across))
		var before: float = (a - s[0]).dot(at.front)
		var clear: Vector3 = s[0] + at.front * 1.2
		var rest := _len(a, s[1]) + _len(s[1], b)
		if a.y > s[0].y + 0.3 and beside < 1.1 and absf(before) < 0.9:  # on it
			if beside < 0.35:
				return [Vector3(s[0].x, a.y + 0.8, s[0].z) - at.front * 1.1, rest]
			return [clear, _off(a, clear) + _len(clear, s[1]) + _len(s[1], b)]
		if beside < 0.28 and before < 1.7 and before > -0.6:
			return [s[1], rest + beside]
		var w := _open(a, clear)
		return [w[0], w[1] + _len(clear, s[1]) + _len(s[1], b)]
	if tb and not ta:
		for k in range(s.size() - 1, 0, -1):  # already on the stairs or the ladder
			if Geometry3D.get_closest_point_to_segment(a, s[k - 1], s[k]).distance_to(a) < 1.0 and (a.y > s[0].y + 0.3 or _off(a, s[0]) < 0.9):
				return [s[k], _len(a, s[k]) + _sum(s.slice(k)) + _len(s[-1], b)]
		var w := _open(a, s[0])
		return [w[0], w[1] + _sum(s) + _len(s[-1], b)]
	if ta and not tb:
		for k in range(s.size() - 1, 0, -1):  # on the way down
			if _off(a, s[k]) < 0.8 or Geometry3D.get_closest_point_to_segment(a, s[k - 1], s[k]).distance_to(a) < 1.0:
				return [s[k - 1], _len(a, s[k - 1]) + _sum(s.slice(0, k)) + _open(s[0], b)[1]]
		return [s[-1], _len(a, s[-1]) + _sum(s) + _open(s[0], b)[1]]
	if ta:
		return [b, _len(a, b)]
	return _open(a, b)


func _on_top(v: Vector3) -> bool:
	var q: Vector3 = v - at.lookout
	return absf(q.y) < 1.2 and absf(q.dot(at.across)) < 3.4 and absf(q.dot(at.front)) < 3.4


static func _off(a: Vector3, b: Vector3) -> float:
	return Vector2(a.x - b.x, a.z - b.z).length()


static func _len(a: Vector3, b: Vector3) -> float:
	return Vector2(_off(a, b), 1.3 * (b.y - a.y)).length()


func _sum(line: Array) -> float:
	var s := 0.0
	for i in line.size() - 1:
		s += _len(line[i], line[i + 1])
	return s


## Is this point in the cave? [the way it lies at, the nearest point of that way]
func _in_hole(v: Vector3) -> Array:
	if v.y > at.crag.y + 3.6 or _off(v, at.crag) > 17.2:
		return []
	var best := []
	var least := 1e9
	for k in range(1, 5):
		var q := Geometry3D.get_closest_point_to_segment(v, _hole[_UP[k]], _hole[k])
		var d := _off(v, q)
		if d < least and d < (2.4 if k == 1 else 4.6):
			least = d
			best = [k, q]
	if best and best[0] > 1 and not [4.0, 5.0, 6.0, 7.2].any(func(up): return stone(v + Vector3(0, up, 0)) > 0.0):
		return []  # close to the rock, but with the sky above: outside
	return best


func _under(a: Vector3, i: Array, b: Vector3, j: Array) -> Array:
	var line: Array = [i[1]]
	if i[0] == j[0] or _off(a, b) < 2.4:
		if _off(a, i[1]) < 1.2 or _off(a, b) < 3.0:
			return [b, _len(a, b)]
	else:
		var up := []  # from the goal back to the door
		var k: int = j[0]
		while k > 0:
			up.append(k)
			k = _UP[k]
		k = i[0]
		if k in up:  # further in
			var on_ := up.slice(0, up.find(k) + 1)
			on_.reverse()
			for q in on_.slice(0, -1):
				line.append(_hole[q])
		else:
			while k > 0 and k not in up:
				k = _UP[k]
				line.append(_hole[k])
			var on_ := up.slice(0, up.find(k))
			on_.reverse()
			for q in on_.slice(0, -1):
				line.append(_hole[q])
	line.append(j[1])
	line.append(b)
	var next: Vector3 = line[-1]  # a little ahead on that line
	var far := 2.3
	for k in line.size() - 1:
		var l := _off(line[k], line[k + 1])
		if l >= far:
			next = line[k].lerp(line[k + 1], far / l)
			break
		far -= l
	return [next, 1.1 * _off(a, i[1]) + _sum(line)]


func _id(v: Vector3) -> int:
	return clampi(roundi(v.z / CELL) + _half, 0, _n - 1) * _n + clampi(roundi(v.x / CELL) + _half, 0, _n - 1)


func _mid(id: Vector2i) -> Vector3:
	return on(Vector3((id.x - _half) * CELL, 0, (id.y - _half) * CELL))


## What the straight way costs; -1 when something stands in it.
func _straight(a: Vector3, b: Vector3) -> float:
	var far := _off(a, b)
	if far < 1.5:
		return far
	var n := int(far / 0.7) + 1
	var sum := 0.0
	for i in n:
		var t := (i + 0.5) / n
		var c := _worth[_id(a.lerp(b, t))]
		if c > 50.0:
			if t * far > 0.8 and (1.0 - t) * far > 1.7:
				return -1.0
			c = 1.0
		sum += c
	return sum * far / n


func _free_near(v: Vector3) -> Vector2i:
	var id := _id(v)
	var best := Vector2i(id % _n, id / _n)
	if _worth[id] < 50.0:
		return best
	var mid := best
	var least := 1e9
	for ring in range(1, 6):
		for j in range(-ring, ring + 1):
			for i in range(-ring, ring + 1):
				if maxi(absi(i), absi(j)) != ring:
					continue
				var q := mid + Vector2i(i, j)
				if q.x < 1 or q.y < 1 or q.x > _n - 2 or q.y > _n - 2 or _worth[q.y * _n + q.x] > 50.0:
					continue
				var d := Vector2((q.x - _half) * CELL - v.x, (q.y - _half) * CELL - v.z).length()
				if d < least:
					least = d
					best = q
		if least < 1e8:
			break
	return best


## Over open ground.
func _open(a: Vector3, b: Vector3) -> Array:
	var s := _straight(a, b)
	if s >= 0.0 and s < 1.1 * _off(a, b) + 0.6:
		return [b, s]
	var way := _net.get_id_path(_free_near(a), _free_near(b))
	if way.size() < 3:
		return [b, maxf(s, _off(a, b))]
	var k := 1
	var next := _mid(way[1])
	var first := _off(a, next)
	while k + 2 < way.size():
		var q := _mid(way[k + 2])
		var c := _straight(a, q)
		if c < 0.0 or c > 1.35 * _off(a, q) + 0.4:
			break
		k += 2
		next = q
		first = c
	var left := first
	for m in range(k + 1, way.size()):
		var q := way[m]
		left += _worth[q.y * _n + q.x] * CELL * (1.414 if q.x != way[m - 1].x and q.y != way[m - 1].y else 1.0)
	left += _off(_mid(way[-1]), b)
	return [b, s] if s >= 0.0 and s <= left else [next, left]


# ---- what grows and lies about ----------------------------------------------------------------------------------------------
func _free(q: Vector3, apart: float) -> bool:
	return land._busy(q.x, q.z) == 0 and land.steep(q.x, q.z) < 26.0 and trees.all(func(t): return t.at.distance_squared_to(q) > apart * apart)


func _woods() -> void:
	var tries := 0
	while trees.size() < 3 and tries < 400:  # some near the camp in any case
		tries += 1
		var q := dir(base + r.randf_range(-0.42, 0.42)) * r.randf_range(wide * 0.5, edge(base) - 17.0)
		_grow(q, 5.0, false)
	tries = 0
	while trees.size() < 40 and tries < 900:
		tries += 1
		var a := r.randf() * TAU
		_grow(dir(a) * sqrt(r.randf()) * (edge(a) - 13.0), 4.4, false)
	var palms := int(18 * look.palms)
	tries = 0
	while palms > 0 and tries < 300:
		tries += 1
		var a := base + r.randf_range(-1.3, 1.3) if tries % 3 else r.randf() * TAU
		if _grow(dir(a) * (edge(a) - r.randf_range(6.0, 13.0)), 4.0, true):
			palms -= 1
	_spring()
	var beach := func(x: float, z: float) -> float: return 1.0 if edge(atan2(x, z)) - Vector2(x, z).length() > 11.0 else 0.0
	land.scatter(look.under.map(e), 520, {"tall": Vector2(0.5, 1.25), "solid": "none", "apart": 0.0, "woods": 0.35, "where": beach})
	land.scatter(look.flowers.map(e), 220, {"tall": Vector2(0.4, 0.8), "solid": "none", "apart": 0.0, "woods": 0.9, "where": beach})
	land.scatter(ROCKS.map(e), 90, {"tall": Vector2(0.4, 1.7), "solid": "box", "steep": 50.0, "woods": 0.2, "sink": 0.25})
	land.scatter([e(N + "rock_medium_1"), e(N + "rock_medium_3")], 120, {"tall": Vector2(0.12, 0.35), "solid": "none", "apart": 0.0, "woods": 0.1})
	for i in 150:  # the flanks of the hill
		var a := r.randf() * TAU
		var q: Vector3 = at.hill + dir(a) * r.randf_range(9.0, 23.0)
		var what: String = ROCKS[i % 3] if i % 4 == 0 else look.under[r.randi() % look.under.size()]
		var tall := r.randf_range(0.5, 1.5) if i % 4 == 0 else r.randf_range(0.6, 1.5)
		if land._busy(q.x, q.z) == 0 and land.y(q.x, q.z) > 3.0:
			p.prop(e(what), on(q, -0.3 if i % 4 == 0 else -0.15), r.randf() * TAU, tall, "none")
	for i in 16:  # stones in the surf
		var a := r.randf() * TAU
		var q := dir(a) * (edge(a) + r.randf_range(0.5, 6.0))
		if q.distance_to(at.site) > 9.0 and q.distance_to(at.wreck) > 9.0 and q.distance_to(at.camp.lerp(at.wreck, 0.5)) > 6.0:
			p.prop(e(ROCKS[i % 3]), on(q, -0.5), r.randf() * TAU, r.randf_range(1.0, 2.6), "box")
	land.grass(15000 if kind != "autumn" else 11000, {"tall": 0.44, "far": 52.0})


## Where the river comes out of the rocks.
func _spring() -> void:
	if land.rivers.is_empty():
		return
	var line: PackedVector2Array = land.rivers[0][0]
	var way := (line[2] - line[0]).normalized()
	var u := Vector3(way.x, 0, way.y)
	var v := Vector3(-u.z, 0, u.x)
	var c := on(Vector3(line[0].x, 0, line[0].y))
	var top := maxf(c.y, 0.0)
	for q in [[-1.9, 0.0, 3.5], [-0.8, 1.9, 3.1], [-0.8, -1.9, 3.2], [0.3, 2.9, 2.0], [0.4, -2.9, 2.1], [2.0, 3.2, 1.1], [2.2, -3.3, 1.2], [-2.6, 1.2, 2.6], [-2.6, -1.3, 2.7]]:
		var s: Vector3 = c + u * (q[0] + r.randf_range(-0.2, 0.2)) + v * q[1]
		p.prop(e(ROCKS[r.randi() % 3]), Vector3(s.x, top - 0.7, s.z), r.randf() * TAU, q[2], "box")
	land.fall(Vector3(c.x, top + 2.15, c.z) + u * 0.35, u, 1.9, 2.3)


func _grow(q: Vector3, apart: float, palm: bool) -> bool:
	if not _free(q, apart):
		return false
	var ids: Array = [U + "palmtree_1", U + "palmtree_2", U + "palmtree_3", U + "palmtree_1"] if palm else look.trees
	var tall := r.randf_range(6.0, 8.0) if palm else r.randf_range(look.tall.x, look.tall.y)
	trees.append({"at": on(q), "id": ids[r.randi() % ids.size()], "tall": tall, "palm": palm})
	land.claim(q.x, q.z, 1.4, 4)
	return true
