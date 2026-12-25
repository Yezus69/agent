extends RefCounted
## ROCK: a block of stone to hollow out: caves, tunnels, chimneys, arches, one above the other if you like.
##
##     var rock = Place.Rock.new(place, Vector3(-40, -12, -40), Vector3(40, 10, 40))      # the block, corner to corner
##     rock.room(Vector3(0, 0, 0), 7.0, 5.0)                    # floor in the middle, radius, height
##     rock.tunnel([Vector3(0, 0, 0), Vector3(10, 1, 4), Vector3(20, 3, 0)], 2.2)      # along points on its floor
##     rock.chimney(Vector3(0, 0, 0), 2.0)                      # a hole up into the open
##     rock.pillar(Vector3(3, 0, 1), 1.2)                       # stone left standing
##     rock.raise(land.material("cave"))                        # or any surface words
## Floors are smooth enough to walk, walls and ceilings rough.

var p
var a: Vector3  # lower corner
var step := 1.0
var sx: int
var sy: int
var sz: int
var f := PackedFloat32Array()  # below 0 is air
var g := FastNoiseLite.new()


func _init(place, from: Vector3, to: Vector3, step_ := 1.0) -> void:
	p = place
	a = from
	step = step_
	sx = int((to.x - from.x) / step) + 1
	sy = int((to.y - from.y) / step) + 1
	sz = int((to.z - from.z) / step) + 1
	f.resize(sx * sy * sz)
	f.fill(2.0)
	g.seed = p.r.randi() % 100000
	g.frequency = 0.16
	g.fractal_octaves = 2


## Takes away everything where far(point) is below 0, inside a box.
func _cut(from: Vector3, to: Vector3, far: Callable) -> void:
	var i0 := maxi(1, floori((from.x - a.x) / step) - 1)
	var i1 := mini(sx - 2, ceili((to.x - a.x) / step) + 1)
	var j0 := maxi(1, floori((from.y - a.y) / step) - 1)
	var j1 := mini(sy - 1, ceili((to.y - a.y) / step) + 1)
	var k0 := maxi(1, floori((from.z - a.z) / step) - 1)
	var k1 := mini(sz - 2, ceili((to.z - a.z) / step) + 1)
	for k in range(k0, k1 + 1):
		for j in range(j0, j1 + 1):
			var id := (k * sy + j) * sx + i0
			for i in range(i0, i1 + 1):
				f[id] = minf(f[id], far.call(a + Vector3(i, j, k) * step))
				id += 1


func room(at: Vector3, radius: float, high: float) -> void:
	var big := Vector3(radius, high, radius)
	_cut(at - Vector3(radius + 1, 1, radius + 1), at + Vector3(radius + 1, high + 1, radius + 1), func(q: Vector3) -> float:
		var o := (q - at) / big
		var d := (o.length() - 1.0) * minf(radius, high) + g.get_noise_3dv(q * 1.0) * 1.7 * clampf((q.y - at.y) / 1.5, 0.0, 1.0)
		return maxf(d, at.y - q.y + g.get_noise_2d(q.x, q.z) * 0.12))


## points: on the floor of the tunnel. Its floor follows them evenly.
func tunnel(points: Array, radius := 2.2) -> void:
	for i in points.size() - 1:
		var u: Vector3 = points[i]
		var v: Vector3 = points[i + 1]
		var up := Vector3(0, radius * 0.75, 0)
		var d := v - u
		var flat := Vector3(d.x, 0, d.z)
		var ll := flat.length_squared()
		var lo := Vector3(minf(u.x, v.x), minf(u.y, v.y), minf(u.z, v.z)) - Vector3.ONE * (radius + 1)
		var hi := Vector3(maxf(u.x, v.x), maxf(u.y, v.y), maxf(u.z, v.z)) + Vector3.ONE * (radius * 1.8 + 1)
		_cut(lo, hi, func(q: Vector3) -> float:
			var t := clampf(Vector3(q.x - u.x, 0, q.z - u.z).dot(flat) / ll, 0.0, 1.0)
			var low := u + d * t
			var e := (q - low - up).length() - radius + g.get_noise_3dv(q) * 1.1 * clampf((q.y - low.y) / 1.5, 0.0, 1.0)
			return maxf(e, low.y - q.y))


func chimney(at: Vector3, radius := 1.8) -> void:
	var top := a.y + sy * step
	_cut(Vector3(at.x - radius - 1, at.y + 1, at.z - radius - 1), Vector3(at.x + radius + 1, top, at.z + radius + 1), func(q: Vector3) -> float: return maxf(Vector2(q.x - at.x, q.z - at.z).length() - radius + g.get_noise_3dv(q * 1.5), at.y + 1.0 - q.y))


## Stone left standing (or put back) from floor to ceiling.
func pillar(at: Vector3, radius := 1.0, high := 12.0) -> void:
	var i0 := maxi(1, floori((at.x - radius * 2 - a.x) / step))
	var i1 := mini(sx - 2, ceili((at.x + radius * 2 - a.x) / step))
	var k0 := maxi(1, floori((at.z - radius * 2 - a.z) / step))
	var k1 := mini(sz - 2, ceili((at.z + radius * 2 - a.z) / step))
	for k in range(k0, k1 + 1):
		for j in range(maxi(1, floori((at.y - 1 - a.y) / step)), mini(sy - 2, ceili((at.y + high - a.y) / step)) + 1):
			for i in range(i0, i1 + 1):
				var q := a + Vector3(i, j, k) * step
				var d := radius * (1.0 + 0.5 * pow(absf((q.y - at.y) / high * 2.0 - 1.0), 2.0)) - Vector2(q.x - at.x, q.z - at.z).length() + g.get_noise_3dv(q) * 0.6
				var id := (k * sy + j) * sx + i
				f[id] = maxf(f[id], d)


## Makes the stone real. s: a surface (see Land.material for one that lays earth on floors and rock on walls).
func raise(s) -> void:
	var m: Material = p._mat(s)
	var cell := PackedInt32Array()
	cell.resize(sx * sy * sz)
	cell.fill(-1)
	var v := PackedVector3Array()
	var row := sx
	var lay := sx * sy
	var ends := [0, 1, row, row + 1, lay, lay + 1, lay + row, lay + row + 1]
	var spots := [Vector3(0, 0, 0), Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(1, 1, 0), Vector3(0, 0, 1), Vector3(1, 0, 1), Vector3(0, 1, 1), Vector3(1, 1, 1)]
	var edges := [[0, 1], [2, 3], [4, 5], [6, 7], [0, 2], [1, 3], [4, 6], [5, 7], [0, 4], [1, 5], [2, 6], [3, 7]]
	for k in sz - 1:
		for j in sy - 1:
			var id := (k * sy + j) * sx
			for i in sx - 1:
				var n := 0
				for e in ends:
					if f[id + e] < 0.0:
						n += 1
				if n > 0 and n < 8:
					var sum := Vector3.ZERO
					var c := 0
					for e in edges:
						var x: float = f[id + ends[e[0]]]
						var y: float = f[id + ends[e[1]]]
						if (x < 0.0) != (y < 0.0):
							sum += spots[e[0]].lerp(spots[e[1]], x / (x - y))
							c += 1
					cell[id] = v.size()
					v.append(a + (Vector3(i, j, k) + sum / c) * step)
				id += 1
	var ix := PackedInt32Array()
	for k in range(1, sz - 1):
		for j in range(1, sy - 1):
			var id := (k * sy + j) * sx + 1
			for i in range(1, sx - 1):
				var air := f[id] < 0.0
				if air != (f[id + 1] < 0.0):
					_face(ix, cell[id - row - lay], cell[id - lay], cell[id], cell[id - row], air)
				if air != (f[id + row] < 0.0):
					_face(ix, cell[id - 1 - lay], cell[id - 1], cell[id], cell[id - lay], air)
				if air != (f[id + lay] < 0.0):
					_face(ix, cell[id - 1 - row], cell[id - row], cell[id], cell[id - 1], air)
				id += 1
	var no := PackedVector3Array()
	no.resize(v.size())
	var faces := PackedVector3Array()
	faces.resize(ix.size())
	for i in range(0, ix.size(), 3):
		var x := v[ix[i]]
		var y := v[ix[i + 1]]
		var z := v[ix[i + 2]]
		faces[i] = x
		faces[i + 1] = y
		faces[i + 2] = z
		var w := (z - x).cross(y - x)
		no[ix[i]] += w
		no[ix[i + 1]] += w
		no[ix[i + 2]] += w
	var s3 := ConcavePolygonShape3D.new()
	s3.set_faces(faces)
	var body := StaticBody3D.new()
	body.shape_owner_add_shape(body.create_shape_owner(body), s3)
	body.transform = p.frame
	p.add_child(body)
	if p.seen:
		for i in no.size():
			no[i] = no[i].normalized()
		var arr := []
		arr.resize(Mesh.ARRAY_MAX)
		arr[Mesh.ARRAY_VERTEX] = v
		arr[Mesh.ARRAY_NORMAL] = no
		arr[Mesh.ARRAY_INDEX] = ix
		var am := ArrayMesh.new()
		am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, arr)
		am.surface_set_material(0, m)
		var o := MeshInstance3D.new()
		o.mesh = am
		o.transform = p.frame
		p.add_child(o)


func _face(ix: PackedInt32Array, i: int, j: int, k: int, l: int, turn: bool) -> void:
	if i < 0 or j < 0 or k < 0 or l < 0:
		return
	if turn:
		ix.append_array([i, j, k, i, k, l])
	else:
		ix.append_array([i, k, j, i, l, k])


## How high the ceiling is above a point on a floor, and the floor below a point: [floor height, ceiling height] of the air around it.
func column(at: Vector3) -> Vector2:
	var i := clampi(roundi((at.x - a.x) / step), 0, sx - 1)
	var k := clampi(roundi((at.z - a.z) / step), 0, sz - 1)
	var j := clampi(roundi((at.y + 0.8 - a.y) / step), 1, sy - 2)
	var lo := j
	while lo > 1 and f[(k * sy + lo) * sx + i] < 0:
		lo -= 1
	var hi := j
	while hi < sy - 1 and f[(k * sy + hi) * sx + i] < 0:
		hi += 1
	return Vector2(a.y + lo * step, a.y + hi * step)
