extends Node3D
## The gate of the high street: two leaves of planks that swing outward before a wagon comes or goes. What stops one stands behind them and does not move.

var game
var town
var side := 1.0  # which way is out
var carts := []
var leaves := []
var open := 0.0
var _said := 0.0


func start(at: Vector3, wide: float, high: float) -> void:
	side = signf(at.x)
	position = at
	if not town.p.seen:
		return
	for k in [-1.0, 1.0]:
		var leaf := Node3D.new()
		leaf.position = Vector3(0, 0, k * wide / 2)
		add_child(leaf)
		var m := MeshInstance3D.new()
		m.mesh = _leaf(k, wide / 2 - 0.008, high - 0.03)
		leaf.add_child(m)
		leaves.append([leaf, k])


func _leaf(k: float, w: float, high: float) -> ArrayMesh:
	var wood := SurfaceTool.new()
	var iron := SurfaceTool.new()
	wood.begin(Mesh.PRIMITIVE_TRIANGLES)
	iron.begin(Mesh.PRIMITIVE_TRIANGLES)
	var n := 8
	for i in n:  # boards, none quite like the next
		var tone := 0.86 + 0.34 * fposmod(i * 0.618 + k * 0.23, 1.0)
		_box(wood, Vector3(0.014 * (i % 3), 0.02 + 0.015 * (i % 2), -k * (i + 0.5) * w / n), Vector3(0.1, high - 0.02, w / n), tone)
	for y in [0.22, high * 0.5 - 0.12, high - 0.5]:  # rails on the side of the town
		_box(wood, Vector3(-side * 0.09, y, -k * w / 2), Vector3(0.09, 0.26, w - 0.08), 0.8)
	for y in [0.86, high - 0.86]:  # iron
		_box(iron, Vector3(-side * 0.066, y, -k * w * 0.46), Vector3(0.05, 0.11, w * 0.92), 1.0)
		for i in 5:
			_box(iron, Vector3(-side * 0.1, y + 0.03, -k * w * (0.08 + 0.19 * i)), Vector3(0.05, 0.05, 0.05), 1.3)
	_box(iron, Vector3(-side * 0.1, high * 0.5 - 0.5, -k * (w - 0.2)), Vector3(0.05, 0.36, 0.07), 1.2)
	_box(iron, Vector3(-side * 0.16, high * 0.5 - 0.46, -k * (w - 0.2)), Vector3(0.05, 0.05, 0.05), 1.2)
	var mesh := ArrayMesh.new()
	for s in [wood, iron]:
		s.generate_tangents()
		s.commit(mesh)
	mesh.surface_set_material(0, town.p.surface("planks/brown_planks_05_diff_painted *#ffb878"))
	mesh.surface_set_material(1, town.p.surface("metal #3c3e44"))
	return mesh


## A box from the middle of its underside, its pattern in metres and with the grain upright.
func _box(s: SurfaceTool, at: Vector3, size: Vector3, tone: float) -> void:
	var c := at + Vector3(0, size.y / 2, 0)
	for a in 3:
		for e in [-1.0, 1.0]:
			var out := Vector3.ZERO
			out[a] = e
			var up := Vector3.UP if a != 1 else Vector3.BACK
			var right := up.cross(out)
			var p := []
			for q in [[-1, -1], [1, -1], [1, 1], [-1, 1]]:
				p.append((out + right * q[0] + up * q[1]) * size / 2)
			for i in [0, 2, 1, 0, 3, 2]:
				s.set_color(Color(tone, tone, tone))
				s.set_normal(out)
				s.set_uv(Vector2((c + p[i]).dot(up), (c + p[i]).dot(right)))
				s.add_vertex(c + p[i])


func _physics_process(d: float) -> void:
	var want := 0.0
	for c in carts:
		if c.visible:
			var s: float = (c.global_position.x - global_position.x) * side
			if (c.to.x - c.from.x) * side > 0.0:
				if s > -11.0 and s < 4.0:
					want = 1.0
			elif s > -4.4 and s < 12.0:
				want = 1.0
	if want == open and want == 0.0:
		return
	open = move_toward(open, want, d * 0.95)
	for l in leaves:
		l[0].rotation.y = l[1] * side * 1.72 * smoothstep(0.0, 1.0, open)
	_said -= d
	if open > 0.4 and _said <= 0.0 and game.hero.global_position.distance_to(global_position) < 3.2:
		_said = 12.0
		game.hud.say("Not out there: the keeper is waiting!")
