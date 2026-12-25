extends Node3D
## One arena: its shape, its edges, what goes on in it that belongs to nobody: shock waves, fire on the floor, spikes on the wall.

const Marks := preload("res://kit/marks.gd")

var title := ""
var place := ""  # pit roof bridge ship hall
var half := Vector2(5, 5)  # half its size, along x and z of this node
var round_ := 0.0  # its radius when it is round
var walled := false  # a wall all around: nobody falls
var spikes := false
var sand := false
var door: Node3D  # the bars that shut it
var foe: Node3D
var beaten := false
var outside := Vector3.ZERO  # where one stands before it
var seats := []  # where the crowd is, in the world
var waves := []
var fires := []
var burn := 0.0


func here(p: Vector3) -> Vector3:
	return global_transform.affine_inverse() * p


## Metres to the nearest edge; below 0 outside.
func edge(p: Vector3) -> float:
	var q := here(p)
	if round_ > 0.0:
		return round_ - Vector2(q.x, q.z).length()
	return minf(half.x - absf(q.x), half.y - absf(q.z))


## The way over the ground to the nearest edge.
func way_out(p: Vector3) -> Vector3:
	var q := here(p)
	if round_ > 0.0:
		var o := Vector3(q.x, 0, q.z)
		return global_basis * (o.normalized() if o.length() > 0.05 else Vector3.RIGHT)
	var dx := half.x - absf(q.x)
	var dz := half.y - absf(q.z)
	return global_basis * (Vector3(signf(q.x) if q.x else 1.0, 0, 0) if dx < dz else Vector3(0, 0, signf(q.z) if q.z else 1.0))


func to_middle(p: Vector3) -> Vector3:
	var d := global_position - p
	return Vector3(d.x, 0, d.z).normalized()


func clear() -> void:
	waves.clear()
	for f in fires:
		if is_instance_valid(f.node):
			f.node.queue_free()
	fires.clear()


## A blow on the ground: a wave runs outwards that one has to jump over.
func shock(by: Node3D, at: Vector3, b: Dictionary) -> void:
	at.y = global_position.y
	waves.append({"at": at, "r": 0.4, "by": by, "far": b.get("wave", 5.5), "fast": b.get("fast", 7.5), "hurts": b.power * by.s.power, "met": []})
	Marks.wave(get_parent(), at + Vector3.UP * 0.05, b.get("wave", 5.5) + 0.3, b.get("wave", 5.5) / b.get("fast", 7.5), Color(1.0, 0.62, 0.28), 0.75)
	Marks.burst(get_parent(), at, "dust", 2.0)
	if Yard.game.get("cam"):
		Yard.game.cam.shake(0.35)
	if b.get("fire", false):
		blaze(at)


func blaze(at: Vector3, secs := 7.0) -> void:
	if edge(at) < 0.4 or fires.size() > 5:
		return
	var n := Node3D.new()
	add_child(n)
	n.global_position = Vector3(at.x, global_position.y, at.z)
	for k in 3:
		var e := Node3D.new()
		n.add_child(e)
		e.position = Vector3(sin(k * 2.1), 0, cos(k * 2.1)) * 0.42
		Marks.flame(e, 0.9 - 0.15 * k)
	fires.append({"at": n.global_position, "left": secs, "node": n})


func step(d: float, who: Array) -> void:
	for w in waves.duplicate():
		w.r += w.fast * d
		for f in who:
			if f == w.by or f in w.met or not is_instance_valid(f):
				continue
			var to: Vector3 = f.global_position - w.at
			if absf(Vector2(to.x, to.z).length() - w.r) < 0.4 and to.y < 0.4:
				w.met.append(f)
				f.take_hit(w.hurts, w.at, "caught by the shock wave", 6.0)
			elif absf(Vector2(to.x, to.z).length() - w.r) < 0.3 and to.y >= 0.4 and f == Yard.me:
				w.met.append(f)
				Yard.did("dodge a strike")
		if w.r > w.far:
			waves.erase(w)
	burn -= d
	for f in fires.duplicate():
		f.left -= d
		if f.left <= 0.0:
			f.node.queue_free()
			fires.erase(f)
			continue
		if burn <= 0.0:
			for q in who:
				if is_instance_valid(q) and q.mode in ["ground", "stun"] and Vector2(q.global_position.x - f.at.x, q.global_position.z - f.at.z).length() < 0.95:
					q.take_hit(0.035 if q == Yard.me else 0.0, f.at, "burnt by the fire", 0.2)
					if q == Yard.me:
						Yard.did("burn")
						burn = 0.45
