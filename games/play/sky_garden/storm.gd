extends Node3D
## THE STORM BIRD on the temple island. It circles the tower and calls lightning down on whoever stands below: a ring on the ground shows where.
## Three copper rods stand round the tower: a bolt that falls beside one runs up the rod and back into the bird. Then it lies on the
## ground for some seconds and can be struck. Three times. After the second it is angrier: two bolts, more wind, faster dives.

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Look := preload("res://kit/look.gd")
const Nest := preload("res://play/sky_garden/nest.gd")
const UP := Vector3.UP
const RING := 13.5

var g
var isle
var tower := 2.7
var rods := []  # Rod
var state := "sleep"  # sleep wake circle aim dive wind fall down rise dead
var t := 0.0
var clock := 0.0
var angle := 0.0
var rounds := 0
var need := 3
var body: AnimatableBody3D
var shape: CollisionShape3D
var wings: Node3D
var skins := []
var marks_ := []  # bolts on their way: {"at", "t", "late", "sign", "locked"}
var next_ := ""
var count := 0
var from := Vector3.ZERO
var goal := Vector3.ZERO
var lane: Node3D
var hit_now := false
var hot := 0.0
var pose := 0.0  # 1: lies on the ground
var struck := 0.0
var crown: Node3D
var streaks: Node3D


class Rod extends Node3D:
	var free_ := 0.0  # seconds until it can catch again
	var glow: MeshInstance3D
	var ball: MeshInstance3D

	func _ready() -> void:
		var b := StaticBody3D.new()
		b.collision_layer = 1
		b.collision_mask = 0
		var s := CollisionShape3D.new()
		s.shape = CylinderShape3D.new()
		s.shape.radius = 0.55
		s.shape.height = 1.2
		s.position.y = 0.6
		b.add_child(s)
		add_child(b)
		if Make.blind:
			return
		add_child(Make.once("copper rod", func(m):
			m.color = Color("8d8274")
			m.turned("stone", Vector3.ZERO, [[0.85, 0], [0.85, 0.22], [0.6, 0.34], [0.5, 0.9], [0.62, 1.0], [0.62, 1.16], [0, 1.16]], 20)
			m.color = Color("e08a4a")
			m.tube("metal", Vector3(0, 1.1, 0), Vector3(0, 4.6, 0), 0.075, 12, 0.04)
			m.coil("metal", Vector3(0, 1.2, 0), 0.2, 1.7, 8.0, 0.035)
			for y in [3.1, 3.5]:
				m.ring("metal", Vector3(0, y, 0), 0.34 if y < 3.3 else 0.24, 0.035, 20)
			m.ball("metal", Vector3(0, 4.62, 0), 0.16, 1.0, 14)))
		glow = Make.once("rodglow", func(m):
			m.color = Color("ffd84a")
			m.ring("glow", Vector3(0, 0.05, 0), 1.5, 0.05, 36)
			for i in 12:
				var a := TAU * i / 12
				m.ball("glow", Vector3(sin(a) * 1.5, 0.06, cos(a) * 1.5), 0.075, 0.6, 8))
		add_child(glow)
		ball = Make.once("rodball", func(m):
			m.color = Color("8fe0ff")
			m.ball("glow", Vector3(0, 4.62, 0), 0.24, 1.0, 14))
		add_child(ball)
		ball.hide()

	func ready_() -> bool:
		return free_ <= 0.0

	func _process(d: float) -> void:
		if glow == null:
			return
		glow.visible = free_ <= 0.0
		glow.rotation.y += d * 0.8
		ball.visible = free_ > 11.0


func lay(g_, isle_) -> void:
	g = g_
	isle = isle_
	global_position = isle.at
	var r: RandomNumberGenerator = g.r
	var turn := r.randf() * TAU
	for i in 3:
		var rod := Rod.new()
		add_child(rod)
		var a := turn + TAU * i / 3 + r.randf_range(-0.2, 0.2)
		rod.global_position = isle.on(Vector3(sin(a), 0, cos(a)) * isle.r * r.randf_range(0.60, 0.68))
		isle.keep(rod.global_position, 2.4)
		Yard.thing(rod, "copper rod", {"good": true, "size": Vector3(1.2, 4.7, 1.2)})
		Yard.spot("rod%d" % i, rod.global_position + _out(rod) * -1.25, 1.2)
		rods.append(rod)
	for i in 3:
		Yard.road("rod%d" % i, "rod%d" % ((i + 1) % 3), "walk")
	angle = r.randf() * TAU
	need = 3
	body = AnimatableBody3D.new()
	body.sync_to_physics = false
	body.collision_layer = 0
	body.collision_mask = 0
	shape = CollisionShape3D.new()
	shape.shape = BoxShape3D.new()
	shape.shape.size = Vector3(2.0, 1.3, 2.6)
	shape.position.y = 0.65
	body.add_child(shape)
	body.set_script(preload("res://play/sky_garden/storm_body.gd"))
	body.boss = self
	add_child(body)
	body.global_position = _ring(angle)
	Yard.thing(body, "storm bird", {"hurts": true, "size": Vector3(3.0, 1.6, 3.0)})
	if not Make.blind:
		wings = Nest.Bird.wings("eagle/eagle_562526b4", 10.5, skins)
		body.add_child(wings)
		wings.position.y = 0.7
		for x in skins:
			x.set_shader_parameter("shade", Color(0.13, 0.15, 0.34, 0.80))
			x.set_shader_parameter("shine", Color(0.25, 0.45, 1.0, 0.16))
		_crown()


func _out(rod: Node3D) -> Vector3:
	var d: Vector3 = rod.global_position - isle.at
	return Vector3(d.x, 0, d.z).normalized()


## Dark clouds that go round the tower.
func _crown() -> void:
	crown = Node3D.new()
	add_child(crown)
	var q: RandomNumberGenerator = g.isles.q
	for i in 22:
		var a := TAU * i / 22 + q.randf() * 0.2
		var n: Node3D = g.dark_puff(q.randf_range(3.2, 5.6))
		crown.add_child(n)
		var l := q.randf_range(17.0, 27.0)
		n.position = Vector3(sin(a) * l, q.randf_range(17.0, 25.0), cos(a) * l)
		n.rotation.y = q.randf() * TAU


func _ring(a: float) -> Vector3:
	return isle.at + Vector3(sin(a) * RING, 8.2 + 1.2 * sin(a * 2.0 + clock * 0.4), cos(a) * RING)


func active() -> bool:
	return state not in ["sleep", "dead"]


func wake() -> void:
	if state != "sleep":
		return
	state = "wake"
	t = 0.0
	g.hud.boss("Storm Bird", 1.0)
	g.hud.say("Lead its lightning to a copper rod!")
	Look.shake(0.5)


## The player is gone (fell, died): it calms down but keeps its wounds.
func calm() -> void:
	if state in ["sleep", "dead"]:
		return
	_clear()
	state = "sleep"
	t = 0.0
	g.hero.gust = Vector3.ZERO
	g.hud.boss("")


func _clear() -> void:
	for m in marks_:
		if is_instance_valid(m.sign):
			m.sign.queue_free()
	marks_.clear()
	if is_instance_valid(lane):
		lane.queue_free()
	lane = null


func angry() -> bool:
	return rounds >= 2


func _go(s: String) -> void:
	state = s
	t = 0.0
	hit_now = false


# ---- each step ------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	for rod in rods:
		rod.free_ = maxf(0.0, rod.free_ - d)
	hot = maxf(0.0, hot - d * 5.0)
	struck = maxf(0.0, struck - d)
	if state == "dead":
		t += d
		_dying(d)
		return
	clock += d
	t += d
	_bolts(d)
	var h = g.hero
	var hard := Yard.hard
	match state:
		"sleep":
			angle += 0.45 * d
			_fly_to(_ring(angle), d)
			if g.gate_open and h.mode != "dead" and isle.has(h.global_position, -1.5) and absf(h.global_position.y - isle.at.y) < 3.0:
				wake()
		"wake":
			angle += 0.5 * d
			_fly_to(_ring(angle) + UP * 1.5 * sin(minf(1.0, t) * PI), d)
			if t > 1.6:
				_go("circle")
		"circle":
			angle += lerpf(0.55, 0.85, hard) * (1.25 if angry() else 1.0) * d
			_fly_to(_ring(angle), d)
			if t > lerpf(1.5, 0.7, hard) * (0.7 if angry() else 1.0):
				count += 1
				var kinds := ["bolt", "bolt", "dive", "bolt", "wind"] if rounds > 0 else ["bolt", "bolt", "bolt", "dive"]
				next_ = kinds[count % kinds.size()]
				if next_ == "bolt":
					_go("aim")
					_call_bolt(h.global_position, 0.0)
					if angry() or hard > 0.75:
						_call_bolt(h.global_position + Vector3(h.velocity.x, 0, h.velocity.z) * 1.2 + Vector3(1.5, 0, 1.0), 0.45)
				elif next_ == "dive":
					_go("dive")
					_aim_dive(h)
				else:
					_go("wind")
					g.hud.say("Hold on: it beats its wings!")
		"aim":
			angle += 0.3 * d
			_fly_to(_ring(angle), d)
			if marks_.is_empty() and t > 0.6:
				_go("circle")
		"dive":
			_dive(h, d)
		"wind":
			_wind(h, d)
		"fall":
			var x := minf(1.0, t / 0.9)
			body.global_position = from.lerp(goal, x) + UP * sin(x * PI) * 1.5 * (1.0 - x)
			pose = x
			if x >= 1.0:
				_go("down")
				body.collision_layer = 4
				Look.burst("dust", goal, {"size": 2.0})
				Marks.dizzy(body, 2.2, lerpf(7.5, 5.0, hard), 0.8)
				Look.shake(0.4)
				g.hud.say("It is down. Strike it!")
		"down":
			if hit_now or t > lerpf(8.0, 5.0, hard):
				_rise(hit_now)
		"rise":
			pose = maxf(0.0, pose - 1.6 * d)
			_fly_to(_ring(angle), d * 0.7)
			if t > 1.4:
				_go("circle")
	_turn(d)


func _fly_to(p: Vector3, d: float) -> void:
	body.global_position = body.global_position.lerp(p, 1.0 - exp(-3.2 * d))


var _was := Vector3.ZERO


func _turn(d: float) -> void:
	var v := (body.global_position - _was) / d
	_was = body.global_position
	if state in ["down", "dead"] or v.length() < 1.5 or v.length() > 80.0:
		return
	body.rotation.y = rotate_toward(body.rotation.y, atan2(-v.x, -v.z), 4.0 * d)


# ---- lightning ---------------------------------------------------------------------------------------------------------------
func _call_bolt(at: Vector3, late: float) -> void:
	marks_.append({"at": isle.on(_inside(at) - isle.at), "t": -late, "sign": null, "locked": false, "long": lerpf(1.7, 1.05, Yard.hard) * (0.85 if angry() else 1.0)})


func _inside(p: Vector3) -> Vector3:
	var o := Vector3(p.x - isle.at.x, 0, p.z - isle.at.z)
	return isle.at + o.limit_length(isle.r * 0.97)


func _bolts(d: float) -> void:
	var h = g.hero
	for m in marks_.duplicate():
		m.t += d
		if m.t < 0.0:
			continue
		if m.sign == null:
			m.sign = Marks.ground(g, "circle", m.at, 0.0, 1.7, 90.0, Color(0.45, 0.75, 1.0))
			if m.sign == null:
				m.sign = false
		if not m.locked:  # the ring follows, then it stays
			if m.t < 0.62 * m.long:
				var want: Vector3 = isle.on(_inside(h.global_position) - isle.at)
				m.at = m.at.move_toward(want, lerpf(4.6, 6.2, Yard.hard) * d)
			else:
				m.locked = true
		if m.sign is Node3D and is_instance_valid(m.sign):
			m.sign.global_position = m.at + UP * 0.05
			m.sign.fill = clampf(m.t / m.long, 0.0, 1.0)
		if m.t >= m.long:
			if m.sign is Node3D and is_instance_valid(m.sign):
				m.sign.queue_free()
			marks_.erase(m)
			_strike(m.at, h)


func _strike(at: Vector3, h) -> void:
	var rod: Rod
	for x in rods:
		if x.ready_() and Vector2(x.global_position.x - at.x, x.global_position.z - at.z).length() < lerpf(3.0, 2.3, Yard.hard):
			rod = x
	if rod:
		rod.free_ = 14.0
		var tip := rod.global_position + UP * 4.6
		bolt(tip + Vector3(3, 26, 2), tip)
		bolt(tip, body.global_position + UP * 0.8)
		Marks.burst(g, tip, "sparks", 2.5, Color(0.6, 0.9, 1.0))
		Look.shake(0.6)
		Look.flash(Color(0.8, 0.9, 1.0, 0.5))
		Yard.did("outplay")
		Yard.did("lure")
		if state in ["circle", "aim", "wake"]:
			_go("fall")
			_clear()
			from = body.global_position
			goal = isle.on((rod.global_position - isle.at) * 0.55 + _out(rod).cross(UP) * 3.6) + UP * 0.02
			g.hero.gust = Vector3.ZERO
		return
	bolt(at + Vector3(2, 28, -3), at)
	Marks.wave(g, at, 3.2, 0.35, Color(0.6, 0.85, 1.0))
	Look.shake(0.35)
	if h.mode != "dead" and Vector2(h.global_position.x - at.x, h.global_position.z - at.z).length() < 1.75 and h.global_position.y < at.y + 2.5:
		h.take_hit(1.0 / g.hearts, at - UP, "struck by lightning", 5.0)


## A jagged flash from a to b.
func bolt(a: Vector3, b: Vector3) -> void:
	if Make.blind:
		return
	var q: RandomNumberGenerator = g.isles.q
	var m := Make.new()
	var n := maxi(5, int(a.distance_to(b) / 1.6))
	var was := a
	for i in range(1, n + 1):
		var p := a.lerp(b, float(i) / n)
		if i < n:
			p += Vector3(q.randf_range(-1, 1), q.randf_range(-0.4, 0.4), q.randf_range(-1, 1)) * 0.75
		m.color = Color(0.85, 0.96, 1.0)
		m.tube("glow", was, p, 0.11, 5)
		if q.randf() < 0.35 and i < n:
			var e := p + Vector3(q.randf_range(-1, 1), q.randf_range(-1.2, 0.2), q.randf_range(-1, 1)) * 2.0
			m.tube("glow", p, e, 0.05, 4)
		was = p
	var node := m.node()
	node.set_script(preload("res://play/sky_garden/flash.gd"))
	g.add_child(node)
	node.global_transform = Transform3D.IDENTITY
	Look.light_up(b + UP, Color(0.7, 0.88, 1.0), 6.0)


# ---- the dive ------------------------------------------------------------------------------------------------------------------
func _aim_dive(h) -> void:
	var p: Vector3 = h.global_position
	from = body.global_position
	var way := Vector3(p.x - from.x, 0, p.z - from.z).normalized()
	goal = p + way * 13.0
	goal.y = isle.at.y + 8.0
	var near := Vector3(from.x, isle.at.y + 0.1, from.z) + way * 3.0
	lane = Marks.ground(g, "lane", near, atan2(-way.x, -way.z), 26.0, 3.0, Color(1.0, 0.35, 0.2))


func _dive(h, d: float) -> void:
	var wind_up := lerpf(1.25, 0.75, Yard.hard) * (0.8 if angry() else 1.0)
	var long_ := lerpf(1.5, 1.1, Yard.hard)
	if t < wind_up:
		body.global_position = from + UP * 1.6 * sin(t / wind_up * PI * 0.5)
		if lane:
			lane.fill = t / wind_up
		return
	var x := (t - wind_up) / long_
	if x >= 1.0:
		if is_instance_valid(lane):
			lane.queue_free()
		lane = null
		angle = atan2(body.global_position.x - isle.at.x, body.global_position.z - isle.at.z)
		_go("circle")
		return
	var p := (from + UP * 1.6).lerp(goal, x)
	var ground: float = isle.at.y + 0.35
	p.y = lerpf(p.y, ground, pow(sin(x * PI), 0.8))
	body.global_position = p
	for b in g.drums:  # what lies in its way is thrown about
		var w: Vector3 = b.global_position - p
		if w.length() < 2.6 and b.linear_velocity.length() < 2.0:
			b.sleeping = false
			b.apply_central_impulse((Vector3(w.x, 0, w.z).normalized() * 5.0 + UP * 4.0) * b.mass)
			b.apply_torque_impulse(Vector3(w.z, 1.0, -w.x) * 14.0)
	if not hit_now and h.mode != "dead":
		var o: Vector3 = h.global_position - p
		if Vector2(o.x, o.z).length() < 1.75 and o.y < 1.5 and o.y > -1.6:
			hit_now = true
			h.take_hit(1.0 / g.hearts, p, "hit by the storm bird's dive", 8.0)


# ---- the wind --------------------------------------------------------------------------------------------------------------------
func _wind(h, d: float) -> void:
	var from_: Vector3 = isle.at + UP * 5.5 + Vector3(sin(angle), 0, cos(angle)) * (isle.r * 0.75)
	_fly_to(from_, d)
	var blow := t > 1.0 and t < 3.4
	if blow:
		var way := Vector3(isle.at.x - body.global_position.x, 0, isle.at.z - body.global_position.z).normalized()
		h.gust = way * lerpf(3.2, 5.4, Yard.hard) * (1.0 if isle.has(h.global_position, 1.0) else 0.0)
		if fmod(t, 0.2) < d:
			Marks.burst(g, h.global_position - way * 3.0 + UP, "leaves", 1.0)
	else:
		h.gust = Vector3.ZERO
	if t > 3.6:
		_go("circle")


# ---- struck -------------------------------------------------------------------------------------------------------------------------
func hurt(share: float, why: String) -> bool:
	if state != "down" or hit_now:
		return false
	hit_now = true
	hot = 1.0
	rounds += 1
	Yard.gain(0.05, "struck the storm bird %d" % rounds)
	Yard.did("weak spot")
	Yard.did("stun")
	g.hud.boss("Storm Bird", 1.0 - float(rounds) / need)
	Look.burst("hit", body.global_position + UP, {"size": 2.0})
	Look.shake(0.5)
	return true


func _rise(hurt_: bool) -> void:
	body.collision_layer = 0
	if rounds >= need:
		_go("dead")
		from = body.global_position
		Yard.gain(0.07, "the storm bird is beaten")
		Yard.did("down a foe")
		g.hud.boss("")
		Yard.forget(body)
		return
	if hurt_ and rounds == 2:
		Yard.did("boss phase")
		g.hud.say("Now it is angry!")
		for x in skins:
			x.set_shader_parameter("shine", Color(0.8, 0.35, 1.0, 0.30))
	angle = atan2(body.global_position.x - isle.at.x, body.global_position.z - isle.at.z)
	_go("rise")


func _dying(d: float) -> void:
	# the storm runs out of it: a plain tired bird flies off, the sky clears
	if t < 1.6:
		body.global_position = from + UP * 0.1 * absf(sin(t * 9.0))
	else:
		pose = maxf(0.0, pose - d)
		body.global_position += (Vector3(sin(angle), 0.55, cos(angle)) * 7.0) * d * minf(1.0, t - 1.6)
		body.rotation.y = rotate_toward(body.rotation.y, atan2(-sin(angle), -cos(angle)), 3.0 * d)
	if t > 2.4 and not g.won:
		g.win()


func _process(d: float) -> void:
	if wings == null:
		return
	var speed := 5.5 if state != "dive" else 1.0
	for x in skins:
		x.set_shader_parameter("beat", clock * speed)
		x.set_shader_parameter("much", 0.5 * (1.0 - pose))
		x.set_shader_parameter("fold", 0.55 * pose + (0.45 if state == "dive" and t > 0.8 else 0.0))
		x.set_shader_parameter("hot", hot)
		if state == "dead":
			x.set_shader_parameter("shade", Color(0.13, 0.15, 0.34, maxf(0.0, 0.80 - t * 0.5)))
			x.set_shader_parameter("shine", Color(0.25, 0.45, 1.0, maxf(0.0, 0.16 - t * 0.1)))
	wings.rotation.z = 0.35 * pose + (0.0 if pose > 0.1 else -0.3)
	wings.rotation.x = -0.25 * pose
	if crown:
		crown.rotation.y += d * (0.12 if state != "dead" else 0.4)
		if state == "dead":
			crown.scale = Vector3.ONE * (1.0 + t * 0.5)
			crown.position.y += d * 7.0
			crown.visible = t < 6.0


# ---- for the teacher ----------------------------------------------------------------------------------------------------------------
func want() -> Dictionary:
	var h = g.hero
	if state in ["down", "fall"] and not hit_now:
		var at: Vector3 = goal
		return {"what": "strike the storm bird", "verb": "strike", "at": body, "radius": 1.4, "far": func() -> float: return maxf(0.0, h.global_position.distance_to(at) - 1.6) + 12.0 * (need - rounds) - 8.0}
	var best := 0
	var least := 1e9
	for i in 3:
		var c: float = h.global_position.distance_to(rods[i].global_position) + rods[i].free_ * 5.0
		if c < least:
			least = c
			best = i
	var rod: Rod = rods[best]
	var at := rod.global_position - _out(rod) * 1.25
	return {"what": "stand by copper rod %d" % best, "verb": "lure the lightning to", "at": at, "radius": 0.9, "far": func() -> float: return maxf(0.0, h.global_position.distance_to(at) - 0.9) + 12.0 * (need - rounds)}
