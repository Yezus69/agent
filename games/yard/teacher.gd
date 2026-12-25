extends RefCounted
## A teacher for practice games only: before it presses, it plays many ways on in copies of this very moment and keeps the best.
## It knows nothing about any game but what the game itself says: how far it still is, what was gained, what hurt.

const AHEAD := 24  # decisions a copy looks ahead (2.4 s)
const SEG := 3  # decisions between two choices of a plan
const SLOT := 1024  # floats of shared memory per copy
const LOST := -1000.0  # the worth of a way in which the game broke
const AFTER := 8  # what is known of a try after each stretch: way made (x y z), metres closer, gained, hurt, died, small good things
var y: Node
var chance := RandomNumberGenerator.new()
var last := PackedFloat32Array()  # the plan being followed, as pads from now on
var late := PackedFloat32Array()  # what is pressed first whatever one decides now: real players press a moment after they see
var own := []  # whole ways of going on that the pupil has in mind: they are tried first, and what comes of them teaches it most

# in a copy
var copy := false
var slot := 0
var plan := {}
var i := 0
var value := 0.0
var was := 0.0
var name_was := ""
var pads := PackedFloat32Array()
var from := Vector3.ZERO
var so_far := PackedFloat32Array([0, 0, 0, 0, 0, 0, 0, 0])
var after := PackedFloat32Array()


func _init(yard: Node) -> void:
	y = yard


## -> [worth of the best way, worth of the pupil's own idea, worth of a middling way, how many ways were tried, pads of AHEAD decisions ...]
## Every way that was tried stays in the shared block: worth, its pads, and what came of it.
func search(copies: int, idea: PackedFloat32Array) -> PackedFloat32Array:
	chance.seed = hash([y.life, y.step, y.progress])
	var pool := []
	var first := maxi(6, copies * 3 / 5)
	var got := _try(_fresh(first, idea), 0, 0)
	if copy:
		return PackedFloat32Array()
	pool = got
	var mine := -1e9
	for p in pool:
		if p.plan.has("own"):
			mine = maxf(mine, p.value)
			p.value += 0.05  # when nothing speaks against it, let the pupil have its way
	pool.sort_custom(func(a, b): return a.value > b.value)
	var mid: float = pool[pool.size() / 2].value
	var more := []
	for k in maxi(0, copies - first):
		more.append(_near_to(pool[mini(int(absf(chance.randfn(0, 2.0))), pool.size() - 1)].plan))
	if more:
		got = _try(more, 1, first)
		if copy:
			return PackedFloat32Array()
		pool += got
		pool.sort_custom(func(a, b): return a.value > b.value)
	# the best few once more with other luck, so that nothing rests on one lucky roll
	var few := pool.slice(0, 3)
	var again := []
	for p in few:
		for k in 2:
			again.append({"raw": p.pads})
	var all := pool.size()
	got = _try(again, 2, all)
	if copy:
		return PackedFloat32Array()
	for k in few.size():
		few[k].value = (few[k].value + got[2 * k].value + got[2 * k + 1].value) / 3.0
	few.sort_custom(func(a, b): return a.value > b.value)
	last = few[0].pads.slice(SEG * y.PAD.size())  # as it will be when one asks again
	return PackedFloat32Array([few[0].value, mine if mine > -1e8 else mid, mid, all + again.size()]) + few[0].pads


func _try(plans: Array, turn: int, base: int) -> Array:
	var out := []
	for k in plans.size():
		y.host.put_floats(y.KIDS + 4 * SLOT * (base + k), PackedFloat32Array([2.0 * LOST]))  # it stays so when this copy breaks off
	for k in plans.size():
		if y.host.split() == 0:
			copy = true
			slot = base + k
			from = y.me.global_position if is_instance_valid(y.me) else Vector3.ZERO
			plan = plans[k]
			i = 0
			value = 0.0
			name_was = ""
			pads = PackedFloat32Array()
			so_far.fill(0.0)
			after = PackedFloat32Array()
			seed(hash([y.life, y.step, turn, k]))
			y.r.seed = hash([y.step, turn, k, 1])
			y.now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
			return []
	y.host.join()
	for k in plans.size():
		var a: PackedFloat32Array = y.host.take_floats(y.KIDS + 4 * SLOT * (base + k), 1 + AHEAD * y.PAD.size())
		y.lost += int(a[0] <= LOST)
		if a[0] < 1.5 * LOST and y.lost < 4:
			printerr("a copy of ", y.card.get("title", ""), " broke off at step ", y.step, " of life ", y.life, " (a method called on something already freed?)")
		out.append({"plan": plans[k], "value": a[0], "pads": a.slice(1)})
	return out


## One decision inside a copy.
func copy_step() -> void:
	var w: Dictionary = y.want()
	if i > 0:
		var worth := pow(0.985, i)
		value += worth * (120.0 * y.now.gain + 0.5 * y.now.treat - 12.0 * y.now.hurt - 25.0 * y.now.died)
		if w and w.what == name_was:
			value += worth * clampf((was - w.left) / y.top, -1.0, 1.0) * 1.6  # a door that opens shortens the way at once: that counts as a second of running
			so_far[3] += was - w.left
		so_far[4] += y.now.gain
		so_far[5] += y.now.hurt
		so_far[6] = maxf(so_far[6], float(y.now.died > 0 or y.ended == 1))
		so_far[7] += y.now.treat
		if is_instance_valid(y.me):
			for k in 3:
				so_far[k] = y.me.global_position[k] - from[k]
		if i % SEG == 0:
			after.append_array(so_far)
		if w and i % 4 == 0:
			value += 0.05 * _facing(w.next)
		value -= 0.01 * y.pad.slice(4).count(1.0)
	if w:
		was = w.left
		name_was = w.what
	var cam: Camera3D = y.get_viewport().get_camera_3d()
	var lost: bool = not is_finite(value) or cam and not cam.global_transform.is_finite() or is_instance_valid(y.me) and not y.me.global_transform.is_finite()
	if lost:  # a fault of the game: body or camera are nowhere any more
		value = LOST
		so_far = PackedFloat32Array([0, 0, 0, 0, 0, 0, 0, 0])
		after.fill(0.0)
	if i == AHEAD or y.ended or y.now.died > 0 or lost:
		if y.ended == 2:
			value += 30.0
		elif y.ended == 1:
			value -= 40.0
		pads.resize(AHEAD * y.PAD.size())
		while after.size() < AFTER * AHEAD / SEG:
			after.append_array(so_far)
		y.host.put_floats(y.KIDS + 4 * SLOT * slot, PackedFloat32Array([value]) + pads + after)
		y.host.leave(0)
		return
	y.now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
	var p := _press(w)
	pads.append_array(p)
	y.go(p)
	i += 1


## The buttons worth trying: those the game names, and those that end a talk while somebody speaks.
func _used() -> Array:
	var used: Array = y.card.get("buttons", {}).keys().filter(func(k): return k in y.PAD)
	if y.talk and y.talk.up:
		for i in y.yes:
			if not y.PAD[i] in used:
				used.append(y.PAD[i])
	return used


func _fresh(n: int, idea: PackedFloat32Array) -> Array:
	var used: Array = _used()
	var out := []
	if last.size() > 0:
		var a := last.duplicate()
		while a.size() < AHEAD * y.PAD.size():
			a.append_array(last.slice(-y.PAD.size()))
		out.append({"raw": a})
	for p in own:
		out.append({"raw": (late + p).slice(0, AHEAD * y.PAD.size()), "own": true})
	if own.is_empty() and idea.size() == y.PAD.size():  # what comes of it when the pupil goes on as it does now
		var a := late.duplicate()
		while a.size() < AHEAD * y.PAD.size():
			a.append_array(idea)
		out.append({"raw": a, "own": true})
	out.append(_one(used, 0.0, 0.0))  # straight on, nothing pressed
	for b in used:
		var c := _one(used, 0.0, 0.0)
		c.tap[0][b] = 1
		out.append(c)
	out.append(_one(used, 0.0, 0.0, 3))  # stand still
	if "a" in used:
		var c := _one(used, 0.0, 0.0)
		for s in c.tap.size():
			c.tap[s]["a"] = 2 if s % 2 == 0 else 0
		out.append(c)
	while out.size() < n:
		out.append(_one(used, chance.randf_range(0.2, 1.6), chance.randf_range(0.1, 0.6)))
	return out.slice(0, maxi(n, 4))


## A way of going on: per stretch how to steer (0 toward the next step, 1 toward the target itself, 2 one fixed way over the ground, 3 stand, 4 around the target, 5 away), the slant, how hard, what to tap or hold.
func _one(used: Array, wild: float, busy: float, steer := 0) -> Dictionary:
	var c := {"steer": [], "slant": [], "push": [], "tap": [], "look": []}
	var slant := chance.randfn(0, wild) if wild > 0 else 0.0
	for s in AHEAD / SEG:
		if wild > 0 and chance.randf() < 0.35:
			slant = chance.randfn(0, wild)
			steer = [0, 0, 0, 0, 1, 2, 3, 4, 5][chance.randi() % 9]
		c.steer.append(steer)
		c.slant.append(slant)
		c.push.append(1.0 if wild == 0 or chance.randf() < 0.8 else chance.randf_range(0.25, 0.8))
		c.look.append(0 if chance.randf() < 0.85 else chance.randi_range(1, 2))
		var t := {}
		for b in used:
			if busy > 0 and chance.randf() < busy / sqrt(used.size()):
				t[b] = chance.randi_range(1, 2)
		c.tap.append(t)
	return c


func _near_to(c: Dictionary) -> Dictionary:
	if c.has("raw") and chance.randf() < 0.4:
		return _one(_used(), chance.randf_range(0.1, 1.0), chance.randf_range(0.05, 0.4))
	if c.has("raw"):  # the same, but for a while the stick points elsewhere or one button is pressed otherwise
		var n: int = y.PAD.size()
		var a: PackedFloat32Array = c.raw.duplicate()
		var at: int = late.size() / n + SEG * chance.randi_range(0, AHEAD / SEG - 2)
		var used := _used()
		var by := chance.randfn(0, 0.6)
		var b: int = y.PAD.find(used[chance.randi() % used.size()]) if used and chance.randf() < 0.6 else -1
		var how := chance.randi_range(0, 2)
		for j in range(at, mini(AHEAD, at + SEG * chance.randi_range(1, 5))):
			var s := Vector2(a[j * n], a[j * n + 1]).rotated(by)
			a[j * n] = s.x
			a[j * n + 1] = s.y
			if b >= 0:
				a[j * n + b] = float(how == 2 or how == 1 and (j - at) % SEG == 0)
		return {"raw": a}
	var d: Dictionary = c.duplicate(true)
	for s in d.steer.size():
		if chance.randf() < 0.4:
			d.slant[s] += chance.randfn(0, 0.4)
		if chance.randf() < 0.12:
			d.steer[s] = [0, 1, 2, 3, 4, 5][chance.randi() % 6]
		if chance.randf() < 0.1:
			d.push[s] = [1.0, 0.6, 0.3][chance.randi() % 3]
		for b in _used():
			if chance.randf() < 0.12:
				d.tap[s][b] = chance.randi_range(0, 2)
	return d


func _press(w: Dictionary) -> PackedFloat32Array:
	var n: int = y.PAD.size()
	var j: int = i - late.size() / n  # the plan's own time begins where the choice is free
	if j < 0:
		return late.slice(i * n, (i + 1) * n)
	if plan.has("raw"):
		return plan.raw.slice(i * n, (i + 1) * n)
	var s := mini(j / SEG, plan.steer.size() - 1)
	var p := PackedFloat32Array()
	p.resize(n)
	if w and w.press:
		p[y.PAD.find(w.press)] = float(y.step % 2 == 0)
	for b in plan.tap[s]:
		var how: int = plan.tap[s][b]
		if how == 1 and j % SEG == 0 or how == 2:
			p[y.PAD.find(b)] = 1.0
	if not is_instance_valid(y.me) or not w:
		return p
	var to: Vector3 = (w.goal if plan.steer[s] in [1, 4, 5] else w.next) - y.me.global_position
	var a: float = atan2(to.x, to.z) + plan.slant[s] + (PI / 2 if plan.steer[s] == 4 else PI if plan.steer[s] == 5 else 0.0)
	if plan.steer[s] == 2:
		a = plan.slant[s] * 3.0
	var push: float = plan.push[s] if plan.steer[s] != 3 else 0.0
	if Vector2(to.x, to.z).length() < 0.15 and plan.steer[s] < 2:
		push = 0.0
	var cam: Camera3D = y.get_viewport().get_camera_3d()
	if cam == null:
		return p
	var f := -cam.global_basis.z
	var view := atan2(f.x, f.z)  # which way the picture looks over the ground
	if absf(f.y) > 0.97:
		view = atan2(cam.global_basis.y.x, cam.global_basis.y.z)
	if y.card.get("steer", "camera") == "tank":
		var g: Vector3 = -y.me.global_basis.z
		var off := wrapf(a - atan2(g.x, g.z), -PI, PI)
		p[0] = clampf(-off * 1.5, -1, 1)
		p[1] = push * (1.0 if absf(off) < 1.2 else 0.3)
	else:
		var off := wrapf(a - view, -PI, PI)
		p[0] = -sin(off) * push
		p[1] = cos(off) * push
	# look where one goes
	var eye: Vector3 = (w.goal if plan.look[s] == 1 or y.me.global_position.distance_to(w.goal) < 6.0 else w.next) - cam.global_position
	var turn := wrapf(atan2(eye.x, eye.z) - view, -PI, PI)
	if plan.look[s] < 2:
		p[2] = clampf(-turn * 1.3, -1, 1) if absf(turn) > 0.2 else 0.0
		var lift := asin(clampf(eye.normalized().y, -1, 1)) - asin(clampf(f.y, -1, 1))
		p[3] = clampf(lift * 1.3, -1, 1) if absf(lift) > 0.25 else 0.0
	return p


## 1 when the picture looks toward p, -1 when away from it.
func _facing(p: Vector3) -> float:
	var cam: Camera3D = y.get_viewport().get_camera_3d()
	if cam == null:
		return 0.0
	var d := p - cam.global_position
	return Vector2(d.x, d.z).normalized().dot(Vector2(-cam.global_basis.z.x, -cam.global_basis.z.z).normalized())
