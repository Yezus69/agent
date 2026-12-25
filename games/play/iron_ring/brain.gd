extends RefCounted
## What goes on in the head of an opponent. Each kind of fighter is one lesson. Every blow has a wind-up one can see; what is
## stronger than a guard glows red. All numbers follow Yard.hard.

var me: CharacterBody3D
var you: CharacterBody3D
var ring: Node3D
var kind := ""
var hard := 0.5
var todo := []  # blows still to come in this row
var pause := 1.2  # seconds until it may begin again
var clock := 0.0
var side := 1.0
var phase := 1
var slow := 1.0  # wind-ups times this
var calm := 1.0  # pauses times this
var after := 0.0  # open and out of breath
var turned := 0.0
var copies := []  # the twin: what you did, and when it is due
var charge := 0.0
var charge_way := Vector3.ZERO
var you_missed := false
var idle := 0.0
var row := 0  # hits taken one after the other
var loose := false
var _row_t := 0.0
var _had := 1.0


func _init(body: CharacterBody3D, man: CharacterBody3D, arena: Node3D, what: String, hard_: float) -> void:
	me = body
	you = man
	ring = arena
	kind = what
	hard = hard_
	slow = lerpf(1.4, 0.86, hard)
	calm = lerpf(1.5, 0.6, hard)
	side = 1.0 if Yard.r.randf() < 0.5 else -1.0
	you.fight.missed.connect(_on_miss)
	if kind == "twin":
		you.fight.began.connect(_on_blow)


func forget() -> void:
	if you.fight.missed.is_connected(_on_miss):
		you.fight.missed.disconnect(_on_miss)
	if you.fight.began.is_connected(_on_blow):
		you.fight.began.disconnect(_on_blow)


func _on_miss(_b: Dictionary) -> void:
	you_missed = true


func _on_blow(b: Dictionary) -> void:
	copies.append([clock + lerpf(0.95, 0.6, hard), b.duplicate()])


## A blow of its own. wind in seconds at middling strength.
func mv(play: String, at: float, wind: float, arc: float, reach: float, power: float, o := {}) -> Dictionary:
	var b := {"play": play, "at": at, "wind": wind * slow, "hit": 0.14, "rest": 0.4, "arc": arc, "reach": reach, "power": power, "push": 3.5, "lunge": 2.5, "tilt": 0.3, "track": 0.55}
	b.merge(o, true)
	return b


func step(d: float) -> void:
	clock += d
	pause -= d
	after = maxf(0.0, after - d)
	me.pad.go(Vector3.ZERO, 0.0)
	me.pad.hold("zl", false)
	if me.mode == "dead" or you.mode == "dead":
		return
	me.foe = you
	_row_t -= d
	if _row_t <= 0.0:
		row = 0
	if me.own_health < _had - 0.0005 and me.lying <= 0.0:
		row += 1
		_row_t = 1.7
	_had = me.own_health
	if row >= (3 if me.open_for <= 0.0 else 5):  # nobody lets himself be struck for ever: he tears himself loose
		row = 0
		me.safe = maxf(me.safe, 0.75)
		me.open_for = 0.0
		after = 0.0
		charge = 0.0
		loose = true
	if me.mode == "stun" or me.lying > 0.0:
		todo.clear()
		pause = maxf(pause, 0.15)
		charge = 0.0
		return
	if loose and not me.fight.now:
		loose = false
		todo.clear()
		var gap := you.global_position - me.global_position
		gap.y = 0.0
		if kind in ["wall", "headsman", "giant", "lord"] or not back_off(gap):
			me.fight.begin(mv("push", 0.3, 0.34, 130.0, 0.95, 0.4, {"push": 8.5, "lunge": 3.0, "rest": 0.4, "track": 0.7}))
			pause = 0.7 * calm
		else:
			pause = 0.45 * calm
		return
	if charge > 0.0:
		_charge(d)
		return
	if me.fight.now:
		return
	if after > 0.0:
		return
	var to := you.global_position - me.global_position
	to.y = 0.0
	var far := to.length()
	if todo:
		var b: Dictionary = todo.pop_front()
		if b.has("after"):
			after = b.after * lerpf(1.35, 0.8, hard)
			me.open_for = after
			pause = after + 0.3
			me.look.play("idle", 0.0)
			preload("res://kit/marks.gd").dizzy(me, me.s.tall + 0.15, after)
			return
		if b.has("charge"):
			charge = b.charge
			charge_way = to.normalized()
			return
		me.fight.begin(b)
		return
	call("_" + kind, d, to, far)
	you_missed = false


## Walk that way, but never over the edge.
func walk(way: Vector3, push := 1.0) -> void:
	way.y = 0.0
	if way.length() < 0.01:
		return
	way = way.normalized()
	if not ring.walled or push < 0.99:
		var ahead: float = ring.edge(me.global_position + way * 1.0)
		if ahead < 1.0 and ahead < ring.edge(me.global_position):
			way = (way + ring.to_middle(me.global_position) * 1.6).normalized()
	me.pad.go(way, push)


## Around the other one, at that distance.
func circle(to: Vector3, far: float, keep: float, push := 0.6) -> void:
	turned += 1.0 / 60.0
	if turned > 2.6 or ring.edge(me.global_position) < 1.1 and turned > 0.8:
		turned = 0.0
		side = -side if ring.edge(me.global_position) < 1.1 or Yard.r.randf() < 0.5 else side
	var way := to.normalized().cross(Vector3.UP) * side
	way += to.normalized() * clampf((far - keep) * 1.3, -1.4, 1.4)
	walk(way, push)


func back_off(to: Vector3) -> bool:  # a hop away, if there is room behind
	var way := -to.normalized()
	if ring.edge(me.global_position + way * 2.6) < 0.7:
		way = (way + to.normalized().cross(Vector3.UP) * side * 1.6).normalized()
		if ring.edge(me.global_position + way * 2.6) < 0.7:
			return false
	me.pad.go(way, 1.0)
	me.pad.tap("r")
	return true


# ---- the brawler: wild rows, then no breath left -----------------------------------------------------------------------------
func _brawler(_d: float, to: Vector3, far: float) -> void:
	if far > 1.9:
		if pause <= 0.0 and far > 2.4 and far < 5.0 and ring.sand and Yard.r.randf() < 0.012:
			pause = 1.2 * calm
			me.fight.begin(mv("throw", 0.35, 0.55, 60.0, 3.0, 0.0, {"do": "sand", "lunge": 0.0, "rest": 0.5}))
			return
		walk(to, 1.0 if pause <= 0.0 or far > 3.6 else 0.5)
		return
	if pause > 0.0:
		circle(to, far, 1.8, 0.5)
		return
	if Yard.r.randf() < 0.22:
		todo = [mv("push", 0.3, 0.62, 100.0, 1.0, 0.9, {"do": "grab", "lunge": 4.0, "rest": 0.7})]
		pause = 1.0 * calm
		return
	var n := 2 + int(hard > 0.3) + int(Yard.r.randf() < hard)
	for k in n:
		todo.append(mv("punch", 0.24, 0.5 if k == 0 else 0.34, 170.0, 1.05, 0.75, {"rest": 0.1, "lunge": 4.2, "push": 2.5, "track": 0.8}))
	todo.append(mv("punch", 0.24, 0.6, 190.0, 1.15, 1.25, {"rest": 0.3, "lunge": 5.0, "push": 7.5, "track": 0.7}))
	todo.append({"after": 1.9})


# ---- the fencer: waits for a mistake -------------------------------------------------------------------------------------------
func _fencer(_d: float, to: Vector3, far: float) -> void:
	var lunge := mv("attack2", 0.26, 0.5, 32.0, 1.95, 1.0, {"thrust": true, "lunge": 7.5, "rest": 0.62, "push": 3.5, "track": 0.62})
	if you_missed and far < 4.4:
		lunge.wind = 0.26 * slow
		pause = 1.2 * calm
		me.fight.begin(lunge)
		return
	if you.fight.now and far < 2.4 and you.fight.t < you.fight.now.wind and Yard.r.randf() < lerpf(0.03, 0.11, hard):
		me.pad.hold("zl", true)
		if pause < 0.12:
			pause = 0.12
			todo = [mv("attack1", 0.22, 0.3, 100.0, 1.2, 0.8, {"rest": 0.5, "track": 0.9})]
		return
	if pause <= 0.0 and far < 4.2:
		pause = 1.7 * calm
		if Yard.r.randf() < 0.3:  # only shows it
			var f := lunge.duplicate()
			f.merge({"wind": 0.3 * slow, "hit": 0.02, "rest": 0.15, "power": 0.0, "reach": 0.05, "lunge": 1.0, "push": 0.0}, true)
			me.fight.begin(f)
			pause = 0.4 * calm
			return
		me.fight.begin(lunge)
		return
	if far < 1.7 and Yard.r.randf() < 0.05 and back_off(to):
		return
	circle(to, far, 3.0, 0.6)


# ---- the shield wall -------------------------------------------------------------------------------------------------------------
func _wall(_d: float, to: Vector3, far: float) -> void:
	if pause <= 0.0 and far < 2.0:
		pause = 1.7 * calm
		if Yard.r.randf() < 0.5:
			me.fight.begin(mv("push", 0.3, 0.55, 110.0, 1.0, 0.55, {"push": 8.5, "lunge": 5.5, "rest": 0.65, "track": 0.5}))
		else:
			me.fight.begin(mv("attack1", 0.22, 0.62, 120.0, 1.15, 1.15, {"rest": 0.75, "push": 4.0, "track": 0.5}))
		return
	me.pad.hold("zl", true)
	if far > 1.5:
		walk(to, 0.62 if far < 4.0 else 0.9)
	else:
		circle(to, far, 1.5, 0.3)


# ---- the spear dancer ------------------------------------------------------------------------------------------------------------
func _spear(_d: float, to: Vector3, far: float) -> void:
	if far < 2.0:
		idle += 1.0 / 60.0
		if idle > 0.22 * calm:
			idle = 0.0
			if Yard.r.randf() < 0.55 and back_off(to):
				pause = maxf(pause, 0.25)
				return
			if pause <= 0.3:
				pause = 1.0 * calm
				me.fight.begin(mv("attack1", 0.22, 0.48, 230.0, 1.5, 0.7, {"push": 7.5, "lunge": 0.0, "rest": 0.5, "track": 0.4, "tilt": 0.1}))
				return
	if pause <= 0.0 and far < 4.1 and far > 1.6:
		pause = 1.25 * calm
		var t := mv("attack2", 0.24, 0.46, 26.0, 2.05, 0.95, {"thrust": true, "lunge": 3.6, "rest": 0.5, "push": 4.0, "track": 0.6})
		todo = [t]
		if Yard.r.randf() < 0.2 + 0.5 * hard:
			var u := t.duplicate()
			u.wind = 0.34 * slow
			todo[0].rest = 0.12
			todo.append(u)
		return
	circle(to, far, 3.3, 0.72)


# ---- the twin: does what you did -----------------------------------------------------------------------------------------------------
func _twin(d: float, to: Vector3, far: float) -> void:
	while copies and copies[0][0] < clock - 0.7:
		copies.pop_front()
	if copies and copies[0][0] <= clock:
		var b: Dictionary = copies.pop_front()[1]
		b.wind = maxf(b.wind * 1.5, 0.34) * slow
		b.lunge = maxf(b.lunge, 3.0) * (1.5 if far > 2.2 else 1.0)
		b.track = 0.6
		b.power = clampf(b.power, 0.6, 1.8) * 0.8
		b.erase("deed")
		idle = 0.0
		if far < 3.4:
			me.fight.begin(b)
		return
	idle += d
	if you.mode == "roll" and you.time < 0.05 and Yard.r.randf() < 0.6:
		me.pad.go(to.normalized().cross(Vector3.UP) * side, 1.0)
		me.pad.tap("r")
		return
	if idle > 2.4 * calm and far < 3.0:
		idle = 0.0
		for k in me.fight.blows.size():
			var b: Dictionary = me.fight.blows[k].duplicate()
			b.wind = maxf(b.wind * 1.5, 0.36) * slow
			b.track = 0.6
			b.power *= 0.75
			b.erase("deed")
			todo.append(b)
		return
	if far > 2.3:
		walk(to, 0.9 if far > 4.0 else 0.65)
	else:
		circle(to, far, 2.0, 0.5)


# ---- the champions -----------------------------------------------------------------------------------------------------------------------
## The headsman: slow and long; leaps and splits the floor. In the second part his blade burns.
func _headsman(_d: float, to: Vector3, far: float) -> void:
	if pause > 0.0 or far > 6.0:
		if far > 3.2:
			walk(to, 0.75 if phase == 1 else 1.0)
		else:
			circle(to, far, 2.8, 0.45)
		return
	pause = (1.35 if phase == 1 else 0.85) * calm
	var fire := phase == 2
	var luck := Yard.r.randf()
	if far > 3.3 or luck < 0.25:
		todo = [mv("attack3", 0.62, 0.95, 100.0, 1.6, 0.85, {"do": "wave", "wave": 5.0 + 1.5 * hard, "lunge": 7.0 if far > 3.0 else 2.0, "rest": 0.95, "track": 0.6, "fire": fire, "heavy": true})]
	elif luck < 0.62:
		todo = [mv("attack1", 0.22, 0.75, 215.0, 1.85, 1.15, {"push": 6.0, "lunge": 2.5, "rest": 0.25 if fire else 0.7, "track": 0.5, "tilt": 0.15})]
		if fire or Yard.r.randf() < hard:
			todo.append(mv("attack2", 0.24, 0.5, 215.0, 1.85, 1.0, {"push": 6.0, "lunge": 3.0, "rest": 0.8, "track": 0.5, "tilt": -0.15}))
	else:
		todo = [mv("heavy", 0.52, 0.9, 50.0, 1.95, 1.7, {"push": 8.0, "lunge": 4.0, "rest": 0.9, "track": 0.62, "heavy": true, "through": true, "tilt": 1.45})]


## The giant: a hammer that shakes the floor, and a run nobody stops but a pillar.
func _giant(_d: float, to: Vector3, far: float) -> void:
	if pause > 0.0:
		if far > 3.0:
			walk(to, 0.7)
		else:
			circle(to, far, 2.6, 0.4)
		return
	pause = (1.4 if phase == 1 else 0.9) * calm
	var luck := Yard.r.randf()
	if far > 3.6 and luck < 0.65:
		todo = [mv("push", 0.3, 0.8, 1.0, 0.05, 0.0, {"lunge": 0.0, "rest": 0.05, "track": 0.95, "do": "roar"}), {"charge": 1.25}]
	elif luck < 0.5 or far > 3.2:
		var n := 1 if phase == 1 else 3
		for k in n:
			todo.append(mv("heavy" if k % 2 == 0 else "attack3", 0.52 if k % 2 == 0 else 0.62, 0.9 if k == 0 else 0.62, 90.0, 1.5, 0.8, {"do": "wave", "wave": 5.5 + 1.5 * hard, "lunge": 2.5, "rest": 0.9 if k == n - 1 else 0.2, "track": 0.6, "heavy": true, "tilt": 1.45}))
	elif luck < 0.8:
		todo = [mv("attack1", 0.22, 0.72, 200.0, 1.6, 1.2, {"push": 8.0, "lunge": 2.5, "rest": 0.75, "track": 0.5, "tilt": 0.2, "heavy": true})]
	else:
		todo = [mv("push", 0.3, 0.7, 90.0, 1.1, 1.0, {"do": "grab", "lunge": 4.5, "rest": 0.8, "strong": 1.15})]


func _charge(d: float) -> void:
	charge -= d
	var was := me.global_position
	var to := you.global_position - was
	to.y = 0.0
	charge_way = charge_way.slerp(to.normalized(), clampf(lerpf(0.35, 1.0, hard) * d, 0, 1)).normalized() if charge_way.dot(to.normalized()) > 0.2 else charge_way
	me.face = atan2(-charge_way.x, -charge_way.z)
	me.foe = null
	me.pad.go(charge_way, 1.0)
	me.velocity = charge_way * lerpf(6.5, 8.5, hard)
	if to.length() < 1.25 and charge_way.dot(to.normalized()) > 0.3:
		you.take_hit(1.1 * me.s.power, me, "run over by " + me.name_, 9.5)
		charge = 0.0
		pause = 0.9 * calm
		return
	if me.is_on_wall() and me.get_wall_normal().dot(-charge_way) > 0.6:  # a pillar: his own skull rings
		charge = 0.0
		me.open_for = 2.2
		me._go("stun")
		me.time = -1.9
		me.velocity = -charge_way * 2.0
		me.look.shattered()
		Yard.did("lure")
		if Yard.game.get("cam"):
			Yard.game.cam.shake(0.5)
	elif not ring.walled and ring.edge(me.global_position + charge_way * 0.8) < 0.5:
		charge = 0.0
		pause = 0.8


## The blade lord: a good guard and quick rows. Then he throws the shield away.
func _lord(_d: float, to: Vector3, far: float) -> void:
	if phase == 1 and you.fight.now and far < 2.6 and you.fight.t < you.fight.now.wind and not you.fight.now.get("heavy", false) and Yard.r.randf() < lerpf(0.05, 0.16, hard):
		me.pad.hold("zl", true)
		pause = maxf(pause, 0.15)
		return
	if you_missed and far < 3.6 and Yard.r.randf() < 0.3 + 0.5 * hard:
		pause = 1.0 * calm
		me.fight.begin(mv("attack2", 0.24, 0.34, 40.0, 1.6, 1.0, {"thrust": true, "lunge": 7.0, "rest": 0.6, "track": 0.8}))
		return
	if pause > 0.0:
		if phase == 1 and far < 3.4 and fmod(clock, 2.0) < 1.1:
			me.pad.hold("zl", true)
		if far > 3.4:
			walk(to, 0.8)
		else:
			circle(to, far, 2.7, 0.6)
		return
	if far > 3.0:
		if phase == 2 and far < 6.0 and Yard.r.randf() < 0.5:
			pause = 1.0 * calm
			todo = [mv("attack3", 0.62, 0.7, 80.0, 1.35, 1.3, {"lunge": 9.0, "rest": 0.7, "track": 0.7, "push": 6.5, "tilt": 1.4, "heavy": true})]
			return
		walk(to, 1.0)
		return
	pause = (1.3 if phase == 1 else 0.75) * calm
	var n := (2 if hard < 0.4 else 3) if phase == 1 else (3 if hard < 0.4 else 5)
	for k in n:
		var a := k % 2 == 0
		todo.append(mv("attack1" if a else "attack2", 0.22 if a else 0.24, 0.52 if k == 0 else 0.3, 130.0, 1.2, 0.7, {"rest": 0.08, "lunge": 4.0, "track": 0.75, "tilt": 0.45 if a else -0.35}))
	todo.append(mv("heavy", 0.52, 0.55, 90.0, 1.3, 1.25, {"rest": 0.95, "lunge": 4.5, "track": 0.6, "push": 6.0, "tilt": 1.35}))
