extends "res://kit/hero.gd"
## RIVALS: other players. A rival has exactly the body of the player (kit/hero.gd, every setting there) and presses its own gamepad: it can do
## nothing the player could not do. It wants the same things first: it races, loots, hunts, hides, plays ball and tag, helps its side.
##
##     const Rival := preload("res://kit/rival.gd")
##     var ann := Rival.new("shooter", {"model": "ninja", "title": "Ann", "nature": "greedy", "side": "ann", "lives": 1,
##         "jobs": {"loot": {"from": func(): return guns_on_the_ground}, "hunt": {}, "zone": {"at": func(): return [middle, radius]}}})
##     ann.position = start
##     add_child(ann)                    # tells Yard.thing by itself
##     ann.took.connect(func(who, what): what.queue_free(); who.wear("gun"))
##
## JOBS    what it may do; ten times a second it does what matters most to somebody of its nature. Give any number of them:
##     race   {"path": [places in order], "laps": 1}        runs through them; READ ann.leg, ann.lap, ann.run_so_far(); signal finished(rival)
##     loot   {"from": func() -> Array of things}           fetches the nearest good one; signal took(rival, thing) when it stands at it: what then
##                                                          happens is yours. A thing may carry set_meta("worth", 2.0). Two rivals want the same one? Who is first.
##     hunt   {"sight": 30.0}                               fights everybody of another side with its weapon: closes in, strikes, steps back, rolls out
##                                                          of blows it sees coming, keeps its distance and strafes with a gun or a bow
##     hide   {"from": func() -> Array of seekers}          goes where they cannot see it (Yard.spots, corners) and holds still
##     tag    {"it": func() -> Node3D}                      is it "it", it runs after the nearest; else it runs away; signal touched(rival, who)
##     ball   {"ball": node, "goal": place}                 gets behind the ball and drives it to the goal (b kicks, if the body has a blow)
##     zone   {"at": func() -> [middle, radius]}            never stays outside for long
##     follow {"who": node}     stay {"at": place}
## NATURE  "steady" "careful" "greedy" "wild": how much it likes to fight and to loot, and how little health makes it run away. See NATURES; or your own row.
## SKILL   follows Yard.hard ("skill": 0.8 for one alone): how fast it reacts, how well it aims, how much of its speed it uses, how often it dozes.
## SIDES   "side": "red": friends neither fight nor hurt each other. The player is "me": a rival with that side is a team-mate.
## LIVES   "lives": 1: dead is dead (signal out(rival)); 0: it comes back at its checkpoint.
## WAYS    straight if that is free, else along Yard.spot and Yard.road, else along the wall; it jumps over gaps and low walls by itself.
## WANTS   ann.want() is "go and beat it" with the metres left.
## NOT TRIED YET   roads to climb or drop along, more than one lap, "worth", more than six of them at once.

signal took(rival, thing: Node3D)
signal finished(rival)
signal touched(rival, who: Node3D)
signal out(rival)

const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")
const NATURES := {  # how much it likes to fight, to loot, below which health it runs, how close it dares
	"steady": {"fight": 1.0, "greed": 1.0, "brave": 0.3, "close": 1.0},
	"careful": {"fight": 0.55, "greed": 0.9, "brave": 0.55, "close": 1.5},
	"greedy": {"fight": 0.7, "greed": 1.7, "brave": 0.35, "close": 1.0},
	"wild": {"fight": 1.7, "greed": 0.5, "brave": 0.0, "close": 0.7},
}
const MINE := ["title", "nature", "side", "skill", "jobs"]

var title := "Rival"
var nature: Dictionary = NATURES.steady
var skill := -1.0
var jobs := {}
var job := ""  ## what it does now
var target: Node3D  ## whom it fights
var leg := 0
var lap := 0
var done := false  ## the race is run
var dead := false
var wide := 0.32
var hearts: float:  ## its health in hearts, as foe.gd counts them
	get:
		return own_health * 4.0
var hearts_max := 4.0

var _r_side_ := "rival"
var _r_clock := 0
var _r_shift := 0
var _r_goal := Vector3.ZERO
var _r_push := 1.0
var _r_route := []
var _r_route_at := -999
var _r_route_to := Vector3.INF
var _r_turn := 1.0
var _r_was := Vector3.ZERO
var _r_stuck := 0.0
var _r_doze := 0.0
var _r_react := 0.0
var _r_swing := 0.0
var _r_miss := Vector3.ZERO
var _r_strafe := 1.0
var _r_hold_jump := 0.0
var _r_hide_at := Vector3.INF
var _r_seen := {}  # who was seen when, in ticks
var _r_eye := PhysicsRayQueryParameters3D.new()
var _r_touch_wait := 0.0
var _r_sign: Label3D
static var _r_count := 0
static var _r_life := -1


func _init(preset := "platformer", changes := {}) -> void:
	var rest := changes.duplicate()
	for k in MINE:
		if changes.has(k):
			match k:
				"nature":
					nature = changes[k] if changes[k] is Dictionary else NATURES[changes[k]]
				"side":
					_r_side_ = changes[k]
				_:
					set(k, changes[k])
			rest.erase(k)
	rest.rival = true
	super(preset, rest)
	name = title.validate_node_name()


func _ready() -> void:
	super()
	side = _r_side_
	if side == "me":
		add_to_group("mild")
	wide = s.wide
	if _r_life != Yard.life:  # counted anew in every life, so that it always goes the same way
		_r_life = Yard.life
		_r_count = 0
	_r_count += 1
	_r_shift = _r_count * 5
	_r_turn = 1.0 if randf() < 0.5 else -1.0
	_r_was = global_position
	_r_goal = global_position
	_r_eye.collision_mask = 9
	Yard.thing(self, "rival", {"hurts": side != "me", "good": side == "me", "size": Vector3(2 * wide, tall, 2 * wide)})
	died.connect(func(_why):
		dead = s.lives > 0 and deaths >= s.lives
		target = null
		if dead:
			remove_from_group("fighter")
			Yard.forget(self)
			out.emit(self))
	if Marks.seen:
		_r_sign = Label3D.new()
		_r_sign.text = title
		_r_sign.font_size = 44
		_r_sign.outline_size = 12
		_r_sign.pixel_size = 0.006
		_r_sign.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		_r_sign.modulate = Color(0.6, 1.0, 0.65) if side == "me" else Color(1.0, 0.75, 0.6)
		_r_sign.position.y = tall + 0.35
		add_child(_r_sign)


func level() -> float:
	return skill if skill >= 0.0 else Yard.hard


## Friends do not hurt each other, however close together they fight.
func take_hit(share: float, from = null, why := "", push := 4.0) -> bool:
	if from is Node3D and from != self and Shots.camp(from) == side:
		return false
	return super(share, from, why, push)


func _physics_process(d: float) -> void:
	_r_clock += 1
	if mode == "dead" and not dead and time > s.dead + 1.0:
		come_back()
	if mode != "dead" and mode != "off":
		if (_r_clock + _r_shift) % 6 == 0:
			_r_think()
		_r_walk(d)
	super(d)


# ---- what matters most now, ten times a second ---------------------------------------------------------------------------------
func _r_think() -> void:
	var l := level()
	if _r_doze > 0.0:  # nobody is awake all the time
		_r_doze -= 0.1
	elif randf() < 0.012 * (1.2 - l) and job != "hunt":
		_r_doze = randf_range(0.2, 0.7) * (1.3 - l)
	var near := _r_nearest_enemy()
	var urge := {}
	for j in jobs:
		var q: Dictionary = jobs[j]
		match j:
			"race":
				urge[j] = 0.0 if done else 1.0
			"loot":
				var thing := _r_best_loot(q)
				urge[j] = nature.greed * clampf(1.4 - _r_far(thing.global_position) / 45.0, 0.2, 1.3) if thing else 0.0
				q.now = thing
			"hunt":
				if near and armed():
					urge[j] = nature.fight * clampf(1.4 - _r_far(near.global_position) / q.get("sight", 30.0), 0.0, 1.4) + (0.3 if _r_weaker(near) else 0.0)
			"hide":
				urge[j] = 1.2 if _r_seekers(q).any(func(w): return _r_far(w.global_position) < 22.0) else 0.35
			"tag":
				urge[j] = 1.5
			"ball":
				urge[j] = 1.2
			"zone":
				var z: Array = q.at.call()
				var off: float = Vector2(global_position.x - z[0].x, global_position.z - z[0].z).length() - z[1]
				urge[j] = 4.0 if off > -1.0 else 2.0 if off > -4.0 and job == "zone" else 0.0
			"follow":
				urge[j] = 0.5 if is_instance_valid(q.who) and _r_far(q.who.global_position) > 4.0 else 0.0
			"stay":
				urge[j] = 0.3
	if near and nature.brave > 0.0 and health < nature.brave and _r_far(near.global_position) < 14.0:
		urge.flee = 3.0
	var best := ""
	for j in urge:
		if urge[j] > 0.0 and (best == "" or urge[j] + (0.25 if j == job else 0.0) > urge[best] + (0.25 if best == job else 0.0)):
			best = j
	job = best
	if job != "hunt":
		target = null
		pad.hold("zl", false)
		pad.hold("zr", false)
		pad.aim = null
	_r_push = lerpf(0.82, 1.0, l)
	pad.hold(s.buttons.sprint, s.sprint > 0.0 and job in ["race", "flee", "tag", "zone"] and wind > 0.3)
	match job:
		"race": _r_race(jobs.race)
		"loot": _r_loot(jobs.loot)
		"hunt": _r_hunt(near)
		"hide": _r_hide(jobs.hide)
		"tag": _r_tag(jobs.tag)
		"ball": _r_ball(jobs.ball)
		"zone": _r_goal = jobs.zone.at.call()[0]
		"follow": _r_goal = jobs.follow.who.global_position
		"stay": _r_goal = jobs.stay.at
		"flee": _r_flee(near)
		_: _r_goal = global_position
	if _r_doze > 0.0:
		_r_goal = global_position
	_r_steer()


func armed() -> bool:
	return s.weapon != "" or s.shoot != ""


func _r_far(p: Vector3) -> float:
	return global_position.distance_to(p)


func _r_alive(n) -> bool:
	return is_instance_valid(n) and n.is_inside_tree() and n.get("dead") != true and n.get("mode") != "dead"


func _r_nearest_enemy() -> Node3D:
	var best: Node3D = null
	var least := 1e9
	for w in Shots.against(get_tree(), side):
		if w == self or not _r_alive(w):
			continue
		var c := _r_far(w.global_position)
		if c > 45.0:
			continue
		var seen := c < 7.0 or _r_sees(w)
		if seen:
			_r_seen[w.get_instance_id()] = _r_clock
		elif _r_clock - _r_seen.get(w.get_instance_id(), -9999) > 240:
			continue
		c += 6.0 * float(not seen) - 4.0 * float(w == target) + 2.0 * (Yard.health if w == Yard.me else float(w.get("own_health")) if "own_health" in w else 0.5)
		if c < least:
			least = c
			best = w
	return best


func _r_sees(w: Node3D) -> bool:
	_r_eye.from = global_position + Vector3(0, 0.85 * tall, 0)
	_r_eye.to = w.global_position + Vector3(0, 0.7 * Shots.height(w), 0)
	return get_world_3d().direct_space_state.intersect_ray(_r_eye).is_empty()


func _r_weaker(w: Node3D) -> bool:
	return (Yard.health if w == Yard.me else float(w.get("own_health")) if "own_health" in w else 0.5) < health - 0.2


# ---- the jobs ---------------------------------------------------------------------------------------------------------------------------
func _r_race(q: Dictionary) -> void:
	var at := _r_place(q.path[leg])
	var flat := Vector2(at.x - global_position.x, at.z - global_position.z).length()
	if flat < q.get("near", 2.0) and absf(at.y - global_position.y) < 3.0:
		leg += 1
		if leg >= q.path.size():
			leg = 0
			lap += 1
			if lap >= q.get("laps", 1):
				done = true
				finished.emit(self)
				return
		at = _r_place(q.path[leg])
	# cut the corner a little: look at the next gate already when this one is near
	var next := _r_place(q.path[(leg + 1) % q.path.size()])
	_r_goal = at.lerp(next, clampf(0.35 - flat / 30.0, 0.0, 0.3) * level())


## Metres it has run in the race, to see who is ahead.
func run_so_far() -> float:
	if not jobs.has("race"):
		return 0.0
	return way_done(jobs.race.path, leg, lap, global_position)


## The same for anybody: gates passed in this lap, laps done, where it is.
static func way_done(path: Array, leg_: int, lap_: int, at: Vector3) -> float:
	var all := 0.0
	var until := 0.0
	for i in path.size():
		var a := _r_place(path[(i - 1 + path.size()) % path.size()])
		var b := _r_place(path[i])
		all += a.distance_to(b)
		if i <= leg_:
			until += a.distance_to(b)
	return lap_ * all + until - at.distance_to(_r_place(path[mini(leg_, path.size() - 1)]))


static func _r_place(p) -> Vector3:
	return Yard.spots[p].pos if p is String else p.global_position if p is Node3D else p


func _r_best_loot(q: Dictionary) -> Node3D:
	var best: Node3D = null
	var most := -1e9
	for t in q.from.call():
		if not is_instance_valid(t) or not t.is_inside_tree():
			continue
		var v: float = 12.0 * float(t.get_meta("worth", 1.0)) - _r_far(t.global_position) + (5.0 if t == q.get("now") else 0.0)
		if v > most:
			most = v
			best = t
	return best


func _r_loot(q: Dictionary) -> void:
	_r_goal = q.now.global_position
	var to := _r_goal - global_position
	if Vector2(to.x, to.z).length() < q.get("near", 1.0) and absf(to.y) < 1.6:
		took.emit(self, q.now)


func _r_hunt(who: Node3D) -> void:
	target = who
	var l := level()
	var to := who.global_position - global_position
	var far := Vector2(to.x, to.z).length()
	var f := Vector3(to.x, 0, to.z).normalized()
	var across := f.rotated(Vector3.UP, 1.4 * _r_strafe)
	_r_swing -= 0.1
	if randf() < 0.05:
		_r_strafe = -_r_strafe
	if s.shoot != "":
		var sees := _r_sees(who)
		if randf() < 0.3:
			_r_miss = Vector3(randf_range(-1, 1), randf_range(-0.6, 0.6), randf_range(-1, 1)) * lerpf(1.5, 0.25, l) * clampf(far / 12.0, 0.4, 2.0)
		var lead: Vector3 = (who.velocity if "velocity" in who else Vector3.ZERO) * far / s.shot_speed * l if s.shoot == "bow" else Vector3.ZERO
		pad.aim = who.global_position + Vector3(0, 0.55 * Shots.height(who), 0) + _r_miss + lead
		pad.hold("zl", far > 9.0 and sees)
		_r_react = _r_react + 0.1 if sees else 0.0
		var on: bool = sees and far < s.range and _r_react > lerpf(0.9, 0.2, l) and fmod(_r_clock / 60.0 + _r_shift, 1.6) < lerpf(0.5, 1.1, l)
		pad.hold("zr", on)
		var good: float = 9.0 * nature.close
		if not sees or far > good + 5.0:
			_r_goal = who.global_position
		elif far < good - 3.0:
			_r_goal = global_position - f * 4.0 + across * 2.0
		else:
			_r_goal = global_position + across * 3.0
			_r_push *= 0.7
		if randf() < 0.02 + 0.03 * l and sees:
			_r_jump_now(0.2)
		return
	pad.aim = who.global_position + Vector3(0, 0.9, 0)
	var reach: float = s.reach + 0.25 + (float(who.get("wide")) if "wide" in who else 0.3)
	# a blow is coming: out of the way, or the shield up
	var blow := _r_blow_coming(who)
	pad.hold(s.buttons.block, s.block and blow and far < 3.5 and int(_r_clock / 90.0 + _r_shift) % 2 == 0)
	if blow and far < reach + 1.6 and randf() < lerpf(0.12, 0.6, l):
		if s.roll > 0.0 and pad._taps.is_empty():
			_r_goal = global_position + across * 4.0
			pad.go(across, 1.0)
			pad.tap(s.buttons.dodge)
			_r_swing = 0.35
		else:
			_r_goal = global_position - f * 3.0
		return
	if _r_swing > 0.0:  # between two rows of blows it keeps out of reach and goes round
		_r_goal = global_position + (across * 2.0 + f * clampf(far - (reach + 1.2) * nature.close, -1.5, 1.5) * 2.0)
		_r_push *= 0.65
		return
	_r_goal = who.global_position - f * 0.6 * reach
	if far < reach:
		pad.go(f, 0.4)
		pad.tap(s.buttons.heavy if s.weapon == "sword" and randf() < 0.12 else s.buttons.strike)
		if randf() < lerpf(0.55, 0.28, l) / maxf(nature.fight, 0.5):
			_r_swing = randf_range(0.5, 1.3) * lerpf(1.6, 0.7, l) * nature.close


func _r_blow_coming(who: Node3D) -> bool:
	if who.get("mode") == "wind":
		return true
	var f = who.get("fight")
	return f != null and f.now is Dictionary and not f.now.is_empty() and f.t < f.now.wind + f.now.hit


func _r_flee(from: Node3D) -> void:
	var off := global_position - from.global_position
	off = Vector3(off.x, 0, off.z).normalized()
	_r_goal = _r_refuge([from], off)


func _r_seekers(q: Dictionary) -> Array:
	return (q.from.call() if q.has("from") else Shots.against(get_tree(), side)).filter(func(w): return w != self and _r_alive(w))


func _r_hide(q: Dictionary) -> void:
	var them := _r_seekers(q)
	if _r_hide_at == Vector3.INF or (_r_clock + _r_shift) % 60 == 0 and them.any(func(w): return _r_sees(w) and _r_far(w.global_position) < 18.0):
		_r_hide_at = _r_refuge(them, Vector3.ZERO)
	_r_goal = _r_hide_at


## A place they cannot see, not past them, not too far.
func _r_refuge(them: Array, off: Vector3) -> Vector3:
	var best := global_position + off * 6.0
	var most := -1e9
	var some := []
	for k in Yard.spots:
		some.append(Yard.spots[k].pos)
	for i in 8:
		some.append(global_position + Vector3(cos(i * PI / 4), 0, sin(i * PI / 4)) * 9.0)
	for p: Vector3 in some:
		var c := -0.35 * _r_far(p) + (4.0 * (p - global_position).normalized().dot(off) if off != Vector3.ZERO else 0.0)
		if _r_far(p) > 40.0 or i_blocked(p):
			continue
		for w in them:
			c += minf(p.distance_to(w.global_position), 25.0) * 0.6
			_r_eye.from = w.global_position + Vector3(0, 1.5, 0)
			_r_eye.to = p + Vector3(0, 1.0, 0)
			if get_world_3d().direct_space_state.intersect_ray(_r_eye):
				c += 9.0
		if c > most:
			most = c
			best = p
	return best


func i_blocked(p: Vector3) -> bool:  # inside a wall or over nothing
	_r_eye.from = p + Vector3(0, 1.0, 0)
	_r_eye.to = p - Vector3(0, 1.5, 0)
	return get_world_3d().direct_space_state.intersect_ray(_r_eye).is_empty()


func _r_tag(q: Dictionary) -> void:
	var it: Node3D = q.it.call()
	if it == self:
		var best: Node3D = null
		for w in _r_seekers({}):
			if best == null or _r_far(w.global_position) < _r_far(best.global_position):
				best = w
		if best:
			var v: Vector3 = best.velocity if "velocity" in best else Vector3.ZERO
			_r_goal = best.global_position + v * clampf(_r_far(best.global_position) / 8.0, 0.0, 0.8) * level()
			_r_touch_wait -= 0.1
			if _r_far(best.global_position) < 1.2 and _r_touch_wait <= 0.0:
				_r_touch_wait = 1.0
				touched.emit(self, best)
	elif is_instance_valid(it):
		var far := _r_far(it.global_position)
		if far < 13.0 or _r_hide_at == Vector3.INF or _r_far(_r_hide_at) < 1.5:
			if (_r_clock + _r_shift) % 30 == 0 or _r_hide_at == Vector3.INF or _r_far(_r_hide_at) < 1.5:
				_r_hide_at = _r_refuge([it], (global_position - it.global_position).normalized() * Vector3(1, 0, 1))
			_r_goal = _r_hide_at
		else:
			_r_goal = global_position


func _r_ball(q: Dictionary) -> void:
	if not is_instance_valid(q.ball):
		return
	var b: Vector3 = q.ball.global_position
	var v: Vector3 = q.ball.linear_velocity if "linear_velocity" in q.ball else Vector3.ZERO
	b += v * clampf(_r_far(b) / 7.0, 0.0, 0.7) * level()
	var g := _r_place(q.goal)
	var on: Vector3 = ((g - b) * Vector3(1, 0, 1)).normalized()
	var me := (global_position - b) * Vector3(1, 0, 1)
	var behind := me.normalized().dot(-on)
	if behind > 0.75:  # behind it: drive it on, kick when it is near
		_r_goal = b + on * 1.5
		if me.length() < 1.3 and s.weapon and randf() < 0.3 + 0.4 * level():
			pad.go(on, 1.0)
			pad.tap(s.buttons.strike)
	else:  # around it first
		var aside := on.cross(Vector3.UP) * (1.0 if me.dot(on.cross(Vector3.UP)) > 0.0 else -1.0)
		_r_goal = b - on * 1.4 + aside * (1.3 if behind < 0.0 else 0.0)


# ---- its legs ---------------------------------------------------------------------------------------------------------------------------------
func _r_steer() -> void:
	var to := _r_goal - global_position
	var flat := Vector3(to.x, 0, to.z)
	if flat.length() < 0.35 and absf(to.y) < 1.0:
		pad.go(Vector3.ZERO, 0.0)
		_r_stuck = 0.0
		return
	var next := _r_goal
	if flat.length() > 2.0 and not _r_clear_way(_r_goal):
		if _r_clock - _r_route_at > 60 or _r_route_to.distance_to(_r_goal) > 3.0:
			_r_route_at = _r_clock
			_r_route_to = _r_goal
			_r_route = _r_find_route(global_position, _r_goal)
		while _r_route.size() > 1 and (_r_flat_far(_r_route[0]) < 0.9 or _r_clear_way(_r_route[1])) and absf(_r_route[0].y - global_position.y) < 1.5:
			_r_route.pop_front()
		if _r_route:
			next = _r_route[0]
			if _r_flat_far(next) < 0.7 and absf(next.y - global_position.y) < 1.2:
				_r_route.pop_front()
				next = _r_route[0] if _r_route else _r_goal
	else:
		_r_route = []
	var way := next - global_position
	way = Vector3(way.x, 0, way.z).normalized()
	way = _r_around(way, minf(1.8, _r_flat_far(next)), next)
	if global_position.distance_to(_r_was) > 0.4:
		_r_was = global_position
		_r_stuck = 0.0
	else:
		_r_stuck += 0.1
		if _r_stuck > 0.9:
			_r_stuck = 0.2
			_r_turn = -_r_turn
			_r_route_at = -999
			_r_jump_now(0.3)
			way = way.rotated(Vector3.UP, 0.9 * _r_turn)
	pad.go(way, _r_push if flat.length() > 1.2 else minf(_r_push, 0.6))


func _r_flat_far(p: Vector3) -> float:
	return Vector2(p.x - global_position.x, p.z - global_position.z).length()


func _r_hit(from: Vector3, to: Vector3) -> Dictionary:
	_r_eye.from = from
	_r_eye.to = to
	return get_world_3d().direct_space_state.intersect_ray(_r_eye)


## Nothing between here and there at knee and chest, and ground all the way.
func _r_clear_way(p: Vector3) -> bool:
	return _r_open(global_position, p)


func _r_open(a: Vector3, p: Vector3) -> bool:
	if absf(p.y - a.y) > 1.2 or _r_hit(a + Vector3(0, 0.45, 0), p + Vector3(0, 0.45, 0)) or _r_hit(a + Vector3(0, 1.2, 0), p + Vector3(0, 1.2, 0)):
		return false
	for k: float in [0.25, 0.5, 0.75]:
		var q := a.lerp(p, k) + Vector3(0, 0.5, 0)
		if _r_hit(q, q - Vector3(0, 1.8, 0)).is_empty():
			return false
	return true


## Around what stands in the way, over what is low, across a gap that is narrow enough.
func _r_around(way: Vector3, far: float, next: Vector3) -> Vector3:
	if mode != "ground":
		return way
	for a: float in [0.0, 0.6 * _r_turn, -0.6 * _r_turn, 1.2 * _r_turn, -1.2 * _r_turn, 1.9 * _r_turn]:
		var w := way.rotated(Vector3.UP, a)
		var wall := _r_hit(global_position + Vector3(0, 0.4, 0), global_position + Vector3(0, 0.4, 0) + w * (far + wide))
		if wall and wall.normal.y < 0.6:
			if a == 0.0 and s.jump > 0.0 and _r_hit(global_position + Vector3(0, s.jump * 0.95, 0), global_position + Vector3(0, s.jump * 0.95, 0) + w * (far + wide)).is_empty():
				if wall.position.distance_to(global_position) < 1.3:
					_r_jump_now(0.35)
				return w
			continue
		var edge := global_position + w * (0.7 + velocity.length() * 0.08) + Vector3(0, 0.6, 0)
		if _r_hit(edge, edge - Vector3(0, 2.0, 0)).is_empty():
			if a == 0.0 and s.jump > 0.0:
				var gap: float = leap(clampf(next.y - global_position.y, -4.0, 4.0))
				for k: float in [0.5, 0.75, 1.0]:
					var land: Vector3 = global_position + w * gap * k + Vector3(0, 2.2, 0)
					var g := _r_hit(land, land - Vector3(0, 5.0, 0))
					if g and g.normal.y > 0.6:
						_r_jump_now(0.4)
						return w
				if next.y < global_position.y - 1.5:  # down is where it wants to go
					return w
			continue
		return w
	return way * 0.01


func _r_jump_now(hold_: float) -> void:
	if mode == "ground" and _r_hold_jump <= 0.0:
		_r_hold_jump = hold_


func _r_walk(d: float) -> void:
	if _r_hold_jump > 0.0:
		pad.hold(s.buttons.jump, true)
		_r_hold_jump -= d
		if _r_hold_jump <= 0.0:
			pad.hold(s.buttons.jump, false)
			_r_hold_jump = 0.0


## The nearest spot of the game that one can walk to from there: the nearest of all may be behind a wall.
func _r_spot_by(p: Vector3) -> String:
	var all := Yard.spots.keys()
	all.sort_custom(func(a, b): return Yard.spots[a].pos.distance_squared_to(p) < Yard.spots[b].pos.distance_squared_to(p))
	for k: String in all.slice(0, 10):
		if _r_open(p, Yard.spots[k].pos):
			return k
	return ""


func _r_find_route(from: Vector3, to: Vector3) -> Array:
	if Yard.spots.is_empty():
		return []
	var can_ := ["walk", "door", "drop"] + (["jump"] if s.jump > 0.0 else []) + (["climb"] if s.climb > 0.0 else [])
	var a := _r_spot_by(from)
	var b := _r_spot_by(to)
	if a == "" or b == "":
		return []
	var cost := {a: 0.0}
	var back := {}
	var open := [a]
	while open:
		var k: String = open[0]
		for o in open:
			if cost[o] < cost[k]:
				k = o
		open.erase(k)
		if k == b:
			break
		for e in Yard.spots[k].roads:
			if e.how not in can_ or e.open.is_valid() and not e.open.call():
				continue
			var c: float = cost[k] + Yard.spots[k].pos.distance_to(Yard.spots[e.to].pos)
			if c < cost.get(e.to, 1e9):
				cost[e.to] = c
				back[e.to] = k
				if e.to not in open:
					open.append(e.to)
	if not cost.has(b):
		return []
	var out_ := [to]
	while back.has(b):
		out_.push_front(Yard.spots[b].pos)
		b = back[b]
	out_.push_front(Yard.spots[b].pos)
	return out_


# ---- for wants() -----------------------------------------------------------------------------------------------------------------------------
func want(reach := 1.7, per_heart := 4.0) -> Dictionary:
	return {"what": "beat %s" % title, "verb": "beat", "at": self, "radius": reach, "far": func(): return left(reach, per_heart)}


func left(reach := 1.7, per_heart := 4.0) -> float:
	if dead or not is_instance_valid(Yard.me):
		return 0.0
	return maxf(0.0, Yard.me.global_position.distance_to(global_position) - reach) + per_heart * hearts
