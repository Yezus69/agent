extends RefCounted
## Blows, shield, lock-on, aiming and shooting of a body made with hero.gd (hero.fight). Set through the hero's settings:
##     "weapon" "power" "reach" "heavy" "charge"    "block" "parry" "shield"    "shoot" "shot" "shot_speed" "rate" "clip" "reload" "range"    "lock"
##     "holds": {"right": "golden sword", "left": "shield square"}    what is seen in the hands, words for the library
## A light blow follows the last one while the button keeps coming (three make a row, the third is the strongest). Keep the strike button
## down after a blow for "charge" seconds and let go: a blow all around. "bow": hold shoot to draw, let go to loose, a full draw flies
## fast and hurts most. "gun": hold to fire, "clip" rounds, then it reloads by itself or with the reload button. "throw": one stone a press.
## Any other word for "shoot" is a kind of shots.gd: "fireball" "magic" "ice" "bomb" "rock" ..., one a press, at most one each "rate" seconds.
## A blow has a wind-up (seen, harmless), a short time in which it hits everything in reach and in front once, and a rest in which one is open.
## Change them: hero.fight.blows = hero.fight.BLOWS.sword.duplicate(true), then for example hero.fight.blows[0].wind = 0.3
## READ  hero.fight.now (the blow being made, {} if none)  .aiming  .blocking  .draw (0-1)  .charging (0-1)  .rounds  .reloading (seconds left)

const Shot := preload("res://kit/hero_shot.gd")
const Shots := preload("res://kit/shots.gd")
const BLOWS := {
	"sword": [
		{"play": "attack1", "wind": 0.15, "hit": 0.12, "rest": 0.24, "arc": 130.0, "reach": 1.0, "power": 1.0, "push": 2.5, "lunge": 2.4},
		{"play": "attack2", "wind": 0.13, "hit": 0.12, "rest": 0.24, "arc": 150.0, "reach": 1.0, "power": 1.0, "push": 2.5, "lunge": 2.4},
		{"play": "attack3", "wind": 0.24, "hit": 0.14, "rest": 0.36, "arc": 110.0, "reach": 1.2, "power": 1.6, "push": 6.0, "lunge": 4.0}],
	"fists": [
		{"play": "punch1", "wind": 0.09, "hit": 0.1, "rest": 0.16, "arc": 90.0, "reach": 0.8, "power": 1.0, "push": 2.0, "lunge": 3.0},
		{"play": "punch2", "wind": 0.09, "hit": 0.1, "rest": 0.16, "arc": 90.0, "reach": 0.8, "power": 1.0, "push": 2.0, "lunge": 3.0},
		{"play": "kick", "wind": 0.18, "hit": 0.14, "rest": 0.3, "arc": 120.0, "reach": 1.0, "power": 1.8, "push": 7.0, "lunge": 4.5}],
	"bite": [{"play": "attack1", "wind": 0.16, "hit": 0.14, "rest": 0.26, "arc": 100.0, "reach": 0.9, "power": 1.0, "push": 3.0, "lunge": 5.0}],
}
const HEAVY := {"play": "heavy", "wind": 0.42, "hit": 0.14, "rest": 0.42, "arc": 120.0, "reach": 1.25, "power": 0.0, "push": 8.0, "lunge": 3.2}
const ROUND := {"play": "spin", "wind": 0.12, "hit": 0.26, "rest": 0.34, "arc": 360.0, "reach": 1.3, "power": 0.0, "push": 7.0, "lunge": 0.0}

var h: CharacterBody3D
var blows := []
var now := {}
var t := 0.0
var toward := Vector3.ZERO  # where the blow goes
var _mark: Node3D  # whom it is meant for
var blocking := false
var aiming := false
var draw := 0.0
var charging := 0.0
var rounds := 0
var reloading := 0.0
var _at := 0  # which blow of the row comes next
var _row := 0.0  # seconds left to go on with the row
var _ask := 0.0
var _ask_heavy := 0.0
var _met := []
var _up := 0.0  # how long the shield has been up
var _cool := 0.0
var _hip := 0.0  # seconds it keeps looking where it shot
var _flick := false
var _ball := SphereShape3D.new()
var _q := PhysicsShapeQueryParameters3D.new()


func _init(hero: CharacterBody3D) -> void:
	h = hero
	rounds = h.s.clip
	blows = BLOWS.get(h.s.weapon, [])
	_q.shape = _ball
	_q.collision_mask = 14
	_q.exclude = [h.get_rid()]


## The thing itself or the one it belongs to that can be hurt.
static func can_take(n: Object) -> Node3D:
	while n is Node3D:
		if n.has_method("take_hit"):
			return n
		n = n.get_parent()
	return null


func busy() -> bool:
	return not now.is_empty() and t < now.wind + now.hit + 0.5 * now.rest


## The share of its running speed that is left.
func slows() -> float:
	if now:
		return 0.12 if h.is_on_floor() else 0.7
	if aiming or draw > 0.0:
		return 0.5
	if blocking:
		return 0.45
	return 0.6 if charging > 0.0 else 1.0


func lunge() -> Vector3:
	if now.is_empty() or t > now.wind + 0.5 * now.hit or t < 0.3 * now.wind:
		return Vector3.ZERO
	if is_instance_valid(_mark) and h.global_position.distance_to(_mark.global_position) < 0.7 * h.s.reach:  # near enough
		return Vector3.ZERO
	return toward * now.lunge


func stop() -> void:
	now = {}
	draw = 0.0
	charging = 0.0
	blocking = false
	_ask = 0.0
	_ask_heavy = 0.0


func step(d: float) -> void:
	var s: Dictionary = h.s
	var free: bool = h.mode in ["ground", "air", "swim"] and h.hands.holds == null
	_ask -= d
	_ask_heavy -= d
	_cool -= d
	_row -= d
	_hip -= d
	if s.lock > 0.0:
		_lock()
	blocking = s.block and s.shoot == "" and free and h.mode == "ground" and now.is_empty() and h.down("block")
	_up = _up + d if blocking else 0.0
	if s.shoot:
		_shoot(d, free)
	if s.weapon and not aiming:
		_strike(d, free)


func _strike(d: float, free: bool) -> void:
	var s: Dictionary = h.s
	if h.press("strike") and h.hands.holds == null:
		_ask = 0.28
	if h.press("heavy") and s.heavy > 0.0 and s.shoot == "":
		_ask_heavy = 0.28
	if now:
		t += d
		if t >= now.wind and t - d < now.wind + now.hit:
			_reach()
		var on: bool = _ask > 0.0 or _ask_heavy > 0.0
		if t >= now.wind + now.hit + now.rest * (0.45 if on else 1.0):
			now = {}
			_row = 0.35
	if now or not free:
		return
	if s.charge > 0.0 and h.down("strike") and _ask <= 0.0:
		charging = minf(1.0, charging + d / s.charge)
	elif charging > 0.0:
		var full := charging >= 1.0
		charging = 0.0
		if full:
			_begin(ROUND, s.heavy, "heavy strike")
			return
	if _ask_heavy > 0.0 and h.spend(0.22):
		_begin(HEAVY, s.heavy, "heavy strike")
	elif _ask > 0.0 and blows and h.spend(0.1):
		if _row <= 0.0:
			_at = 0
		_begin(blows[_at], blows[_at].power, "combo" if _at == 2 else "")
		_at = (_at + 1) % blows.size()


func _begin(b: Dictionary, power: float, deed := "") -> void:
	now = b.duplicate()
	now.power = power
	now.deed = deed
	t = 0.0
	_ask = 0.0
	_ask_heavy = 0.0
	_met = []
	toward = h.wish.normalized() if h.wish.length() > 0.3 else h.forward()
	_mark = h.foe if is_instance_valid(h.foe) else null
	if is_instance_valid(h.foe):
		toward = h.foe.global_position - h.global_position
	else:  # a little help: the nearest thing that can be hurt, if it is nearly in front
		var best := 1e9
		for who in _around(h.s.reach * now.reach + 1.2):
			var to: Vector3 = who.global_position - h.global_position
			if _hostile(who) and Vector2(to.x, to.z).normalized().dot(Vector2(toward.x, toward.z)) > 0.45 and to.length() < best:
				best = to.length()
				toward = to
				_mark = who
	toward = Vector3(toward.x, 0, toward.z).normalized()
	h.look.blow(now)


func _hostile(who: Node) -> bool:
	return not who.is_in_group("mild")


func _around(far: float) -> Array:
	_ball.radius = far
	_q.transform = Transform3D(Basis.IDENTITY, h.chest())
	var out := []
	for hit in h.get_world_3d().direct_space_state.intersect_shape(_q, 24):
		var who := can_take(hit.collider)
		if who and who != h and who not in out:
			out.append(who)
	return out


func _reach() -> void:
	for who: Node3D in _around(h.s.reach * now.reach + h.s.wide):
		if who in _met or not _hostile(who):
			continue
		var to := who.global_position - h.global_position
		var flat := Vector3(to.x, 0, to.z)
		if now.arc < 350.0 and flat.length() > 0.5 and rad_to_deg(flat.angle_to(toward)) > 0.5 * now.arc:
			continue
		var wall: Dictionary = h._ray(h.chest(), Vector3(who.global_position.x, h.chest().y, who.global_position.z), 1)
		if wall and can_take(wall.collider) != who and wall.position.distance_to(h.chest()) < flat.length() - 0.5:
			continue
		_met.append(who)
		var behind: bool = h.s.backstab > 1.0 and who is CharacterBody3D and (-who.global_basis.z).dot(flat.normalized()) > 0.6
		if give(who, h.s.power * now.power * (h.s.backstab if behind else 1.0), "struck by " + str(h.name), now.push):
			h.did("hit")
			if now.deed:
				h.did(now.deed)
			if behind:
				h.did("backstab")
			h.stall = 0.05 if now.power < 1.5 else 0.08  # the short halt that makes a blow feel heavy


## Hurt somebody in this body's name.
func give(who: Node3D, share: float, why: String, push: float) -> bool:
	var was_alive := _alive(who)
	var real = who.take_hit(share, h, why, push)
	if real == null or real:
		if was_alive and not _alive(who):
			h.did("down a foe")
		h.struck.emit(who, share)
		var to: Vector3 = who.global_position + Vector3.UP * 0.6 * h.s.tall
		h.look.spark(to + (h.chest() - to).normalized() * 0.3, 0.9 if share < 0.35 else 1.4)
		return true
	return false


## A shot of this body has met somebody at that point.
func hit_by_shot(who: Node3D, at: Vector3, share: float, why: String, push: float) -> void:
	var high: float = who.get("tall") if who.get("tall") is float else 1.7
	var head: bool = who is CharacterBody3D and at.y > who.global_position.y + 0.8 * high
	if give(who, share * (h.s.headshot if head else 1.0), why, push):
		h.did("throw at" if h.s.shoot == "throw" else "shoot")
		if head and h.s.headshot > 1.0:
			h.did("headshot")
		if who is CharacterBody3D and who.velocity.length() > 1.5:
			h.did("moving target")


## Everything near is knocked about.
func burst(far: float, power: float, why: String) -> void:
	for who in _around(far):
		if _hostile(who):
			give(who, h.s.power * power, why, 7.0)


## What of a hit gets past the shield.
func fend(share: float, from, away: Vector3) -> float:
	if not blocking or h.forward().dot(-away) < 0.3:
		return share
	var parried: bool = _up < h.s.parry
	h.fended.emit(from, parried)
	h.did("parry" if parried else "block")
	h.look.fend(parried)
	if parried:
		if from is Object and from.has_method("parried"):
			from.parried(h)
			if from.get("mode") in ["open", "stun"]:
				h.did("stun")
		return 0.0
	if not h.spend(0.12 + share):
		return share * 0.7
	var got: float = share * (1.0 - h.s.shield)
	return got if got > 0.004 else 0.0


# ---- lock-on --------------------------------------------------------------------------------------------------------
func _alive(n) -> bool:
	return is_instance_valid(n) and n.is_inside_tree() and n.get("mode") != "dead" and n.get("dead") != true and not (n.get("health") is float and n.get("health") <= 0.0)


func _lock() -> void:
	if not h.pad.human:
		return
	if h.press("lock"):
		h.foe = null if is_instance_valid(h.foe) else _pick(0.0)
		if h.foe:
			h.did("lock on")
	elif h.foe != null:
		if not _alive(h.foe) or h.global_position.distance_to(h.foe.global_position) > 1.4 * h.s.lock:
			h.foe = _pick(0.0)
		elif absf(h.pad.look.x) > 0.75:
			if not _flick:
				var other := _pick(signf(h.pad.look.x))
				h.foe = other if other else h.foe
			_flick = true
		else:
			_flick = absf(h.pad.look.x) > 0.3


## The foe nearest to the middle of the picture, or the next one to that side.
func _pick(side: float) -> Node3D:
	var best: Node3D = null
	var least := 1e9
	for k in Yard.things:
		var n = k.node
		if not k.hurts or not _alive(n) or n == h or side != 0.0 and n == h.foe or can_take(n) == null:
			continue
		var to: Vector3 = n.global_position - h.global_position
		if to.length() > h.s.lock:
			continue
		var off := wrapf(atan2(-to.x, -to.z) - h.view, -PI, PI)
		if side != 0.0 and signf(-off) != side or absf(off) > 1.7 and to.length() > 4.0:
			continue
		var wall: Dictionary = h._ray(h.eye(), n.global_position + Vector3.UP * 0.8, 1)
		var c: float = absf(off) + to.length() / h.s.lock + (1.5 if wall else 0.0)
		if c < least and not (wall and to.length() > 5.0):
			least = c
			best = n
	return best


# ---- aiming and shooting ----------------------------------------------------------------------------------------------
## [where the look starts, which way it goes]: through the middle of the picture, or from a rival's eye to what it aims at.
func sight() -> Array:
	if h.pad.human:
		var cam := h.get_viewport().get_camera_3d()
		if cam:
			var f := -cam.global_basis.z
			return [cam.global_position + f * maxf(0.0, (h.eye() - cam.global_position).dot(f) + 0.25), f]
	elif h.pad.aim != null:
		return [h.eye(), (h.pad.aim - h.eye()).normalized()]
	return [h.eye(), h.forward()]


func muzzle() -> Vector3:
	var side := Vector3.UP.cross(h.forward()) * -1.0
	return h.eye() - Vector3.UP * 0.22 * h.s.tall + side * 0.22 + h.forward() * 0.45


func _shoot(d: float, free: bool) -> void:
	var s: Dictionary = h.s
	aiming = free and (h.down("aim") or _hip > 0.0 or draw > 0.0)
	if reloading > 0.0:
		reloading -= d
		if reloading <= 0.0:
			rounds = s.clip
		return
	if not free:
		draw = 0.0
		return
	if s.clip > 0 and (rounds == 0 and _cool <= 0.0 or h.press("reload") and rounds < s.clip):
		reloading = s.reload
		h.did("reload")
		h.look.act("reload", s.reload)
		return
	match s.shoot:
		"gun":
			if h.down("shoot") and _cool <= 0.0:
				_cool = s.rate
				_hip = 0.5
				rounds -= 1
				_fire()
		"bow":
			if h.down("shoot"):
				draw = minf(1.0, draw + d / 0.6)
				_hip = 0.4
			elif draw > 0.0:
				if draw > 0.2 and _cool <= 0.0:
					_cool = 0.25
					rounds -= 1
					_loose(s.shot_speed * (0.45 + 0.55 * draw), s.shot * (0.35 + 0.65 * draw), 9.0)
				draw = 0.0
		_:
			if h.press("shoot") and _cool <= 0.0:
				_cool = maxf(s.rate, 0.3)
				_hip = 0.4
				rounds -= 1
				if s.shoot == "throw":
					_loose(0.45 * s.shot_speed, s.shot, 16.0)
				else:
					var from := muzzle()
					Shots.fire(s.shoot, h.get_parent(), from, from + _way(from) * 20.0, {"by": h, "side": h.side, "hurts": s.shot, "why": "hit by " + s.shoot})
					h.look.act("cast", 0.4)


## The way a shot has to go so that it ends where one looks, bent a little toward a foe that is almost there.
func _way(from: Vector3) -> Vector3:
	var look := sight()
	var at: Vector3 = look[0]
	var f: Vector3 = look[1]
	if h.pad.human:
		var near := cos(deg_to_rad(2.2))
		for k in Yard.things:
			if k.hurts and _alive(k.node) and can_take(k.node):
				var to: Vector3 = k.node.global_position + Vector3.UP * 0.55 * k.size.y - at
				if to.length() < h.s.range and to.normalized().dot(f) > near:
					near = to.normalized().dot(f)
					f = to.normalized()
	var hit: Dictionary = h._ray(at, at + f * h.s.range, 13)
	var to: Vector3 = (hit.position if hit else at + f * h.s.range) - from
	return to.normalized() if to.length() > 0.6 and to.normalized().dot(f) > 0.3 else f


func _fire() -> void:
	var from := muzzle()
	var way := _way(from)
	var hit: Dictionary = h._ray(from, from + way * h.s.range, 15)
	h.look.shot(from, hit.position if hit else from + way * h.s.range, not hit.is_empty())
	if hit:
		var who := can_take(hit.collider)
		if who and who != h and _hostile(who):
			hit_by_shot(who, hit.position, h.s.shot, "shot by " + str(h.name), 1.5)
		elif hit.collider is RigidBody3D:
			hit.collider.apply_impulse(way * 2.0, hit.position - hit.collider.global_position)


func _loose(speed: float, share: float, pull: float) -> void:
	var a := Shot.new()
	a.by = h
	a.share = share
	a.pull = pull
	a.kind = "arrow" if h.s.shoot == "bow" else "stone"
	var from := muzzle()
	var way := _way(from)
	a.velocity = way * speed
	h.get_parent().add_child(a)
	a.global_position = from
	h.look.act("shoot", 0.3)
