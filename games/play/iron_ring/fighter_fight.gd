extends "res://kit/hero_fight.gd"
## Blows of all weapons, the guard and how it breaks, throws, sand. One light blow of a sword is worth 1; the fighter's "power" says how much that is.

## play: the movement, at: seconds into it when the weapon strikes. arc in degrees, reach times the body's "reach".
const ARMS := {
	"sword": {
		"light": [
			{"play": "attack1", "at": 0.22, "wind": 0.16, "hit": 0.12, "rest": 0.24, "arc": 130.0, "reach": 1.05, "power": 1.0, "push": 2.5, "lunge": 2.8, "tilt": 0.5},
			{"play": "attack2", "at": 0.24, "wind": 0.15, "hit": 0.12, "rest": 0.24, "arc": 120.0, "reach": 1.1, "power": 1.0, "push": 2.5, "lunge": 3.2, "tilt": -0.35},
			{"play": "heavy", "at": 0.52, "wind": 0.27, "hit": 0.14, "rest": 0.38, "arc": 110.0, "reach": 1.2, "power": 1.7, "push": 5.0, "lunge": 4.0, "tilt": 1.3, "deed": "combo"}],
		"heavy": {"play": "heavy", "at": 0.52, "wind": 0.44, "hit": 0.14, "rest": 0.42, "arc": 120.0, "reach": 1.25, "power": 2.3, "push": 6.5, "lunge": 3.6, "tilt": 1.4, "heavy": true, "deed": "heavy strike"},
		"guard": 0.9, "tire": 1.0, "breaks": 0.55, "blow": 0.09},
	"spear": {
		"light": [
			{"play": "attack2", "at": 0.24, "wind": 0.18, "hit": 0.12, "rest": 0.26, "arc": 44.0, "reach": 1.75, "power": 0.95, "push": 3.0, "lunge": 2.0, "tilt": 0.0, "thrust": true},
			{"play": "attack2", "at": 0.24, "wind": 0.17, "hit": 0.12, "rest": 0.26, "arc": 44.0, "reach": 1.8, "power": 0.95, "push": 3.0, "lunge": 2.4, "tilt": 0.0, "thrust": true},
			{"play": "attack1", "at": 0.22, "wind": 0.24, "hit": 0.16, "rest": 0.4, "arc": 200.0, "reach": 1.6, "power": 1.4, "push": 5.0, "lunge": 1.0, "tilt": 0.1, "deed": "combo"}],
		"heavy": {"play": "attack2", "at": 0.24, "wind": 0.46, "hit": 0.14, "rest": 0.44, "arc": 40.0, "reach": 1.95, "power": 2.1, "push": 6.5, "lunge": 5.0, "tilt": 0.0, "thrust": true, "heavy": true, "deed": "heavy strike"},
		"guard": 0.75, "tire": 1.3, "breaks": 0.5, "blow": 0.09},
	"hammer": {
		"light": [
			{"play": "attack1", "at": 0.22, "wind": 0.3, "hit": 0.13, "rest": 0.34, "arc": 130.0, "reach": 1.1, "power": 1.6, "push": 4.0, "lunge": 2.4, "tilt": 0.4},
			{"play": "heavy", "at": 0.52, "wind": 0.38, "hit": 0.14, "rest": 0.42, "arc": 110.0, "reach": 1.15, "power": 2.1, "push": 5.5, "lunge": 3.0, "tilt": 1.3, "deed": "combo"}],
		"heavy": {"play": "attack3", "at": 0.62, "wind": 0.6, "hit": 0.16, "rest": 0.5, "arc": 150.0, "reach": 1.3, "power": 3.3, "push": 9.0, "lunge": 4.2, "tilt": 1.5, "heavy": true, "deed": "heavy strike"},
		"guard": 0.7, "tire": 1.2, "breaks": 1.2, "blow": 0.13},
	"fists": {
		"light": [
			{"play": "punch", "at": 0.24, "wind": 0.1, "hit": 0.1, "rest": 0.16, "arc": 90.0, "reach": 0.85, "power": 0.6, "push": 2.0, "lunge": 3.2, "tilt": 0.0},
			{"play": "punch", "at": 0.24, "wind": 0.1, "hit": 0.1, "rest": 0.16, "arc": 90.0, "reach": 0.85, "power": 0.6, "push": 2.0, "lunge": 3.2, "tilt": 0.0},
			{"play": "punch", "at": 0.24, "wind": 0.2, "hit": 0.12, "rest": 0.3, "arc": 100.0, "reach": 0.95, "power": 1.2, "push": 6.0, "lunge": 4.5, "tilt": 0.0, "deed": "combo"}],
		"heavy": {"play": "punch", "at": 0.24, "wind": 0.42, "hit": 0.14, "rest": 0.4, "arc": 100.0, "reach": 1.0, "power": 2.0, "push": 7.5, "lunge": 5.0, "tilt": 0.0, "heavy": true, "deed": "heavy strike"},
		"guard": 0.6, "tire": 1.5, "breaks": 0.4, "blow": 0.06},
}
const WHIRL := {"play": "attack3", "at": 0.62, "wind": 0.14, "hit": 0.3, "rest": 0.36, "arc": 360.0, "reach": 1.35, "power": 2.4, "push": 7.0, "lunge": 0.0, "tilt": 0.0, "heavy": true, "deed": "heavy strike"}
const GRAB := {"play": "push", "at": 0.3, "wind": 0.14, "hit": 0.16, "rest": 0.34, "arc": 130.0, "reach": 0.95, "power": 0.7, "push": 0.0, "lunge": 3.0, "tilt": 0.0, "do": "grab"}
const SAND := {"play": "throw", "at": 0.35, "wind": 0.34, "hit": 0.14, "rest": 0.36, "arc": 70.0, "reach": 2.6, "power": 0.0, "push": 0.0, "lunge": 0.0, "tilt": 0.0, "do": "sand"}

signal began(b: Dictionary)
signal missed(b: Dictionary)

var kit := {}
var _hit := false
var _things := PhysicsShapeQueryParameters3D.new()
var _done := false


func _init(hero: CharacterBody3D) -> void:
	super(hero)
	_things.shape = SphereShape3D.new()
	_things.collision_mask = 8


func arm(what: String) -> void:
	kit = ARMS[what]
	blows = kit.light


func slows() -> float:
	if now and now.has("pace"):
		return now.pace
	return super()


## A blow somebody else has chosen (the brains of the rivals).
func begin(b: Dictionary) -> void:
	_begin(b, b.get("power", 1.0), b.get("deed", ""))


func _begin(b: Dictionary, power: float, deed := "") -> void:
	super(b, power, deed)
	_hit = false
	_done = false
	began.emit(now)


func _strike(d: float, free: bool) -> void:
	var s: Dictionary = h.s
	if h.hands.holds == null and h.sip <= 0.0:
		if h.press("strike"):
			_ask = 0.28
		if h.press("heavy"):
			_ask_heavy = 0.28
	if now:
		t += d
		if now.has("track") and t < now.track * now.wind and is_instance_valid(_mark):  # it still turns with its man
			var to: Vector3 = _mark.global_position - h.global_position
			toward = Vector3(to.x, 0, to.z).normalized()
		if t >= now.wind and t - d < now.wind + now.hit:
			_reach()
		if not _done and t >= now.wind + now.hit:
			_done = true
			if not _hit:
				missed.emit(now)
		var on: bool = _ask > 0.0 or _ask_heavy > 0.0
		if t >= now.wind + now.hit + now.rest * (0.45 if on and h.pad.human else 1.0):
			now = {}
			_row = 0.35
	if now or not free or h.sip > 0.0 or not h.pad.human:
		return
	if s.charge > 0.0 and h.down("strike") and _ask <= 0.0:
		charging = minf(1.0, charging + d / s.charge)
	elif charging > 0.0:
		var full := charging >= 1.0
		charging = 0.0
		if full:
			_begin(WHIRL, WHIRL.power, WHIRL.deed)
			return
	if _ask_heavy > 0.0 and h.spend(0.22):
		_begin(kit.heavy, kit.heavy.power, kit.heavy.deed)
	elif _ask > 0.0 and h.spend(kit.blow):
		if _row <= 0.0:
			_at = 0
		_begin(blows[_at], blows[_at].power, blows[_at].get("deed", ""))
		_at = (_at + 1) % blows.size()


func _reach() -> void:
	match now.get("do", ""):
		"grab":
			for who in _around(h.s.reach * now.reach + h.s.wide):
				if who in _met or not who.has_method("fling") or not _in_front(who):
					continue
				_met.append(who)
				var way: Vector3 = h.wish.normalized() if h.wish.length() > 0.4 else toward
				if who.fight.now and who.fight.t > 0.5 * who.fight.now.wind and who.fight.t < who.fight.now.wind + who.fight.now.hit:
					continue  # one does not take hold of a man in the middle of his blow
				if who.fling(way, h, h.s.power * now.power, now.get("strong", 1.0)):
					_hit = true
					h.did("throw")
					h.struck.emit(who, 0.0)
					h.stall = 0.06
		"sand":
			if not _done and t - 0.02 < now.wind + 0.05:
				h.look.toss_sand(toward)
			for who in _around(h.s.reach * now.reach):
				if who in _met or not who.has_method("dazzle") or not _in_front(who):
					continue
				_met.append(who)
				_hit = true
				if not (who.fight.blocking and who.forward().dot(-toward) > 0.5):
					who.dazzle(2.4)
		"wave":
			if _met.is_empty():
				_met.append(h)
				h.ring.shock(h, h.global_position + toward * 0.9, now)
		_:
			var before := _met.size()
			super()
			if _met.size() > before:
				_hit = true
	if now and t < now.wind + 0.04 and now.get("do", "") != "sand":
		_sweep()


func _in_front(who: Node3D) -> bool:
	var to := who.global_position - h.global_position
	var flat := Vector3(to.x, 0, to.z)
	return absf(to.y) < 1.4 and (flat.length() < 0.4 or rad_to_deg(flat.angle_to(toward)) < 0.5 * now.arc)


## Loose things in the way of the weapon fly.
func _sweep() -> void:
	_things.shape.radius = h.s.reach * now.reach
	_things.transform = Transform3D(Basis.IDENTITY, h.chest())
	for q in h.get_world_3d().direct_space_state.intersect_shape(_things, 8):
		var b = q.collider
		if b is RigidBody3D and not b.has_method("take_hit") and _in_front(b):
			b.sleeping = false
			b.apply_central_impulse((toward + Vector3.UP * 0.5) * b.mass * (2.0 + 1.5 * now.power / maxf(now.power, 1.0)))


## What of a hit gets past the guard.
func fend(share: float, from, away: Vector3) -> float:
	if not blocking or h.forward().dot(-away) < 0.15:
		return share
	var b: Dictionary = from.fight.now if from is CharacterBody3D and from.get("fight") != null else {}
	if b.get("do", "") == "grab" or b.get("through", false):
		return share
	var just: bool = _up < h.s.parry
	h.fended.emit(from, just)
	h.did("parry" if just else "block")
	h.look.fend(just)
	if just:
		if from is Object and from.has_method("parried"):
			from.parried(h)
			h.did("stun")
		return 0.0
	var cost: float = (0.1 + 0.6 * minf(share, 0.4)) * kit.tire
	if b.get("heavy", false):
		cost += from.fight.kit.breaks if from.fight.kit else 0.5
	if h.s.get("wall", false):  # behind a great shield light blows are nothing
		cost = 0.03 if not b.get("heavy", false) else maxf(cost, 0.55)
	if h.wind - cost <= 0.0:
		h.wind = 0.0
		h.broken(from if from is Node3D else h)
		if from is CharacterBody3D and from == Yard.me:
			Yard.did("stun")
		return share * 0.45
	h.wind -= cost
	h._rest = 0.0
	var got: float = share * (1.0 - h.s.shield)
	return got if got > 0.004 else 0.0
