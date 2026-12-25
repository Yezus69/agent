extends "res://kit/hero.gd"
## One body and one set of rules for everybody who steps into a ring: the player and all who fight him.
## On top of kit/hero.gd: weapons with their own blows (fighter_fight.gd), a guard that can be broken, throws, falls, sand in the
## eyes, poise, a drink from the flask.

const MyLook := preload("res://play/iron_ring/fighter_look.gd")
const MyFight := preload("res://play/iron_ring/fighter_fight.gd")
const MyHands := preload("res://play/iron_ring/fighter_hands.gd")

signal drank
signal landed_hard(way: Vector3)  ## came down on its back after a throw

var arms := "fists"
var kind := "me"
var tough := 1.0  # how many times more than its health says it takes to bring it down
var armour := 0.0  # the share of every hit it swallows
var poise := 0.0  # light blows it takes without a flinch
var lying := 0.0  # seconds it still lies on the ground
var blind := 0.0  # seconds there is sand in its eyes
var open_for := 0.0  # seconds it stands open after a mistake: every hit counts half as much again
var ring = null  # the arena while a duel goes on
var stance := false  # stands on guard
var glad := false
var sips := 0
var sip := 0.0
var heals := 0.4
var looks := {}  # how fighter_look.gd shall dress it
var name_ := ""

var _poise := 0.0
var _flung := false


func _ready() -> void:  # as in kit/hero.gd, with my own fight, hands and looks
	if Lib.dark:  # nobody looks and nothing asks the model: the copies of a teacher stay small
		s.model = ""
	face = rotation.y
	heading = Vector3.FORWARD.rotated(UP, face)
	floor_max_angle = deg_to_rad(s.slope)
	wall_min_slide_angle = 0.0
	floor_snap_length = s.step + 0.05
	if s.rival:
		side = "foe"
		add_to_group("fighter")
	collision_layer = 4 if s.rival else 2
	collision_mask = 15 if s.rival else 13
	_shape.radius = s.wide
	_solid.shape = _shape
	add_child(_solid)
	_fit(s.tall)
	_ray_query.exclude = [get_rid()]
	_shape_query.exclude = [get_rid()]
	_spot.collide_with_areas = true
	_spot.collide_with_bodies = false
	_spot.collision_mask = 16
	pad.uses = ["a", "b", "x", "y", "l", "r", "zl", "zr"]
	_plane = global_position.z
	_line = global_position
	if checkpoint == Vector3.INF:
		checkpoint = global_position
		checkpoint_face = face
	last_safe = global_position
	_peak = global_position.y
	fight = MyFight.new(self)
	hands = MyHands.new(self)
	look = MyLook.new()
	look.hero = self
	add_child(look)
	if not s.rival:
		Yard.me = self
		Yard.tall = s.tall
	process_physics_priority = -1
	wield(arms)


## Take this weapon: fists, sword, spear or hammer.
func wield(what: String) -> void:
	arms = what
	fight.stop()
	fight.arm(what)
	look.dress()


func _physics_process(d: float) -> void:
	if stall <= 0.0:
		blind = maxf(0.0, blind - d)
		open_for = maxf(0.0, open_for - d)
		lying = maxf(0.0, lying - d)
		if sip > 0.0:
			_drink(d)
		if poise > 0.0:
			_poise = minf(poise, _poise + 0.35 * d)
	super(d)
	if _flung and is_on_floor() and time > -0.75:
		_flung = false
		landed_hard.emit(_flat())
		look.puff(global_position, 1.0)
	if pad.human and press("drink") and sip <= 0.0 and sips > 0 and health < 0.98 and mode == "ground" and not fight.busy() and hands.holds == null:
		sip = 1.0
		look.play("eat", 1.0)
		look.cup(true)


func _drink(d: float) -> void:
	var was := sip
	sip -= d
	if mode != "ground":  # struck while drinking: the flask stays full
		sip = 0.0
	elif was > 0.42 and sip <= 0.42:
		sips -= 1
		heal(heals, "a sip of the stew")
		look.heal()
		drank.emit()
	if sip <= 0.0:
		look.cup(false)


func _ground(d: float) -> void:
	if ground_normal.y < 0.1:  # beside small loose things the engine sometimes names no floor normal; the kit divides by it
		ground_normal = UP
	super(d)


func _pace() -> float:
	return super() * (0.3 if sip > 0.0 else 0.6 if blind > 0.0 and s.rival else 1.0)


func take_hit(share: float, from = null, why := "", push := 4.0) -> bool:
	if mode in ["dead", "off"] or safe > 0.0 or lying > 0.0:
		return false
	var b: Dictionary = from.fight.now if from is CharacterBody3D and from.get("fight") != null else {}
	var much := share * (1.0 - armour) / tough
	var heavy: bool = b.get("heavy", false)
	var open := open_for > 0.0
	if open:
		much *= 1.5
	var still := poise > 0.0 and not heavy and not open and push < 5.5 and _poise > 1.0
	var had := health
	var got: bool = super(much, from, why, 0.3 if still else push)
	if got and mode != "dead" and health < had:
		if still:
			_poise -= 1.0
		elif poise > 0.0:
			_poise = poise
		if open and from is CharacterBody3D and from == Yard.me:
			Yard.did("weak spot")
		if push >= 9.0 and mode == "stun":  # off its feet
			_fall(0.55)
	return got


func _fall(secs: float) -> void:
	lying = secs + 0.35
	time = -lying + 0.32
	look.fall()


## Lifted and flung by somebody's hands.
func fling(way: Vector3, by: Node3D, share: float, strong := 1.0) -> bool:
	if mode in ["dead", "off", "roll"] or safe > 0.0 or lying > 0.0:
		return false
	fight.stop()
	hands.jolt(99.0)
	global_position.y += 0.05
	_lose(share * (1.0 - armour) / tough, "thrown by " + str(by.name_ if by.get("name_") else by.name))
	velocity = way * 7.4 * strong + UP * 4.0
	if mode == "dead":
		return true
	_go("stun")
	time = -1.0
	lying = 1.32
	_flung = true
	open_for = 0.0
	look.fall()
	did("knocked back")
	return true


## Its blow was caught at the right moment: it stands open.
func parried(by: Node) -> void:
	if mode in ["dead", "off"]:
		return
	super(by)
	open_for = 1.15
	time = -0.75


## Its guard has been broken.
func broken(from: Node3D) -> void:
	fight.stop()
	var away := global_position - from.global_position
	velocity = Vector3(away.x, 0, away.z).normalized() * 4.5
	_go("stun")
	time = -0.65
	open_for = 1.1
	wind = 0.15
	look.shattered()


## Sand in its eyes.
func dazzle(secs: float) -> void:
	if mode == "roll" or mode == "dead" or safe > 0.0 or lying > 0.0:
		return
	blind = secs
	fight.stop()
	sip = 0.0
	if s.rival:
		_go("stun")
		time = -0.35
	look.sand()


func room_ahead() -> float:  # metres to the edge or wall of the ring
	return ring.edge(global_position) if ring else 99.0


func _pick_name() -> String:
	return name_ if name_ else str(name)
