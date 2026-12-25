extends CharacterBody3D
## THE PLAYER'S BODY: walks, jumps, climbs, swims, fights, carries. Everything it can do follows from one dictionary of numbers.
##
##     const Hero := preload("res://kit/hero.gd")
##     const Cam := preload("res://kit/cam.gd")
##     hero = Hero.new("adventurer", {"model": "knight", "run": 6.0, "jump": 1.6, "glide": 2.5})
##     hero.position = start            # its origin is at its feet
##     add_child(hero)                  # makes itself Yard.me and sets Yard.tall (a rival does not)
##     add_child(Cam.new(hero, {"distance": 5.0}))
##     ... in about():  "buttons": Hero.buttons("adventurer", {"glide": 2.5})      # the same words again
##
## PRESETS  any setting can be changed, 0, false or "" takes a move away; Hero.buttons(preset, changes) names the buttons of what is left
##     "platformer"  second jump in the air, long and high jump, wall slide and wall kick, ledges, pound, stomp, crouch slide, fists
##     "acrobat"     the same without the second jump: a row of three running jumps, each higher; more momentum, heavier
##     "swordsman"   three blows in a row, heavy and charged blow, shield, parry, roll, sprint, stamina, lock-on
##     "adventurer"  the same and climbing, ledges, a glider (press jump again in the air and keep it down), carrying
##     "shooter"     gun over the shoulder, aim, reload, sprint, crouch slide; "shoot": "bow", "throw" or a word of shots.gd ("fireball")
##     "runner"      runs by itself, the stick moves it aside      "robot"  slow, two hands seen in first person, use with Cam kind "robot"
##     "animal"      four legs, fast, bites                        "swimmer"  goes through all space, for games under water
## MODEL    "model" is what Lib.make understands (words or an entry of the library) or a Node3D of your own.
## MARKS    What the world must carry so that the body knows it:
##     group "climb"   a ladder, vine, pole or wall it can climb (a body, or an Area3D in front of the wall); also group "pole" if it is round
##     group "zone"    an Area3D on layer 5 with the metas "kind", "top" (height of its surface), "push" (metres a second), "hurt" (share a second),
##                     as place.gd makes them: "water" it swims in, "ladder" it climbs, "mud" and "swamp" slow it, "ice" is slippery, "wind" blows,
##                     "lava" and whatever has "hurt" burns it.   hero.zone is the kind it stands in, "" for none
##     group "carry"   a thing it may pick up (RigidBody3D or any Node3D); set_meta("heavy", true) slows it down.
##                     If it has them, these are called: picked(by)  dropped(by)  thrown(by, velocity)
##     group "rope"    made with hero_rope.gd: it catches it in the air and swings
##     group "use"     a thing with use(by): doors, chests, levers. Nearest one in front is used with the use button
##     RigidBody3D     up to "push" kilograms is pushed by walking into it; anything with pushed(by, direction, speed) is told so
##     take_hit(share, from, why, push)   whatever has it can be struck and shot; it answers true if it really was hurt
##     group "mild"    never stomped on, struck or locked on to (friends)
## HARM     hero.take_hit(0.2, wolf, "bitten by the wolf", 5.0): a share of full health, who or where from, why, how hard it knocks (m/s).
##          Rolling, a raised shield and the moments after a hit protect it. hero.heal(0.3). hero.die("fell into the lava") at once.
##          If it is Yard.me it tells Yard.hurt, Yard.heal and Yard.died by itself, lies there for "dead" seconds and comes back at
##          hero.checkpoint (set it: hero.checkpoint = flag.global_position). With "lives": 3 the third death is Yard.over(false).
## READ     hero.mode ("ground" "air" "wall" "ledge" "pull" "climb" "swim" "swing" "roll" "pound" "stun" "dead" "off"), hero.health, hero.wind (stamina 0-1),
##          hero.breath (0-1), hero.sprinting, hero.gliding, hero.sliding, hero.low (crouched), hero.foe (locked on to), hero.fight.aiming, hero.fight.rounds, hero.hands.holds (what it carries)
##          hero.leap(rise)  metres of gap a running jump clears when it lands `rise` metres higher (after 2 to 3 m of run-up), hero.reach()  the
##          highest top it gets onto; both without the special jumps. Lay out gaps and ledges with them, then every life can draw other numbers.
## DO       hero.put(position, yaw)   hero.launch(velocity) (springs, cannons)   hero.stop(true) (hold still, in a talk or a car)
##          hero.wear("bow") another weapon   hero.track(direction, point) a runner's new way   hero.spend(0.2) uses up stamina, false if there is none
## COUNTED  it tells Yard.did by itself what the player does with it: jumps of all kinds, skid, slide, roll, climb, swim, blows, parries, shots,
##          carrying, throwing, pushing, narrow ways, moving platforms and so on. Your game reports only its own pieces.
## RIVAL    Hero.new("swordsman", {"rival": true, "model": "skeleton"}) is steered through hero.pad (see hero_pad.gd) and keeps its own health.
## SIGNALS  see below. Looks (movements, dust, trails) are in hero_look.gd, blows and shots in hero_fight.gd, carrying and hands in hero_hands.gd.

signal jumped(how: String)  ## "jump" "second" "triple" "double" "high" "long" "wall" "stomp" "hop"
signal landed(speed: float)
signal bumped(what: Node)  ## a runner ("auto") has run into something at full speed
signal hurt(share: float, why: String)
signal fended(from, parried: bool)  ## caught with the shield
signal struck(who: Node, share: float)  ## a blow or shot of this body met something that can be hurt
signal died(why: String)
signal returned
signal picked(thing: Node)
signal let_go(thing: Node, how: String)  ## "put" "threw" "lost"
signal used(thing: Node)

const Pad := preload("res://kit/hero_pad.gd")
const Look := preload("res://kit/hero_look.gd")
const Fight := preload("res://kit/hero_fight.gd")
const Hands := preload("res://kit/hero_hands.gd")
const UP := Vector3.UP

## Metres, seconds, metres per second; 0, false or "" switches a move off.
const BASE := {
	"model": "adventurer", "tall": 1.7, "wide": 0.32, "rival": false,
	# over the ground: how far the stick is pushed chooses between sneak, walk and run
	"sneak": 1.4, "walk": 3.0, "run": 6.0, "gain": 24.0, "brake": 26.0,  # how fast it gains (half as fast near full speed) and loses speed
	"skid": true, "slide": 0.0,  # turning round at full speed it skids first; crouching at full speed slides on and loses this much speed a second (0: no slide)
	"turn": 11.0,  # radians per second
	"slope": 47.0, "step": 0.36,  # steepest ground in degrees, highest step
	"steer": "camera",  # "camera": where the stick points in the picture; "tank": x turns, y drives; "auto": runs along hero.heading by itself, the stick moves it aside
	"lane": 0.0,  # above 0 and "auto": three lanes this many metres apart, a push of the stick changes to the next one; see track()
	"flat": false,  # true: never leaves the plane it starts in (games seen from the side)
	"free": false,  # true: swims or flies through all space
	# in the air
	"gravity": 24.0, "jump": 1.5, "tap": 0.35,  # height of a held jump; the share of it a tap gives
	"air": 0.6, "fall": 26.0, "grace": 0.1, "early": 0.13,  # say in the air 0-1, fastest fall, late and early jumps
	"triple": 0.0, "high_jump": 0.0,  # metres: the third of three running jumps in a row; a jump out of a skid or a still crouch
	"jumps": 1, "long_jump": 0.0, "wall_slide": 0.0, "wall_jump": false, "glide": 0.0, "pound": 0.0, "stomp": 0.0,  # metres, speed, -, speed, speed, share of health taken
	"fall_safe": 0.0, "fall_hurt": 0.12,  # falls deeper than fall_safe metres cost this share for each further metre
	"hard": 5.0,  # a fall deeper than this brings it to its knees for a moment
	"bottom": -40.0, "bottom_costs": 1.0,  # below this height it is lost: 1 dies, less: loses this share and stands where it last stood safely
	# other moves
	"crouch": true, "ledge": false, "climb": 2.2, "swim": 2.8, "breath": 20.0,  # breath in seconds, 0 endless
	"roll": 0.0, "roll_time": 0.5, "roll_safe": 0.28, "sprint": 0.0, "stamina": 0.0, "lock": 0.0,  # metres, s, s, speed, seconds of sprint, metres
	"carry": true, "throw": 9.0, "push": 80.0, "hands": "",  # may it carry ("front": before the chest, not over the head); m/s; kg; "robot" or "human" hands in first person
	# fighting
	"weapon": "", "power": 0.25, "reach": 1.5, "heavy": 2.0, "charge": 0.0,  # weapon: "sword" "fists" "bite"; share a light blow takes; metres; heavy and charged blows take that much more
	"backstab": 1.0, "headshot": 1.0,  # how many times more a blow from behind and a shot into the head take
	"block": false, "parry": 0.16, "shield": 0.9,  # seconds, share of a hit a raised shield swallows
	"shoot": "", "shot": 0.2, "shot_speed": 38.0, "rate": 0.16, "clip": 0, "reload": 1.3, "range": 60.0,  # shoot: "bow" "gun" "throw"
	"holds": {},  # {"right": "axe", "left": "shield square"}: what is seen in its hands, words for the library; else what goes with its weapon
	"mercy": 0.8, "dead": 1.3, "lives": 0,  # seconds nothing hurts it after a hit; seconds it lies there; deaths until the game is lost, 0 endless
	"buttons": {"jump": "a", "strike": "b", "use": "x", "throw": "b", "crouch": "zl", "heavy": "zr", "dodge": "r", "sprint": "r", "lock": "l", "block": "zl", "aim": "zl", "shoot": "zr", "reload": "y", "left": "zl", "right": "zr"},
}
const PRESETS := {
	"platformer": {"run": 6.5, "gain": 20.0, "brake": 22.0, "jump": 1.9, "jumps": 2, "air": 0.85, "long_jump": 7.0, "high_jump": 3.0, "slide": 7.0, "wall_slide": 2.2, "wall_jump": true, "ledge": true, "pound": 24.0, "stomp": 1.0, "weapon": "fists", "tall": 1.5},
	"acrobat": {"run": 7.5, "gain": 17.0, "brake": 18.0, "gravity": 28.0, "jump": 1.7, "triple": 3.6, "high_jump": 3.2, "long_jump": 8.0, "slide": 6.0, "air": 0.5, "turn": 9.0, "wall_slide": 3.5, "wall_jump": true, "ledge": true, "pound": 26.0, "stomp": 1.0, "weapon": "fists", "tall": 1.5, "fall_safe": 9.0},
	"swordsman": {"run": 4.8, "jump": 1.0, "gain": 20.0, "backstab": 2.0, "roll": 3.8, "sprint": 7.0, "stamina": 4.0, "lock": 16.0, "weapon": "sword", "charge": 0.7, "block": true, "crouch": false, "carry": false, "fall_safe": 7.0},
	"adventurer": {"run": 5.6, "jump": 1.4, "backstab": 1.5, "ledge": true, "roll": 3.4, "sprint": 7.6, "stamina": 5.0, "lock": 14.0, "weapon": "sword", "charge": 0.8, "block": true, "crouch": false, "glide": 2.4, "fall_safe": 8.0},
	"shooter": {"run": 5.0, "sprint": 7.4, "jump": 1.1, "shoot": "gun", "clip": 20, "gain": 34.0, "brake": 34.0, "slide": 6.0, "headshot": 2.0, "carry": false, "climb": 2.4, "ledge": true, "fall_safe": 6.0, "buttons": {"crouch": "b", "strike": "", "throw": "", "heavy": ""}},
	"runner": {"steer": "auto", "run": 9.0, "jump": 1.7, "gain": 14.0, "brake": 14.0, "early": 0.2, "carry": false, "climb": 0.0, "swim": 0.0, "push": 0.0},
	"robot": {"model": "", "tall": 1.55, "wide": 0.28, "sneak": 0.35, "walk": 0.7, "run": 1.3, "gain": 3.5, "brake": 5.0, "turn": 2.5, "jump": 0.0, "step": 0.2, "slope": 25.0, "climb": 0.0, "swim": 0.0, "hands": "robot", "throw": 3.0, "push": 25.0, "buttons": {"crouch": "l", "use": "x", "throw": "b"}},
	"animal": {"model": "wolf", "tall": 0.9, "wide": 0.35, "sneak": 1.2, "walk": 2.6, "run": 8.5, "gain": 22.0, "turn": 7.0, "jump": 1.5, "long_jump": 6.0, "weapon": "bite", "climb": 0.0, "carry": false, "crouch": true},
	"swimmer": {"model": "fish", "tall": 0.7, "wide": 0.35, "free": true, "swim": 5.0, "breath": 0.0, "sprint": 8.0, "stamina": 4.0, "gain": 9.0, "turn": 5.0, "climb": 0.0, "carry": false, "weapon": "bite", "gravity": 14.0},
}
const JUMPS := {"double": "double jump", "triple": "triple jump", "high": "high jump", "long": "long jump", "wall": "wall kick", "stomp": "stomp"}
const SAYS := {"jump": "jump", "strike": "strike", "heavy": "heavy strike", "use": "use, pick up, put down", "throw": "throw what you carry", "crouch": "crouch", "dodge": "roll out of the way", "sprint": "hold to sprint",
	"lock": "keep your eyes on a foe", "block": "raise the shield", "aim": "aim", "shoot": "shoot", "reload": "reload", "left": "left hand: grasp, let go", "right": "right hand: grasp, let go"}

var s := {}  ## the settings in use
var pad := Pad.new()
var side := "me"  ## whose side it is on, for foe.gd and shots.gd; a rival is "foe"
var tall: float:
	get:
		return s.tall
var look: Look
var fight: Fight
var hands: Hands
var mode := "air"
var time := 0.0  ## seconds in this mode
var wish := Vector3.ZERO  ## where it wants to go over the ground, 0 to 1 long
var face := 0.0  ## which way it looks, as rotation.y
var heading := Vector3.FORWARD  ## for "auto": the way it runs
var view := 0.0  ## which way the picture looks
var view_up := 0.0  ## and how far up
var face_view := false  ## the camera sets this when the body must look where the picture looks
var foe: Node3D
var low := false
var sprinting := false
var gliding := false
var sliding := false
var skidding := 0.0
var pushing := 0.0
var safe := 0.0  ## seconds nothing can hurt it
var wind := 1.0
var breath := 1.0
var soft := 0.0  ## metres its looks and the camera lag behind a step
var stall := 0.0  ## seconds it holds still because a blow has landed
var own_health := 1.0
var health: float:
	get:
		return Yard.health if Yard.me == self else own_health
var deaths := 0
var checkpoint := Vector3.INF
var checkpoint_face := 0.0
var last_safe := Vector3.ZERO
var ground_normal := UP
var surface := 0.0  ## height of the water it is in
var zone := ""  ## the kind of zone its feet are in
var hold := {}  ## the wall, ledge or ladder it holds on to

var _shape := CylinderShape3D.new()
var _solid := CollisionShape3D.new()
var _ray_query := PhysicsRayQueryParameters3D.new()
var _shape_query := PhysicsShapeQueryParameters3D.new()
var _bump := KinematicCollision3D.new()
var _spot := PhysicsPointQueryParameters3D.new()
var _ask := 0.0  # a jump asked for
var _left := 0  # jumps left in the air
var _leapt := false  # left the ground on purpose
var _rising := false
var _cut := 0.0
var _peak := 0.0
var _no_hold := 0.0  # seconds before it may hold on to something again
var _no_say := 0.0  # seconds the stick has no say (after a wall jump)
var _wall := 0.0  # seconds since a wall was touched, counting down
var _wall_n := Vector3.ZERO
var _to := Vector3.ZERO  # way of a roll or a jump off
var _tired := false
var _rest := 0.0
var _plane := 0.0
var _felt := -100  # the step in which it last felt for zones
var _zone_push := Vector3.ZERO
var _zone_hurt := 0.0
var _burn := 0.0
var _ticks := 0
var _depth := -1.0
var _drown := 0.0
var _line := Vector3.ZERO  # for lanes: a point of the middle one
var _lane := 0
var _pushed := false


func _init(preset := "platformer", changes := {}) -> void:
	s = settings(preset, changes)
	if not s.rival:
		for k in ["run", "jump", "gravity", "gain", "brake", "turn"]:
			s[k] *= Yard.feel.get(k, 1.0)
		for k in ["sprint", "walk", "long_jump"]:
			s[k] *= Yard.feel.get("run", 1.0)
		for k in ["triple", "high_jump"]:
			s[k] *= Yard.feel.get("jump", 1.0)
	name = "Hero"
	pad.human = not s.rival


static func settings(preset: String, changes := {}) -> Dictionary:
	var o: Dictionary = BASE.duplicate(true)
	for more: Dictionary in [PRESETS.get(preset, {}), changes]:
		for k in more:
			if k == "buttons":
				o.buttons.merge(more[k], true)
			else:
				o[k] = more[k]
	return o


## For about(): which button does what with these settings.
static func buttons(preset: String, changes := {}) -> Dictionary:
	var q := settings(preset, changes)
	var o := {}
	for verb in SAYS:
		var b: String = q.buttons.get(verb, "")
		if b and _able(q, verb):
			o[b] = o[b] + "; " + SAYS[verb] if o.has(b) else SAYS[verb]
	return o


static func _able(q: Dictionary, verb: String) -> bool:
	match verb:
		"jump": return q.jump > 0.0 or q.free or q.swim > 0.0 and q.hands == ""
		"strike": return q.weapon != ""
		"heavy": return q.weapon != "" and q.weapon != "bite" and q.heavy > 0.0 and q.shoot == ""
		"use": return true
		"throw": return q.carry and q.throw > 0.0
		"crouch": return q.crouch or q.free
		"dodge": return q.roll > 0.0
		"sprint": return q.sprint > 0.0
		"lock": return q.lock > 0.0
		"block": return q.block and q.shoot == ""
		"aim", "shoot": return q.shoot != ""
		"reload": return q.shoot != "" and q.clip > 0
		"left", "right": return q.hands != ""
	return false


func _ready() -> void:
	face = rotation.y
	heading = Vector3.FORWARD.rotated(UP, face)
	floor_max_angle = deg_to_rad(s.slope)
	wall_min_slide_angle = 0.0  # never sticks to a wall or a door frame it runs against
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
	pad.uses = []
	for verb in s.buttons:
		if s.buttons[verb] and _able(s, verb) and s.buttons[verb] not in pad.uses:
			pad.uses.append(s.buttons[verb])
	_plane = global_position.z
	_line = global_position
	if checkpoint == Vector3.INF:
		checkpoint = global_position
		checkpoint_face = face
	last_safe = global_position
	_peak = global_position.y
	fight = Fight.new(self)
	hands = Hands.new(self)
	look = Look.new()
	look.hero = self
	add_child(look)
	if s.free:
		_go("swim")
	if not s.rival:
		Yard.me = self
		Yard.tall = s.tall
	process_physics_priority = -1  # before foes and the camera


# ---- what a game may ask for ---------------------------------------------------------------------------------------
func put(at: Vector3, yaw := INF) -> void:
	global_position = at
	velocity = Vector3.ZERO
	if yaw != INF:
		face = yaw
		rotation.y = yaw
	_peak = at.y
	soft = 0.0
	hold = {}
	if mode != "off":
		_go("swim" if s.free else "air")
	reset_physics_interpolation()


## Thrown by a spring, a cannon, an explosion.
func launch(v: Vector3) -> void:
	velocity = v
	_go("air")
	did("bounce")
	_leapt = true
	_left = s.jumps - 1
	global_position.y += 0.02


## Hold still, without a say, in a talk or sitting in a car; stop(false) goes on.
func stop(on := true) -> void:
	if on:
		velocity = Vector3.ZERO
		_go("off")
	else:
		_go("swim" if s.free else "air")


## For a body that runs by itself ("auto"): from now on it runs that way, along a line through `at` (its middle lane).
func track(way: Vector3, at := Vector3.INF) -> void:
	heading = Vector3(way.x, 0, way.z).normalized()
	_line = global_position if at == Vector3.INF else at


## Take up another weapon: "sword" "fists", or to shoot with "bow" "gun" "fireball" ..., or "" for none. thing: words for the library ("golden axe").
func wear(kind: String, thing := "") -> void:
	var blade: bool = Fight.BLOWS.has(kind)
	s.weapon = kind if blade else ""
	s.shoot = "" if blade else kind
	s.holds = {"left" if kind == "bow" else "right": thing} if thing else {}
	if blade and s.buttons.strike == "":
		s.buttons.strike = s.buttons.shoot
	fight.stop()
	fight.blows = Fight.BLOWS.get(s.weapon, [])
	fight.rounds = s.clip
	for verb in s.buttons:
		if s.buttons[verb] and _able(s, verb) and s.buttons[verb] not in pad.uses:
			pad.uses.append(s.buttons[verb])
	look.dress()


## Metres of gap a running jump clears when it lands `rise` metres higher, with a little to spare.
func leap(rise := 0.0) -> float:
	var g: float = s.gravity
	var h: float = s.jump
	var t := sqrt(2.0 * h / g)
	for i in s.jumps - 1:
		h += 0.8 * s.jump
		t += sqrt(2.0 * 0.8 * s.jump / g)
	if rise > h - 0.1:
		return 0.0
	return 0.85 * s.run * (t + sqrt(2.0 * (h - rise) / g))


## The highest top it gets onto from flat ground.
func reach() -> float:
	return (s.jump * (1.0 + 0.8 * (s.jumps - 1)) + (1.15 * s.tall if s.ledge else 0.0)) * 0.95


func eye() -> Vector3:
	return global_position + UP * (soft + (0.46 if low else 0.92) * s.tall)


func chest() -> Vector3:
	return global_position + UP * ((0.3 if low else 0.62) * s.tall)


func forward() -> Vector3:
	return Vector3(-sin(face), 0, -cos(face))


## Something hurts it. from: a node or a point. push: how hard it is knocked away. Answers whether it was really hurt.
func take_hit(share: float, from = null, why := "", push := 4.0) -> bool:
	if mode in ["dead", "off"] or safe > 0.0:
		return false
	var at: Vector3 = from.global_position if from is Node3D else from if from is Vector3 else global_position - forward()
	var away := global_position - at
	away = Vector3(away.x, 0, away.z).normalized()
	if mode == "roll" and time < s.roll_safe:
		if not _dodged:
			did("dodge a strike")
		_dodged = true
		return false
	var got := fight.fend(share, from, away)
	if got <= 0.0:
		velocity += away * push * 0.4
		return false
	if got < share:  # only a scratch behind the shield
		_lose(got, why)
		velocity += away * push * 0.4
		return true
	safe = s.mercy
	hands.jolt(push)
	look.hit(at)
	_lose(got, why)
	if mode == "dead":
		return true
	if push > 0.5 and mode != "climb":
		velocity = away * push + UP * minf(push * 0.55, 6.0)
		did("knocked back")
		if mode not in ["swim"]:
			_go("stun")
			fight.stop()
	elif mode in ["climb", "ledge", "wall"] and share > 0.15:
		_no_hold = 0.5
		_go("air")
	return true


## Its blow was caught by a shield at the right moment: it stands open for a while.
func parried(_by: Node) -> void:
	if mode in ["dead", "off"]:
		return
	velocity = -forward() * 2.5
	fight.stop()
	_go("stun")
	time = -0.7


func heal(share: float, why := "") -> void:
	if mode == "dead":
		return
	if Yard.me == self:
		if Yard.health < 0.4 and Yard.things.any(func(t): return t.hurts and is_instance_valid(t.node) and t.node.global_position.distance_to(global_position) < 14.0):
			did("heal in danger")
		Yard.heal(share, why)
	else:
		own_health = minf(1.0, own_health + share)


func die(why: String) -> void:
	if mode == "dead":
		return
	own_health = 0.0
	_go("dead")
	deaths += 1
	fight.stop()
	hands.jolt(99.0)
	foe = null
	if Yard.me == self:
		Yard.died(why)
		Yard.health = 0.0  # the bar stays empty until it is back
	died.emit(why)
	if s.lives > 0 and deaths >= s.lives and Yard.me == self:
		Yard.over(false, "no lives left")


## Alive again, at the checkpoint or at a place given.
func come_back(at := Vector3.INF) -> void:
	own_health = 1.0
	if Yard.me == self:
		Yard.health = 1.0
	wind = 1.0
	breath = 1.0
	safe = 1.0
	_go("air")
	put(checkpoint if at == Vector3.INF else at, checkpoint_face)
	last_safe = global_position
	look.back()
	returned.emit()


# ---- each physics step ---------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	if mode == "off":
		look.step(d)
		return
	pad.read()
	if press("jump"):
		_ask = s.early
	if stall > 0.0:
		stall -= d
		look.step(0.0)
		return
	_count(d)
	wish = _wish(d)
	match mode:
		"ground": _ground(d)
		"air": _air(d)
		"wall": _wall_slide(d)
		"ledge": _ledge(d)
		"pull": _pull(d)
		"climb": _climb(d)
		"swim": _swim(d)
		"roll": _roll(d)
		"swing": _swing(d)
		"pound": _pound(d)
		"stun": _stun(d)
		"dead": _dead(d)
	if s.flat:
		global_position.z = _plane
	if mode != "dead":
		_zones(d)
	if mode != "dead":
		fight.step(d)
		hands.step(d)
		if global_position.y < s.bottom:
			_lost()
	rotation.y = face
	look.step(d)
	if _ticks % 10 == 0 and Yard.me == self:
		_notice(10.0 * d)


## Tells the harness which piece of play (a name of yard/play.json) the player has just done.
func did(what: String) -> void:
	if Yard.me == self:
		Yard.did(what)


## What goes on for a while counts once each time.
func _notice(d: float) -> void:
	var v := _flat().length()
	var ground := mode == "ground"
	var ride := get_platform_velocity().length() if ground else 0.0
	_lasts("ladder" if hold.get("ladder", false) else "climb", mode == "climb", 0.5, d)
	_lasts("swing", mode == "swing", 0.5, d)
	_lasts("swim", mode == "swim" and not s.free, 1.0, d)
	_lasts("dive", mode == "swim" and _depth > 1.6 * s.tall, 0.6, d)
	_lasts("glide", gliding, 0.5, d)
	_lasts("slide", sliding, 0.3, d)
	_lasts("sneak", ground and s.hands == "" and v > 0.3 and v < 1.25 * s.sneak, 1.0, d)
	_lasts("push", pushing > 0.0, 0.5, d)
	_lasts("carry", hands.holds != null and v > 0.5, 1.0, d)
	_lasts("wind", _zone_push.length() > 0.5, 0.4, d)
	_lasts("moving platform", ride > 0.3, 0.5, d)
	_lasts("narrow way", ground and v > 0.4 and _narrow(), 0.8, d)


func _lasts(what: String, on: bool, long: float, d: float) -> void:
	var t: float = _since.get(what, 0.0)
	if on and t < long and t + d >= long:
		did(what)
	_since[what] = t + d if on else 0.0


## A beam, a wall top, a rope bridge: nothing on both sides.
func _narrow() -> bool:
	var out := _flat().normalized().cross(UP) * 0.7
	for k: float in [-1.0, 1.0]:
		var p := global_position + out * k + UP * 0.3
		if _ray(p, p - UP * 1.6):
			return false
	return true


func press(verb: String) -> bool:
	return pad.pressed(s.buttons.get(verb, ""))


func down(verb: String) -> bool:
	return pad.down(s.buttons.get(verb, ""))


func _go(to: String) -> void:
	mode = to
	time = 0.0
	gliding = false
	if to != "ground" and to != "roll":
		sprinting = false


func _count(d: float) -> void:
	_ticks += 1
	_pressing = 0.0 if press("sprint") else _pressing + d if down("sprint") else _pressing
	time += d
	safe = maxf(0.0, safe - d)
	_ask -= d
	_no_hold -= d
	_no_say -= d
	_wall -= d
	pushing -= d
	soft = move_toward(soft, 0.0, (absf(soft) * 11.0 + 0.15) * d)
	_rest += d
	if sprinting and wish and s.stamina > 0.0:
		spend(d / s.stamina)
	elif gliding and s.stamina > 0.0:
		spend(d / (s.stamina * 1.6))
	elif _rest > 0.45:
		wind = minf(1.0, wind + d / 2.2)
	_knees -= d
	if wind <= 0.0:
		if not _tired:
			did("stamina gone")
		_tired = true
	elif wind > 0.35:
		_tired = false


## Use up some stamina; false when there is not enough (a body without "stamina" never tires).
func spend(share: float) -> bool:
	if s.stamina <= 0.0:
		return true
	if _tired or wind <= 0.0:
		return false
	wind = maxf(0.0, wind - share)
	_rest = 0.0
	return true


func _wish(d: float) -> Vector3:
	if pad.human:
		var cam := get_viewport().get_camera_3d()
		if cam:
			var f := -cam.global_basis.z
			view_up = asin(clampf(f.y, -1, 1))
			if absf(f.y) > 0.97:
				f = cam.global_basis.y * -signf(f.y)
			view = atan2(-f.x, -f.z)
	elif pad.aim != null:
		var f: Vector3 = pad.aim - eye()
		view = atan2(-f.x, -f.z)
		view_up = asin(clampf(f.normalized().y, -1, 1))
	else:
		view = face
		view_up = 0.0
	if _no_say > 0.0:
		return Vector3.ZERO
	var p := pad.stick
	if s.steer == "auto":
		var aside := heading.cross(UP)
		var x := p.x * 0.55
		if s.lane > 0.0:
			if absf(p.x) > 0.5 and not _pushed:
				_lane = clampi(_lane + int(signf(p.x)), -1, 1)
			_pushed = absf(p.x) > 0.3
			x = clampf((_lane * s.lane - (global_position - _line).dot(aside)) * 0.9, -0.7, 0.7)
		return heading * (1.0 - 0.3 * maxf(p.y, 0.0)) + aside * x
	if s.steer == "tank" and pad.human:
		if mode in ["ground", "air", "swim"]:
			face -= p.x * minf(s.turn, 3.0) * d
		return forward() * -p.y * (1.0 if p.y < 0.0 else 0.5)
	if p == Vector2.ZERO:
		return pad.way.limit_length(1.0)
	var w := Vector3(p.x, 0, p.y).rotated(UP, view)
	return Vector3(w.x, 0, 0) if s.flat else w


## How fast it wants to go now.
func _pace() -> float:
	var p := wish.length()
	if _knees > 0.0:
		p = minf(p, 0.2)
	if p < 0.03:
		return 0.0
	if s.steer == "auto":
		return s.run * p * (0.9 if low else 1.0)
	var v: float = s.sneak * p / 0.35 if p < 0.35 else lerpf(s.sneak, s.walk, (p - 0.35) / 0.35) if p < 0.7 else lerpf(s.walk, s.run, (p - 0.7) / 0.28) if p < 0.98 else s.run
	if low:
		return minf(v, s.sneak * 1.15)
	if sprinting:
		return s.sprint
	if pushing > 0.0:
		return minf(v, 0.6 * s.walk)
	return minf(v, s.run * fight.slows() * hands.slows() * (0.45 if zone in ["mud", "swamp"] else 0.75 if _depth > 0.3 else 1.0))


func _turn(d: float, much := 1.0) -> void:
	if s.steer == "tank":
		return
	var to := face
	if fight.busy() and fight.toward != Vector3.ZERO:
		to = atan2(-fight.toward.x, -fight.toward.z)
	elif face_view or fight.aiming:
		to = view
		much = 3.0
	elif is_instance_valid(foe) and not sprinting:
		var f := foe.global_position - global_position
		to = atan2(-f.x, -f.z)
	elif wish.length() > 0.03:
		to = atan2(-wish.x, -wish.z)
	face = rotate_toward(face, to, s.turn * much * d)


func _flat() -> Vector3:
	return Vector3(velocity.x, 0, velocity.z)


func _ground(d: float) -> void:
	_duck()
	if s.sprint > 0.0:
		sprinting = down("sprint") and wish.length() > 0.5 and not low and not _tired and not fight.aiming and not fight.blocking and (s.roll <= 0.0 or _pressing > 0.22) and hands.slows() > 0.9
	if _ask > 0.0 and s.jump > 0.0 and fight.slows() > 0.4 and _knees <= 0.0:
		if low and s.long_jump > 0.0 and _flat().length() > 0.7 * s.sneak and wish.length() > 0.7:
			_long_jump()
			return
		if s.high_jump > 0.0 and (skidding > 0.0 or low and _flat().length() < 0.6 and wish.length() < 0.3) and _stand():
			_high_jump(wish.normalized() if skidding > 0.0 else -forward())
			_air(d)
			return
		if not low or _stand():
			var high: float = s.jump
			var how := "jump"
			if s.triple > 0.0 and _row > 0 and time < 0.2 and _flat().length() > 0.6 * s.run:
				how = "second" if _row == 1 else "triple"
				high = lerpf(s.jump, s.triple, 0.35) if _row == 1 else float(s.triple)
			_row = {"jump": 1, "second": 2, "triple": 0}[how]
			_jump(high, how)
			_air(d)
			return
	if s.roll > 0.0 and _tapped("dodge") and not low and hands.holds == null and spend(0.18):
		_to = wish.normalized() if wish.length() > 0.1 else forward()
		if wish.length() > 0.1 and foe == null:
			face = atan2(-_to.x, -_to.z)
		_go("roll")
		_dodged = false
		did("roll")
		fight.stop()
		return
	if s.climb > 0.0 and wish.length() > 0.3 and _no_hold <= 0.0 and _ticks % 2 == 0 and _find_climb(wish.normalized()):
		return
	var to := wish.normalized() * _pace()
	var flat := _flat()
	var speed := flat.length()
	var grip := 0.12 if zone == "ice" else 1.0
	if to and ground_normal.y < 0.99 and _deep() <= 0.0:  # uphill is slower, downhill faster
		to *= clampf(1.0 + 0.6 * ground_normal.dot(wish.normalized()) / ground_normal.y, 0.5, 1.25)
	if skidding <= 0.0 and s.skid and speed > 0.65 * s.run and to.length() > 0.5 * s.run and to.dot(flat) < -0.5 * speed * to.length() and not face_view and foe == null and s.steer != "auto":
		skidding = 0.6
		did("skid")
	sliding = low and s.slide > 0.0 and speed > (1.2 * s.sneak if sliding else 0.75 * s.run)
	if skidding > 0.0:  # turning round at full speed: the feet slide on first
		skidding -= d
		flat = flat.move_toward(Vector3.ZERO, 0.75 * s.brake * grip * d)
		if flat.length() < 0.9 or to.dot(flat) > 0.0 or sliding:
			skidding = 0.0
	elif sliding:  # on the seat of its trousers: slopes pull, the stick only steers
		flat += Vector3(ground_normal.x, 0, ground_normal.z) * ground_normal.y * s.gravity * d
		flat = (flat + wish * 7.0 * d).normalized() * maxf(0.0, minf(flat.length(), 2.2 * s.run) - s.slide * grip * d)
		face = rotate_toward(face, atan2(-flat.x, -flat.z), 6.0 * d)
	else:
		_turn(d)
		var slower := to.length() < speed or to.dot(flat) < 0.0
		flat = flat.move_toward(to, (s.brake if slower else s.gain * (1.0 - 0.5 * minf(speed / s.run, 1.0))) * grip * d)
	var lunge := fight.lunge()
	velocity = lunge if lunge != Vector3.ZERO else flat
	_walk(d)
	if not is_on_floor():
		skidding = 0.0
		_go("air")
		_leapt = false
		_left = s.jumps - 1
		_peak = global_position.y
		if s.climb > 0.0 and _no_hold <= 0.0 and wish.length() > 0.1:  # over the head of a ladder: turn round and hold on
			var back := flat.normalized()
			var foot := global_position + back * 0.1 - UP * 0.5
			var hit := _climb_ray(foot, foot - back * (2.0 * s.wide + 0.4))
			if hit:
				_hang_on(hit)
		return
	ground_normal = get_floor_normal()
	if ground_normal.y < 0.2:  # beside a rolling body the engine now and then says it stands on the floor, but not on which
		ground_normal = UP
	_left = s.jumps - 1
	if _ticks % 20 == 0 and ground_normal.y > 0.9 and safe <= 0.0 and get_floor_node_still():
		last_safe = global_position
	if _deep() > 0.66 * s.tall and s.swim > 0.0:
		_go("swim")


func get_floor_node_still() -> bool:
	return get_platform_velocity().length_squared() < 0.0001


## Moves over the ground with the speed it has, up and down steps, pushing what can be pushed.
func _walk(d: float) -> void:
	var go := _flat() * d
	var was := global_position.y
	if go.length_squared() > 1e-7 and _step_up(go):
		var v := velocity
		velocity = Vector3.ZERO
		move_and_slide()
		velocity = v
	else:
		var v := velocity
		move_and_slide()
		_touch(v)
	if is_on_floor():
		var n := get_floor_normal()
		var slope := -(n.x * go.x + n.z * go.z) / maxf(n.y, 0.3)
		var jump := global_position.y - was - slope - get_platform_velocity().y * d
		if absf(jump) > 0.02:
			soft = clampf(soft - jump, -0.6, 0.6)


func _step_up(go: Vector3) -> bool:
	if not test_move(global_transform, go, _bump) or _bump.get_normal().y > 0.65 or _bump.get_collider() is RigidBody3D or _bump.get_collider() is CharacterBody3D:
		return false
	var at := global_transform
	var lift: float = s.step
	if test_move(at, UP * lift, _bump):
		lift = _bump.get_travel().y
	at.origin.y += lift
	var on := go.normalized() * maxf(go.length(), 0.06)
	if test_move(at, on):
		return false
	at.origin += on
	if not test_move(at, UP * -lift, _bump) or _bump.get_normal().y < cos(floor_max_angle):
		return false
	var rise := lift + _bump.get_travel().y
	if rise < 0.015:
		return false
	global_position = at.origin + _bump.get_travel()
	return true


## What it ran into: crates are pushed, foes under the feet stomped on.
func _touch(v: Vector3) -> void:
	for i in get_slide_collision_count():
		var c := get_slide_collision(i)
		var b := c.get_collider()
		if b == null:
			continue
		var n := c.get_normal()
		if n.y > 0.5:
			if s.stomp > 0.0 and v.y < -1.5 and mode in ["air", "pound"] and not b.is_in_group("mild"):
				var who := Fight.can_take(b)
				if who and who != self:
					fight.give(who, s.stomp * s.power * (2.0 if mode == "pound" else 1.0), "jumped on", 2.0)
					_jump(s.jump * (0.9 if down("jump") else 0.45), "stomp")
			continue
		if s.steer == "auto" and absf(n.y) < 0.4 and v.dot(-n) > 0.6 * s.run:
			bumped.emit(b)
		if absf(n.y) > 0.4 or s.push <= 0.0 or wish.dot(-n) < 0.4:
			continue
		var way := Vector3(-n.x, 0, -n.z).normalized()
		if b is RigidBody3D and not b.freeze and b.mass <= s.push:
			pushing = 0.2
			var pace: float = 0.62 * s.walk
			b.sleeping = false
			b.linear_velocity = Vector3(way.x * pace, minf(b.linear_velocity.y, 0.0), way.z * pace)
			b.angular_velocity *= 0.3
		elif b.has_method("pushed"):
			pushing = 0.2
			b.pushed(self, way, 0.6 * s.walk)


var _sail := false
var _row := 0  # running jumps in a row
var _knees := 0.0  # seconds it still kneels after a deep fall
var _dodged := false
var _since := {}
var _pressing := 0.0  # how long the sprint button was held, last time


func _tapped(verb: String) -> bool:  # the same button rolls when tapped and sprints when held
	if s.sprint <= 0.0 or s.buttons.sprint != s.buttons.dodge:
		return press(verb)
	return pad.released(s.buttons[verb]) and _pressing <= 0.22


func _fit(high: float) -> void:
	_shape.height = high
	_solid.position.y = 0.5 * high


func _duck() -> void:
	var want: bool = s.crouch and down("crouch") and hands.holds == null and not (s.shoot and s.buttons.crouch == s.buttons.aim)
	if want and not low:
		low = true
		_fit(0.55 * s.tall)
	elif low and not want:
		_stand()


## Straighten up if there is room.
func _stand() -> bool:
	if low:
		if test_move(global_transform, UP * (0.45 * s.tall + 0.01)):
			return false
		low = false
		_fit(s.tall)
	return true


func _jump(height: float, how: String) -> void:
	velocity.y = sqrt(2.0 * s.gravity * height)
	_cut = sqrt(2.0 * s.gravity * height * s.tap)
	_rising = how != "stomp"
	_sail = false
	_leapt = true
	_ask = 0.0
	if mode != "air":
		_go("air")
	time = 0.0
	_peak = global_position.y
	jumped.emit(how)
	if JUMPS.has(how):
		did(JUMPS[how])
	look.jump(how)


## Out of a skid or a crouch: nearly straight up, with a somersault.
func _high_jump(way: Vector3) -> void:
	skidding = 0.0
	_jump(s.high_jump, "high")
	velocity.x = way.x * 0.3 * s.run
	velocity.z = way.z * 0.3 * s.run
	if way.dot(forward()) > -0.9 or wish.length() > 0.3:
		face = atan2(-way.x, -way.z)
	_no_say = 0.12


func _long_jump() -> void:
	low = false
	_fit(s.tall)
	var high: float = 0.55 * s.jump
	var way := wish.normalized()
	_jump(high, "long")
	_rising = false
	var t: float = 2.0 * velocity.y / s.gravity
	velocity.x = way.x * s.long_jump / t
	velocity.z = way.z * s.long_jump / t
	face = atan2(-way.x, -way.z)
	_no_say = 0.6 * t
	sliding = false


func _air(d: float) -> void:
	_peak = maxf(_peak, global_position.y)
	sliding = false
	if low:
		_stand()
	if _ask > 0.0 and s.jump > 0.0 and time > 0.0:
		if not _leapt and time < s.grace:
			_jump(s.jump, "jump")
		elif s.wall_jump and _wall > 0.0:
			_wall_jump()
		elif _left > 0 and fight.slows() > 0.4:
			_left -= 1
			velocity.y = 0.0
			_jump(0.8 * s.jump, "double")
	if s.pound > 0.0 and press("crouch") and time > 0.05:
		velocity = Vector3.ZERO
		_go("pound")
		fight.stop()
		return
	if _rising and not down("jump"):
		velocity.y = minf(velocity.y, _cut)
		_rising = false
	if velocity.y <= 0.0:
		_rising = false
	_sail = down("jump") and (_sail or press("jump") and time > 0.1)  # a new press in the air opens the glider
	gliding = _sail and s.glide > 0.0 and velocity.y < 0.0 and not _tired and hands.holds == null
	_turn(d, 0.7)
	var flat := _flat()
	var to := wish.normalized() * maxf(_pace(), flat.length() if wish.dot(flat) > 0.0 else 0.0)
	if _no_say <= 0.0:
		flat = flat.move_toward(to, s.gain * s.air * d * (1.0 if wish.length() > 0.05 else 0.25))
	velocity.x = flat.x
	velocity.z = flat.z
	var g: float = s.gravity
	if gliding:
		velocity.y = move_toward(velocity.y, -s.glide, 70.0 * d)
		_peak = global_position.y
		g = 0.0
	velocity.y = maxf(velocity.y - 0.5 * g * d, -s.fall)
	var v := velocity
	move_and_slide()
	if is_on_floor() and v.y <= 0.05:
		_land(v)
		return
	if mode != "air":
		return
	velocity.y = maxf(velocity.y - 0.5 * g * d, -s.fall)
	_touch(v)
	if mode != "air" or time == 0.0 and _leapt and velocity.y > 0.0:
		return
	if is_on_wall():
		_wall_n = get_wall_normal()
		if absf(_wall_n.y) < 0.2:
			_wall = 0.12
		elif _wall_n.y > 0.3 and velocity.y < 0.5:  # too steep to stand on: down it goes
			sliding = true
			_peak = global_position.y
			face = rotate_toward(face, atan2(-_wall_n.x, -_wall_n.z), 5.0 * d)
	if s.swim > 0.0 and velocity.y < 1.0 and _deep() > 0.7 * s.tall:
		velocity.y *= 0.3
		_go("swim")
		look.splash()
		return
	if _no_hold > 0.0:
		return
	var way := wish.normalized() if wish.length() > 0.2 else forward()
	if s.climb > 0.0 and wish.length() > 0.2 and _find_climb(way):
		return
	if _find_rope():
		return
	if s.ledge and velocity.y < 1.5 and hands.holds == null and wish.dot(way) >= 0.0:
		var l := _find_ledge(way)
		if l and l.high > 0.36 * s.tall:
			_hold_ledge(l)
			return
	if s.wall_slide > 0.0 and velocity.y < 0.0 and _wall > 0.1 and wish.dot(-_wall_n) > 0.3 and not b_is_loose():
		_go("wall")


func b_is_loose() -> bool:
	var c := get_last_slide_collision()
	return c != null and (c.get_collider() is RigidBody3D or c.get_collider() is CharacterBody3D)


func _land(v: Vector3) -> void:
	var deep := _peak - global_position.y
	_go("ground")
	velocity.y = 0.0
	_left = s.jumps - 1
	landed.emit(-v.y)
	look.land(-v.y)
	if _deep() < 0.3 and s.hard > 0.0 and deep > s.hard:
		_knees = 0.35
		velocity *= 0.3
		did("hard landing")
	if s.fall_safe > 0.0 and deep > s.fall_safe and _deep() < 0.3:
		_lose((deep - s.fall_safe) * s.fall_hurt, "fell too deep")


# ---- ropes ----------------------------------------------------------------------------------------------------------
func _grip() -> Vector3:  # where the hands hold a rope, seen from the feet
	return UP * 0.8 * s.tall + forward() * 0.17 * s.tall


func _find_rope() -> bool:
	if hands.holds != null or _ticks % 2 == 1:
		return false
	for r in get_tree().get_nodes_in_group("rope"):
		var grip := global_position + _grip()
		var n: Array = r.near(grip)
		if n[1] < 0.6 and not is_instance_valid(r.by):
			hold = {"rope": r, "down": n[0]}
			r.by = self
			fight.stop()
			_go("swing")
			_left = s.jumps - 1
			return true
	return false


## A pendulum: the hands stay at the same place of the rope, gravity and the stick do the rest.
func _swing(d: float) -> void:
	var r = hold.get("rope")
	if not is_instance_valid(r):
		_go("air")
		return
	var top: Vector3 = r.global_position
	var up := _grip()
	velocity.y -= s.gravity * d
	velocity += wish * 5.5 * d
	velocity *= 1.0 - 0.12 * d
	var way: Vector3 = (global_position + up - top).normalized()
	velocity -= way * velocity.dot(way)
	move_and_slide()
	way = (global_position + up - top).normalized()
	if way.y > -0.15:  # never over the top
		way = Vector3(way.x, -0.15, way.z).normalized()
	hold.down = clampf(hold.down, 0.8, r.long - 0.15)
	move_and_collide(top + way * hold.down - up - global_position)
	r.at = (global_position + up - top).normalized()
	r.speed = velocity / hold.down
	_peak = global_position.y
	if _flat().length() > 1.0:
		var ahead := wish if wish.length() > 0.3 else _flat()
		face = rotate_toward(face, atan2(-ahead.x, -ahead.z), 4.0 * d)
	if _ask > 0.0 and time > 0.15 or press("crouch"):
		var on := velocity
		_no_hold = 0.5
		if _ask > 0.0:
			_jump(0.35 * s.jump, "jump")
			_rising = false
			velocity += on * Vector3(1.1, 0.0, 1.1) + UP * maxf(on.y, 0.0)
		else:
			_go("air")


func _wall_jump() -> void:
	var n := Vector3(_wall_n.x, 0, _wall_n.z).normalized()
	_jump(0.9 * s.jump, "wall")
	_rising = false
	velocity.x = n.x * s.run * 0.95
	velocity.z = n.z * s.run * 0.95
	face = atan2(-n.x, -n.z)
	_no_say = 0.22
	_wall = 0.0


func _wall_slide(d: float) -> void:
	if _ask > 0.0 and s.wall_jump:
		_wall_jump()
		return
	velocity = -_wall_n * 0.6 + UP * maxf(velocity.y - 0.5 * s.gravity * d, -s.wall_slide)
	face = rotate_toward(face, atan2(_wall_n.x, _wall_n.z), 15.0 * d)
	var v := velocity
	move_and_slide()
	if is_on_floor():
		_land(v)
		return
	if is_on_wall():
		_wall = 0.12
		_wall_n = get_wall_normal()
	if s.ledge:
		var l := _find_ledge(-_wall_n)
		if l and l.high > 0.36 * s.tall:
			_hold_ledge(l)
			return
	_peak = global_position.y
	if _wall <= 0.0 or wish.dot(_wall_n) > 0.3 or wish.length() < 0.1 and time > 0.15:
		_go("air")


# ---- ledges ---------------------------------------------------------------------------------------------------------
func _ray(a: Vector3, b: Vector3, mask := 9, areas := false) -> Dictionary:
	_ray_query.from = a
	_ray_query.to = b
	_ray_query.collision_mask = mask
	_ray_query.collide_with_areas = areas
	_ray_query.collide_with_bodies = not areas
	return get_world_3d().direct_space_state.intersect_ray(_ray_query)


## Is there room for a body this high, standing at that point?
func room(at: Vector3, high: float) -> bool:
	var c := CylinderShape3D.new()
	c.radius = 0.9 * s.wide
	c.height = high - 0.06
	_shape_query.shape = c
	_shape_query.transform = Transform3D(Basis.IDENTITY, at + UP * (0.5 * high + 0.03))
	_shape_query.collision_mask = 9
	return get_world_3d().direct_space_state.intersect_shape(_shape_query, 1).is_empty()


## A top edge in front, within reach of the hands.
func _find_ledge(f: Vector3, lowest := 0.3, highest := 1.22, deep := 0.24) -> Dictionary:
	var p := global_position
	var over: Vector3 = p + f * (s.wide + deep)
	var top := _ray(Vector3(over.x, p.y + highest * s.tall, over.z), Vector3(over.x, p.y + lowest * s.tall, over.z))
	if top.is_empty() or top.normal.y < 0.75 or top.collider is RigidBody3D or top.collider is CharacterBody3D:
		return {}
	var at := Vector3(p.x, top.position.y - 0.07, p.z)
	var side := _ray(at, at + f * (s.wide + deep + 0.21))
	if side.is_empty() or absf(side.normal.y) > 0.35:
		return {}
	var n := Vector3(side.normal.x, 0, side.normal.z).normalized()
	var stand: Vector3 = side.position - n * (s.wide + 0.06)
	stand.y = top.position.y + 0.02
	if not room(stand, 0.55 * s.tall):
		return {}
	var b: Node3D = side.collider
	return {"n": n, "at": Vector3(side.position.x, top.position.y, side.position.z), "stand": stand, "body": b, "here": b.global_transform.affine_inverse(), "high": top.position.y - p.y}


func _hold_ledge(l: Dictionary) -> void:
	hold = l
	hold.at = l.here * l.at
	hold.stand = l.here * l.stand
	hold.n = l.here.basis * l.n
	velocity = Vector3.ZERO
	fight.stop()
	_left = s.jumps - 1
	did("ledge grab")
	if l.high < 0.8 * s.tall:  # low enough to go straight over
		_start_pull()
	else:
		_go("ledge")


func _world(v: Vector3) -> Vector3:
	return hold.body.global_transform * v if is_instance_valid(hold.body) else v


func _start_pull() -> void:
	hold.from = hold.body.global_transform.affine_inverse() * global_position
	hold.long = clampf(0.2 + 0.17 * (_world(hold.stand).y - global_position.y), 0.26, 0.65)
	_go("pull")


func _ledge(d: float) -> void:
	if not is_instance_valid(hold.body):
		_go("air")
		return
	var n: Vector3 = (hold.body.global_basis * hold.n).normalized()
	var at := _world(hold.at)
	var to: Vector3 = at + n * (s.wide + 0.04) - UP * (1.12 * s.tall)
	global_position = global_position.lerp(to, 1.0 - exp(-22.0 * d))
	face = rotate_toward(face, atan2(n.x, n.z), 14.0 * d)
	velocity = Vector3.ZERO
	_peak = global_position.y
	if time < 0.18:
		return
	var toward := wish.dot(-n)
	if _ask > 0.0 and toward < -0.4:
		_wall_n = n
		_wall_jump()
		_no_hold = 0.3
	elif _ask > 0.0 or toward > 0.6:
		_ask = 0.0
		_start_pull()
	elif press("crouch") or toward < -0.6:
		_no_hold = 0.45
		_leapt = true
		_go("air")
	else:
		var side := n.cross(UP)
		var go := wish.dot(side)
		if absf(go) > 0.3:  # hand over hand along the edge
			var was := global_position
			global_position += side * signf(go) * 1.1 * d
			var l := _find_ledge(-n, 0.9, 1.3)
			if l and l.body == hold.body and not test_move(global_transform, side * signf(go) * 0.05):
				hold.at = l.here * l.at
				hold.stand = l.here * l.stand
				hold.n = l.here.basis * l.n
				velocity = side * signf(go) * 1.1
			else:
				global_position = was


func _pull(_d: float) -> void:
	if not is_instance_valid(hold.body):
		_go("air")
		return
	var k := clampf(time / hold.long, 0.0, 1.0)
	var a := _world(hold.from)
	var b := _world(hold.stand)
	var up := smoothstep(0.0, 0.62, k)
	var on := smoothstep(0.5, 1.0, k)
	var was := global_position
	global_position = Vector3(lerpf(a.x, b.x, on), lerpf(a.y, b.y, up), lerpf(a.z, b.z, on))
	velocity = (global_position - was) * 60.0
	_peak = global_position.y
	if k >= 1.0:
		velocity = Vector3.ZERO
		if not room(b, s.tall):
			low = true
			_fit(0.55 * s.tall)
		_go("ground")
		move_and_slide()


# ---- ladders, poles, vines -------------------------------------------------------------------------------------------
func _climb_ray(a: Vector3, b: Vector3) -> Dictionary:
	var hit := _ray(a, b)
	if hit and _climbable(hit.collider):
		return hit
	hit = _ray(a, b, 24, true)
	return hit if hit and _climbable(hit.collider) else {}


static func _climbable(c: Node) -> bool:
	return c.is_in_group("climb") or c.get_meta("kind", "") == "ladder" or c.get_parent() is Node3D and c.get_parent().is_in_group("climb")


func _find_climb(f: Vector3) -> bool:
	if hands.holds:
		return false
	var a: Vector3 = global_position + UP * 0.5 * s.tall
	var hit := _climb_ray(a, a + f * (s.wide + 0.28))
	if hit.is_empty() or absf(hit.normal.y) > 0.5 or f.dot(-hit.normal) < 0.5 and not hit.collider.is_in_group("pole"):
		return false
	_hang_on(hit)
	return true


func _hang_on(hit: Dictionary) -> void:
	var n := Vector3(hit.normal.x, 0, hit.normal.z).normalized()
	var name_: String = (str(hit.collider.get_meta("kind", "")) + hit.collider.name + hit.collider.get_parent().name).to_lower()
	hold = {"n": n, "body": hit.collider, "ladder": "ladder" in name_}
	velocity = Vector3.ZERO
	fight.stop()
	if low:
		_stand()
	_go("climb")


func _climb(d: float) -> void:
	if not is_instance_valid(hold.body):
		_go("air")
		return
	var n: Vector3 = hold.n
	if hold.body.is_in_group("pole"):
		n = global_position - hold.body.global_position
		n = Vector3(n.x, 0, n.z).normalized()
	var a: Vector3 = global_position + UP * 0.62 * s.tall
	var hit := _climb_ray(a + n * 0.1, a - n * (s.wide + 0.6))
	var under := _climb_ray(global_position + UP * 0.12 + n * 0.1, global_position + UP * 0.12 - n * (s.wide + 0.6))
	if hit:
		n = Vector3(hit.normal.x, 0, hit.normal.z).normalized()
		hold.n = n
	face = rotate_toward(face, atan2(n.x, n.z), 12.0 * d)
	_peak = global_position.y
	_left = s.jumps - 1
	if _ask > 0.0 and time > 0.12:
		_no_hold = 0.35
		_wall_n = n
		_wall_jump()
		return
	if press("crouch"):
		_no_hold = 0.4
		_leapt = true
		_go("air")
		return
	var up := wish.dot(-n)
	var side := n.cross(UP)
	var aside := wish.dot(side)
	if time < 0.12:
		up = maxf(up, 0.0)
	if absf(up) < 0.25 * absf(aside):
		up = 0.0
	if hit.is_empty() and up > 0.0:  # its head is above the top
		var l := _find_ledge(-n, -0.1, 1.2)
		if l.is_empty():
			l = _find_ledge(-n, -0.1, 1.2, 0.6)  # the ladder leans a little before its wall
		if l:
			_hold_ledge(l)
			_start_pull()
			return
		if under.is_empty():
			_no_hold = 0.3
			_go("air")
			return
		up = 0.0
	if hit.is_empty() and under.is_empty():
		_go("air")
		return
	var at: Vector3 = hit.position if hit else under.position
	var gap: float = (global_position - at).dot(n) - (s.wide + 0.05)
	velocity = UP * up * s.climb + side * aside * 0.6 * s.climb - n * gap * 10.0
	var was := global_position
	move_and_slide()
	if absf(aside) > 0.1 and not hold.body.is_in_group("pole"):  # not past its side edge
		var b: Vector3 = global_position + UP * 0.62 * s.tall
		if hit and _climb_ray(b + n * 0.1, b - n * (s.wide + 0.6)).is_empty():
			global_position.x = was.x
			global_position.z = was.z
	if up < 0.0 and is_on_floor() and time > 0.12:
		_no_hold = 0.3
		_go("ground")


# ---- water ----------------------------------------------------------------------------------------------------------
## How far the feet are under water (below 0: in the dry).
func _deep() -> float:
	if s.free:
		return 100.0
	_feel()
	return _depth


## What zones are at its feet?
func _feel() -> void:
	if _ticks - _felt < (1 if _depth > 0.0 else 3):
		return
	_felt = _ticks
	_depth = -1.0
	zone = ""
	_zone_push = Vector3.ZERO
	_zone_hurt = 0.0
	if get_tree().get_first_node_in_group("zone") == null:
		return
	_spot.position = global_position + UP * 0.05
	for hit in get_world_3d().direct_space_state.intersect_point(_spot, 6):
		var a: Node3D = hit.collider
		if not a.is_in_group("zone"):
			continue
		zone = a.get_meta("kind", "")
		_zone_push += a.get_meta("push", Vector3.ZERO)
		_zone_hurt = maxf(_zone_hurt, a.get_meta("hurt", 0.0))
		if zone == "water":
			surface = a.get_meta("top", global_position.y)
			_depth = maxf(_depth, surface - global_position.y)
	if _depth > 0.0:
		zone = "water"


func _zones(d: float) -> void:
	_feel()
	if _zone_push != Vector3.ZERO and mode in ["ground", "air", "swim", "wall"]:
		var v := velocity
		velocity = _zone_push
		var y := velocity.y
		velocity.y = 0.0
		move_and_collide(velocity * d)
		velocity = v
		if y > 3.0 and mode == "ground":  # strong enough to lift it off its feet
			_go("air")
		if y > 0.0 and mode == "air":
			velocity.y = move_toward(velocity.y, y, (s.gravity + 12.0) * d)
	if _zone_hurt > 0.0:
		_burn -= d
		if _burn <= 0.0:
			_burn = 0.4
			look.tint(Color(1, 0.35, 0.1), 0.25)
			_lose(_zone_hurt * 0.4, "burnt by the " + zone if zone == "lava" else "the " + zone)
			if zone == "lava" and mode in ["ground", "air"] and s.jump > 0.0:
				_jump(0.7 * s.jump, "hop")
	else:
		_burn = 0.0


func _swim(d: float) -> void:
	var deep := _deep()
	if deep < 0.45 * s.tall:
		_go("ground" if is_on_floor() else "air")
		_leapt = true
		_peak = global_position.y
		return
	var under: bool = deep > 0.98 * s.tall
	var fast: float = s.swim
	if s.sprint > 0.0 and s.free:
		sprinting = down("sprint") and wish.length() > 0.3 and not _tired
		if sprinting:
			fast = s.sprint
	var to := wish * fast
	var lift := float(down("jump")) - float(down("crouch"))
	if under and pad.stick.y < 0.0 and pad.human and s.steer == "camera":  # forward goes where the picture looks
		var ahead := Vector3(-sin(view), 0, -cos(view)) * -pad.stick.y * fast
		to += ahead * (cos(view_up) - 1.0) + UP * sin(view_up) * -pad.stick.y * fast
	elif under and not pad.human and pad.aim != null:
		to.y = sin(view_up) * wish.length() * fast
	to.y += lift * 0.75 * fast
	_turn(d, 0.6)
	if not under and lift >= 0.0 and to.y > -0.3:  # afloat, head out
		var rest: float = surface - 0.8 * s.tall
		velocity.x = move_toward(velocity.x, to.x, 9.0 * d)
		velocity.z = move_toward(velocity.z, to.z, 9.0 * d)
		velocity.y = lerpf(velocity.y, clampf((rest - global_position.y) * 5.0, -1.5, 2.0), 1.0 - exp(-9.0 * d))
		if _ask > 0.0 and s.jump > 0.0:
			_jump(0.45 * s.jump, "hop")
			look.splash()
			return
	else:
		if not s.free and lift == 0.0 and to.length() < 0.1:
			to.y = 0.35
		velocity = velocity.move_toward(to, (s.gain if s.free else 8.0) * d)
	move_and_slide()
	_peak = global_position.y
	if not s.free and wish.length() > 0.3 and not under and _no_hold <= 0.0:
		var f := wish.normalized()
		if s.climb > 0.0 and _find_climb(f):
			return
		var l := _find_ledge(f, 0.4, 1.25)
		if l:
			_hold_ledge(l)
			_start_pull()
			return
	if s.breath > 0.0:
		if deep > 1.02 * s.tall:
			breath = maxf(0.0, breath - d / s.breath)
			if breath <= 0.0:
				_drown -= d
				if _drown <= 0.0:
					_drown = 1.0
					_lose(0.15, "no air under water")
		else:
			breath = minf(1.0, breath + d / 1.2)
			_drown = 0.0


# ---- short moves ----------------------------------------------------------------------------------------------------
func _roll(d: float) -> void:
	var k: float = time / s.roll_time
	var v: Vector3 = _to * s.roll / s.roll_time * (1.5 - k)
	velocity = Vector3(v.x, velocity.y if not is_on_floor() else 0.0, v.z)
	if is_on_floor():
		_walk(d)
	else:
		velocity.y -= s.gravity * d
		move_and_slide()
	if k >= 1.0:
		_peak = global_position.y
		_leapt = false
		velocity = _to * minf(s.run, _pace())
		_go("ground" if is_on_floor() else "air")


func _pound(d: float) -> void:
	if time < 0.2:
		velocity = Vector3.ZERO
		return
	velocity = UP * -s.pound
	var v := velocity
	move_and_slide()
	_touch(v)
	if mode == "pound" and is_on_floor():
		_go("stun")
		time = 0.12
		velocity = Vector3.ZERO
		landed.emit(-v.y)
		look.boom()
		fight.burst(1.9, 1.6, "a pound on the ground")
	elif _deep() > 0.7 * s.tall:
		_go("swim")
		look.splash()


func _stun(d: float) -> void:
	var flat := _flat().move_toward(Vector3.ZERO, (14.0 if is_on_floor() else 3.0) * d)
	velocity = Vector3(flat.x, velocity.y - s.gravity * d, flat.z)
	move_and_slide()
	if time > 0.32 and is_on_floor() or time > 0.7:
		_leapt = false
		_peak = global_position.y
		_go("ground" if is_on_floor() else "air")


func _dead(d: float) -> void:
	var flat := _flat().move_toward(Vector3.ZERO, 9.0 * d)
	velocity = Vector3(flat.x, velocity.y - s.gravity * d if _depth < 0.5 else -0.4, flat.z)
	if global_position.y > s.bottom - 5.0:
		move_and_slide()
	if time > s.dead and s.dead > 0.0 and not (Yard.me == self and Yard.ended) and not s.rival:
		come_back()


func _lose(share: float, why: String) -> void:
	if Yard.me == self:
		Yard.hurt(share, why)
	else:
		own_health = maxf(0.0, own_health - share)
	hurt.emit(share, why)
	if health <= 0.0001:
		die(why)


func _lost() -> void:
	if s.bottom_costs >= 1.0:
		die("fell into the depths")
		return
	_lose(s.bottom_costs, "fell into the depths")
	if mode != "dead":
		put(last_safe)
		safe = 1.0
		returned.emit()
