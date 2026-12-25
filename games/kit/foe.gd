extends CharacterBody3D
## FOES: any animated creature of the library as a living opponent (or a friend who fights for you).
##
##     const Foe := preload("res://kit/foe.gd")
##     var w := Foe.new("wolf", {"does": "patrol", "path": [a, b, c], "drops": ["heart"]})   # a kind, and what to change about it
##     w.position = Vector3(3, 0, -8)                                                       # its feet
##     add_child(w)                                                                         # tells Yard.thing by itself
##     w.died.connect(func(f): Yard.gain(0.1, "beat the wolf"))
##
## KINDS   rat spider slime spiky bat wasp skeleton bones goblin wolf archer mage knight zombie orc ghost robot turret bull giant
##         ("bones" is a skeleton that lies under the ground until you come near). See KINDS below: a kind is one row of numbers.
##         Every variable under "settings" can be changed the same way, {"hearts": 5, "tall": 2.4, "look": ["orc"], "run": 6.0}, also while it lives.
## HARDER  Yard.hard makes them quicker, stronger, more of them strike at once and gives less warning. {"level": 0.9} for one alone.
## BLOWS   "attacks" is a list; what is left out is taken from BLOW below. {"do": "swing", "clip": "attack1", "wind": 0.6, "reach": 1.8, "hurts": 0.15}
##         do:  swing  everything in front (reach metres, arc degrees), it steps into it         lunge  darts forward (dash m/s for hit seconds)
##              slam   everything around (reach)                               leap   jumps at you (air seconds), lands on the marked ring
##              charge runs straight on (dash m/s, at most long metres); a wall leaves it dizzy for open seconds
##              spin   whirls after you for hit seconds                        shoot  shots.gd: shot "arrow", count, spread degrees, each seconds apart
##              call   a function of yours: "run": func(foe): ...
##         Every blow is announced: wind seconds (0.35 at the least) with a raised pose, a glow (orange; red cannot be blocked)
##         and, with "mark": true, a warning on the ground. In the last third of it the direction is fixed: step aside.
##         wave > 0: a ring runs that far over the ground, jump over it. then: "name" goes on with the blow of that name at once.
## SENSES  sight metres within cone degrees unless a wall is between, hearing metres for somebody running (sneak and it hears nothing).
##         First "?", then "!", then it comes, and calls friends within calls metres. Out of sight it follows you for nerve seconds, searches, goes home.
## DOES    while nothing is wrong: "stand" "patrol" (path: places or names of Yard spots) "wander" (roam metres) "sleep" "under" "follow" (stays by you)
## HARM    foe.take_hit(share, from, why, push): a share of a person's health, 0.25 (a plain blow of hero.gd) is one heart; a whole number counts
##         hearts: take_hit(1). True if it hurt. foe.burn(3.0), foe.stun(2.0), foe.fling(velocity). With guard it holds its shield up between
##         blows: strike from behind, after its own blow, or hard (0.5) which breaks the guard. Small ones (weight under 1) can be picked up while
##         they are dizzy and thrown (group "carry"). Whoever lands on its head hurts it and bounces off: a body of hero.gd with "stomp" as hard as
##         its own numbers say, a player of your own by the foe's setting stomp (hearts; 0: not at all). With spikes it pricks instead.
##         What is of its own side never hurts it. One light hit does not stop a blow that has begun, two do; after reeling it strikes back.
## FRIENDS {"side": "me", "does": "follow"}: fights with you against all others. Any other word for side is a camp of its own.
## READ    foe.mode ("calm" "notice" "chase" "wind" "hit" "rest" "hop" "hurt" "open" "flung" "search" "home" "flee" "held" "under" "dead"), hearts, target
##         signals died(foe), noticed(foe), hurt(foe, hearts_lost), begins(foe, blow)
## WANTS   in your wants():   return [Foe.away(self)] if Foe.away(self) else [w.want()]
##         w.want() is "go and beat it" with the metres left (way to striking distance + 4 m a heart); Foe.away(node) is {} or "get away from them"
##         when health is low; Foe.near(node, 12.0) is the nearest one that hunts you, or null.
## ROADS   it follows your trail round corners and goes along a wall until the way is free (14 m of wall within the usual nerve of 6 s; longer
##         walls want more nerve). Out of a dead end it finds only by Yard.spot and Yard.road, which it takes after 5 s without seeing you: give it
##         nerve 12 or more there. It does not run off edges (edges = true: it does).
## NOT TRIED YET   "do": "call", drops "treat", a path given as names of spots, weight under 1 for something that is not a rat.

signal died(foe)
signal noticed(foe)
signal hurt(foe, lost: float)
signal begins(foe, blow: Dictionary)

const Marks := preload("res://kit/marks.gd")
const Shots := preload("res://kit/shots.gd")
const HEART := 0.25  # the share of a person's health that is one heart
const SOLID := 1 | 8

const BLOW := {
	"do": "swing", "name": "", "clip": "attack1", "wind": 0.6, "hit": 0.14, "rest": 0.7, "reach": 1.7, "arc": 110.0, "hurts": 0.12, "push": 4.0,
	"near": 0.0, "far": 0.0,  # how far away you must be for it to be used; far 0: just within reach
	"dash": 7.0, "wait": 0.0, "odds": 1.0,  # speed of a lunge or a charge, seconds before it can be used again, how often it is chosen
	"mark": false, "red": false, "then": "", "low": false, "open": 0.0, "wave": 0.0, "air": 0.7, "long": 10.0, "late": 0.0,
	"shot": "arrow", "count": 1, "spread": 0.0, "each": 0.0, "with": {}, "run": Callable(), "say": "",
}
const KINDS := {
	"rat": {"look": ["easy_enemy/rat", "mouse/rat_978e0656"], "tall": 0.45, "wide": 0.25, "hearts": 2.0, "wary": 0.50, "weight": 0.3, "walk": 1.8, "run": 4.6, "sight": 8.0, "does": "wander", "gap": 1.3, "press": true, "bleeds": "dust",
		"attacks": [{"do": "lunge", "wind": 0.45, "hit": 0.28, "rest": 0.6, "far": 2.1, "reach": 0.55, "dash": 5.5, "hurts": 0.09, "push": 1.5}]},
	"spider": {"look": ["spider/spider_enemy_427ddd9d", "easy_enemy/spider"], "tall": 0.6, "wide": 0.45, "hearts": 3.0, "wary": 0.75, "weight": 0.6, "walk": 1.6, "run": 4.4, "sight": 9.0, "does": "wander", "circle": 0.8,
		"attacks": [{"do": "leap", "wind": 0.6, "air": 0.45, "rest": 0.8, "near": 1.5, "far": 5.0, "reach": 0.9, "hurts": 0.14, "mark": true}, {"wind": 0.5, "reach": 1.2, "hurts": 0.11}]},
	"slime": {"look": ["slime/slime_3f97fc43", "slime/slime_a37bc31e", "slime/green_slime_707b25ac", "slime/slime_0340caf0", "slime/slime_c3fcd9b4"], "tall": 0.8, "wide": 0.42, "hearts": 4.0, "weight": 0.7, "walk": 1.6, "run": 2.6, "hops": 0.7, "touch": 0.09, "sight": 8.0, "does": "wander", "stomp": 2.0, "press": true, "soft": true, "bleeds": "splash", "gap": 2.0,
		"attacks": [{"do": "leap", "wind": 0.7, "air": 0.6, "rest": 0.9, "near": 1.2, "far": 4.0, "reach": 0.9, "hurts": 0.13, "mark": true}]},
	"spiky": {"look": ["ultimate_monsters/greenspikyblob", "cute_monsters/cactus"], "tall": 0.9, "wide": 0.45, "hearts": 5.0, "weight": 1.0, "walk": 1.3, "run": 2.2, "hops": 0.9, "touch": 0.1, "spikes": true, "sight": 7.0, "does": "wander", "press": true, "soft": true, "bleeds": "splash", "attacks": []},
	"bat": {"look": ["cute_monsters/bat", "ultimate_monsters/squidle"], "tall": 0.6, "wide": 0.3, "hearts": 2.0, "wary": 0.60, "weight": 0.3, "walk": 2.2, "run": 5.0, "flies": 1.7, "sight": 10.0, "cone": 200.0, "does": "wander", "circle": 1.0, "gap": 1.8,
		"attacks": [{"do": "lunge", "wind": 0.55, "hit": 0.5, "rest": 0.7, "far": 4.5, "near": 1.0, "reach": 0.6, "dash": 7.5, "hurts": 0.08, "push": 1.5}]},
	"wasp": {"look": ["ultimate_monsters/armabee", "cute_monsters/bee"], "tall": 0.6, "wide": 0.3, "hearts": 2.0, "wary": 0.60, "weight": 0.3, "walk": 2.0, "run": 4.4, "flies": 1.5, "sight": 10.0, "does": "wander", "keep": 5.0, "gap": 2.2,
		"attacks": [{"do": "shoot", "shot": "bolt", "wind": 0.6, "far": 9.0, "hurts": 0.06, "rest": 0.5}]},
	"skeleton": {"look": ["skeletons_1.0/skeleton_warrior", "skeletons_1.0/skeleton_minion"], "tall": 1.75, "hearts": 4.0, "wary": 0.80, "walk": 1.4, "run": 3.9, "holds": {"right": "skeletons_1.0/skeleton_blade"}, "bleeds": "dust",
		"attacks": [{"clip": "attack2", "wind": 0.65, "reach": 1.7, "hurts": 0.17}, {"clip": "attack1", "wind": 0.6, "reach": 1.8, "arc": 180.0, "hurts": 0.16, "odds": 0.6}]},
	"bones": {"look": ["skeletons_1.0/skeleton_minion"], "tall": 1.6, "hearts": 3.0, "wary": 0.50, "walk": 1.2, "run": 3.2, "does": "under", "sight": 6.0, "cone": 360.0, "press": true, "bleeds": "dust", "attacks": [{"clip": "attack2", "wind": 0.65, "reach": 1.4, "hurts": 0.15}]},
	"goblin": {"look": ["ultimate_animated_characters/goblin_male", "ultimate_animated_characters/goblin_female", "cubeworldkit/goblin"], "holds": {"right": "adventurers_1.0/dagger"}, "tall": 1.25, "wide": 0.33, "hearts": 3.0, "wary": 0.85, "weight": 0.7, "walk": 1.8, "run": 4.6, "circle": 0.8, "flee": 0.0, "gap": 1.0, "calls": 16.0,
		"attacks": [{"wind": 0.5, "reach": 1.4, "hurts": 0.11}]},
	"wolf": {"look": ["ultimate_animated_animals/wolf", "cubeworldkit/wolf"], "tall": 1.05, "wide": 0.42, "hearts": 3.0, "wary": 0.80, "weight": 0.9, "walk": 1.8, "run": 6.0, "sight": 16.0, "hearing": 9.0, "does": "wander", "circle": 1.0, "gap": 1.5, "calls": 25.0,
		"attacks": [{"do": "lunge", "wind": 0.55, "hit": 0.34, "rest": 0.7, "near": 1.4, "far": 3.6, "reach": 0.8, "dash": 8.5, "hurts": 0.12}, {"wind": 0.45, "reach": 1.4, "hurts": 0.09, "arc": 90.0}]},
	"archer": {"look": ["skeletons_1.0/skeleton_rogue", "adventurers_1.0/rogue_hooded"], "tall": 1.7, "hearts": 3.0, "wary": 0.70, "walk": 1.5, "run": 3.6, "sight": 20.0, "keep": 9.0, "gap": 1.7, "holds": {"right": "skeletons_1.0/skeleton_crossbow"}, "bleeds": "dust",
		"attacks": [{"do": "shoot", "shot": "arrow", "clip": "shoot", "wind": 0.85, "far": 18.0, "near": 2.4, "hurts": 0.11, "rest": 0.5}, {"clip": "attack2", "wind": 0.5, "reach": 1.4, "hurts": 0.07, "push": 6.0}]},
	"mage": {"look": ["skeletons_1.0/skeleton_mage", "adventurers_1.0/mage"], "tall": 1.75, "hearts": 3.0, "wary": 0.70, "walk": 1.3, "run": 3.0, "sight": 18.0, "keep": 8.0, "gap": 1.8, "holds": {"right": "skeletons_1.0/skeleton_staff"}, "bleeds": "magic",
		"attacks": [{"do": "shoot", "shot": "magic", "clip": "cast", "wind": 0.9, "far": 15.0, "hurts": 0.13, "rest": 0.7}, {"do": "shoot", "shot": "spikes", "clip": "cast", "wind": 0.7, "far": 12.0, "hurts": 0.15, "rest": 0.8, "wait": 5.0},
			{"do": "shoot", "shot": "magic", "clip": "cast", "wind": 1.0, "far": 12.0, "count": 3, "spread": 40.0, "hurts": 0.09, "rest": 1.0, "wait": 7.0}]},
	"knight": {"look": ["adventurers_1.0/knight", "ultimate_animated_characters/knight_golden_male"], "tall": 1.85, "wide": 0.45, "hearts": 6.0, "wary": 0.60, "weight": 1.8, "poise": 2.0, "walk": 1.4, "run": 3.4, "guard": 0.9, "gap": 1.5, "holds": {"right": "adventurers_1.0/sword_1handed", "left": "adventurers_1.0/shield_square_color"},
		"attacks": [{"clip": "attack2", "wind": 0.65, "reach": 1.8, "hurts": 0.19}, {"do": "lunge", "clip": "attack3", "wind": 0.75, "hit": 0.3, "rest": 1.0, "near": 1.8, "far": 4.0, "reach": 1.2, "dash": 7.0, "hurts": 0.20, "wait": 4.0},
			{"clip": "slam", "wind": 1.0, "reach": 2.0, "hurts": 0.30, "rest": 1.2, "red": true, "wait": 6.0, "push": 7.0}]},
	"zombie": {"look": ["zombieapocalypsekit/zombie", "zombieapocalypsekit/zombie_4fa2", "ultimate_animated_characters/zombie_male", "ultimate_animated_characters/zombie_female", "cubeworldkit/zombie"], "tall": 1.75, "hearts": 4.0, "walk": 0.8, "run": 1.7, "sight": 11.0, "cone": 160.0, "hearing": 14.0, "does": "wander", "press": true, "gap": 1.0, "nerve": 12.0, "turn": 3.0, "bleeds": "blood",
		"attacks": [{"wind": 0.7, "reach": 1.25, "hurts": 0.11, "rest": 0.9, "push": 1.5}]},
	"orc": {"look": ["ultimate_monsters/orc", "ultimate_monsters/orc_skull"], "tall": 2.1, "wide": 0.6, "hearts": 8.0, "wary": 0.45, "weight": 2.2, "poise": 2.5, "walk": 1.5, "run": 3.8, "gap": 1.3,
		"attacks": [{"wind": 0.75, "reach": 2.1, "hurts": 0.18, "push": 7.0}, {"do": "slam", "clip": "heavy", "wind": 1.05, "reach": 2.6, "hurts": 0.22, "rest": 1.1, "mark": true, "red": true, "wait": 5.0, "push": 8.0}]},
	"ghost": {"look": ["ultimate_monsters/ghost", "ultimate_monsters/ghost_skull"], "tall": 1.3, "wide": 0.4, "hearts": 4.0, "wary": 0.70, "weight": 0.6, "walk": 1.4, "run": 3.0, "flies": 0.7, "sight": 12.0, "cone": 360.0, "does": "wander", "bleeds": "magic", "gap": 2.0, "circle": 1.0,
		"attacks": [{"do": "lunge", "wind": 0.8, "hit": 0.6, "far": 5.0, "near": 1.2, "reach": 0.7, "dash": 6.0, "hurts": 0.15}]},
	"robot": {"look": ["cyberpunkgamekit/robot_enemy", "animated_mech/george", "animated_mech/stan"], "tall": 1.7, "wide": 0.5, "hearts": 5.0, "wary": 0.40, "weight": 2.0, "poise": 2.0, "walk": 1.4, "run": 3.2, "sight": 20.0, "keep": 7.0, "gap": 1.6, "burns": false,
		"attacks": [{"do": "shoot", "shot": "bolt", "clip": "shoot", "wind": 0.7, "far": 16.0, "count": 3, "each": 0.18, "hurts": 0.06, "rest": 0.8}, {"wind": 0.6, "reach": 1.7, "hurts": 0.14, "push": 7.0}]},
	"turret": {"look": ["turretpack/gun", "cyberpunkgamekit/turret_gun"], "tall": 1.3, "wide": 0.5, "hearts": 5.0, "weight": 99.0, "poise": 99.0, "stays": true, "sight": 18.0, "cone": 360.0, "turn": 2.2, "gap": 1.4, "burns": false,
		"attacks": [{"do": "shoot", "shot": "bolt", "clip": "shoot", "wind": 0.8, "far": 18.0, "count": 3, "each": 0.15, "hurts": 0.07, "rest": 0.6}]},
	"bull": {"look": ["ultimate_animated_animals/bull"], "tall": 1.6, "wide": 0.6, "hearts": 9.0, "weight": 2.4, "poise": 99.0, "walk": 1.3, "run": 4.2, "sight": 16.0, "does": "wander", "turn": 3.5, "gap": 1.6, "press": true,
		"attacks": [{"do": "charge", "wind": 1.0, "dash": 10.0, "long": 15.0, "near": 3.0, "far": 14.0, "reach": 1.0, "hurts": 0.24, "push": 10.0, "open": 2.6, "rest": 0.9, "mark": true, "red": true}, {"wind": 0.6, "reach": 1.9, "hurts": 0.14, "push": 7.0, "arc": 80.0}]},
	"giant": {"look": ["ultimate_monsters/yeti", "ultimate_monsters/bluedemon", "cubeworldkit/giant"], "tall": 3.4, "wide": 1.0, "hearts": 12.0, "weight": 6.0, "poise": 5.0, "walk": 1.4, "run": 2.9, "sight": 18.0, "turn": 2.6, "gap": 1.6,
		"attacks": [{"wind": 0.9, "reach": 3.0, "arc": 140.0, "hurts": 0.2, "push": 8.0, "rest": 1.0}, {"do": "slam", "clip": "heavy", "wind": 1.15, "reach": 2.8, "wave": 7.0, "hurts": 0.22, "rest": 1.4, "mark": true, "red": true, "wait": 5.0, "push": 8.0},
			{"do": "shoot", "shot": "rock", "clip": "throw", "wind": 1.0, "near": 5.0, "far": 16.0, "hurts": 0.18, "rest": 0.8}]},
}

# ---- settings: each can be given in the second thing of new() ----------------------------------------------------------
var kind := "skeleton"
var look = []  ## words for the library, one is chosen by chance; or a Node3D of your own
var style := ""  ## "toon", "painted" ... only creatures of this style
var tall := 1.7
var wide := 0.4  ## half its thickness
var holds := {}  ## {"right": "sword", "left": "shield"}
var tint := Color.WHITE  ## colours the whole creature
var soft := false  ## squashes and stretches (blobs)
var bleeds := "sparks"  ## what flies off when it is hit: any burst of marks.gd
var hearts := 3.0
var weight := 1.0  ## 0.3: a rat, flies far when hit; 5: a giant, hardly moves
var poise := 1.0  ## hearts lost in a short time that make it reel (one more while it strikes); 99: never
var wary := 0.0  ## 0-1: how often it hops back when you begin a blow near it, and then answers at once. A wall behind it prevents that
var guard := 0.0  ## how often it has its shield up between blows, 0 to 1
var burns := true
var spikes := false  ## who jumps on it gets hurt
var stomp := 0.0  ## hearts a jump on its head takes, for players that do not do that themselves
var touch := 0.0  ## share of health lost by touching it
var walk := 1.6
var run := 4.0
var turn := 7.0  ## radians a second
var flies := 0.0  ## metres above the ground, 0: walks
var hops := 0.0  ## moves by hops, this many seconds apart
var stays := false  ## never leaves its place
var edges := false  ## true: runs off edges
var sight := 14.0
var cone := 130.0
var hearing := 7.0
var nerve := 6.0  ## seconds it goes on after it lost sight of you
var leash := 45.0  ## metres from home at which it turns back
var calls := 12.0  ## friends this near come too
var flee := 0.0  ## runs away when only this share of its hearts is left
var does := "stand"
var path := []
var roam := 7.0
var attacks := [{}]
var gap := 1.2  ## seconds between two blows
var press := false  ## comes on all the time; otherwise it keeps out of reach between blows
var circle := 0.5  ## how much it walks around you while it waits
var keep := 0.0  ## the distance it likes (archers); 0: close
var side := "foe"
var level := -1.0  ## how hard it is, -1: as Yard.hard
var drops := []  ## what it leaves: "heart", "coin", or a function(at)
var names := ""  ## what it is called in "killed by ..."

# ---- how it is now -----------------------------------------------------------------------------------------------------
var mode := "calm"
var dead := false
var hearts_max := 3.0
var target: Node3D
var time := 0.0  # seconds in this mode
var now := {}  # the blow being made
var number := 0
var home := Vector3.ZERO
var home_face := 0.0
var face := 0.0  # which way it looks, as rotation.y
var wish := Vector3.ZERO  # where it wants to go, metres a second
var watch := Vector3.INF  # what it turns to, INF: where it goes
var cool := 1.0  # seconds until it may strike
var guarding := false
var safe := 0.0  # seconds nothing hurts it
var firm := 0.0  # seconds nothing makes it reel
var burning := 0.0
var lost := 0.0  # seconds since it saw its target
var known := Vector3.ZERO  # where it saw it last
var body: Node3D  # the model, only with pictures
var clock := 0

var _shift := 0
var _k := {"pace": 1.0, "hurts": 1.0, "gap": 1.0, "wind": 1.0}
var _alert := 0.0
var _asked := false
var _crumbs := []  # the way the target went since it was lost
var _trail := []  # the way back home
var _road := []
var _side := 1.0
var _aside := 0.0
var _stuck := 0.0
var _road_at := 0  # not before this moment does it look for a road again
var _was := Vector3.ZERO
var _far := 0.0
var _sees := false
var _shaken := 0.0
var _heeded := false  # this blow of the target has been looked at
var _hop := Vector3.ZERO
var _open_way := false  # nothing in the way of the step it takes while it raises its weapon
var _stride := 0.0  # speed of the step into the blow
var _wait := 0.0
var _step := 0
var _place := Vector3.ZERO
var _waits := {}
var _met := []
var _start := Vector3.ZERO
var _aim := Vector3.ZERO
var _next_hop := 0.0
var _floor_y := 0.0
var _touched := 0.0
var _tick_fire := 0.0
var _deaths := 0
var _prey := []
var _prey_at := 0
var _shots := 0
var _tries := 0
var _thrown_by: Node3D
var _solid := CollisionShape3D.new()
var _ray := PhysicsRayQueryParameters3D.new()
var _space: PhysicsDirectSpaceState3D
static var _count := 0
static var _count_life := -1
static var _fleeing := 0  # the life in which the player is running away, plus the hearts to come back


func _init(kind_ := "skeleton", change := {}) -> void:
	kind = kind_
	if not KINDS.has(kind_) and change.is_empty():
		push_error("foe.gd: no kind '%s', use one of %s" % [kind_, KINDS.keys()])
	_set_all(KINDS.get(kind_, {}))
	_set_all(change)
	if names == "":
		names = kind


func _set_all(what: Dictionary) -> void:
	for k in what:
		if not k in self:
			push_error("foe.gd: a foe has no setting '%s'" % k)
			continue
		set(k, what[k].duplicate(true) if what[k] is Array or what[k] is Dictionary else what[k])


func _ready() -> void:
	if _count_life != Yard.life:
		_count_life = Yard.life
		_count = 0
	_count += 1
	number = _count
	_shift = number * 7
	hearts_max = hearts
	home = global_position
	home_face = rotation.y
	face = home_face
	known = home
	_was = home
	_floor_y = home.y
	_deaths = Yard.deaths
	collision_layer = 4
	collision_mask = 1 | 2 | 8
	floor_snap_length = 0.35 if flies <= 0.0 else 0.0
	floor_max_angle = deg_to_rad(50)
	motion_mode = MOTION_MODE_GROUNDED if flies <= 0.0 else MOTION_MODE_FLOATING
	var c := CapsuleShape3D.new()
	c.radius = wide
	c.height = maxf(tall, 2.0 * wide)
	_solid.shape = c
	_solid.position.y = c.height / 2.0
	add_child(_solid)
	_ray.collision_mask = SOLID
	_space = get_world_3d().direct_space_state
	_tune()
	add_to_group(&"fighter")
	if side == "me":
		add_to_group("mild")
	Yard.thing(self, kind, {"hurts": side != "me", "good": side == "me", "size": Vector3(2 * wide, tall, 2 * wide)})
	if does == "under":
		_go("under")
		_solid.disabled = true
	_wait = randf_range(0.2, 2.0)
	_side = 1.0 if randf() < 0.5 else -1.0
	if not path.is_empty() and does == "stand":
		does = "patrol"
	_dress()
	set_process(Marks.seen)


## The numbers of its blows for this level.
func _tune() -> void:
	var l := level if level >= 0.0 else Yard.hard
	_k = {"pace": lerpf(0.82, 1.08, l), "hurts": lerpf(1.25, 1.85, l), "gap": lerpf(1.2, 0.6, l), "wind": lerpf(1.35, 0.75, l), "turns": 1 + int(l * 2.5 + 0.5), "level": l}
	for i in attacks.size():
		var a: Dictionary = BLOW.duplicate()
		a.merge(attacks[i], true)
		if a.far <= 0.0:
			a.far = a.reach + 0.45
		a.id = a.name if a.name else "%s %d" % [a.do, i]
		attacks[i] = a


# ---- every step ----------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	clock += 1
	if dead:
		_dying(d)
		return
	if mode == "held":
		return
	var near := global_position.distance_squared_to(Yard.me.global_position) if is_instance_valid(Yard.me) else 1e9
	if mode in ["calm", "under"] and near > 1600.0:  # nobody is near: think and walk rarely, in long steps
		if (clock + _shift) % 8 != 0:
			return
		d *= 8.0
	time += d
	cool -= d
	safe -= d
	firm -= d
	_touched -= d
	_shaken = maxf(0.0, _shaken - 0.5 * d)
	if burning > 0.0:
		_burn(d)
		if dead:
			return
	if (clock + _shift) % 6 == 0 or d > 0.1:
		_think()
	match mode:
		"wind": _winding(d)
		"hit": _hitting(d)
		"rest":
			wish = Vector3.ZERO
			if time > now.rest:
				_after()
		"hurt":
			wish = Vector3.ZERO
			if time > 0.42:
				firm = 1.3
				_go("chase" if target else "calm")
		"chase":
			if wary > 0.0 and _far < 4.0:
				_heed()
		"hop":
			wish = _hop * maxf(0.0, 1.0 - time / 0.3)
			if time > 0.34:
				cool = minf(cool, 0.05)
				_go("chase" if target else "calm")
		"open":
			wish = Vector3.ZERO
			if time > _wait:
				firm = 1.0
				if is_in_group("carry"):
					remove_from_group("carry")
				_go("chase" if target else "calm")
		"notice":
			wish = Vector3.ZERO
			if time > _wait:
				_go("chase")
		"flung":
			_flying()
		"under":
			return
	if near < 9.0:
		_touching()
	_travel(d)


func _go(to: String) -> void:
	if mode == "open" and is_in_group("carry") and to != "held":
		remove_from_group("carry")
	mode = to
	time = 0.0


func forward() -> Vector3:
	return Vector3(-sin(face), 0, -cos(face))


func eye() -> Vector3:
	return global_position + Vector3(0, 0.85 * tall, 0)


# ---- thinking, ten times a second -----------------------------------------------------------------------------------------
func _think() -> void:
	if Yard.deaths != _deaths:  # the player died: glad, then back home
		_deaths = Yard.deaths
		if target == Yard.me:
			target = null
			_alert = -2.0
			_unmark()
			if not mode in ["open", "flung", "held"]:
				_go("home")
	if target != null and not _fine(target):
		target = null
		if mode in ["chase", "search", "flee"]:
			_go("home")
	match mode:
		"calm":
			_idle()
			_notice()
		"home":
			_go_home()
			_notice()
		"search":
			_searching()
			_notice()
		"under":
			_notice()
		"chase":
			_hunt()
		"flee":
			_run_off()


## You begin a blow: a wary one hops out of the way and comes back while you are still open.
func _heed() -> void:
	var f = target.get("fight") if _fine(target) else null
	if f == null or f.now.is_empty():
		_heeded = false
		return
	if _heeded or f.t > f.now.wind or _far > 3.4:
		return
	_heeded = true
	if randf() > wary * lerpf(0.85, 1.15, _k.level) or not is_on_floor() and flies <= 0.0:
		return
	var off := _flat(global_position - target.global_position).normalized().rotated(Vector3.UP, randf_range(-0.6, 0.6))
	if off == Vector3.ZERO or not _free(off, 1.2):
		return
	guarding = false
	_hop = off * 8.5
	velocity = _hop + Vector3(0, 2.6 if flies <= 0.0 else 0.0, 0)
	_go("hop")
	Marks.burst(self, global_position + Vector3(0, 0.1, 0), "dust", 0.7)


func _fine(who) -> bool:
	return is_instance_valid(who) and who.is_inside_tree() and who.get("dead") != true and not (who.get("mode") is String and who.get("mode") in ["dead", "off"])


## Whom it would fight.
func _enemies() -> Array:
	if clock >= _prey_at:
		_prey_at = clock + 40 + _shift % 10
		_prey = Shots.against(get_tree(), side)
	return _prey.filter(_fine)


func _notice() -> void:
	var best: Node3D = null
	var much := 0.0
	for who in _enemies():
		var to: Vector3 = who.global_position - global_position
		var far := to.length()
		var see := sight * (0.55 if who.get("low") == true else 1.0) * (1.4 if mode in ["search", "home"] else 1.0)
		var m := 0.0
		if does == "sleep" and mode == "calm" or does == "under" and mode == "under":
			see = minf(see, 2.0) if does == "sleep" else see
		elif far > see and far > hearing:
			continue
		if far < see and _in_view(to, far) and _clear(who):
			m = clampf(1.6 - far / see, 0.6, 1.6)
		else:
			var v: Vector3 = who.velocity if "velocity" in who else Vector3.ZERO
			var loud := clampf((Vector2(v.x, v.z).length() - 2.6) / 3.0, 0.0, 1.0)
			if far < hearing * loud:
				m = 0.7
		if m > much:
			much = m
			best = who
	if best == null:
		_alert = maxf(minf(_alert, 0.0), _alert - 0.04) if _alert > 0.0 else minf(0.0, _alert + 0.1)
		if _alert <= 0.0:
			_asked = false
		return
	_alert += 0.1 * much * (3.2 if side == "me" or mode == "search" else lerpf(1.5, 3.0, _k.level))
	if _alert > 0.25 and not _asked:
		_asked = true
		if side != "me" and mode != "under":
			Marks.say(self, "?", tall + 0.35 + flies * 0.0, Color(1.0, 0.95, 0.6), 0.8)
	if _alert > 0.1 and mode != "under":
		watch = best.global_position
	if _alert >= 1.0:
		wake(best)


## It knows of somebody now (you may call it: an alarm, a trap).
func wake(who: Node3D, by_friend := false) -> void:
	if dead or mode in ["held", "flung", "open"] or target != null or not _fine(who):
		return
	target = who
	known = who.global_position
	lost = 0.0
	_alert = 0.0
	_asked = false
	_crumbs.clear()
	_trail = [global_position]
	_deaths = Yard.deaths
	cool = randf_range(0.3, 0.9) * _k.gap
	_wait = randf_range(0.3, 0.5) if not by_friend else randf_range(0.2, 0.7)
	if mode == "under":
		_solid.disabled = false
		_wait = 0.9
		Marks.burst(self, global_position, "dust", 1.6)
	_go("notice")
	noticed.emit(self)
	if side != "me":
		Marks.say(self, "!", tall + 0.35, Color(1.0, 0.35, 0.15), 0.9)
	if not by_friend and calls > 0.0:
		for f in get_tree().get_nodes_in_group(&"fighter"):
			if f != self and Shots.camp(f) == side and f.has_method("wake") and f.global_position.distance_to(global_position) < calls and f.get("mode") in ["calm", "home", "search"]:
				f.wake(who, true)


func _in_view(to: Vector3, far: float) -> bool:
	return cone >= 360.0 or far < wide + 1.0 or rad_to_deg(forward().angle_to(Vector3(to.x, 0, to.z))) < cone / 2.0


## Nothing solid between its eyes and that body.
func _clear(who: Node3D) -> bool:
	_ray.from = eye()
	_ray.to = who.global_position + Vector3(0, 0.75 * Shots.height(who), 0)
	return _space.intersect_ray(_ray).is_empty()


# what it does while nothing is wrong
func _idle() -> void:
	watch = Vector3.INF
	wish = Vector3.ZERO
	if stays or does == "sleep":
		return
	match does:
		"patrol":
			if path.is_empty():
				return
			var p = path[_step % path.size()]
			if p is String:
				p = Yard.spots[p].pos
			if _flat(p - global_position).length() < 0.5 + wide:
				if _wait > 0.0:
					_wait -= 0.1
					return
				_step += 1
				_wait = 0.6
				return
			_head(p, walk)
			if _stuck > 3.0:
				_step += 1
				_stuck = 0.0
		"wander":
			if _wait > 0.0:
				_wait -= 0.1
				if _wait <= 0.0:
					var a := randf() * TAU
					_place = home + Vector3(cos(a), 0, sin(a)) * randf_range(0.3, 1.0) * roam
					_stuck = 0.0
				return
			if _flat(_place - global_position).length() < 0.6 or _stuck > 1.2:
				_wait = randf_range(0.8, 3.0)
				return
			_head(_place, walk)
		"follow":
			if is_instance_valid(Yard.me):
				var far := _flat(Yard.me.global_position - global_position).length()
				if far > 3.2 or wish != Vector3.ZERO and far > 2.4:
					_head(Yard.me.global_position, run if far > 5.0 else walk * 1.5)
				if far > 30.0:
					global_position = Yard.me.global_position - _flat(Yard.me.global_position - global_position).normalized() * 3.0
				home = global_position
		_:
			if _flat(home - global_position).length() > 0.8:
				_head(home, walk)
			else:
				_wait -= 0.1
				if _wait <= 0.0:
					_wait = randf_range(1.5, 4.5)
					_aside = randf_range(-0.7, 0.7)
				watch = global_position + Vector3(-sin(home_face + _aside), 0, -cos(home_face + _aside)) * 5.0


# after somebody
func _hunt() -> void:
	var to := target.global_position - global_position
	_far = _flat(to).length()
	_sees = _clear(target) and _far < sight * 1.6
	if _sees:
		lost = 0.0
		known = target.global_position
		_crumbs.clear()
	else:
		lost += 0.1
		if lost < nerve * 0.7:  # it hears where you run
			known = target.global_position
			if _crumbs.is_empty() or known.distance_to(_crumbs[-1]) > 1.0:
				_crumbs.append(known)
	if _trail.is_empty() or global_position.distance_to(_trail[-1]) > 2.0:
		_trail.append(global_position)
		if _trail.size() > 60:
			_trail.pop_front()
	if lost > nerve or global_position.distance_to(home) > leash and side != "me" or _stuck > 5.0:
		_unsee()
		return
	if flee > 0.0 and hearts <= flee * hearts_max and _far < 10.0:
		Marks.say(self, "!!", tall + 0.35, Color(0.6, 0.85, 1.0))
		_go("flee")
		return
	watch = known if _far < 9.0 else Vector3.INF
	if cool <= 0.0 and _sees:
		var a := _choose(to)
		if a and _my_turn(a):
			_begin(a)
			return
	var closest := 1e9  # how near it has to be for any of its blows
	for a in attacks:
		if _waits.get(a.id, 0) <= clock:
			closest = minf(closest, 0.85 * a.far) if a.do in ["swing", "slam"] else closest
	if closest > 1e8:
		closest = keep if keep > 0.0 else 0.1 if touch > 0.0 else 1.2 + wide
	var on := press or cool < 0.35 and keep <= 0.0  # coming in for the next blow
	var ring := closest if on else maxf(keep, closest + 1.5)
	guarding = guard > 0.0 and cool > 0.3 and _sees and _far < 6.0 and fmod(number * 0.37 + floorf(clock / 150.0) * 0.61, 1.0) < guard
	var pace := run if _far > ring + 1.5 and not guarding else walk * 1.5
	if stays:
		wish = Vector3.ZERO
	elif not _sees or _far > ring + (0.0 if on else 0.6):
		_head(_next_place(), pace)
	elif _far < ring - 1.0 and not press:
		_head(global_position - _flat(to).normalized() * 3.0, walk * 1.6, true)
	else:
		_wait -= 0.1
		if _wait <= 0.0:
			_wait = randf_range(1.0, 2.6)
			_aside = signf(randf() - 0.5) if randf() < circle else 0.0
		if _aside != 0.0 and not press:
			_head(global_position + _flat(to).normalized().rotated(Vector3.UP, 1.45 * signf(_aside)) * 3.0, walk * 1.2, true)
		else:
			wish = Vector3.ZERO
	if not stays:
		wish += _room() * 1.5


## Where to go to get to the target: straight, along its trail, or along the roads of the game.
func _next_place() -> Vector3:
	if _road.is_empty() and clock >= _road_at and (_stuck > 1.5 or lost > 5.0 and (_crumbs.is_empty() or not _open_to(_crumbs[0]))):
		_road_at = clock + 180
		_road = way(global_position, known)
	if _road and _sees and _stuck < 0.3:
		_road.clear()
	if _road:
		if _flat(_road[0] - global_position).length() < 1.0 or _road.size() > 1 and _open_to(_road[1]):
			_road.pop_front()
		if _road:
			return _road[0]
	if _sees:
		return target.global_position
	if _crumbs:
		if _flat(_crumbs[0] - global_position).length() < 0.9 or _crumbs.size() > 1 and _open_to(_crumbs[1]):
			_crumbs.pop_front()
		if _crumbs:
			return _crumbs[0]
	return known


func _open_to(p: Vector3) -> bool:
	_ray.from = global_position + Vector3(0, 0.5 * tall, 0)
	_ray.to = p + Vector3(0, 0.5 * tall, 0)
	return _space.intersect_ray(_ray).is_empty()


## Lost: look around where it was seen last.
func _unsee() -> void:
	target = null
	guarding = false
	_road.clear()
	_tries = 0
	_wait = 0.0
	_place = known
	_stuck = 0.0
	if global_position.distance_to(home) > leash:
		_alert = -3.0
		_go("home")
		return
	_go("search")
	Marks.say(self, "?", tall + 0.35, Color(1.0, 0.95, 0.6), 1.2)


func _searching() -> void:
	watch = Vector3.INF
	if time > nerve + 3.0 or stays:
		_go("home")
	elif _wait > 0.0:
		_wait -= 0.1
		wish = Vector3.ZERO
		watch = global_position + forward().rotated(Vector3.UP, 0.5 * _side) * 3.0
	elif _flat(_place - global_position).length() < 0.8 + wide or _stuck > 1.0:
		_wait = randf_range(0.7, 1.3)
		_stuck = 0.0
		_side = -_side
		_tries += 1
		var a := randf() * TAU
		_place = known + Vector3(cos(a), 0, sin(a)) * randf_range(2.0, 5.0)
	else:
		_head(_place, lerpf(walk, run, 0.4))


func _go_home() -> void:
	watch = Vector3.INF
	if stays or _flat(home - global_position).length() < 0.7:
		_trail.clear()
		rotation.y = face
		_go("calm")
		return
	var to := home
	while _trail.size() > 1 and _open_to(_trail[-2]):
		_trail.pop_back()
	if not _open_to(home) and _trail:
		to = _trail[-1]
		if _flat(to - global_position).length() < 1.0:
			_trail.pop_back()
	_head(to, lerpf(walk, run, 0.3))
	if _stuck > 4.0:  # no way back: this is home now
		home = global_position
		_stuck = 0.0


func _run_off() -> void:
	var to := target.global_position - global_position if target else Vector3.FORWARD
	watch = Vector3.INF
	if _flat(to).length() > 13.0 or time > 7.0:
		flee = 0.0  # once is enough
		_go("chase")
		return
	_head(global_position - _flat(to).normalized().rotated(Vector3.UP, 0.5 * _side) * 4.0, run)


## Room between it and the others of its kind.
func _room() -> Vector3:
	var out := Vector3.ZERO
	for f in get_tree().get_nodes_in_group(&"fighter"):
		if f == self or Shots.camp(f) != side:
			continue
		var d := _flat(global_position - f.global_position)
		var need: float = wide + (f.wide if "wide" in f else 0.4) + 0.7
		if d.length_squared() < need * need:
			out += d.normalized() * (1.0 - d.length() / need) if d.length() > 0.05 else Vector3(sin(number), 0, cos(number))
	return out


# ---- walking -----------------------------------------------------------------------------------------------------------------
func _flat(v: Vector3) -> Vector3:
	return Vector3(v.x, 0, v.z)


## Go there, around what is in the way.
func _head(to: Vector3, pace: float, looking := false) -> void:
	var flat := _flat(to - global_position)
	var far := flat.length()
	if far < 0.05 or stays:
		wish = Vector3.ZERO
		return
	pace *= _k.pace
	if not looking and mode != "chase":
		watch = Vector3.INF
	var ahead := clampf(pace * 0.45, 0.8, 2.6)
	var way_ := flat / far
	if not _free(way_, minf(ahead, far)):
		var found := false
		for s: float in [_side, -_side]:  # along the wall on one side until that is a dead end, only then the other way
			for a: float in [0.6, 1.1, 1.6, 2.2, 2.7]:
				var w := way_.rotated(Vector3.UP, a * s)
				if _free(w, ahead):
					way_ = w
					_side = s
					found = true
					break
			if found:
				break
		if not found:
			wish = Vector3.ZERO
			_stuck += 0.1
			return
	wish = way_ * pace
	if global_position.distance_to(_was) > 0.35:
		_was = global_position
		_stuck = maxf(0.0, _stuck - 0.3)
	else:
		_stuck += 0.1


## No wall and no edge that way.
func _free(way_: Vector3, far: float) -> bool:
	var high := clampf(0.4 * tall, 0.3, 0.6)
	var across := Vector3(-way_.z, 0, way_.x) * wide * 0.8
	for s in [across, -across]:
		_ray.from = global_position + Vector3(0, high, 0) + s
		_ray.to = _ray.from + way_ * (far + wide)
		var hit := _space.intersect_ray(_ray)
		if hit and hit.normal.y < 0.6:
			return false
	if edges or flies > 0.0:
		return true
	var step := minf(far, 0.9) + wide
	_ray.from = global_position + Vector3(0, 0.9, 0) + way_ * step
	_ray.to = _ray.from - Vector3(0, 2.3, 0)
	return not _space.intersect_ray(_ray).is_empty()


## The shortest way along Yard's spots and roads that a walker can take, as places.
static func way(from: Vector3, to: Vector3) -> Array:
	if Yard.spots.is_empty():
		return []
	var a: String = Yard._near(from)
	var b: String = Yard._near(to)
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
			if not e.how in ["walk", "door"] or e.open.is_valid() and not e.open.call():
				continue
			var c: float = cost[k] + Yard.spots[k].pos.distance_to(Yard.spots[e.to].pos)
			if c < cost.get(e.to, 1e9):
				cost[e.to] = c
				back[e.to] = k
				if e.to not in open:
					open.append(e.to)
	if not cost.has(b):
		return []
	var out := [Yard.spots[b].pos]
	while back.has(b):
		b = back[b]
		out.push_front(Yard.spots[b].pos)
	return out


func _travel(d: float) -> void:
	# turning
	var to := wish if watch == Vector3.INF else watch - global_position
	if mode in ["calm", "home", "search", "chase", "notice", "flee"] and _flat(to).length() > 0.1:
		face = rotate_toward(face, atan2(-to.x, -to.z), turn * d)
	if absf(angle_difference(rotation.y, face)) > 0.001:
		rotation.y = face
	# the air
	if flies > 0.0 and mode != "flung":
		if (clock + _shift) % 6 == 0:
			_ray.from = global_position + Vector3(0, 0.3, 0)
			_ray.to = _ray.from - Vector3(0, 12.0, 0)
			var hit := _space.intersect_ray(_ray)
			_floor_y = hit.position.y if hit else _floor_y
		if mode != "hit":
			var high := _floor_y + flies * (0.35 if mode == "open" else 1.0)
			velocity.y = clampf((high - global_position.y) * 3.0, -4.0, 4.0)
		velocity = velocity.move_toward(Vector3(wish.x, velocity.y, wish.z), 14.0 * d)
		_slide(d)
		return
	# the ground
	var on := is_on_floor()
	if mode in ["flung", "hop"] or mode == "hit" and now.do in ["leap"]:
		velocity.y -= 24.0 * d
		if mode == "hop":
			velocity.x = wish.x
			velocity.z = wish.z
		_slide(d)
		return
	if hops > 0.0 and not mode in ["hit", "wind"]:
		_next_hop -= d
		if on:
			velocity.x = move_toward(velocity.x, 0.0, 30.0 * d)
			velocity.z = move_toward(velocity.z, 0.0, 30.0 * d)
			if _next_hop <= 0.0 and wish.length() > 0.3:
				_next_hop = hops * randf_range(0.8, 1.2)
				velocity = wish * 1.7 + Vector3(0, 5.2, 0)
				on = false
	else:
		var grip := 34.0 if on else 6.0
		if mode in ["hurt", "open", "rest"]:
			grip = 11.0
		velocity.x = move_toward(velocity.x, wish.x, grip * d)
		velocity.z = move_toward(velocity.z, wish.z, grip * d)
	if on and velocity.y <= 0.0 and absf(velocity.x) + absf(velocity.z) < 0.02:
		velocity = Vector3.ZERO
		if clock % 12 != 0:  # standing costs nothing
			return
	velocity.y -= 24.0 * d
	_slide(d)
	if is_on_wall() and wish.length() > 0.5 and is_on_floor() and hops <= 0.0 and _low_step():
		velocity.y = 6.4  # up a step
	if global_position.y < home.y - 40.0:
		_die("fell", Vector3.ZERO)


## One move; far away the steps are longer than the engine's own.
func _slide(d: float) -> void:
	var k := d * 60.0
	if k > 1.5:
		velocity *= k
		move_and_slide()
		velocity /= k
	else:
		move_and_slide()


func _low_step() -> bool:
	var w := wish.normalized()
	_ray.from = global_position + Vector3(0, 0.85, 0)
	_ray.to = _ray.from + w * (wide + 0.5)
	if _space.intersect_ray(_ray):
		return false
	_ray.from = _ray.to
	_ray.to = _ray.from - Vector3(0, 0.8, 0)
	var hit := _space.intersect_ray(_ray)
	return hit and hit.position.y > global_position.y + 0.06


# ---- fighting ------------------------------------------------------------------------------------------------------------------
func _choose(to: Vector3) -> Dictionary:
	var fit := []
	var all := 0.0
	for a in attacks:
		if _waits.get(a.id, 0) > clock or a.odds <= 0.0:
			continue
		if _far < a.near or _far > a.far or a.do in ["swing", "slam", "lunge"] and absf(to.y) > maxf(1.4, 0.8 * tall) and flies <= 0.0:
			continue
		if a.do in ["lunge", "charge", "leap"] and not _free(_flat(to).normalized(), minf(_far, 2.0)):
			continue
		fit.append(a)
		all += a.odds
	var dice := randf() * all
	for a in fit:
		dice -= a.odds
		if dice <= 0.0:
			return a
	return {}


## Not everybody at once: only so many of them strike at the same body at a time.
func _my_turn(a: Dictionary) -> bool:
	var busy := 0
	for f in get_tree().get_nodes_in_group(&"fighter"):
		if f != self and Shots.camp(f) == side and f.get("target") == target and f.get("mode") in ["wind", "hit"]:
			busy += 1
	return busy < _k.turns + (1 if a.do == "shoot" else 0)


## Start this blow (one of attacks, or your own row of numbers).
func _begin(a: Dictionary) -> void:
	now = a.duplicate()
	now.wind = clampf(a.wind * _k.wind, 0.35, maxf(1.25, a.wind))
	now.hurts = a.hurts * _k.hurts
	guarding = false
	_met = []
	_shots = 0
	wish = Vector3.ZERO
	_aim = known
	_go("wind")
	if a.say:
		Marks.say(self, a.say, tall + 0.35)
	_mark(null)
	if a.mark:
		_draw_mark()
	begins.emit(self, now)


## Start the blow with this name now.
func do_blow(blow_name: String) -> void:
	for a in attacks:
		if a.id == blow_name:
			_begin(a)


var _marked: Node3D


func _mark(m: Node3D) -> void:
	if is_instance_valid(_marked):
		_marked.queue_free()
	_marked = m


func _unmark() -> void:
	_mark(null)


func _draw_mark() -> void:
	var c := Color(1.0, 0.18, 0.1) if now.red else Color(1.0, 0.55, 0.1)
	var feet := global_position - Vector3(0, global_position.y - _floor_y if flies > 0.0 else 0.0, 0)
	match now.do:
		"slam", "spin": _mark(Marks.ground(self, "circle", feet, 0.0, now.reach, 0.0, c))
		"leap": _mark(Marks.ground(self, "circle", _aim, 0.0, now.reach, 0.0, c))
		"charge": _mark(Marks.ground(self, "lane", feet, face, now.long, 2.0 * now.reach, c))
		"lunge": _mark(Marks.ground(self, "lane", feet, face, now.dash * now.hit + now.reach + wide, 2.0 * now.reach, c))
		"swing": _mark(Marks.ground(self, "cone", feet, face, now.reach + 0.3, now.arc, c))


func _winding(d: float) -> void:
	wish = Vector3.ZERO
	var k: float = time / now.wind
	if k < 0.68 and _fine(target):  # it still turns with you, then the way of the blow is fixed
		known = target.global_position
		var to := known - global_position
		face = rotate_toward(face, atan2(-to.x, -to.z), turn * d)
		_aim = known
		if now.do == "swing" and not stays:  # it comes after you with the weapon raised
			if (clock + _shift) % 6 == 0:
				_open_way = _free(_flat(to).normalized(), 0.6)
			if _open_way and _flat(to).length() > 0.75 * now.reach:
				wish = _flat(to).normalized() * minf(0.6 * run, 2.4)
		if now.do == "leap":
			var flat := _flat(to)
			_aim = global_position + flat.normalized() * clampf(flat.length(), 0.5, now.far + 1.0) + Vector3(0, to.y, 0)
			_aim.y = known.y
	if is_instance_valid(_marked):
		_marked.fill = k
		if k < 0.7:
			if now.do == "leap":
				_marked.global_position = _aim
			elif now.do in ["charge", "swing", "lunge"]:
				_marked.rotation.y = face
	if time >= now.wind + now.late:
		_waits[now.id] = clock + int(now.wait * 60.0)
		_go("hit")
		_start = global_position
		_strike_now()


## The moment the blow falls (or the run or the jump begins).
func _strike_now() -> void:
	var f := forward()
	match now.do:
		"swing":  # a step into the blow, as long as it needs, at most 0.8 m
			var gap_ := _flat(target.global_position - global_position).length() - maxf(wide + 0.6, 0.7 * now.reach) if _fine(target) else 0.0
			_stride = clampf(gap_ / 0.12, 0.0, 6.5) if not stays and _free(f, 0.8) else 0.0
		"slam":
			_circle(global_position, now.reach)
			_unmark()
		"leap":
			var t: float = now.air
			var to := _aim - global_position
			velocity = _flat(to) / t + Vector3(0, to.y / t + 12.0 * t, 0)
		"lunge":
			velocity = f * now.dash
			if flies > 0.0:
				var chest := _aim + Vector3(0, 0.4 * Shots.height(target), 0) if _fine(target) else _aim
				velocity = (chest - global_position).normalized() * now.dash
		"charge":
			velocity = f * now.dash * 0.4
		"call":
			if now.run.is_valid():
				now.run.call(self)


func _hitting(d: float) -> void:
	var f := forward()
	match now.do:
		"swing":
			wish = f * _stride if time < 0.12 else Vector3.ZERO
			_sweep(now.reach, now.arc)
			if time > now.hit:
				_rest()
		"lunge":
			wish = _flat(velocity) if flies > 0.0 else f * now.dash
			_sweep(now.reach + wide, 130.0)
			if time > now.hit:
				_rest()
		"slam":
			if time > now.hit:
				_rest()
		"spin":
			face = wrapf(face + 13.0 * d, -PI, PI)
			if _fine(target):
				wish = _flat(target.global_position - global_position).normalized() * now.dash
			if fmod(time, 0.45) < d:
				_met.clear()
			_sweep(now.reach, 360.0)
			if is_instance_valid(_marked):
				_marked.global_position = global_position
			if time > now.hit:
				_rest()
		"leap":
			if time > 0.15 and is_on_floor() or time > now.air + 0.6:
				velocity = Vector3.ZERO
				_circle(global_position, now.reach)
				_unmark()
				_rest()
		"charge":
			if _fine(target):
				var to := target.global_position - global_position
				face = rotate_toward(face, atan2(-to.x, -to.z), 0.35 * d)
			wish = f * now.dash
			_sweep(now.reach + 0.2, 120.0)
			if is_on_wall() and time > 0.12 and get_wall_normal().dot(f) < -0.5:
				_crash()
			elif time > 0.3 and _flat(velocity).length() < 0.25 * now.dash and _met.is_empty():
				_crash()
			elif global_position.distance_to(_start) > now.long or not _met.is_empty() and time > 0.2 or not edges and not _free(f, 0.6) and _no_floor(f):
				velocity *= 0.35
				_unmark()
				_rest()
		"shoot":
			while _shots < now.count and time >= _shots * now.each:
				_shoot(_shots)
				_shots += 1
			if _shots >= now.count and time > now.hit:
				_rest()
		_:
			if time > now.hit:
				_rest()


func _no_floor(f: Vector3) -> bool:
	_ray.from = global_position + Vector3(0, 0.9, 0) + f * (0.6 + wide)
	_ray.to = _ray.from - Vector3(0, 2.3, 0)
	return _space.intersect_ray(_ray).is_empty()


func _crash() -> void:
	velocity = -forward() * 3.0
	_unmark()
	Marks.burst(self, global_position + forward() * wide + Vector3(0, 0.6 * tall, 0), "dust", 2.0)
	if now.open > 0.0:
		stun(now.open)
	else:
		_rest()


func _rest() -> void:
	_unmark()
	wish = Vector3.ZERO
	_go("rest")


func _after() -> void:
	if now.then:
		for a in attacks:
			if a.id == now.then or a.name == now.then:
				_begin(a)
				return
	cool = gap * _k.gap * randf_range(0.7, 1.3)
	_wait = 0.0
	_go("chase" if target else "calm")


## Everybody in front, once a blow.
func _sweep(reach: float, arc: float) -> void:
	for who in _enemies():
		if who in _met:
			continue
		var to: Vector3 = who.global_position - global_position
		var flat := _flat(to)
		var thick: float = 0.3
		if flat.length() - thick > reach or to.y > tall + 0.3 or to.y < -Shots.height(who) - 0.2 or now.low and to.y > 0.45:
			continue
		if arc < 350.0 and flat.length() > 0.5 and rad_to_deg(forward().angle_to(flat)) > arc / 2.0:
			continue
		if not _clear(who):
			continue
		_met.append(who)
		_give(who)


func _circle(at: Vector3, reach: float) -> void:
	Marks.burst(self, at, "dust", 0.6 + reach * 0.5)
	Marks.wave(self, at, reach, 0.25, Color(1.0, 0.8, 0.5), 0.35)
	for who in _enemies():
		var to: Vector3 = who.global_position - at
		if _flat(to).length() < reach + 0.2 and absf(to.y) < 1.1 and who not in _met:
			_met.append(who)
			_give(who)
	if now.wave > 0.0:
		var parent := get_parent()
		Shots.fire("wave", parent, at, at, {"by": self, "side": side, "far": now.wave, "hurts": now.hurts, "push": now.push, "why": "hit by the shock wave of the " + names})


func _give(who: Node3D) -> void:
	if Shots.strike(who, now.hurts, self, "hit by the " + names, now.push):
		Marks.burst(self, who.global_position + Vector3(0, 0.6 * Shots.height(who), 0), "sparks", 0.8, Color(1, 0.4, 0.3))


func _shoot(i: int) -> void:
	var from := global_position + Vector3(0, 0.62 * tall, 0) + forward() * (wide + 0.25)
	var to := _aim + Vector3(0, 0.55 * Shots.height(target), 0) if _fine(target) else _aim + Vector3(0, 0.9, 0)
	var what: Dictionary = {"by": self, "side": side, "hurts": now.hurts, "push": now.push, "why": "hit by the %s of the %s" % [now.shot, names]}
	what.merge(now.with, true)
	var row: Dictionary = Shots.KINDS[now.shot]
	var area: bool = row.has("wait") and now.shot != "beam"
	if area or row.get("lob", false):  # an area or something thrown: at the feet
		from = _aim if area else global_position + Vector3(0, tall, 0)
		to = _aim
		if now.count > 1 and i > 0:
			var a: float = TAU * i / (now.count - 1)
			to += Vector3(cos(a), 0, sin(a)) * now.spread * 0.06
			from = to if area else from
	else:
		if _k.level > 0.35 and _fine(target) and "velocity" in target:  # it aims where you will be
			to += _flat(target.velocity) * (from.distance_to(to) / row.get("speed", 30.0)) * 0.7 * _k.level
		if now.count > 1 and now.each <= 0.0:
			var off: float = deg_to_rad(now.spread) * (float(i) / (now.count - 1) - 0.5)
			to = from + (to - from).rotated(Vector3.UP, off)
	Shots.fire(now.shot, get_parent(), from, target if row.has("home") and now.count == 1 and _fine(target) else to, what)
	if stays or tall < 1.2:
		Marks.burst(self, from, "sparks", 0.5)


func _touching() -> void:
	if touch > 0.0 and _touched <= 0.0 and mode not in ["open", "hurt", "flung", "under"]:
		for who in _enemies():
			var to: Vector3 = who.global_position - global_position
			if _flat(to).length() < wide + 0.42 and to.y < tall * 0.8 and to.y > -Shots.height(who):
				if Shots.strike(who, touch * _k.hurts, self, "touched the " + names, 4.0):
					_touched = 1.0
	_trodden()


## Somebody lands on its head: it is hurt (or pricks, with spikes) and the player bounces off.
func _trodden() -> void:
	var me = Yard.me
	if side == "me" or not is_instance_valid(me) or not me is CharacterBody3D or me.velocity.y > -1.5:
		return
	var to: Vector3 = me.global_position - global_position
	if _flat(to).length() > wide + 0.4 or to.y < 0.55 * tall or to.y > tall + 0.25 - me.velocity.y / 60.0:
		return
	var much := stomp * HEART
	if "fight" in me:  # kit/hero.gd: its own numbers say how hard it lands
		much = me.s.stomp * me.s.power * (2.0 if me.mode == "pound" else 1.0)
	if much <= 0.0:
		return
	_touched = 0.6
	take_hit(much, me, "jumped on", 0.5)
	if me.get("dead") == true:
		return
	if me.has_method("_jump") and "fight" in me:
		me._jump(me.s.jump * (0.9 if me.down("jump") else 0.45), "stomp")
	else:
		me.velocity.y = 9.0


# ---- being hurt ------------------------------------------------------------------------------------------------------------------
## amount: a share of a person's health (0.25 is one heart), or, as a whole number, hearts. True if it hurt.
func take_hit(amount = 0.25, from = null, why := "", push := 3.0) -> bool:
	if dead or safe > 0.0 or mode in ["under", "held"] or from is Node3D and from != self and Shots.camp(from) == side:
		return false  # its own side never hurts it
	var lose: float = float(amount) if amount is int else float(amount) / HEART
	var at: Vector3 = from.global_position if from is Node3D else from if from is Vector3 else global_position + forward()
	var who: Node3D = from.by if from is Node3D and "by" in from and from.by is Node3D else from if from is CharacterBody3D else null
	var away := _flat(global_position - at).normalized()
	var chest := global_position + Vector3(0, 0.6 * tall, 0) - away * wide
	if spikes and why == "jumped on":
		Shots.strike(who, 0.12 * _k.hurts, self, "jumped on the spikes of the " + names, 6.0)
		return false
	if guarding and forward().dot(-away) > 0.3:
		if lose < 1.9:
			Marks.burst(self, chest, "sparks", 1.0)
			velocity += away * push * 0.5 / weight
			cool = minf(cool, 0.45)
			return false
		stun(1.3)  # a heavy blow breaks the guard
	if mode == "calm" and does == "sleep" or target == null and mode == "calm":
		lose *= 1.5  # it did not see it coming
	lose = _worth(lose, at)
	if lose <= 0.0:
		Marks.burst(self, chest, "sparks", 0.8, Color(0.8, 0.9, 1.0))
		return false
	hearts = maxf(0.0, hearts - lose)
	Marks.flash(body)
	Marks.burst(self, chest, bleeds, 1.0)
	_show_bar()
	hurt.emit(self, lose)
	if hearts <= 0.01:
		_die(why, away * push)
		return true
	if target == null and who and _fine(who) and Shots.camp(who) != side:
		does = "stand" if does == "sleep" else does
		wake(who)
		_wait = 0.1
	_shaken += lose
	var shove := push / weight
	if shove > 7.5 and mode != "open" and not stays:
		fling(away * shove * 0.8 + Vector3(0, 4.0, 0))
	elif mode != "open" and firm <= 0.0 and _shaken >= poise + (1.0 if mode in ["wind", "hit"] else 0.0) and not (mode == "hit" and now.do in ["leap", "charge"]):
		_shaken = 0.0
		_unmark()
		velocity = away * shove
		cool = 0.5  # it answers as soon as it stands again
		_go("hurt")
	elif not stays and mode not in ["hit"]:
		velocity += away * shove * 0.5
	return true


## How much of a hit counts. Bosses look here where it struck.
func _worth(lose: float, _at: Vector3) -> float:
	return lose


## Dizzy and open for so many seconds.
func stun(seconds: float) -> void:
	if dead:
		return
	_unmark()
	guarding = false
	_wait = seconds
	_go("open")
	Marks.dizzy(self, tall + 0.15, seconds, clampf(wide * 0.8, 0.22, 0.9))
	if weight < 1.0:
		add_to_group("carry")


## A shield caught its blow at the right moment.
func parried(_by) -> void:
	if weight < 4.0:
		stun(1.4)


func burn(seconds := 3.0) -> void:
	if not burns or dead:
		return
	if burning <= 0.0:
		_fire_mark = Marks.flame(self, tall * 0.9)
	burning = maxf(burning, seconds)


var _fire_mark: Node3D


func _burn(d: float) -> void:
	burning -= d
	_tick_fire += d
	if _tick_fire > 0.8:
		_tick_fire = 0.0
		hearts -= 0.5
		Marks.flash(body, Color(1, 0.6, 0.2))
		_show_bar()
		if hearts <= 0.01:
			_die("burned", Vector3.ZERO)
	if burning <= 0.0 and is_instance_valid(_fire_mark):
		_fire_mark.queue_free()


## Thrown through the air: by an explosion, a spring, a strong blow.
func fling(v: Vector3) -> void:
	if dead or stays:
		return
	_unmark()
	guarding = false
	velocity = v
	_start = global_position
	_met = []
	_go("flung")


func _flying() -> void:
	if _thrown_by and velocity.length() > 4.0:
		for who in get_tree().get_nodes_in_group(&"fighter"):
			if who != self and who != _thrown_by and who not in _met and who.has_method("take_hit") and who.global_position.distance_to(global_position) < wide + 0.9:
				_met.append(who)
				who.take_hit(1.5 * HEART, _thrown_by, "hit by a thrown " + names, 6.0)
	if time > 0.2 and (is_on_floor() or flies > 0.0 and (global_position.y < _floor_y + 0.2 or time > 1.2)):  # what flies never stands on a floor
		Marks.burst(self, global_position, "dust", 1.0)
		var fell := _thrown_by
		_thrown_by = null
		velocity *= 0.3
		if fell:
			hearts = maxf(0.0, hearts - 1.0)
			Marks.flash(body)
			if hearts <= 0.01:
				_die("thrown down", Vector3.ZERO)
				return
		stun(0.8)


# the player's hands (kit/hero_hands.gd)
func picked(_by) -> void:
	remove_from_group("carry")
	_go("held")


func dropped(_by) -> void:
	_go("chase" if target else "calm")


func thrown(by_: Node3D, v: Vector3) -> void:
	_thrown_by = by_
	_go("calm")
	fling(v)


func _die(why: String, push: Vector3) -> void:
	dead = true
	_go("dead")
	hearts = 0.0
	guarding = false
	_unmark()
	if is_instance_valid(_fire_mark):
		_fire_mark.queue_free()
	if is_instance_valid(_bar):
		_bar.queue_free()
	remove_from_group(&"fighter")
	collision_layer = 0
	collision_mask = 1
	velocity = push / weight + Vector3(0, 2.0 if push.length() > 4.0 else 0.0, 0)
	motion_mode = MOTION_MODE_GROUNDED
	Yard.forget(self)
	_play_die()
	died.emit(self)
	for what in drops:
		if what is Callable:
			what.call(global_position)
		else:
			_drop(what)


func _dying(d: float) -> void:
	time += d
	if time < 1.2:
		velocity.x = move_toward(velocity.x, 0.0, 14.0 * d)
		velocity.z = move_toward(velocity.z, 0.0, 14.0 * d)
		if not is_on_floor() or velocity.length() > 0.05:
			velocity.y -= 24.0 * d
			move_and_slide()
	elif time > 1.9:
		Marks.burst(get_parent(), global_position + Vector3(0, 0.3, 0), "smoke", clampf(tall * 0.7, 0.7, 3.0))
		queue_free()


## A small thing to pick up where it died.
func _drop(what: String) -> void:
	var n := Area3D.new()
	n.collision_layer = 0
	n.collision_mask = 0
	n.set_script(load("res://kit/foe_drop.gd"))
	n.what = what
	n.velocity = Vector3(randf_range(-1.5, 1.5), 5.0, randf_range(-1.5, 1.5))
	n.position = global_position + Vector3(0, 0.5, 0)
	get_parent().add_child(n)


# ---- for wants() --------------------------------------------------------------------------------------------------------------------
## "Go and beat it." reach: from where the player strikes; per_heart: metres each of its hearts counts for.
func want(reach := 1.7, per_heart := 4.0) -> Dictionary:
	return {"what": "beat the %s %d" % [names, number], "verb": "beat", "at": self, "radius": reach + wide, "far": func(): return left(reach, per_heart)}


func left(reach := 1.7, per_heart := 4.0) -> float:
	if dead or not is_instance_valid(Yard.me):
		return 0.0
	var to := global_position - Yard.me.global_position
	return maxf(0.0, _flat(to).length() - reach - wide) + maxf(0.0, absf(to.y) - 1.5) + per_heart * maxf(hearts, 0.0)


## The nearest one that hunts the player within so many metres, or null.
static func near(node: Node, far := 12.0) -> Node3D:
	var best: Node3D = null
	for f in node.get_tree().get_nodes_in_group(&"fighter"):
		if f.get("target") == Yard.me and is_instance_valid(Yard.me):
			var d: float = f.global_position.distance_to(Yard.me.global_position)
			if d < far:
				far = d
				best = f
	return best


## {} or "get away from them", from the moment health falls under low until it is well above or nobody hunts any more.
static func away(node: Node, low := 0.25, safe_ := 14.0) -> Dictionary:
	var f := near(node, safe_)
	var on := _fleeing == Yard.life and Yard.life > 0
	if f == null or Yard.health > low + (0.2 if on else 0.0):
		_fleeing = 0
		return {}
	_fleeing = Yard.life
	var me: Vector3 = Yard.me.global_position
	var off := (me - f.global_position) * Vector3(1, 0, 1)
	var to := me + off.normalized() * 8.0
	var best := -1e9
	for k in Yard.spots:
		var p: Vector3 = Yard.spots[k].pos
		var v: float = minf(p.distance_to(f.global_position), 2.0 * safe_) - 0.6 * p.distance_to(me) + 4.0 * (p - me).normalized().dot(off.normalized())
		if v > best:
			best = v
			to = p
	return {"what": "get away", "verb": "flee", "at": to, "radius": 1.0, "far": func():
		var g := near(node, safe_)
		return 0.0 if g == null else 1.5 * (safe_ - g.global_position.distance_to(Yard.me.global_position))}


# ---- how it looks (only with pictures) ------------------------------------------------------------------------------------------------
const INSTEAD := {"sleep": "idle", "sneak": "walk", "run": "walk", "walk": "run", "sprint": "run", "slam": "heavy", "spin": "heavy", "slice": "attack3", "kick": "attack2", "heavy": "attack2", "attack2": "attack1", "attack3": "attack1", "cast": "attack1", "throw": "attack1",
	"shoot": "attack1", "aim": "idle", "cheer": "idle", "fly": "run", "block": "idle", "fall": "jump", "land": "idle", "jump": "run", "attack1": "hit", "idle": "walk"}
static var _moments := {}  # when in a movement the blow falls, found once
var _player: AnimationPlayer
var _clip_now := ""
var _bar: Node3D
var _bar_until := 0.0
var _glowing := false
var _age := 0.0
var _tilt := 0.0


## Which of its looks it gets: those of the game's style first, creatures that can move first.
func _choose_look() -> Dictionary:
	var some := []
	for w in look if look is Array and not look.is_empty() else [look if look is String else kind]:
		var fit := Lib.find(w, style)
		var alive := fit.filter(func(e): return e.get("clips", []).size() > 1)
		if alive or Lib.by_id.has(w):
			some.append(alive[0] if alive else fit[0] if fit else {})
	some = some.filter(func(e): return not e.is_empty())
	if some.is_empty() and style != "":
		var all := Lib.find(kind, style).filter(func(e): return e.get("clips", []).size() > 1)
		some = all if all else _any_look()
	var dice := randi()
	return some[dice % some.size()] if some else {}


func _any_look() -> Array:
	return (look if look is Array else [look]).map(func(w): return Lib.find(w)).filter(func(a): return not a.is_empty()).map(func(a): return a[0])


func _dress() -> void:
	var made: Node3D = look if look is Node3D else null
	if made == null:
		var e := _choose_look()
		if not Marks.seen:
			return
		if e.is_empty():
			push_warning("foe.gd: the library has nothing for '%s' %s" % [kind, look])
			return
		made = Lib.make(e, tall)
	body = Node3D.new()
	add_child(body)
	body.add_child(made)
	var a := made.find_children("*", "AnimationPlayer", true, false)
	_player = a[0] if a else null
	if _player and _player.get_animation_list().size() < 2:
		_player = null
	for s in holds:
		_hold(made, s, holds[s])
	if tint != Color.WHITE:
		Marks.glow(body, tint, 0.35)
	if mode == "under":
		body.visible = false
	_clip("idle")


## Puts a weapon into a hand, blade ahead when the arm is stretched out.
func _hold(made: Node3D, side_: String, words: String) -> void:
	var bones := made.find_children("*", "Skeleton3D", true, false)
	if bones.is_empty() or Lib.find(words).is_empty():
		return
	var s: Skeleton3D = bones[0]
	var l := side_.left(1)
	for part in ["handslot", "hand", "fist", "wrist", "palm", "lowerarm"]:
		for i in s.get_bone_count():
			var n := s.get_bone_name(i).to_lower()
			if part in n and (n.ends_with("." + l) or n.ends_with("_" + l) or side_ in n):
				var b := BoneAttachment3D.new()
				s.add_child(b)
				b.bone_idx = i
				var grip := Node3D.new()
				b.add_child(grip)
				var rest: Transform3D = made.global_transform.affine_inverse() * s.global_transform * s.get_bone_global_rest(i)
				var size := rest.basis.get_scale()
				grip.transform = Transform3D(rest.basis.orthonormalized().inverse() * Basis.from_euler(Vector3(-PI / 2, 0, 0)), Vector3.ZERO).scaled_local(Vector3.ONE / size)
				grip.add_child(Lib.make(words, 0.0))
				return


func _clip(plain: String, speed := 1.0) -> void:
	if body == null or _player == null:
		return
	var c := plain
	for i in 4:
		if Lib.has(body.get_child(0), c):
			break
		c = INSTEAD.get(c, "")
	if c == "":
		return
	if c != _clip_now:
		_clip_now = c
		_player.speed_scale = 1.0
		Lib.play(body.get_child(0), c, 0.15, 1.0)
	_player.speed_scale = speed


func _process(d: float) -> void:
	_age += d
	if body == null:
		return
	var on := mode in ["wind", "hit", "rest"] and not now.is_empty()
	var v := _flat(velocity).length()
	if dead:
		_look_dead(d)
		return
	if on:
		_look_blow()
	elif mode == "under":
		return
	elif mode == "notice" and does == "under":
		body.visible = true
		body.position.y = -tall * maxf(0.0, 1.0 - time / 0.8)
		_clip("idle")
	elif mode == "hurt":
		_clip("hit")
	elif mode == "hop":
		_clip("jump")
	elif mode == "calm" and does == "sleep":
		_clip("sleep")
		if fmod(_age, 2.2) < d:
			Marks.say(self, "z", tall * 0.7 + 0.3, Color(0.8, 0.9, 1.0), 1.6)
	elif flies > 0.0:
		_clip("fly" if v > 1.0 else "idle")
	elif guarding and v < 0.6:
		_clip("block")
	elif v > 0.5 * (walk * 1.6 + run) and v > 1.5:
		_clip("run", clampf(v / (4.2 * sqrt(tall / 1.7)), 0.7, 1.7))
	elif v > 0.15:
		_clip("walk", clampf(v / (1.5 * sqrt(tall / 1.7)), 0.6, 1.8))
	else:
		_clip("idle", 1.0 if mode != "open" else 0.5)
	# small things that make it alive
	var y := 0.0
	var lean := 0.0
	if flies > 0.0:
		y = 0.12 * sin(_age * 4.0 + number)
		lean = -0.25 * minf(v / 5.0, 1.0)
	if mode == "open":
		lean = 0.12 * sin(_age * 6.0)
	if soft:
		var k := clampf(velocity.y * 0.05, -0.25, 0.3) if not is_on_floor() else -0.12 * absf(sin(_age * 3.0))
		if mode == "wind":
			k = -0.35 * minf(time / now.wind, 1.0)
		body.scale = Vector3(1.0 - 0.5 * k, 1.0 + k, 1.0 - 0.5 * k)
	if not (mode == "notice" and does == "under"):
		body.position.y = move_toward(body.position.y, y, 6.0 * d)
	if _player == null and v > 0.3 and flies <= 0.0:  # no walk of its own: it waddles
		y += 0.05 * tall * absf(sin(_age * 9.0))
		body.rotation.z = 0.08 * sin(_age * 9.0)
	if not on or _player:
		body.position.z = move_toward(body.position.z, 0.0, 3.0 * d)
		body.rotation.x = lerpf(body.rotation.x, lean, minf(1.0, 8.0 * d))
	_look_glow(on)
	if is_instance_valid(_bar):
		_bar.fill = hearts / hearts_max
		_bar_until -= d
		if _bar_until <= 0.0 and target == null:
			_bar.queue_free()


func _show_bar() -> void:
	_bar_until = 6.0
	if not is_instance_valid(_bar):
		_bar = Marks.bar(self, tall + 0.22, clampf(tall * 0.55, 0.6, 1.8))


## The blow is drawn out while it winds up: raised quickly, held so that one can read it, then through in a moment.
func _look_blow() -> void:
	var fall: float = now.wind + now.late + (now.air if now.do == "leap" else 0.0)  # when it hits
	var t: float = time + (0.0 if mode == "wind" else now.wind + now.late)
	if mode == "rest":
		t = fall + 0.05 + time
	if now.do == "charge" and mode == "hit":
		_clip("run", 1.6)
		return
	if now.do == "spin" and mode == "hit":
		_clip("spin" if Lib.has(body.get_child(0), "spin") else "idle")
		return
	_clip(now.clip)
	if _player == null:  # it has no movements: it leans back and thrusts
		var k: float = clampf(t / fall, 0.0, 1.0)
		var thrust := maxf(0.0, 1.0 - absf(t - fall) / 0.15)
		body.rotation.x = 0.4 * smoothstep(0.0, 0.8, k) * float(t < fall) - 0.5 * thrust
		body.position.z = 0.25 * tall * (smoothstep(0.0, 0.8, k) * float(t < fall) - 1.4 * thrust)
		return
	if _player.current_animation == "":
		_clip("idle")
		return
	var long := _player.current_animation_length
	var m := _moment(_player.current_animation)
	var p := 0.0
	if t < fall - 0.1:
		var k: float = t / maxf(0.05, fall - 0.1)
		p = m * (0.66 * smoothstep(0.0, 0.45, k) + 0.1 * k)
	elif t < fall:
		p = lerpf(0.76 * m, m, (t - fall + 0.1) / 0.1)
	else:
		p = m + (t - fall)
	if p > long - 0.06:
		if mode == "rest":
			_clip("idle")
			return
		p = long - 0.06
	_player.seek(p, true)


## When in this movement the blow falls: where the bones move fastest.
func _moment(clip: String) -> float:
	var key := str(_player.get_animation(clip).get_instance_id())
	if _moments.has(key):
		return _moments[key]
	var long := _player.get_animation(clip).length
	var out := 0.45 * long
	var bones := _player.get_parent().find_children("*", "Skeleton3D", true, false)
	if bones and long > 0.1:
		var s: Skeleton3D = bones[0]
		var was := []
		var best := 0.0
		for i in 25:
			_player.seek(long * i / 24.0, true)
			var at := []
			var sum := 0.0
			for b in range(0, s.get_bone_count(), 1 if s.get_bone_count() < 30 else 2):
				at.append(s.get_bone_global_pose(b).origin)
				if was:
					sum += at[-1].distance_to(was[at.size() - 1])
			if was and sum > best and i > 3 and i < 17:
				best = sum
				out = long * (i - 0.2) / 24.0
			was = at
	_moments[key] = out
	return out


func _look_glow(on: bool) -> void:
	if on and mode == "wind":
		var k: float = clampf(time / now.wind, 0.0, 1.0)
		var c := Color(1.0, 0.12, 0.05) if now.red else Color(1.0, 0.55, 0.1)
		Marks.glow(body, c, (0.15 + 0.5 * k) * (0.75 + 0.25 * sin(_age * 22.0)) if k < 0.85 else 0.9)
		_glowing = true
	elif _glowing:
		_glowing = false
		Marks.glow(body, tint, 0.35 if tint != Color.WHITE else 0.0)


func _play_die() -> void:
	if body == null:
		return
	Marks.glow(body, Color(), 0.0)
	Marks.flash(body)
	_tilt = 0.0
	if Lib.has(body.get_child(0), "die"):
		_clip_now = ""
		_clip("die", 1.15)
		_tilt = -1.0


func _look_dead(d: float) -> void:
	if _tilt >= 0.0:  # it has no such movement: it falls over
		_tilt = minf(1.0, _tilt + d * 2.6)
		body.rotation.x = PI / 2.0 * _tilt * _tilt
		body.position.y = wide * 0.5 * _tilt
		if _player:
			_player.speed_scale = 0.3
	if time > 1.5:
		body.position.y -= d * tall * 0.5
