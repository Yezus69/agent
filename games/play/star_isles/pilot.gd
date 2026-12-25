extends "res://kit/hero.gd"

const PILOTS := [
	["adventurers_2.0/rogue_hooded",1.42,7.6,24,2.05],
	["adventurers_2.0/knight",1.62,6.7,29,1.92],
	["adventurers_2.0/ranger",1.55,7.4,25,2.12],
	["adventurers_2.0/mage",1.39,7.1,21,2.24],
	["adventurers_2.0/barbarian",1.76,6.8,30,1.98],
	["mini_game_variety/bear",1.28,7.0,26,2.18],
	["mini_game_variety/duck",1.23,7.8,23,2.06],
	["pirate_kit/characters_mako",1.81,6.9,28,2.02],
	["ultimate_animated_characters/pirate_female",1.65,7.7,27,2.25]
]
var tuck := 0.0
var diving := false
var impact := -10.0
var base_run: float

func _init(index: int):
	var p: Array = PILOTS[index]
	super("acrobat", {"model":p[0], "tall":p[1], "run":p[2], "gravity":float(p[3]), "jump":p[4],
		"gain":610.0 / p[3], "brake":580.0 / p[3], "turn":11.5, "tap":0.64, "air":0.78, "roll":3.4,
		"fall_safe":6.0, "fall_hurt":0.115, "swim":4.8, "bottom":-14.0, "breath":14.0, "grace":0.14,
		"power":0.36, "reach":2.05, "heavy":1.85, "stomp":0.75, "climb":3.8, "lock":16.0, "push":45.0})
	base_run = s.run

func _physics_process(dt: float) -> void:
	impact -= dt
	tuck -= dt
	if mode != "air":
		diving = false
	super(dt)

func _air(dt: float) -> void:
	if press("dodge"):
		tuck = 0.36
		if not diving and hands.holds == null and velocity.y > -10:
			diving = true
			velocity = (wish.normalized() if wish.length() > 0.3 else forward()) * s.run * 1.58 + UP * minf(1.0,velocity.y)
			_no_say = 0.24
			look.act("roll",0.52)
			did("dive")
	super(dt)

func _land(v: Vector3) -> void:
	if tuck > 0 and _peak - position.y > s.hard:
		_peak = position.y
		look.act("roll",0.43)
		did("roll")
	super(v)

func _pound(dt: float) -> void:
	super(dt)
	if mode == "stun":
		impact = 0.18
