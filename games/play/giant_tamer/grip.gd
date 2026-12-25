extends "res://kit/hero_limbs.gd"

var game
var reach := Vector3.ZERO
var width := 0.0
var weight := 0.0
var bend := 0.0

func _ready():
	super()
	for side in ["l","r"]:
		var suffix: String = "_"+side.to_upper()
		parts[side].arm = [bones.find_bone("UpperArm"+suffix),bones.find_bone("LowerArm"+suffix),bones.find_bone("Fist"+suffix)]

func _process_modification_with_delta(dt: float):
	if not game or not game.bout: return
	var mode: String = game.bout.mode
	var goal := Vector3.ZERO
	var span := .27
	var raise := 0.0
	if game.low and game.slide<=.15:
		goal = Vector3(0,.065,-.47)
		span = .28
	elif game.phase=="carry":
		goal = Vector3(0,1.09,-.54)
		span = .32
	elif game.phase=="fight":
		match mode:
			"lift":
				goal = Vector3(0,1.56,-.19)
				span = .38
				raise = .22
			"spin":
				span = .16
				goal = Vector3(0,1.16,-.54)
			"bear","half":
				goal = Vector3(0,1.27,-.49)
				span = .36
			"rock":
				goal = Vector3(0,1.26,-.47)
				span = .31
			"stone":
				if game.bout.interact: goal = Vector3(0,1.46,-.33)
	var step := maxf(.03,dt*9)
	weight = move_toward(weight,0 if goal.is_zero_approx() else 1,step)
	if weight<=0: return
	if not goal.is_zero_approx():
		reach = goal
		width = span
		bend = raise
	var frame: Transform3D = game.player.global_transform
	for side in ["l","r"]:
		var x := 1 if side=="r" else -1
		var point := frame*(reach+Vector3.RIGHT*width*x)
		if game.low:
			var crawl: float = game.age*12.0
			point.z += frame.basis.z.z*.17*x*cos(crawl)
			point.x += frame.basis.z.x*.17*x*cos(crawl)
			point.y += maxf(0,sin(crawl)*x)*.14
		var elbow := frame.basis*Vector3(.57*x,-.63+bend,.31)
		_bend(parts[side].arm,point,weight,elbow)

