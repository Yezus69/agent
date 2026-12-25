extends "res://kit/hero.gd"

var belly := 0.0
var stroke := 0.0

func _physics_process(dt:float):
	stroke -= dt
	belly -= dt
	if mode=="swim" and Input.is_action_just_pressed("a") and stroke<0 and _deep()>tall:
		velocity += (wish*4.0 + UP*2.0)
		stroke=0.38
		look.splash()
	if mode=="air" and time>0.09 and Input.is_action_just_pressed("b") and hands.holds==null and belly<0:
		belly = 0.8
		velocity = forward()*maxf(9,_flat().length())+UP*minf(velocity.y,2.7)
		did("dive")
	if mode=="ground" and belly>0:
		velocity += ground_normal.slide(UP)*s.gravity*dt
		var a := _flat().move_toward(Vector3.ZERO,6*dt)
		a = (a+wish*8*dt).normalized()*a.length()
		velocity.x = a.x
		velocity.z = a.z
		if Input.is_action_just_pressed("a"):
			belly=0
		else:
			pad.read()
			_count(dt)
			wish = _wish(dt)
			_walk(dt)
			if not is_on_floor(): _go("air")
			look.step(dt)
			_belly()
			return
	super(dt)
	if belly>0 and mode=="air": _belly()
	elif mode!="ground": belly=0

func _belly():
	if Lib.dark: return
	look._body.rotation.x = -1.34
	look._body.position.y = 0.31

