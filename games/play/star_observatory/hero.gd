extends "res://kit/hero.gd"

var surf := 0.0
var stroke := 0.0

func _ground(d: float):
	var rapid := ground_normal.y < 0.942 and ground_normal.y>0.65
	if rapid:
		var down := Vector3(ground_normal.x,0,ground_normal.z).normalized()
		var speed := maxf(0.0,velocity.dot(down))
		surf += d
		if surf>=0.25 and surf-d<0.25:
			did("slide")
		super(d)
		if mode == "ground":
			velocity += down*maxf(0.0,minf(13.0,speed+16.5*d)-velocity.dot(down))
			sliding = true
	else:
		surf = 0.0
		super(d)

func _swim(d: float):
	stroke = maxf(0.0,stroke-d)
	if press("jump") and stroke <= 0.0:
		stroke = 0.42
		velocity += 2.5*wish+Vector3.UP*1.4
	super(d)
