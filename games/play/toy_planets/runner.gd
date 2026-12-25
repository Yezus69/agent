extends "res://kit/hero.gd"

var diving := false
var belly := 0.0

func _init() -> void:
	super("acrobat", {"model":"ultimatespacekit/astronaut_raetheredpanda", "run":6.9, "jump":1.85,
		"gravity":23.0, "gain":29.0, "brake":32.0, "turn":13.0, "air":0.8, "tap":0.86, "grace":0.14,
		"fall_safe":12.0, "swim":4.8, "climb":3.8, "reach":2.1, "stomp":2.5, "heavy":2.25, "power":0.29,
		"mercy":1.2, "bottom":-6.0, "lock":14.0, "dead":1.1, "tall":1.5})

func _jump(h:float, how:String) -> void:
	super(h + (0.47 * minf(1, _flat().length()/s.run) if how=="jump" else 0.0), how)
	belly = 0.0

func _air(d:float) -> void:
	if Input.is_action_just_pressed("y") and not diving and hands.holds == null:
		diving = true
		var dir := wish.normalized() if wish.length()>0.2 else forward()
		velocity = dir * 10.6 + UP * clampf(velocity.y+2.4, 1.7, 5.4)
		_no_say = 0.27
		_rising = false
		face = atan2(-dir.x,-dir.z)
		did("dive")
	super(d)

func _physics_process(d:float) -> void:
	super(d)
	if diving and mode != "air":
		diving = false
		if mode == "ground":
			belly = 0.55
			did("slide")
	if belly > 0.0:
		belly = maxf(0,belly-d)
		if mode == "ground":
			velocity = forward() * (belly * 14.0 + 2.1)
		else:
			belly = 0.0
	if look and not Lib.dark:
		look.rotation.x = lerpf(look.rotation.x,-1.32 if diving or belly>0.0 else 0.0,0.33)
		look.position.y = -0.31 * look.rotation.x

func put(at:Vector3, yaw:=INF) -> void:
	super(at,yaw)
	diving = false
	belly = 0.0
	foe = null
	_leapt = false
	_ask = 0
	_no_say = 0
	skidding = 0
	fight.stop()
