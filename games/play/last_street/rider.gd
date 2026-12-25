extends CharacterBody3D

const SUITS = [
	["PIP", "ultimatespacekit/astronaut_raetheredpanda", 1.72, 7.4, 0.93, 8.5],
	["REEF", "pirate_kit/characters_sharky", 2.02, 6.35, 1.37, 8.25],
	["VOLTA", "animated_robot/robot", 1.55, 7.95, 0.85, 8.2],
	["STILT", "ultimatespacekit/astronaut_fernandotheflamingo", 1.93, 7.35, 1.1, 9.2],
	["GLOW", "animatedalien/alien_helmet", 1.5, 7.6, 0.76, 9.45],
	["BUZZ", "ultimatespacekit/astronaut_barbarathebee", 1.8, 7.9, 0.94, 8.75],
	["CHUM", "pirate_kit/characters_mako", 2.1, 6.7, 1.45, 8.1],
	["BLOB", "ultimatespacekit/astronaut_finnthefrog", 1.72, 6.9, 0.97, 10.0],
	["SPIN", "ultimate_monsters/alien", 1.64, 7.2, 0.88, 9.0],
	["CINDER", "toonshootergamekit/character_enemy", 1.85, 7.1, 1.17, 8.4],
	["MOTE", "animatedalien/alien", 1.51, 8.1, 0.79, 8.3],
	["NITRO", "toonshootergamekit/character_hazmat", 1.94, 6.55, 1.25, 8.8],
	["LEAF", "ultimatespacekit/enemy_large", 1.73, 7.5, 1.04, 9.1],
	["BRASS", "toonshootergamekit/character_soldier", 1.8, 7.0, 1.08, 8.1],
]
const GUNS = ["BARE", "PULSE", "ZIP", "LANCE", "BURST"]
const CLIPS = [0, 8, 16, 4, 5]
const RATES = [0.5, 0.26, 0.118, 0.64, 0.49]
const SPEEDS = [0, 41, 37, 68, 32]
const POWER = [0, 0.225, 0.145, 0.52, 0.36]

var id: int
var tag: String
var side: int
var suit: Array
var tall: float
var pace: float
var mass_kg: float
var leap: float
var nature: int
var hp := 1.0
var plate := 0.0
var alive := true
var pit: Vector3
var cell := false
var spent := false
var gun := 0
var ammo := 0
var food := 0
var bombs := 1
var held := 0.0
var frag := 0
var dealt := 0.0
var place := 0
var face := Vector3.FORWARD
var drive := Vector3.ZERO
var glide := Vector3.ZERO
var guard := false
var charge := 1.0
var cool := 0.0
var loading := 0.0
var dash := 0.0
var evade := 0.0
var hurt := 0.0
var tossed := 0.0
var eating := 0.0
var fire := 0.0
var wall := false
var climbing := 0.0
var spool := 0.0
var target := -1
var seen := Vector3.ZERO
var memory := 0.0
var patrol := Vector3.ZERO
var roam := 0.0
var strafe := 1.0
var trigger := false
var hop := false
var disguised := false
var death_time := 0.0
var shape := CollisionShape3D.new()
var model: Node3D
var costume: Node3D
var shell: Node3D
var circlet: Node3D
var hand: Node3D
var skel: Skeleton3D
var palm := -1
var carried := -1
var flare: Node3D
var mixer: AnimationPlayer
var puppet: Node3D
var pose := ""
var low := false


func _init(index: int, call_sign: String, skin: int, team: int, style: int):
	id = index
	tag = call_sign
	side = team
	nature = style
	suit = SUITS[skin]
	tall = suit[2]
	pace = suit[3]
	mass_kg = suit[4]
	leap = suit[5]
	if id == 0:
		pace *= Yard.feel.get("run", 1.0)
		leap *= Yard.feel.get("jump", 1.0)
	var body := CapsuleShape3D.new()
	body.radius = 0.29 * tall
	body.height = tall
	shape.shape = body
	shape.position.y = tall * 0.5
	add_child(shape)
	collision_layer = 2 if not id else 4
	collision_mask = 1 | 8 | 16
	floor_snap_length = 0.28
	floor_stop_on_slope = true
	max_slides = 3


func bonus() -> int:
	return floori(dealt * 2.0 + 0.0001)


func chest() -> Vector3:
	return position + Vector3.UP * (tall * (0.4 if guard or disguised else 0.63))


func equip(type: int):
	gun = type
	ammo = CLIPS[gun]
	loading = 0


func reload_gun():
	if gun and ammo < CLIPS[gun] and loading <= 0:
		loading = 0.68 + 0.035 * CLIPS[gun]


func snack():
	if food and hp < 0.99 and eating <= 0:
		food -= 1
		eating = 0.74
		if not id:
			Yard.did("ration")


func block(on: bool, dt: float):
	guard = on and charge > (0.01 if guard else 0.35) and dash <= 0 and eating <= 0
	charge = clampf(charge + (-0.37 if guard else 0.19) * dt, 0, 1)
	if low != (guard or disguised):
		low = guard or disguised
		var h := tall * (0.69 if low else 1.0)
		shape.shape.height = h
		shape.position.y = h * 0.5


func roll():
	if evade <= 0 and eating <= 0 and dash <= 0:
		dash = 0.33
		evade = 1.42
		glide = (drive.normalized() if drive.length_squared() > 0.05 else face) * 13.4
		if not id:
			Yard.did("roll")


func step(dt: float, g):
	cool -= dt
	dash -= dt
	evade -= dt
	hurt -= dt
	tossed -= dt
	fire -= dt
	climbing -= dt
	if loading > 0:
		loading -= dt
		if loading <= 0:
			ammo = CLIPS[gun]
			if not id:
				Yard.did("reload")
				if g.sounds:
					g.sounds.play(10, chest())
	if eating > 0:
		eating -= dt
		if eating <= 0:
			var amount := minf(1.0 - hp, 0.48)
			hp += amount
			if not id:
				Yard.heal(amount, "lunch")
				Yard.treat("ate a bun")
				if g.sounds:
					g.sounds.cue(8)
				if g.engaged:
					Yard.did("heal in danger")
	var foot := is_on_floor()
	var hvel := Vector3(velocity.x, 0, velocity.z)
	var speed := pace
	if guard:
		speed *= 0.47
	if eating > 0:
		speed *= 0.54
	if g.zone.kind == 6 and position.y < -0.24:
		speed *= 0.48
	if dash > 0:
		hvel = glide
	else:
		if not id and foot and drive.dot(hvel) < -4.5 and (drive - hvel.normalized()).length() > 1.75 and g.frame - g.skid > 24:
			Yard.did("skid")
			g.skid = g.frame
		hvel = hvel.move_toward(drive * speed, dt * (42.0 if foot else 15.0) / mass_kg)
	if hop and foot:
		velocity.y = leap
	elif hop and wall and climbing <= -0.35 and velocity.y < 3.0 and drive.length_squared() > 0.15:
		var p := position + drive.normalized() * 0.88
		var lip = g.ray(p + Vector3.UP * 1.72, p + Vector3.UP * 0.26, 1)
		if lip and lip.normal.y > 0.8:
			velocity.y = 9.0
			climbing = 0.38
			if not id:
				Yard.did("climb")
	if climbing > 0:
		hvel = drive.normalized() * 4.5
	velocity.y -= dt * g.gravity
	velocity.x = hvel.x
	velocity.z = hvel.z
	move_and_slide()
	wall = is_on_wall()
	if wall and get_slide_collision_count():
		var c := get_slide_collision(0)
		if c.get_collider() is RigidBody3D:
			c.get_collider().apply_central_impulse(-c.get_normal() * 1.5)
			if not id:
				Yard.did("push")
	if position.y < -6.0:
		g.damage(self, null, 2.0, "fell")
