extends Node3D

# height, speed, drive, brakes, turn speed, lift, gravity, air control, reach, wind-up, recovery
const FORMS := {
	"Kid": ["ultimate_modular_ruins/character_animated","Double jump","Punch",1.55,6.4,30,33,13,9.6,25,0.72,2.1,0.1,0.38],
	"Giant": ["cubeworldkit/giant","Bound","Quake",3.1,5.3,11,10,4,9.25,30,0.26,4.5,0.35,0.72],
	"Mouse": ["mouse/rat_5deb007a","Pounce","Bite",0.53,8.2,46,39,21,7.2,25,0.85,1.8,0.05,0.21],
	"Frog": ["easy_enemy/frog","Big hop","Tongue",0.82,6.1,36,50,16,11.5,24,0.46,4.3,0.1,0.41],
	"Crab": ["ultimate_platformer/crab","Vault","Pincer",1.1,6.6,36,32,12,7.8,24,0.62,2.7,0.14,0.32],
	"Kite": ["bird/low_poly_bird_animated_82ada91f","Hold glide","Dive",0.82,8.1,15,11,6,9.3,20,1.0,2.6,0.09,0.46],
	"Goldfish": ["fish/cartoon_fish_2ce6e525","Breach","Tail flick",0.89,6.4,17,9,7,7.8,22,0.22,2.4,0.06,0.34],
	"Snail": ["snail/lowpoly_cute_monster_snail_three_8bb433df","Hold climb","Shell spin",1.28,3.9,20,42,4,5.3,19,0.9,2.3,0.21,0.52],
	"Marble": ["platformer/ball","Bounce","Slam",1.37,8.5,10,3,18,10.4,27,0.49,2.6,0.04,0.46],
	"Axle": ["animated_robot/robot","Jet hop","Turbo",1.68,9.4,13,16,4.6,7.5,24,0.19,2.3,0.14,0.66],
	"Spider": ["easy_enemy/spider","Hold silk","Fangs",0.75,6.2,44,48,19,9.0,20,0.9,2.1,0.06,0.25],
	"Roo": ["","Spring","Kick",1.83,7.7,26,20,10,12.8,27,0.34,2.9,0.17,0.34],
	"Ghost": ["ultimate_monsters/ghost_skull","Float","Phase",1.48,5.9,14,11,6,6.2,12,0.97,2.9,0.07,0.57],
	"Snowman": ["holiday_bits/snowman_b","Skip","Snow burst",1.92,5.9,19,8,6.5,7.5,21,0.6,3.6,0.18,0.57],
	"Rider": ["ultimate_animated_animals/horse_white","Hurdle","Gallop",2.36,10.2,18,15,3.7,9.2,24,0.23,3.3,0.16,0.68],
	"Skiff": ["boat/small_wooden_boat_b6d5e398","Skip","Oars",1.02,8.7,11,5,3.2,6.1,19,0.15,3.7,0.24,0.51],
	"Balloon": ["hot_air_balloon/hot_air_balloon_7dc8c30e","Hold rise","Vent",2.4,5.0,8,6,2.9,4.0,10,1.0,2.8,0.11,0.54],
	"Scoop": ["toy_digger/mini_excavator","Tip up","Excavate",1.7,5.2,12,24,3.4,6.5,28,0.23,3.1,0.31,0.6],
	"Magnet": ["magnet/stylised_magnet_47e09cdb","Repel","Pull",1.5,5.7,28,21,7.8,9.3,25,0.74,5.5,0.11,0.49],
	"Skater": ["cubeworldkit/cube_woman_character","Axel","Spin stop",1.71,9.8,10.5,2.1,5,9.6,25,0.44,2.8,0.09,0.39],
	"Puppet": ["doll/3d_dollhouse_happy_brother","Hold hoist","Drop",1.56,6.2,14,13,5,6.2,18,1.0,2.8,0.09,0.5],
	"Mole": ["","Pop up","Burrow",1.07,5.4,27,38,11.5,8.5,30,0.63,1.9,0.07,0.6],
	"Bee": ["ultimate_platformer/bee","Flap","Sting",1.14,6.8,24,23,13,7.0,17,0.94,2.7,0.06,0.34],
	"Puffin": ["cute_monsters/penguin","Flop","Slide",1.12,5.6,18,14,8.5,7.3,22,0.4,2.2,0.08,0.57],
	"Panda": ["cute_monsters/panda","Tumble","Pound",1.42,5.0,23,29,8.0,8.7,24,0.58,3.3,0.26,0.41],
	"Lynx": ["cubeworldkit/cat","Double leap","Claw",0.85,7.3,39,42,18,9.4,26,0.83,2.2,0.07,0.27],
	"Wolf": ["ultimate_animated_animals/wolf","Leap","Lunge",1.14,8.4,26,19,9,8.8,26,0.37,2.55,0.12,0.44],
	"Jelly": ["slime/slime_a37bc31e","Rebound","Splash",1.25,6.0,29,19,10,10.8,30,0.61,2.7,0.22,0.4],
	"Spark": ["animated_mech/mike","Thrusters","Pulse",2.1,5.8,18,26,6.3,9.0,29,0.39,3.5,0.22,0.5]
}

var kind: String
var data: Array
var height: float
var speed: float
var reach: float
var velocity := Vector3.ZERO
var ground := 0
var grace := 0.0
var buffer := 0.0
var phase := 0.0
var lift := 0.0
var swing := 0.0
var release := false
var double := false
var immune := 0.0
var skid := false
var at_wall := false
var dragging := false
var melting := 0.0
var rope := Vector3.ZERO
var used := false
var jumped := false
var spring := false
var strike := false
var face := Vector3.FORWARD
var hurt := 0.0
var age := 0.0
var drift := Vector3.ZERO

func setup(form: String, start: Vector3):
	kind = form
	data = FORMS[form]
	height = data[3]
	speed = data[4] * sqrt(Yard.feel.get("run",1.0))
	reach = data[11]
	position = start
	Yard.me = self
	Yard.tall = height

func is_on_floor():
	return ground >= 0

func buried() -> bool:
	return kind == "Mole" and phase > 0

func tick(dt: float, yaw: float, g):
	age += dt
	var stick := Input.get_vector("left","right","forward","back")
	var stick3 := Vector3(stick.x,0,stick.y).rotated(Vector3.UP,yaw)
	var hold := Input.is_action_pressed("a")
	buffer = 0.16 if Input.is_action_just_pressed("a") else buffer - dt
	immune -= dt
	hurt -= dt
	phase -= dt
	jumped = false
	strike = false
	swing -= dt
	if swing <= 0 and Input.is_action_pressed("b") and hurt <= 0:
		swing = data[12] + data[13]
		release = true
	if release and swing <= data[13]:
		release = false
		strike = true
		match kind:
			"Skater": velocity *= 0.21
			"Ghost","Mole": phase = 0.85
			"Puppet","Balloon","Marble","Kite","Panda": velocity.y = -13
			"Wolf","Puffin","Axle","Rider","Skiff","Goldfish","Bee","Mouse":
				phase = 0.31
				velocity += (stick3.normalized() if stick.length() > 0.1 else face) * 4.6
			"Snowman": melting = maxf(0,melting-0.05)
	if kind == "Snowman": melting += dt / (30.0 - 10 * Yard.hard)
	var flat := Vector3(velocity.x,0,velocity.z)
	var drive := stick3 * speed * (0.72 if dragging else 1.0)
	var can := ground >= 0
	if can:
		grace = 0.12
		double = true
		lift = 0.0
	else:
		grace -= dt
	if kind == "Crab":
		drive *= 1.0 - 0.27 * absf(stick.y)
	if kind in ["Rider","Skiff","Axle","Scoop"]:
		drive *= maxf(0.22,face.dot(stick3.normalized()))
	if phase > 0 and kind in ["Wolf","Puffin","Axle","Rider","Skiff","Goldfish","Bee","Mouse","Mole"]:
		drive *= 1.54
	if kind == "Mouse" and buffer > 0: drive *= 1.3
	if kind == "Roo" and can: drive *= 0.55
	var slowing := flat.length() > 0.75 * speed and drive.dot(flat) < -0.28 * speed * speed
	if can and slowing and not skid: Yard.did("skid")
	skid = slowing
	var accel: float = data[6] if stick.length() < 0.02 else data[5]
	if not can: accel *= data[10]
	if hurt > 0:
		drive = Vector3.ZERO
		accel *= 0.18
	if kind == "Frog" and can:
		flat = Vector3.ZERO
	elif kind == "Puppet":
		drift = drift.lerp((drive-flat)*5.0,1.0-exp(-7*dt))
		flat = (flat+drift*dt).limit_length(speed*1.2)
	else:
		flat = flat.move_toward(drive,accel*dt)
	if stick.length() > 0.04:
		var dir := atan2(-stick3.x,-stick3.z)
		if kind == "Crab": dir += PI/2 if stick.x >= 0 else -PI/2
		rotation.y = rotate_toward(rotation.y,dir,data[7]*dt)
		face = -basis.z
	var hop := can and stick.length() > 0.02 and kind in ["Frog","Roo","Jelly"]
	var second := double and kind in ["Kid","Lynx","Spark"]
	var flap := kind == "Bee" and velocity.y < 0
	if hurt <= 0 and (hop or buffer > 0 and (grace > 0 or second or flap)):
		var v: float = data[8] * sqrt(Yard.feel.get("jump",1.0))
		spring = hop and buffer<=0 and not hold
		if hop:
			if spring: v *= 0.52
			flat = drive if kind != "Roo" else stick3 * speed
			Yard.did("bounce")
		if grace <= 0 and second:
			double = false
			Yard.did("double jump")
		if kind == "Mouse": flat += stick3 * 2.0
		if v > 10.5: Yard.did("high jump")
		if flat.length() > 7.0: Yard.did("long jump")
		velocity.y = v
		ground = -1
		grace = 0.0
		buffer = 0.0
		jumped = true
		rope = position + Vector3.UP * 7 + stick3 * 3.5
	if spring and buffer>0 and velocity.y> -4.5:
		velocity.y = data[8]*.92
		spring = false
		buffer = 0.0
		Yard.did("high jump")
	velocity.y -= dt * data[9]
	if kind in ["Puppet","Balloon","Spider"] and hold and lift < 1.0:
		if kind == "Spider":
			var toward := (rope-position).normalized()
			flat += Vector3(toward.x,0,toward.z)*dt*11.0
			if lift == 0: Yard.did("swing")
		velocity.y = maxf(velocity.y,5.2 - 2.2*lift)
		lift += dt
	elif hold and kind in ["Kite","Ghost"] and velocity.y < -1.6 and lift < 2.1:
		if lift == 0: Yard.did("glide")
		lift += dt
		velocity.y = -1.6
	velocity.x = flat.x
	velocity.z = flat.z
	if kind == "Goldfish" and can and not used and flat.length() > 1: Yard.did("swim"); used = true
	if kind in ["Rider","Skiff"] and not used and flat.length() > 2: Yard.did("ride"); used = true
	if kind == "Puffin" and phase > 0 and strike: Yard.did("slide")
	if kind == "Marble" and not used and flat.length() > 2: Yard.did("roll"); used = true
	if kind == "Mole" and strike: Yard.did("dig")
	g.travel(self,dt,hold)


func reaches(n: Node3D,pad := 0.) -> bool:
	var delta := n.position-position
	delta.y = 0
	if delta.length()>reach+pad: return false
	if delta.length()<1.1+pad: return true
	var dot := delta.normalized().dot(face)
	match kind:
		"Frog","Bee","Wolf","Spider","Mouse": return dot>.14
		"Kid","Lynx","Rider","Roo","Axle","Spark": return dot>-.24
		"Crab": return absf(dot)<.87 or dot>0
	return true

