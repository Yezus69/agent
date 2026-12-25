extends "res://yard/game.gd"

const Valley = preload("res://play/silent_shrines/valley.gd")
const Court = preload("res://play/silent_shrines/court.gd")
const Hand = preload("res://play/silent_shrines/hand.gd")
const Keep = preload("res://play/silent_shrines/keeper.gd")
const Art = preload("res://play/silent_shrines/art.gd")
const Face = preload("res://play/silent_shrines/face.gd")
const Marks = preload("res://kit/marks.gd")
const U = Vector3.UP
var chimes=preload("res://play/silent_shrines/chimes.gd").new()
var pace=0.0
var pose=""
var land = Valley.new()
var hand = Hand.new()
var keep = Keep.new()
var art = Art.new()
var body := CharacterBody3D.new()
var cam := Camera3D.new()
var model: Node3D
var face
var courts := []
var visit
var next
var seals := 0
var clock := 0.0
var yaw := 0.0
var pitch := -0.14
var lately := 0.0
var save: Vector3
var start: Vector3
var gate: Vector3
var tower: Vector3
var climb := false
var glide := false
var distance := 4.5
var marked := false
var hurt := 0.0
var dead := 0.0
var cast := 0.0
var jump := 0.0
var bump := 0.0
var wet := false
var wind := Vector3.ZERO
var message := ""
var note_time := 0.0
var skidding := false
var shake := 0.0
var hard := 0.0

func about() -> Dictionary:
	return {"title":"Silent Shrines · The Hollow Sun","minutes":7,"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],
	"buttons":{"a":"jump, climb at ladder, glide","x":"take or release iron, mark from tower","b":"gust, strike or throw","zr":"stop time and store blows","y":"raise ice from water","l":"extend grasp"},
	"manual":"Carry four sun seals from the hills to the gate in the lake. Ring the keeper's heart. Walk with the left stick, look with the right. A jumps and catches the tower ladder. Keep A down to glide on the way down. X marks the distant suns from its summit. In each court wake the gold mechanism and touch its seal. X pulls nearby striped metal up to your hand from afar. Walk it into place, hold L to reach farther, X to drop. B blows in front of you or throws held metal toward a gold target. Repeated gusts turn sails and drive enemies back. ZR arrests a moving object for a few seconds. Hit it with B while time stands still to store force. Y raises a temporary pillar beneath you on water. Watch the red rings. A machine's flash warns of a strike. A copper tray tilts under your feet. X also lets you pull on its rim with the left stick. A seal heals and saves your place. Falling or losing all health returns you there."}

func build(r: RandomNumberGenerator) -> void:
	hard = Yard.hard
	Lib.style = "painted"
	art.start(self,r)
	land.setup(self,r)
	hand.setup(self)
	keep.setup(self,r)
	add_child(body)
	body.collision_layer = 2
	body.collision_mask = 1 | 8
	body.floor_max_angle = 1.05
	body.floor_snap_length = 0.48
	body.platform_floor_layers = 1
	var cap := CapsuleShape3D.new()
	cap.radius = 0.34
	cap.height = 1.68
	shape(body,cap,U*0.84)
	Yard.me = body
	Yard.tall = 1.7
	save = start
	yaw = atan2(start.x-gate.x,start.z-gate.z)*0.58
	body.position = start
	if not Lib.dark:
		model = Lib.make("people/ranger_woman_2",1.72)
		body.add_child(model)
		art.finish()
		chimes.setup(self)
	add_child(cam)
	cam.current = true
	cam.near = 0.08
	cam.far = 560
	cam.fov = 58
	camera(0.0)
	choose()
	if not Lib.dark:
		face = Face.new()
		add_child(face)
		face.setup(self)

func shape(parent, s, p: Vector3):
	var node := CollisionShape3D.new()
	node.shape = s
	node.position = p
	parent.add_child(node)
	return node

func block(parent, p: Vector3, size: Vector3, mat := "stone", solid := true):
	var n := StaticBody3D.new()
	parent.add_child(n)
	n.position = p
	if solid:
		var s := BoxShape3D.new()
		s.size = size
		shape(n,s,Vector3.ZERO)
	if not Lib.dark:
		art.box(n,Vector3.ZERO,size,mat)
	return n

func thing(parent,p:Vector3, kind:String, size:=Vector3.ONE, flag:="use"):
	var n := Node3D.new()
	parent.add_child(n)
	n.position = p
	var info = {"size":size}
	info[flag] = true
	Yard.thing(n,kind,info)
	return n

func choose():
	next = null
	for c in courts:
		if not c.taken and (not next or body.position.distance_to(c.entry) < body.position.distance_to(next.entry)):
			next = c

func wants() -> Array:
	if dead > 0.0 or Yard.ended or keep.hp==0: return []
	if seals == 4: return [keep.want()]
	if visit and not visit.taken: return [visit.want()]
	var foe = keep.near(7.7)
	if foe: return [keep.hunt(foe)]
	if not marked and seals==0 and flat(body.position,tower)<19 and flat(start,tower)<13.5:
		var high=body.position.y>tower.y+11.5
		return [{"what":"lookout","at":tower+Vector3(0,12,1.6) if high or climb else tower+Vector3(0,0,3.22),"verb":"mark" if high else "climb","press":"x" if high else ("a" if not climb and flat(body.position,tower+Vector3(0,0,2.73))<1.25 else "")}]
	return [{"what":next.title,"at":next.entry,"verb":"visit"}]

func announce(msg: String, length:=2.2):
	message = msg
	note_time = length

func hit(damage:float, why:String, push:Vector3):
	if dead > 0 or hurt > 0: return
	Yard.hurt(damage,why)
	chimes.play("blast",0.76,-6.)
	hurt = 1.15
	body.velocity.y+=clampf(push.y,0,4.5)
	wind=Vector3(push.x,0,push.z)
	body.velocity+=wind
	shake = 0.3
	Yard.did("knocked back")
	Marks.burst(self,body.position+U,"sparks")
	if Yard.health <= 0: die(why)

func die(why:String):
	if dead > 0: return
	Yard.died(why)
	dead = 1.35
	hurt = 3
	climb = false
	hand.drop()
	announce("Back to the last bell")

func collect(c):
	if seals == 0: Yard.did("choose the way")
	seals += 1
	chimes.play("chord",[0.75,1.,1.125,1.5][seals-1])
	c.taken = true
	c.seal.hide()
	Yard.forget(c.seal)
	Yard.gain(0.07,c.title + " seal")
	Yard.did("take")
	Yard.did("checkpoint")
	Yard.heal(0.45,"warm seal")
	save = c.entry + U*0.25
	Marks.burst(self,body.position+U,"magic",2.2)
	announce("The lake gate opens" if seals == 4 else "Sun seal     %d / 4"%seals)
	choose()
	art.complete(c)

func _physics_process(dt:float):
	if Yard.ended: return
	clock += dt
	if keep.hp==0:
		sunrise(dt)
		return
	hurt -= dt
	cast -= dt
	jump -= dt
	bump -= dt
	shake = maxf(0, shake-dt)
	note_time -= dt
	if dead > 0:
		dead -= dt
		if dead <= 0:
			body.position = save
			body.velocity = Vector3.ZERO
			wind = Vector3.ZERO
			yaw = atan2((save-gate).x,(save-gate).z)
			pitch = -0.27
			camera(0.0)
			choose()
	for c in courts:
		c.step(dt)
	visit = null
	for c in courts:
		if c.inside():
			visit = c
			if not c.taken: next = c
			break
	keep.step(dt)
	if keep.hp==0:return
	wet = land.wet(body.position) or (visit and visit.wet())
	hand.step(dt)
	if dead <= 0:
		walk(dt)
		if body.position.y < -7.0: die("fell into the deep")
	camera(dt)
	if not Lib.dark:
		show_body()
		art.step(dt)

func sunrise(dt:float):
	var k=keep
	k.won+=dt
	var d=body.position-k.mid
	d.y=0
	var dir=d.normalized() if d.length()>0.1 else Vector3.BACK
	body.rotation.y=atan2(dir.x,dir.z)
	body.velocity=Vector3(0,-5,0)
	body.move_and_slide()
	var eye=k.mid+dir.rotated(U,0.54+0.08*k.won)*11.75+U*6.15
	var target=k.mid+U*2.95
	var t=Transform3D(Basis.looking_at(target-eye),eye)
	cam.transform=cam.transform.interpolate_with(t,1-exp(-dt*2.1))
	if not Lib.dark:
		model.show()
		Lib.play(model,"cheer")
		art.step(dt)
	if k.won>=3.05:Yard.over(true,"the morning returns")

func walk(dt:float):
	var stick := Input.get_vector("left","right","forward","back")
	var dir := Vector3(stick.x,0,stick.y).rotated(U,yaw)
	if visit and visit.grip and not visit.solved:dir=Vector3.ZERO
	var p := body.position
	var v := body.velocity
	if keep.awake and flat(p,keep.mid)<2.52:
		var normal=p-keep.mid
		normal.y=0
		if normal.length()>0.01:
			body.position+=normal.normalized()*(2.52-normal.length())
	var rise := Input.is_action_just_pressed("a")
	var ladder := tower + Vector3(0,0,2.73)
	if v.y> -4.0 and not climb and flat(p,ladder)<1.3 and p.y < tower.y+11 and (rise or dir.z < -0.4):
		climb = true
		Yard.did("climb")
		Yard.did("ladder")
	if climb:
		body.position = Vector3(ladder.x,p.y+dt*3.6,ladder.z)
		body.rotation.y = 0
		body.velocity = Vector3.ZERO
		if body.position.y >= tower.y+12:
			climb = false
			body.position = tower + Vector3(0,12.05,0.96)
			pitch = -0.3
		return
	if rise: jump = 0.16
	var floor := body.is_on_floor()
	if floor: lately = 0.11
	else: lately -= dt
	var speed:float = (3.9 if hand.held else (3.6 if wet else 5.25)) * Yard.feel.get("run",1.0)
	var h := Vector3(v.x,0,v.z)-wind
	if floor and h.dot(dir)<-4.1 and not skidding: Yard.did("skid")
	skidding = h.dot(dir)<-1
	h = h.move_toward(dir*speed,dt*(26 if floor else 13))
	if dir.length()>0.05:
		body.rotation.y = lerp_angle(body.rotation.y,atan2(-dir.x,-dir.z),1-exp(-dt*17))
	if jump > 0 and lately > 0:
		v.y = 8.0 * sqrt(Yard.feel.get("jump",1.0))
		lately = 0
		jump = 0
	v.y -= 24.0*dt
	var floating=Input.is_action_pressed("a") and v.y< -4 and not floor
	if floating and not glide:Yard.did("glide")
	glide=floating
	if glide:v.y=maxf(v.y,-4.25)
	body.velocity = Vector3(h.x,clampf(v.y,-50,11),h.z)+wind
	wind = wind.move_toward(Vector3.ZERO,dt*14)
	body.move_and_slide()
	if v.y < -21 and body.is_on_floor():
		Yard.did("hard landing")
		hit(0.18,"a long fall",Vector3.ZERO)
	for i in body.get_slide_collision_count():
		var col := body.get_slide_collision(i)
		if col.get_collider() is RigidBody3D and col.get_normal().y < 0.5:
			col.get_collider().apply_central_impulse(-col.get_normal()*dt*h.length()*2.6)
			if h.length()>1.3 and bump<=0:
				bump=0.35
				Yard.did("push")

func show_body():
	if body.is_on_floor() and dead<=0:
		pace+=body.velocity.length()/60.
		if pace>1.66:
			pace=0
			chimes.play("tap",0.87+0.08*sin(clock*14),-20.0)
	var clip = "idle"
	if dead>0: clip="die"
	elif hurt>0.93 and hurt<1.16: clip="hit"
	elif climb: clip="climb"
	elif cast>0: clip="cast"
	elif glide: clip="fall"
	elif not body.is_on_floor(): clip="jump" if body.velocity.y>0 else "fall"
	elif body.velocity.length()>2: clip="run"
	elif body.velocity.length()>0.25: clip="walk"
	elif hand.held: clip="carry"
	if pose!=clip:
		pose=clip
		Lib.play(model,clip,0.14,1.35 if clip=="run" else 1.0)

func camera(dt:float):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	yaw -= look.x*dt*2.75
	pitch = clampf(pitch-look.y*dt*1.85,-1.12,0.28)
	var d := 4.5
	var p := body.position + U*1.29
	var top=flat(body.position,tower)<3.6 and body.position.y>tower.y+11.6
	cam.fov=lerpf(cam.fov,75 if top else 58,dt*4.7)
	if top:
		d=6.6
		pitch=lerpf(pitch,-0.235,dt*4.2)
	elif climb:
		yaw=lerp_angle(yaw,0,dt*4.5)
		pitch=lerpf(pitch,0.07,dt*4.5)
	elif visit and not visit.taken:
		d = 8.15 if not visit.solved else 5.65
		pitch = lerpf(pitch,-0.63,dt*2.5)
		yaw = lerp_angle(yaw,visit.rotation.y,dt*2.9)
	elif keep.awake:
		d = 6.6
		yaw = lerp_angle(yaw,atan2((p-keep.mid).x,(p-keep.mid).z),dt*2.7)
		pitch = lerpf(pitch,-0.29,dt*2)
	elif not look:
		pitch = lerpf(pitch,-0.17,dt*0.85)
	var b := Basis(U,yaw)*Basis(Vector3.RIGHT,pitch)
	distance=lerpf(distance,d,1-exp(-dt*5.3))
	var dest := p + b.z*distance
	if visit and visit.solved and visit.mover and visit.kind in [3,4,5,6]:
		var m:Vector3=visit.mover.global_position
		if Geometry3D.get_closest_point_to_segment(m,p,dest).distance_to(m)<2.4:
			dest=p+b.z*maxf(1.9,p.distance_to(m)-2.45)
	var q := PhysicsRayQueryParameters3D.create(p,dest,1)
	var ray := get_world_3d().direct_space_state.intersect_ray(q)
	if ray: dest = ray.position + ray.normal*0.15
	if shake>0: dest += Vector3(sin(clock*94),cos(clock*108),0)*shake*0.36
	cam.transform = Transform3D(b,dest)
	if model: model.visible = dest.distance_to(p)>0.95

func flat(a:Vector3,b:Vector3) -> float:
	return Vector2(a.x-b.x,a.z-b.z).length()
