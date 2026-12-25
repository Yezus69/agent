extends Camera3D

var h
var yaw := 0.0
var pitch := -0.37
var turn := 0.0
var pan := 0.0
var height := 0.0
var last := 0.0
var pull := 6.2

func snap(facing):
	yaw = facing
	turn = yaw
	pitch = -0.37
	height = h.position.y
	last = 0.0
	pan = 0
	pull = 6.2
	fov = 62
	far = 105
	near = 0.06
	place(0)

func _physics_process(dt):
	var aim := Input.get_vector("look_left","look_right","look_up","look_down")
	pan -= dt
	if absf(aim.x)>0.19:
		if pan<=0 or last*aim.x<=0:
			turn -= signf(aim.x)*PI/6
			pan=0.24
		last = aim.x
	else: last = 0
	yaw = rotate_toward(yaw,turn,dt*4.9)
	pitch=clampf(pitch-aim.y*dt*1.55,-0.94,-0.16)
	height = lerpf(height,h.position.y+h.soft,1-exp(-dt*(5.2 if h.mode=="air" else 13.0)))
	height = clampf(height,h.position.y-1.1,h.position.y+1.2)
	place(dt)

func place(dt):
	rotation = Vector3(pitch,yaw,0)
	var focus:Vector3 = h.position
	focus.y = height+1.17
	var arm := basis.z*6.2
	var q:=PhysicsRayQueryParameters3D.create(focus,focus+arm,1)
	var hit := get_world_3d().direct_space_state.intersect_ray(q)
	var length := 6.2
	if hit:
		length = maxf(0.35,focus.distance_to(hit.position)-0.32)
	pull = minf(length,pull+dt*13)
	position = focus + basis.z*pull
	h.look.hidden = pull<1.04

