extends Node3D

const Foe = preload("res://kit/foe.gd")
const U := Vector3.UP
const F := Vector3.FORWARD
const R := Vector3.RIGHT
const PEAK := ["Petal spire","Top of the stack","Flags at dawn","Up the spout","Signals high","The north light","Icing on top"]
const SLEEPER := ["The night gardener","Snake eyes","Tin captain","The bath plug","The fare dodger","The first thaw","Cookie thief"]
const LAND := Vector3(0,0,16)
var game
var hero
var art
var kind:int
var index:int
var entry:Vector3
var hue:Color
var deck:Node3D
var globe:Node3D
var planet:Node3D
var radius:float
var studs := []
var errand := preload("errand.gd").new()
var guard
var base:Vector3
var peaks := []
var coins := []
var got := []
var done := false
var orbit := true
var top := -1
var order := 0
var side := 1.0
var door:Node3D
var land:Vector3
var trial = preload('orbit.gd').new()
var chime=preload("chime.gd").new()
var stored:=[]
var guard_tail:Node3D
var tug:=0.0
var drones:=[]

func start(g,k:int,i:int,p:Vector3,r:RandomNumberGenerator) -> void:
	game=g
	hero=g.hero
	art=g.art
	kind=k
	entry=p
	index=i
	hue=Color(g.COLORS[k])
	side=1.0 if r.randf()<0.5 else -1.0
	globe=Node3D.new()
	globe.position=Vector3(0,0,133)
	add_child(globe)
	planet=Node3D.new()
	radius=r.randf_range(10.3,14.0)+Yard.hard*3
	globe.add_child(planet)
	planet.position=-U*radius
	var core:=StaticBody3D.new()
	globe.add_child(core)
	core.position=planet.position
	var c:=CollisionShape3D.new()
	var ball:=SphereShape3D.new()
	ball.radius=radius
	c.shape=ball
	core.add_child(c)
	var n:=8
	var slope:=r.randf_range(-0.48,0.48)
	for j in n:
		var a:float=TAU*(j+0.64)/(n+0.46)
		var dir := U.rotated(-R,a).rotated(U,slope)
		dir=(dir+R.rotated(U,slope)*r.randf_range(-0.42,0.42)).normalized()
		var t:Node3D=g.marker(planet,dir*radius,"ruby button",Vector3.ONE*1.1,false)
		t.basis=Basis(Quaternion(U,dir))
		studs.append(t)
		art.token(t,"ruby")
	trial.make(self)
	art.moon(self)
	deck=Node3D.new()
	add_child(deck)
	if k!=3:g.solid(deck,-U,Vector3(42,2,42))
	base=Vector3(side*r.randf_range(5,11),0,-17)
	land=LAND
	errand.make(self,r)
	for x in [-18.1,18.1]:
		for z in [-18.1,18.1]:
			g.solid(deck,Vector3(x,1.87,z),Vector3(3.6,3.74,3.6),kind!=1)
	if k==2:
		for sign_ in [-1,1]:g.solid(deck,Vector3(sign_*5.9,2.2,6),Vector3(3.29,4.4,3.29))
		g.solid(deck,Vector3(0,3.8,6),Vector3(9,1.26,2.8))
	guard=Foe.new("giant",{"look":[["ultimate_monsters/mushroomking","ultimate_monsters/ghost","ultimatespacekit/mech_finnthefrog","ultimate_platformer/crab","ultimatespacekit/mech_fernandotheflamingo","ultimate_monsters/yeti","ultimate_monsters/bunny"][k]],
		"tall":2.7,"wide":0.83,"hearts":6.0+5.0*Yard.hard,"does":"sleep","cone":360.0,"hearing":4.0,"leash":16.0,
		"attacks":[{"do":"slam","clip":"heavy","mark":true,"wind":0.92,"reach":3.4,"hurts":0.15,"wave":6.0,"rest":1.0},
		{"do":"lunge","wind":0.7,"reach":1.8,"far":5.0,"dash":7.0,"hit":0.34,"hurts":0.11}]})
	guard.position=Vector3(-side*r.randf_range(9,14),0,-13)
	guard.rotation.y=PI
	deck.add_child(guard)
	guard.died.connect(func(_who): win(2,SLEEPER[kind]))
	for j in (2 if Yard.hard>.56 else 1):
		var patrol:= [Vector3(-8,0,3-j*10),Vector3(8,0,2-j*9)]
		var bee:=Foe.new("bat",{"names":"brass bee","look":["ultimate_monsters/armabee"],"does":"patrol",
			"path":[position+patrol[0],position+patrol[1]],"sight":8.0,"run":3.2+1.55*Yard.hard,
			"hearts":1.0+Yard.hard,"tall":.91,"flies":1.05,"calls":0,"leash":15.0,"hearing":5.0,
			"attacks":[{"do":"lunge","mark":true,"wind":.63,"hit":.56,"rest":1.1,"reach":.85,"far":4.5,"dash":8.0,"hurts":.09}]})
		bee.position=patrol[j]
		deck.add_child(bee)
		drones.append(bee)
		bee.process_mode=Node.PROCESS_MODE_DISABLED
	for j in 7:
		coins.append(g.coin(deck,Vector3(r.randf_range(-8,8),0,13-j*4.5)))
	var v:=base
	var steps:=r.randi_range(10,13)+roundi(Yard.hard*4.0)
	var a:=0.0
	var turn:=side*r.randf_range(0.24,0.51)
	for j in steps:
		var z:=r.randf_range(5.2,6.0)-Yard.hard*0.65
		var rise:=r.randf_range(0.85,1.4)+0.25*Yard.hard
		var gap:=r.randf_range(0.8,1.5)+0.9*Yard.hard
		var last:float=peaks.back().z*0.5 if peaks else 4.0
		if j>0:
			var shift:=turn if j<=steps/2 else -turn
			match kind:
				0,5: shift=turn*(1.15 if (j+2)%7<4 else -1.3)
				1,2: shift=turn*2.4 if j%3==1 else (-turn*2.4 if j%3==0 else 0.)
				3: shift=turn if j%6<3 else -turn
				4: shift=turn*.37 if j<5 else -turn*.29
			a=clampf(a+shift+r.randf_range(-.16,.16),-1.42,1.42)
			if j%4==3:rise=-.75

		v+=F.rotated(U,a)*(last+gap+z*0.5)+U*rise
		var moving:=j%3==1 and j<steps-1
		var pl:Node3D
		if moving:
			pl=AnimatableBody3D.new()
			pl.sync_to_physics=false
			pl.position=v-U*.66
			var shape:=CylinderShape3D.new()
			shape.height=1.32
			shape.radius=z*.5
			var col:=CollisionShape3D.new()
			col.shape=shape
			pl.add_child(col)
			deck.add_child(pl)
		else:pl=g.solid(deck,v-U*0.66,Vector3(z,1.32,z),true)
		peaks.append({"p":v,"z":z,"node":pl,"i":j,"moving":moving,"axis":R.rotated(U,a)})
		if j==steps-1:
			door=g.marker(deck,v,"summit star",Vector3.ONE*1.6,false)
			art.token(door,"star")
		else:
			var token:Node3D=g.coin(pl,U*.66)
			coins.append(token)
	guard.process_mode=Node.PROCESS_MODE_DISABLED
	chime.build(self,r)
	guard_tail=art.node(guard,Vector3(0,1.25,1.5))
	if not Lib.dark:art.tail(guard)
	art.table(self)
	_stow()
	hide()

func _stow():
	stored.clear()
	for t in Yard.things.duplicate():
		if is_instance_valid(t.node) and is_ancestor_of(t.node):
			stored.append([t.node,t.kind,{"size":t.size,"good":t.good,"use":t.use,"hurts":t.hurts}])
			Yard.forget(t.node)

func main_clear() -> bool:
	return 0 in got and 1 in got and 2 in got and 3 in got

func enter() -> void:
	for t in stored:
		if is_instance_valid(t[0]):Yard.thing(t[0],t[1],t[2])
	stored.clear()
	done=false
	show()
	game.scene=game.NAMES[kind]
	game.art.light(kind)
	if 0 in got:
		land_on_board()
	else:
		orbit=true
		deck.hide()
		globe.show()
		game.place(globe.global_position)
	_guide()

func land_on_board() -> void:
	orbit=false
	if is_instance_valid(guard):guard.process_mode=Node.PROCESS_MODE_INHERIT
	for bee in drones:
		if is_instance_valid(bee):bee.process_mode=Node.PROCESS_MODE_INHERIT
	globe.hide()
	deck.show()
	game.clear_roads()
	game.place(position+land)
	Yard.spot("takeoff",position+base,3.6)
	var prev:="takeoff"
	for j in peaks.size():
		var name_ := "step "+str(j)
		Yard.spot(name_,position+peaks[j].p,peaks[j].z*0.51)
		Yard.road(prev,name_,"jump")
		prev=name_
	for x in range(-1,2):
		for z in range(-1,2):
			var p:=Vector3(x*12,0,z*12)
			var tag:=str(x,"/",z)
			Yard.spot(tag,position+p,7)
			if x>-1: Yard.road(tag,str(x-1,"/",z))
			if z>-1: Yard.road(tag,str(x,"/",z-1))
			if z==-1 and absf(p.x-base.x)<12: Yard.road(tag,"takeoff")
	chime.roads()
	top=-1

func leave() -> void:
	tug=0.0
	if is_instance_valid(guard):guard.process_mode=Node.PROCESS_MODE_DISABLED
	for bee in drones:
		if is_instance_valid(bee):bee.process_mode=Node.PROCESS_MODE_DISABLED
	_stow()
	hide()

func win(id:int,label:String) -> void:
	if got.has(id): return
	got.append(id)
	game.award(label)
	if main_clear() or game.stars>=game.need:
		done=true
		game.pause=1.0

func _orbit(d:float) -> void:
	# Parallel transport to the tangent plane at the runner's new feet.
	var v:Vector3=hero.global_position-planet.global_position
	var axis:=v.cross(U)
	if axis.length_squared()>1e-11:
		var q:=Basis(axis.normalized(),atan2(axis.length(),v.y))
		planet.basis=(q*planet.basis).orthonormalized()
		hero.global_position=planet.global_position+U*v.length()
		hero.velocity=q*hero.velocity
		hero.ground_normal=U
	trial.step(d)

func step(_d:float) -> void:
	if done: return
	if orbit:
		_orbit(_d)
	else:
		for j in range(1,peaks.size()-1,3):
			var p=peaks[j]
			var at:Vector3=position+p.p+p.axis*(.8+Yard.hard)*sin(game.clock*1.51+j)
			p.node.global_position=at-U*.66
			Yard.spots["step "+str(j)].pos=at
		game.collect(coins)
		errand.step(_d)
		if not 3 in got:
			if game.close(door.global_position,1.45):
				game.remove(door)
				win(3,PEAK[kind])
			elif hero.mode=="ground":
				for j in peaks.size():
					if game.close(position+peaks[j].p,peaks[j].z*0.5,0.25):
						if top<j and j%3==0:
							hero.checkpoint=position+peaks[j].p+U*0.09
							var way:Vector3=peaks[mini(j+1,peaks.size()-1)].p-peaks[j].p
							hero.checkpoint_face=atan2(-way.x,-way.z)
							Yard.did("checkpoint")
						top=j
						break
	_guide()
	if not orbit:
		if not 2 in got:_tail(_d)
		chime.step()

func _tail(d:float):
	if not is_instance_valid(guard) or not is_instance_valid(guard_tail):return
	if tug>0:
		tug-=d
		if not Input.is_action_pressed("x") or tug<=0:
			var way:Vector3=hero.wish.normalized() if hero.wish.length()>.3 else hero.forward()
			tug=0
			guard.fling(way*8+U*6.0)
			guard.take_hit(4,hero,"tail toss",0.0)
			Yard.did("throw")
			Yard.did("weak spot")
		else:
			hero.face+=d*7
			guard.global_position=hero.position+hero.forward()*2.26+U*.34
			guard.rotation.y=hero.face
			guard.face=hero.face
			guard.velocity=Vector3.ZERO
			game.tip="Release X to fling!"
	elif game.close(guard_tail.global_position-U*1.25,1.24,1.62) and not hero.hands.holds:
		game.tip="X grab the winding tail"
		if Input.is_action_just_pressed("x"):
			tug=.81
			guard.stun(1.4)
			hero.look.act("carry",.81)
			Yard.did("stun")
			Yard.did("take")

func _button() -> Node3D:
	for t in studs:
		if t.visible: return t
	return null

func _guide() -> void:
	game.count=""
	if done: return
	if orbit:
		trial.guide()
	elif not 1 in got:
		errand.guide()
	elif not 2 in got:
		game.title=SLEEPER[kind]
		game.tip="Wake the big one • B punch or ZR smash"
	elif main_clear():
		game.title="Shop song"
		game.tip="Remember the code • Climb the candy pole"
	else:
		game.title=PEAK[kind]
		game.tip="Jump up to the summit star"
	var at=goal().at
	game.target=at.global_position if at is Node3D else at

func goal() -> Dictionary:
	if done: return {"what":"return","at":hero.position}
	if orbit:
		var t:=_button()
		return {"what":"ruby "+str(order),"at":t,"verb":"take","far":func(): return radius*U.angle_to(t.global_position-planet.global_position)}
	if not 1 in got:
		return errand.want()
	if not 2 in got:
		var wanted:Dictionary=guard.want(1.65,4.5)
		if game.close(guard_tail.global_position-U*1.25,1.25,1.62) and not hero.hands.holds:
			wanted.press="x"
		return wanted
	if main_clear():
		if 4 in got:return {"what":"return to shop","press":"select","at":hero.position}
		return {"what":"ring "+str(chime.played),"at":chime.keys[chime.code[chime.played]-1],"verb":"ring"}
	return {"what":PEAK[kind],"verb":"climb","at":door,"radius":0.3}
