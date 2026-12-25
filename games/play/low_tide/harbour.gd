extends Node3D
const U=Vector3.UP
const E=Vector3.RIGHT
const F=Vector3.FORWARD
const Marks=preload("res://kit/marks.gd")
var g
var p
var town
var flotsam=[]
var brood=[]
var cat
var raft
var hut
var bed
var rope
var skiff
var boat
var wharf
var moving=[]
var shore
var life=[]
var docks=[]
var dragged=Vector3.ZERO
var tied=false

func setup(game,spots,r):
	g=game
	town=g.town
	p=g.pip
	var c=spots[1]
	var b=spots[2]
	hut=town.point[c]
	bed=town.outer[c]+town.out[c]*1.5
	shore=town.out[c]
	raft=platform(bed-U*2.46,shore,3.32,4.12,"barge")
	cat=g.model("ultimate_monsters/cat",raft.position,.78,"Soot")
	if !Lib.dark:
		var barrel=Lib.make("dungeon_remastered/barrel_small",.94)
		raft.add_child(barrel)
		barrel.position=Vector3(-1,0,-1.37)
	boat=town.outer[b]+town.out[b]*4
	wharf=town.bank[b]+town.out[b]*1.75
	skiff=g.model("ships/boat",boat-U*3,.85,"Skiff",town.yaw(town.out[b]))
	if !Lib.dark:
		rope=g.cube(self,boat,Vector3(.065,.065,1),"ffbf4a")
		rope.visible=false
	for i in 4:
		var origin=town.outer[g.district]+U*g.tide+town.out[g.district].rotated(U,TAU*i/4+.55)*2.3
		var body=RigidBody3D.new()
		body.gravity_scale=0
		body.mass=4
		body.collision_layer=8
		body.collision_mask=9
		body.position=origin
		body.linear_damp=1.18
		body.angular_damp=2
		body.can_sleep=false
		var shape=CollisionShape3D.new()
		shape.shape=SphereShape3D.new()
		shape.shape.radius=.45
		body.add_child(shape)
		add_child(body)
		if !Lib.dark:
			var model=Lib.make("dungeon_remastered/barrel_small",.94)
			body.add_child(model)
			model.position.y=-.47
		Yard.thing(body,"Cask",{"size":Vector3.ONE*.86})
		flotsam.append([body,origin])
	var sites=[g.district,"Mill",c,b]
	for k in sites:
		var n=town.out[k]
		var origin=town.outer[k]+n.cross(U)*r.randf_range(-4.5,4.5)
		jelly(origin,n)
		if Yard.hard>.55:jelly(origin-n.cross(U)*5.4,n)
	jelly(town.inner+town.axis.cross(U)*2,town.axis)
	for k in town.ring:
		var n=town.out[k]
		var side=n.cross(U)
		if k==town.last:continue
		var berth=town.bank[k]+side*4.62+n*1.21
		if k in ["Reed","Rime","Fern","Tin"]:
			for i in 3:
				var base=berth+n*i*2.7
				var obj=platform(base-U*2.5,n,2.4,2.2,"ice" if k=="Rime" else "logs")
				moving.append([obj,base,i+1.4])
		else:
			var landed=g.model("ships/boat",berth-U*3,.89,"Rowboat",town.yaw(side))
			life.append([landed,berth,-2.37])
			var deck=AnimatableBody3D.new()
			deck.sync_to_physics=false
			add_child(deck)
			deck.position=berth-U*2.1
			deck.rotation.y=town.yaw(n)
			var plank=CollisionShape3D.new()
			plank.shape=BoxShape3D.new()
			plank.shape.size=Vector3(2.64,.3,1.42)
			plank.position.y=-.15
			deck.add_child(plank)
			docks.append([deck,landed])
			town.landing(berth-n*1.21,n,0,k)
			town.box(berth-U*8,Vector3(5.8,5.65,2.58),"sand #eac081",town.yaw(n))
			for j in 5:
				var at=berth+side*(j-2)*.85
				town.beam(at-U*2.42,at-U*2.22,.18,.35,town.WOOD)
	if !Lib.dark:
		for i in 9:
			var fish=g.model("animated_fish/fish"+str(1+i%3),town.outer[sites[i%4]]-U*5,.32,"")
			Lib.play(fish.get_child(0),"swim")
			life.append([fish,fish.position,0.0])

func platform(at,n,w,l,kind):
	var b=AnimatableBody3D.new()
	b.sync_to_physics=false
	var col=CollisionShape3D.new()
	col.shape=BoxShape3D.new()
	col.shape.size=Vector3(w,.44,l)
	col.position.y=-.22
	b.add_child(col)
	add_child(b)
	b.position=at
	b.rotation.y=town.yaw(n)
	Yard.thing(b,kind,{"size":col.shape.size})
	if !Lib.dark:
		var v=preload("res://kit/place.gd").new()
		b.add_child(v)
		var chance=RandomNumberGenerator.new()
		chance.seed=53
		v.start(chance,{"style":"toon"})
		if kind=="ice":
			v.turned(-U*.51,[[1.22,0],[1.35,.36],[1.1,.51]],"marble #aaf8ff",7,false)
		else:
			var count=5 if kind=="logs" else 10
			for i in count:
				var x=(i-(count-1)*.5)*w/count
				v.box(E*x-U*.4,Vector3(w/count-.024,.4,l),town.PLANK if i%3 else "planks #93503a",0,"",false)
			for s in [-1,1]:
				v.beam(F*l*.39*s-E*w*.5-U*.17,F*l*.39*s+E*w*.5-U*.17,.15,.41,town.GOLD)
		v.done(false)
	return b

func jelly(base,n):
	var unit=g.model("jellyfish/simple_jellyfish_f77876d8",base-U*4,1.43,"Sting bell",0,{"hurts":true,"size":Vector3(.95,1.43,.95)})
	if !Lib.dark:
		Lib.play(unit.get_child(0),"swim")
		var glow=OmniLight3D.new()
		glow.omni_range=3.3
		glow.light_color=Color("40dfff")
		glow.light_energy=2.8
		glow.position=U*.87
		unit.add_child(glow)
	brood.append({"unit":unit,"base":base,"side":n.cross(U),"state":0,"wait":0.0,"aim":U,"phase":brood.size()*1.48})

func sting(e,d):
	var u=e.unit
	var pos=u.position
	var school=e.base+e.side*3.8*sin(g.age*.55+e.phase)+U*(g.tide-1.84+.81*cos(g.age*.98+e.phase))
	var delta=p.position-pos
	var range_to=delta.length()
	var sight=p.wet and range_to<6.6 and (p.position-e.base).length()<9 and p.dead<=0
	e.wait-=d
	match e.state:
		0,1:
			if sight:
				if e.state==0:
					e.state=1
					Yard.did("chased")
				u.position=pos.move_toward(p.position,d*lerpf(1.6,3.11,Yard.hard))
				if range_to<2.6:
					e.wait=lerpf(.91,.46,Yard.hard)
					e.state=2
					e.aim=delta.normalized()
					Marks.say(u,"!",1.82)
					if !Lib.dark:
						u.get_child(1).light_color=Color("ff2c55")
						Marks.glow(u.get_child(0),Color("ff1841"),.79)
			else:
				if e.state==1:Yard.did("shake off")
				e.state=0
				u.position=pos.move_toward(school,1.65*d)
		2:
			if e.wait<=0:
				if range_to<2.9 and p.wet and p.flash<=0:
					p.hurt(.16+.14*Yard.hard,"jelly sting")
					p.force=e.aim*3.5
					Yard.did("knocked back")
				e.state=3
				e.wait=3.2
				if !Lib.dark:
					Marks.glow(u.get_child(0),Color(),0)
					u.get_child(1).light_color=Color("40dfff")
		3:
			u.position=pos.move_toward(school,d*2)
			if e.wait<=0:e.state=0
	u.position.y=clampf(u.position.y,-7.74,g.tide-1.1)

func buoy(obj,at,d):
	var delta=p.position-obj.position
	var loaded=absf(delta.x)<1.61 and absf(delta.z)<1.61 and absf(delta.y)<.39 and !p.wet
	at.y+=g.tide+(.12 if loaded else .43)+.073*sin(g.age*2+at.x)
	obj.position=obj.position.move_toward(at,d*1.8)
	if loaded and !obj.has_meta("rode"):
		obj.set_meta("rode",true)
		Yard.did("moving platform")
		Yard.did("weigh down")

func update(d):
	var t=g.age
	var slow_tick=int(t*60+.5)%6==0
	for pair in docks:
		if slow_tick or p.position.distance_squared_to(pair[0].position)<144:
			pair[0].position=pair[1].position+U*.55
	for e in brood:
		if e.state!=0 or p.position.distance_squared_to(e.base)<400:sting(e,d)
		elif slow_tick:sting(e,d*6)
	for c in flotsam:
		var b=c[0]
		var pull=c[1]-b.position
		pull.y=0
		pull*=.63
		pull.y=21*(g.tide-b.position.y)-b.linear_velocity.y*4
		b.apply_central_force((pull+Vector3(sin(t*.64)*1.32,0,.6*cos(t*.41)))*b.mass)
	var target=bed+shore.cross(U)*sin(t*.51)*2.76+shore*cos(t*.7)*1.32
	if p.position.distance_squared_to(target)<324:buoy(raft,target,d)
	elif slow_tick:buoy(raft,target,d*6)
	for f in moving:
		var far=p.position.distance_squared_to(f[1])>225
		if far and !slow_tick:continue
		buoy(f[0],f[1]+E*.27*sin(t+f[2]),d*6 if far else d)
	if !g.earned.has("cat"):cat.position=raft.position
	var hook=p.position+U*.55
	if g.cargo=="skiff":
		var delta=hook-skiff.position
		delta.y=0
		dragged+=(delta.normalized()*maxf(delta.length()-1.55,0)*9-dragged*3.2)*d
		skiff.position+=dragged*d
		if delta.length()>.1:skiff.rotation.y=lerp_angle(skiff.rotation.y,town.yaw(delta),d*4)
		if rope:
			rope.visible=true
			rope.scale.z=skiff.position.distance_to(hook)
			rope.position=skiff.position.lerp(hook,.5)
			rope.look_at(hook+E*.001)
	else:
		skiff.position=skiff.position.move_toward((wharf if tied else boat+shore*sin(t*.4))+U*(g.tide-.38),d*2)
		if rope:rope.visible=false
	skiff.position.y=g.tide-.38
	for f in life:
		var item=f[0]
		if !slow_tick and p.position.distance_squared_to(f[1])>225:continue
		if f[2]<0:
			item.position.y=maxf(f[2]+.17,g.tide-.42)
			item.rotation.z=.19 if g.tide<f[2]+.59 else .03*sin(2*t)
		else:
			var a=t*.75+f[1].x
			item.position=f[1]+Vector3(3*cos(a),sin(2*a)*.7,2*sin(a))
			item.rotation.y=-a-PI


func board(dir):
	if dir.length_squared()<.08:return {}
	if p.position.distance_squared_to(raft.position)<12:
		var hit=grab(raft,dir,2.35)
		if hit:return hit
	for f in moving:
		if p.position.distance_squared_to(f[0].position)<7:
			var hit=grab(f[0],dir,1.64)
			if hit:return hit
	for f in docks:
		if p.position.distance_squared_to(f[0].position)<6:
			var hit=grab(f[0],dir,1.57)
			if hit:return hit
	return {}

func grab(body,dir,radius):
	var loc=body.position
	var dist=p.position-loc
	dist.y=0
	if dist.length()>radius+.36 or dir.dot(dist.normalized())>-.27:return {}
	var n=dist.normalized()
	return {"p":loc+n*(radius-.52),"n":n,"h":0.0,"float":body}
