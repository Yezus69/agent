extends "res://play/rail_run/stock.gd"

var model: Node3D
var sun := DirectionalLight3D.new()
var land := Node3D.new()
var rail := Node3D.new()
var cast := []
var clothes := []
var revolver: Node3D
var line: Node3D
var lead: Node3D
var loop: Node3D
var clouds := []
var trestle: Node3D
var foe_train := Node3D.new()
var hero_light := OmniLight3D.new()
var mile := 0.0
var segments := []
var ground: Node3D
var paths := []
var turnouts := []
var noon := false
var painted := 0.0

func make(game, seed_: int) -> void:
	g = game
	r.seed = seed_
	noon = r.randf()>0.45
	light()
	trains()
	country()
	commit_batches()
	model = prop(g.hero,PEOPLE+"cowboy_female",Vector3.ZERO,1.72)
	outfit(model,true)
	revolver = prop(g.hero,"animatedguns/revolver",Vector3.ZERO,0.23)
	var m_ := Make.new()
	rod(m_,Color("ffdc88"),Vector3.ZERO,Vector3.FORWARD,0.019,"glow")
	line = stamp(self,m_)
	m_ = Make.new()
	rod(m_,BRASS,Vector3.ZERO,Vector3.FORWARD,0.031,"cloth")
	lead = stamp(self,m_)
	m_ = Make.new()
	m_.color = Color("ffe293")
	m_.ring("cloth",Vector3.ZERO,0.62,0.038)
	loop = stamp(self,m_)
	for m in g.gang.men:
		var id := "oldclassy_male" if m==g.gang.boss else ("cowboy_male" if m.name!="Thug" else "cowboy_hair")
		var foe := prop(m.node,PEOPLE+id,Vector3.ZERO,1.99 if m==g.gang.boss else 1.76)
		outfit(foe,false)
		var horse: Node3D
		if m.rides:
			horse = prop(self,ANIMALS+"horse",Vector3.ZERO,2.02)
			Lib.play(horse,"run",0.1,1.55)
		cast.append([m,foe,horse])
	scenery(0.0)
	update(0.0)

func light() -> void:
	var w := WorldEnvironment.new()
	var e := Environment.new()
	e.background_mode = Environment.BG_SKY
	e.sky = Sky.new()
	var sky := ProceduralSkyMaterial.new()
	sky.sky_top_color = Color("237ab4") if noon else Color("525592")
	sky.sky_horizon_color = Color("ffdfa8") if noon else Color("ffb175")
	sky.sky_curve = 0.105
	sky.ground_horizon_color = sky.sky_horizon_color
	sky.ground_bottom_color = sky.sky_horizon_color
	e.sky.sky_material = sky
	e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color = Color("cfdefe") if noon else Color("ced5ff")
	e.ambient_light_energy = 0.57
	e.fog_enabled = true
	e.fog_light_color = Color("ffdcac") if noon else Color("ffaf8c")
	e.fog_density = 0.004
	e.fog_sky_affect = 0.03
	e.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	e.tonemap_exposure = 1.12
	e.fog_depth_begin = 8
	e.fog_depth_end = 145
	e.fog_mode = Environment.FOG_MODE_DEPTH
	e.fog_density = 0.93
	e.fog_depth_curve = 1.55
	w.environment = e
	add_child(w)
	sun.rotation_degrees = Vector3(-50 if noon else -30, r.randf_range(40,77)*(1 if r.randf()>0.5 else -1),0)
	sun.light_color = Color("ffe6c3") if noon else Color("ffb36d")
	sun.light_energy = 1.78
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 37
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.shadow_bias = 0.04
	add_child(sun)
	g.hero.add_child(hero_light)
	hero_light.position = Vector3(0,2,1)
	hero_light.light_color = Color("ffe4bf")
	hero_light.omni_range = 4
	hero_light.light_energy = 0.68

func country() -> void:
	add_child(land)
	add_child(rail)
	var sand := Lib.surface("sand/sand_01_diff_toon",null,6).duplicate() as StandardMaterial3D
	sand.uv1_world_triplanar = false
	sand.albedo_color = Color("e9ab7e")
	ground = board(land,Vector3(0,-2.11,0),Vector3(510,0.54,510),sand)
	var m := Make.new()
	for x in [-1.34,1.34]:
		box(m,"metal",STEEL,Vector3(x,-1.76,0),0.16,0.2,196)
	for j in 62:
		box(m,"wood",OAK,Vector3(0,-1.81,(j-31)*0.93),3.68,0.14,0.28)
	stamp(rail,m)
	for sw in g.switches:
		var path := node(self,Vector3(sw.side*6.4,0,0))
		path.add_child(rail.get_child(0).duplicate())
		paths.append(path)
		var fork := Make.new()
		for x in [-1.34,1.34]:
			var last: Vector3 = g.point(g.finish+50,x,-1.72)
			for j in 12:
				var t := (j+1)/12.0
				var q: Vector3 = g.point(g.finish+50-32*t,x+sw.side*6.4*smoothstep(0,1,t),-1.72)
				rod(fork,BRASS,last,q,0.093)
				last = q
		turnouts.append(stamp(self,fork))
	landscape()
	prop(self,"modulartrain/locomotive_front",g.point(g.finish+7,0,-1.81),6.16)
	add_child(foe_train)
	prop(foe_train,"modulartrain/locomotive_front",Vector3.ZERO,6.2,PI)
	for j in 5:
		prop(foe_train,"modulartrain/locomotive_passengerwagon",Vector3(0,0,-13.25-j*12.3))
	m = Make.new()
	for x in [-5.9,5.9]:
		box(m,"stone",Color("834430"),Vector3(x,-1.8,-3.0),6,8,7)
		for z in [0.5,-6]:
			box(m,"wood",OAK,Vector3(signf(x)*2.98,-2.35,z),0.46,6.65,0.7)
	box(m,"stone",Color("964534"),Vector3(0,1.2,-3),12,2.4,7)
	for j in 4:
		box(m,"wood",OAK,Vector3(0,0.22,-2*j),6.55,0.44,0.44)
	for j in 13:
		box(m,"paint",RED if j%2 else BRASS,Vector3(j*0.5-3,0.24,-6.24),0.51,0.49,0.08)
	stamp(g.tunnel,m)
	rock_face()
	steam()
	bridge()

func scenery(dt: float) -> void:
	mile += 11.0*dt*(1.0-smoothstep(0.0,1.9,g.braking))
	trestle.visible = g.clock<15
	if trestle.visible:
		trestle.position = g.point(g.finish+14+11*g.clock)
	rail.position.z = -g.world_s-11.0+fposmod(mile+g.world_s,0.93)
	ground.position.z = fposmod(mile+g.world_s,6)-g.world_s
	for i in segments.size():
		var s := wrapf(i*30.0+mile+g.world_s,-215,205)
		var show_: bool = absf(s)<170 and (absf(s)<48 or s*cos(g.yaw)<0)
		if segments[i].visible!=show_:
			segments[i].visible = show_
		if show_:
			segments[i].position.z = s-g.world_s
	for i in paths.size():
		paths[i].visible = g.crossing==i and g.stations[g.switches[i].id].done
		turnouts[i].visible = paths[i].visible
		paths[i].position.z = rail.position.z
	for c in g.cars:
		var see := absf((g.finish if g.clock<=0 else g.world_s)-c.m)<51.0
		if c.layer.visible!=see:
			c.layer.visible = see
		var mode := PROCESS_MODE_INHERIT if absf(g.world_s-c.m)<26 else PROCESS_MODE_DISABLED
		if c.layer.process_mode!=mode:
			c.layer.process_mode = mode
		if c.kind=="Express":
			c.roof.visible = g.on_steps<=0
			for hatch in g.hatches:
				hatch.node.visible = c.roof.visible
	for passenger in g.passengers:
		var mode := PROCESS_MODE_INHERIT if absf(g.world_s+passenger.global_position.z)<19 else PROCESS_MODE_DISABLED
		if passenger.process_mode!=mode:
			passenger.process_mode = mode
			passenger.visible = mode==PROCESS_MODE_INHERIT
	for it in sides:
		it[0].visible = g.braking>0 or g.clock<=0 or g.cam.position.x*it[1] < 2.01 or absf(g.world_s-it[2].m)>it[2].len*0.5+2
	foe_train.visible = g.crossing>=0
	if foe_train.visible:
		var sw: Dictionary = g.switches[g.crossing]
		var forked: bool = g.stations[sw.id].done
		for i in foe_train.get_child_count():
			var d := 31.0*float(sw.left)+12.35*i
			var t := smoothstep(32.0,0.0,d) if forked else 0.0
			var coach := foe_train.get_child(i) as Node3D
			coach.position = g.point(g.finish+18+d,sw.side*6.4*t,-1.83)
			coach.rotation.y = (PI if i==0 else 0.0)+sw.side*1.04*t*(1.0-t)
	g.tunnel.visible = g.bore>0
	for i in (clouds.size() if g.finish-g.world_s < 128 else 0):
		var t := fposmod(g.time*0.35+float(i)/clouds.size(),1.0)
		clouds[i].position = g.point(g.finish+11-28*t,sin(t*4)*1.6,4.25+t*7.0)
		clouds[i].scale = Vector3.ONE*(0.68+t*1.12)*smoothstep(1,0.79,t)
	for id in levers:
		levers[id].rotation.x = lerpf(levers[id].rotation.x,-0.75 if g.stations[id].done else 0.58,0.16)
	hook.rotation.z = g.ladder.position.x/3.5
	slab.position.x = move_toward(slab.position.x,2.2 if g.stations.Door.done else 0.,dt*4.0)
	seal.visible = not g.stations.Seal.done
	seal.rotation.y = sin(g.time*2.4)
	dial.rotation.z = lerpf(dial.rotation.z,PI if g.key else 0.,0.16)
	if g.key:
		strongbox.rotation.y = move_toward(strongbox.rotation.y,-1.49,dt*3.3)
		pendant.visible = pendant.position.y<2.8
		if pendant.visible:
			pendant.position.y += dt*1.05
			pendant.position.x = -g.stations.Safe.car.side*0.92
			pendant.rotation.y = g.time*3.0
	for i in 3:
		wheels[i].rotation.z = lerpf(wheels[i].rotation.z,PI*1.5 if g.code.find(i)<g.valve else 0.,0.12)
func _process(_delta: float) -> void:
	if painted < g.time:
		scenery(g.time-painted)
		painted = g.time
		costume()

func update(dt: float) -> void:
	var v: Vector3 = g.hero.velocity
	var speed := Vector2(v.x,v.z).length()
	var clip := "idle"
	var rate := 1.0
	if g.stun>0:
		clip = "hit"
	elif g.climb>0 or g.on_steps>0:
		clip = "climb"
	elif g.busy>0:
		clip = g.action
		rate = 1.5
	elif g.crouch:
		clip = "slide"
	elif not g.hero.is_on_floor():
		clip = "jump" if v.y>=0 else "fall"
	elif g.held:
		clip = "carry"
	elif speed>0.2:
		clip = "run" if speed>1.8 else "walk"
		rate = speed/(3.0 if speed>1.8 else 1.1)
	Lib.play(model,clip,0.09,rate)
	for info in cast:
		var m: Dictionary = info[0]
		var horse: Node3D = info[2]
		var close := absf(g.world_s-m.car.m)<27
		if not close and not info[1].visible:
			continue
		var mode := PROCESS_MODE_INHERIT if close else PROCESS_MODE_DISABLED
		if info[1].process_mode!=mode:
			info[1].process_mode = mode
			info[1].visible = close
			if horse:
				horse.process_mode = mode
				horse.visible = close
		if not close:
			continue
		if horse:
			if m.state=="ride":
				horse.position = m.node.position
				horse.position.y = -1.84
			else:
				horse.position.z += 3.6*dt
			horse.visible = absf(horse.position.z+g.world_s)<48
		Lib.play(info[1],"sit" if m.state=="ride" else m.move,0.11)


func landscape() -> void:
	var dirt := Color("ae5536")
	var cap := Color("ef9961")
	var shadows := Color("8c3f36")
	var pole := Make.new()
	rod(pole,OAK,Vector3(0,-2,0),Vector3(0,5,0),0.15,"wood")
	box(pole,"wood",OAK,Vector3(0,4.5,0),3,0.19,0.17)
	for x in [-1.3,-0.6,0.6,1.3]:
		rod(pole,TEAL,Vector3(x,4.54,0),Vector3(x,4.87,0),0.09)
		rod(pole,INK,Vector3(x,4.8,0),Vector3(x,4.2,15),0.024)
		rod(pole,INK,Vector3(x,4.2,15),Vector3(x,4.8,30),0.024)
	var poles := pole.mesh()
	var start := r.randi_range(0,13)
	for j in 14:
		var chunk := node(land)
		chunk.set_meta("batch",true)
		segments.append(chunk)
		var timber := (j+start)%14<4
		var n := MeshInstance3D.new()
		n.mesh = poles
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		chunk.add_child(n)
		n.position = Vector3(11,0,-15)
		var m := Make.new()
		for side in [-1,1]:
			for i in 4:
				var pos := Vector3(side*r.randf_range(28,67),-2.8,r.randf_range(-15,15))
				var ht := r.randf_range(9,34)
				var rad := minf(r.randf_range(6,20),absf(pos.x)-16)
				var top := rad*r.randf_range(0.29,0.62)
				m.color = dirt.darkened(r.randf()*0.18)
				m.turned("stone",pos,[[rad,0],[rad*0.84,ht*0.24],[top+1.2,ht*0.38],[top+0.95,ht*0.54],[top,ht*0.63],[top*0.94,ht]],8,true)
				m.color = shadows
				m.turned("stone",pos,[[top+1.2,ht*0.43],[top+1.22,ht*0.51],[top+0.7,ht*0.57]],8,true)
				m.color = cap
				m.turned("stone",pos,[[top,ht-0.9],[top+0.34,ht-0.44],[top,ht],[0,ht]],8,true)
			for i in 6:
				var pos := Vector3(side*r.randf_range(12,27),-2.03,r.randf_range(-15,15))
				var ht := r.randf_range(0.55,3.77)
				m.color = dirt.lerp(cap,r.randf())
				m.turned("stone",pos,[[ht*1.6,0],[ht*0.8,ht*0.6],[ht*0.55,ht],[0,ht*1.07]],6,true)
			for i in 8:
				var small := i%2==0
				var pos := Vector3(side*r.randf_range(9.5,20),-1.93,r.randf_range(-14.9,14.9))
				if timber and not small:
					prop(chunk,"ultimatenature/birchtree_autumn_3" if j%2 else "ultimatenature/birchtree_1",pos,r.randf_range(4.2,9.4),r.randf()*TAU)
				elif small:
					prop(chunk,"ultimatenature/cactus_2" if j%2 else "ultimatenature/cactusflower_3",pos,r.randf_range(1.1,4.25),r.randf()*TAU)
			for i in 26:
				var pos := Vector3(side*r.randf_range(3.2,14),-1.91,r.randf_range(-15,15))
				var ht := r.randf_range(0.19,0.62)
				var color := Color("cca855").lerp(Color("63683b"),r.randf())
				for k in 3:
					m.color = color
					m.turned("paint",Transform3D(Basis(Vector3.BACK,(k-1)*0.53),pos),[[ht*0.16,0],[0,ht*(1.34 if k==1 else 1.0)]],4,true)
		stamp(chunk,m)


func rock_face() -> void:
	var m := Make.new()
	for j in 13:
		var radius := 4.6 if abs(j-6)>2 else 2.9
		var pos := Vector3((j-6)*3.45,1.2 if abs(j-6)<2 else -6.3,-3)
		var ht := r.randf_range(10,17) if abs(j-6)>2 else r.randf_range(6,10)
		m.color = Color("a64b34").lightened(r.randf()*0.17)
		m.turned("stone",pos,[[radius,0],[radius,ht*0.64],[radius*0.75,ht*0.77],[radius*0.72,ht],[0,ht]],7,true)
		m.color = Color("f89256")
		m.turned("stone",pos,[[radius*1.03,ht*0.52],[radius*1.03,ht*0.6],[radius*0.94,ht*0.65]],7,true)
	for z in [-6.66,0.66]:
		for side in [-1,1]:
			box(m,"wood",OAK,Vector3(side*2.98,-2.05,z),0.52,7.3,0.45)
			rod(m,INK,Vector3(side*3,-0.9,z-0.32),Vector3(side*1.62,0.67,z-0.32),0.2,"wood")
			for j in 4:
				box(m,"metal",STEEL,Vector3(side*2.98,-4+j*1.49,z),0.59,0.16,0.56)
		box(m,"wood",OAK,Vector3(0,0.82,z),8.4,1.13,0.45)
		box(m,"metal",INK,Vector3(0,0.87,z),4.36,1.05,0.56)
	plate(g.tunnel,"GET LOW",Vector3(0,0.85,-7.01),0.57,BRASS,PI)
	stamp(g.tunnel,m)

func steam() -> void:
	var m := Make.new()
	for i in 5:
		m.color = Color("a68e86").lightened(r.randf()*0.31)
		m.ball("paint",Vector3(r.randf_range(-0.65,0.65),r.randf_range(0,0.73),r.randf_range(-0.6,0.6)),0.78,1.0,7)
	var mesh := m.mesh()
	for j in 22:
		var puff := MeshInstance3D.new()
		puff.mesh = mesh
		puff.position = g.point(g.finish+4,0,4.5)
		puff.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(puff)
		clouds.append(puff)

func outfit(who: Node3D, deputy: bool) -> void:
	var sk: Skeleton3D = who.find_children("*","Skeleton3D",true,false)[0]
	var accessory := Make.new()
	var color := Color("09a8bf") if deputy else Color("ea2924")
	accessory.color = color
	accessory.turned("cloth",Vector3.ZERO,[[0.185,-0.13],[0.234,-0.1],[0.225,-0.032],[0.195,0.014]],12)
	for i in 2:
		var p := Vector3(-0.185+i*0.05,-0.13+i*0.05,0.3)
		box(accessory,"cloth",color,Transform3D(Basis(Vector3.RIGHT,0.38)*Basis(Vector3.UP,-0.38-i*0.19),p),0.12,0.049,0.56-i*0.14)
	if deputy:
		accessory.color = BRASS
		accessory.cut("gold",Vector3(-0.095,-0.168,-0.165),Make.star(0.08),0.03)
	var band := stamp(who,accessory)
	clothes.append([sk,band,sk.find_bone("Neck"),sk.find_bone("Fist_R")])

func draw_line(mesh: Node3D, p: Vector3, q: Vector3) -> void:
	var d := q-p
	if d.length()<0.01:
		mesh.visible = false
		return
	mesh.visible = true
	mesh.global_transform = Transform3D(Basis.looking_at(d,Vector3.UP if absf(d.normalized().y)<0.97 else Vector3.RIGHT).scaled_local(Vector3(1,1,d.length())),p)

func costume() -> void:
	lead.visible = false
	loop.visible = false
	line.visible = false
	for i in clothes.size():
		var it: Array = clothes[i]
		var sk: Skeleton3D = it[0]
		var band: Node3D = it[1]
		var owner_: Node3D = band.get_parent()
		if not owner_.visible or owner_.global_position.distance_to(g.hero.position)>29:
			band.visible = false
			continue
		var m: Dictionary = cast[i-1][0] if i else {}
		band.visible = (i==0 and not g.crouch and g.stun<=0) or (i>0 and m.hp>0 and m.state not in ["board","hurt"])
		band.global_position = (sk.global_transform*sk.get_bone_global_pose(it[2])).origin
		band.rotation.x = sin(g.time*13)*0.09
		var hand: Vector3 = (sk.global_transform*sk.get_bone_global_pose(it[3])).origin
		if i==0:
			var firing: bool = g.action=="shoot" and g.busy>0
			revolver.visible = firing or (g.ammo>0 and not g.crouch and g.stun<=0 and g.climb<=0)
			revolver.rotation.x = 0 if firing else -1.35
			if firing:
				revolver.global_position = hand-Vector3.UP*0.035-owner_.global_basis.z*0.09
				if g.gang.tracer>0.0:
					draw_line(line,hand,g.gang.shot_at)
			else:
				revolver.position = Vector3(0.242,0.63,0.04)
		elif m.attack=="LASSO" and m.hp>0:
			var anchor: Vector3 = owner_.global_position
			if m.state=="wind":
				loop.visible = true
				loop.position = anchor+Vector3(sin(g.time*14)*0.38,2.02,cos(g.time*14)*0.34)
				draw_line(lead,hand,loop.position)
			elif m.state=="strike" or g.rope>0:
				loop.visible = true
				loop.position = (g.hero.position if g.rope>0 else m.mark)+Vector3.UP*1.02
				draw_line(lead,hand,loop.position)


func bridge() -> void:
	var m := Make.new()
	box(m,"paint",Color("36788a"),Vector3(0,-1.78,-6),180,0.06,15)
	for side in [-1,1]:
		for z in [6,-18]:
			for i in 4:
				rod(m,OAK,Vector3(side*2.6,-1.84,z+i-2),Vector3(side*2.6,1.05,z+i-2),0.16,"wood")
			box(m,"wood",OAK,Vector3(side*2.6,0.83,z),0.23,0.26,5.8)
			box(m,"metal",STEEL,Vector3(side*2.4,-1.46,z),0.36,0.55,7)
		for z in [5.8,2.3]:
			rod(m,RED,Vector3(side*2.6,-1.5,z),Vector3(side*2.6,5.2,z),0.24)
		rod(m,RED,Vector3(side*2.6,-1.5,2.3),Vector3(side*2.6,5.2,5.8),0.17)
		rod(m,RED,Vector3(side*2.6,-1.5,5.8),Vector3(side*2.6,5.2,2.3),0.17)
	for j in 12:
		var turn := (0.3*j-1.6) if j<5 else 0.0
		box(m,"wood",OAK,Transform3D(Basis(Vector3.UP,turn),Vector3(0,-1.52,j*0.68)),4.76,0.24,0.62)
	rod(m,RED,Vector3(-2.6,5.2,2.3),Vector3(2.6,5.2,2.3),0.26)
	trestle = stamp(self,m)

