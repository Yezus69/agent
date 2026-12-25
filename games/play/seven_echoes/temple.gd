extends "res://play/seven_echoes/ornament.gd"

var caps = []
var beacons = []
var shadows = []
var fish = []
var sleeve = preload("res://play/seven_echoes/sleeve.gd").new()
var focus = -1
var shields = []
var cable
var rooms = []
var sea = Color("31cfef")

func build(g):
	world = g
	prepare()
	light()
	for r in g.rooms:
		hall(r)
	for e in g.edges:
		gallery(e)
	for f in g.foes:
		start(f.ice)
		block("mosaic",Color("8affff"),Vector3.ZERO,Vector3(1.5,1.05,1.5))
		for y in [-0.4,0.38]: ring("lit",MINT,UP*y,0.68)
		finish()
		if f.kind>=2:
			var ward = Node3D.new()
			f.add_child(ward)
			start(ward)
			var tint = GOLD if f.kind==2 else MINT
			for i in 10:
				base = Transform3D(Basis(UP,PI*i/5),Vector3.ZERO)
				block("gold",WHITE,Vector3(0,1.76,1.68),Vector3(0.36,0.36,0.082),Basis(Z,PI/4))
				block("lit",tint,Vector3(0,1.76,1.75),Vector3(0.22,0.22,0.09),Basis(Z,PI/4))
			base = Transform3D.IDENTITY
			for y in [1.44,2.08]:
				ring("lit",tint,UP*y,1.76,"thin")
			shields.append([ward,f])
			finish()
		if f.kind == 3:
			start(f.resonator)
			if f.weak==0:
				prop("bell/bell_528a4d85",1.24,UP*3.15)
				bar("gold",WHITE,UP*4.26,UP*g.rooms[22].height,0.075)
				ring("lit",LIT,UP*0.12,1.5,"hoop")
				ring("lit",LIT,UP*3.15,0.81,"hoop")
				var mark = label("SPRING",UP*2.32,0.46)
				mark.billboard = BaseMaterial3D.BILLBOARD_ENABLED
			else:
				shrine(f.weak)
			finish()
	for k in g.reliquaries:
		var item = g.reliquaries[k]
		if k in range(5):
			start(item.lid)
			disk("black",WHITE,Vector3.ZERO,0.82,0.78,8)
			for y in [-0.34,0.34]:
				disk("gold",WHITE,UP*y,0.88,0.11,8)
			for i in 8:
				base = Transform3D(Basis(UP,i*PI/4),Vector3.ZERO)
				block("gold",WHITE,Z*0.81,Vector3(0.19,0.62,0.08))
			base = Transform3D.IDENTITY
			ring("lit",MINT,UP*0.405,0.57)
			finish()
		start(item.node)
		if k == -1:
			ring("gold",WHITE,UP*0.08,1.92)
			ring("lit",MINT,UP*0.1,1.73,"thin")
			for j in 4:
				base = Transform3D(Basis(UP,j*PI/2+PI/4),Vector3.ZERO)
				bar("gold",WHITE,Z*1.8,Z*1.8+UP*4.8,0.08)
			base = Transform3D.IDENTITY
			disk("black",WHITE,UP*4.65,2,0.42)
			ring("lit",LIT,UP*4.45,1.96)
		elif k == 7:
			shrine(7)
		else:
			shrine(g.plan.tools[k])
			item.crystal = beacons[-1]
			caps.append(item)
		finish()
	for j in 2:
		start(g.dials[j])
		disk("black",WHITE,UP*0.6,0.72,1.2,8)
		disk("gold",WHITE,UP*1.2,0.8,0.18,8)
		prop("bell/bell_528a4d85",1.2,UP*1.29)
		ring("lit",MINT,UP*0.1,1.05)
		var letters = label(["BASALT","VEIL"][j],UP*2.94,0.46)
		letters.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		finish()
	cable = Node3D.new()
	g.add_child(cable)
	start(cable)
	block("lit",MINT,Z*0.5,Vector3(0.046,0.046,1))
	finish()
	cable.hide()
	sleeve.dress(self,g)
	sync()

func light():
	var env = Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color("0d374d")
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("96b7d9")
	env.ambient_light_energy = 0.34
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.12
	env.tonemap_white = 4.0
	env.fog_enabled = true
	env.fog_light_color = Color("2284af")
	env.fog_light_energy = 0.52
	env.fog_density = 0.013
	env.fog_sky_affect = 0.0
	env.ssao_enabled = false
	env.ssao_intensity = 2.6
	env.ssao_radius = 0.85
	env.glow_enabled = true
	env.glow_intensity = 0.86
	env.glow_bloom = 0.08
	env.glow_blend_mode = Environment.GLOW_BLEND_MODE_ADDITIVE
	world.hero.camera.environment = env
	start(world)
	var n = lamp(Vector3.ZERO,Color("fff2d3"),1.4,6.5)
	n.reparent(world.hero)
	n.position = Vector3(0,2.0,0.52)

func hall(r):
	var hub = Node3D.new()
	hub.position = r.p
	world.add_child(hub)
	rooms.append(hub)
	start(hub)
	var ink = Color("ff623b") if r.hot else r.ink.lerp(Color.from_hsv(fmod(r.id*0.3819,1),0.87,1),0.28)
	if r.prize in [5,6]: ink = Color("a74473") if r.prize==6 else Color("de792f")
	if r.id==0: ink = Color("1795ac")
	var theme = r.motif
	var signed = false
	var h = r.height
	var floor_tone = ink.lerp(Color.WHITE,0.53)
	block("tile" if theme not in ["works","choir","archive"] else "black",floor_tone,UP*-0.175,Vector3(13.66,0.35,13.66))
	block("black",ink,UP*h,Vector3(14,0.4,14))
	emblem(r)
	for radius in [2.35,2.75,5.65]:
		ring("gold",WHITE,UP*-0.002,radius,"thin")
	disk("mosaic",ink,UP*0.008,2.54,0.01,48)
	disk("black",Color.WHITE,UP*0.017,2.16,0.012,48)
	ring("gold",WHITE,UP*0.02,2.03,"thin")
	for j in 16:
		base = Transform3D(Basis(UP,j*PI/8),Vector3.ZERO)
		block("gold",WHITE,Vector3(0,0.026,1.45),Vector3(0.35,0.02,0.35),Basis(UP,PI/4))
		if j%2==0:
			bar("gold",LIT,Z*0.55+UP*0.03,Z*1.35+UP*0.03,0.04)
	for k in 4:
		var c = r.cell + world.plan.DIR[k]
		var j = world.plan.cells.get(c,-1)
		base = Transform3D(Basis(UP,-k*PI/2),Vector3.ZERO)
		var next = world.rooms[j] if j >= 0 else {}
		if j in r.links:
			arch(next,r.links[j],ink,h)
			threshold_trim(r,k,ink)
		else:
			window_wall(r,k,ink,h)
			mural(theme,r,k,ink)
			if not signed and (r.id!=0 or k==2):
				inscription(r,k)
				signed = true
		if k % 2 == 0:
			bar("gold",WHITE,Vector3(-6,h-0.5,0),Vector3(6,h-0.5,0),0.22)
		base = base * Transform3D(Basis(UP,-PI/4),Vector3.ZERO)
		alcove(r,k,ink,h)
	base = Transform3D.IDENTITY
	disk("gold",WHITE,UP*(h-0.45),2.35,0.52)
	ring("lit",ink,UP*(h-0.75),2.18)
	disk("glass",Color.WHITE,UP*(h-0.73),2,0.14,48)
	var main = lamp(Vector3(1.8,5.4,1),Color("ff7845") if r.hot else Color("ffdfaa"),6.4,12.8)
	shadows.append(main)
	lamp(Vector3(-3.5,3.7,-2.2),ink,4.6,11)
	finish()

func arch(next,e,ink,h):
	var plaque = next.title.to_upper()
	var mark = Color("ffe397")
	if e.lock >= 0:
		mark = MINT if e.lock == 9 else Color("ff9a5a")
		plaque = (world.plan.TOOLS+["Seven echoes","Latch","Lift"])[e.lock].to_upper()
	block("wall",ink,Vector3(0,(5.2+h)*0.5,-7.0),Vector3(8.8,h-5.1,0.4))
	for s in [-1,1]:
		block("wall",ink,Vector3(3.63*s,0.5*h,-7.0),Vector3(1.9,h,0.4))
		block("black",Color.WHITE,Vector3(2.84*s,2.62,-6.55),Vector3(0.45,5.24,0.76))
		for m in [0.38,4.7]:
			block("gold",WHITE,Vector3(2.88*s,m,-6.55),Vector3(0.7,0.5,0.91))
		block("lit",mark,Vector3(2.79*s,2.56,-6.12),Vector3(0.09,3.65,0.08))
		bar("gold",WHITE,Vector3(2.8*s,3.78,-6.55),Vector3(1.52*s,5.05,-6.55),0.45,0.54)
		for m in [2.04,2.26]:
			block("gold",WHITE,Vector3(m*s,0.016,-4.14),Vector3(0.055,0.022,5.3))
	block("black",Color.WHITE,Vector3(0,5.25,-6.47),Vector3(6.05,1.3,0.95))
	for m in [4.66,5.84]:
		block("gold",WHITE,Vector3(0,m,-6.44),Vector3(6.38,0.14,1.1))
	label(plaque,Vector3(0,5.24,-5.97),0.64,mark)
	if e.lock >= 0:
		label(next.title,Vector3(0,4.39,-6.07),0.4)
	for j in 5:
		block("gold",LIT,Vector3(0,0.034,-3-j*0.78),Vector3(0.22,0.028,0.22),Basis(UP,PI/4))

func window_wall(r,k,ink,h):
	block("wall",ink,Vector3(0,h*0.5,-7.0),Vector3(9.6,h,0.39))
	block("black",Color.WHITE,Vector3(0,0.58,-6.45),Vector3(8.9,1.16,0.72))
	block("gold",WHITE,Vector3(0,1.16,-6.4),Vector3(8.9,0.15,0.9))
	block("glass",WHITE,Vector3(0,3.89,-6.76),Vector3(8.6,5.33,0.05))
	for s in [-1,0,1]:
		var mid = Vector3(s*2.7,3.85,-6.42)
		for n in [-1,1]:
			block("gold",LIT,mid+X*n*1.35,Vector3(0.15,5.45,0.28))
			bar("gold",WHITE,mid+Vector3(1.34*n,1.38,0),mid+Vector3(0,2.66,0),0.12)
		block("gold",WHITE,mid+UP*2.66,Vector3(2.8,0.12,0.18))
		if s != 0:
			coral(mid+Vector3(0,-2.66,0.47),0.8,1+k)
	block("gold",WHITE,Vector3(0,1.55,-6.17),Vector3(8.5,0.08,0.12))
	lamp(Vector3(0,3,-5.8),sea,3.3,7.0)
	if (r.id+k)%3 == 1:
		var n = prop("animated_fish/manta_ray",0.35,Vector3(0,3.6,-6.6),PI/2)
		n.process_mode = Node.PROCESS_MODE_DISABLED
		fish.append([n,n.transform,r.id])

func alcove(r,k,ink,h):
	var c = Vector3(0,0,-7.41)
	block("mosaic",ink,c+UP*h/2,Vector3(4.4,h,0.42))
	for s in [-1,1]:
		var b = c+Vector3(1.68*s,0,0.56)
		disk("wall",ink.lerp(Color.WHITE,0.4),b+UP*h/2,0.41,h,8)
		for m in [0.28,1.22,4.85,5.53]:
			disk("gold",WHITE,b+UP*m,0.54,0.17)
		disk("black",Color.WHITE,b+UP*0.58,0.55,1.15,8)
		disk("lit",LIT,b+UP*5.23,0.47,0.54,8)
	disk("black",Color.WHITE,c+Vector3(0,0.35,0.76),1.33,0.7,8)
	ring("gold",WHITE,c+Vector3(0,0.65,0.76),1.32)
	var at = c+Vector3(0,0.7,1.02)
	var type = (r.id*3+k)%6
	if r.id == 0: type = 3 if k%2==0 else 0
	if r.motif == "garden": type = 0 if k%2==0 else 1
	if r.motif == "choir": type = 5 if k%2==0 else 3
	if r.motif == "works": type = 2
	match type:
		0,1:
			coral(at,1.68,type)
			prop("stylized_nature_megakit/fern_1",0.69,at+Vector3(0.46,0,0.36),-0.36)
		2:
			prop("obelisk/obelisk_0590d1be",3.72,at,PI)
		3:
			prop("statue/statue_7c7feb0f",3.33,at,PI)
		4:
			prop("crystal/blue_crystals_2a7c720e",2.65,at)
			lamp(at+UP*2,ink,1.7,5)
		5:
			prop("bell/bell_528a4d85",1.68,at+UP*2.06)
			bar("gold",WHITE,at+UP*3.65,at+UP*(h-0.7),0.09)
			coral(at,0.76,k)
	if (k+r.id)%2 == 0:
		prop("medieval_village_megakit/prop_vine5",2.86,c+Vector3(0,3.91,0.4),PI)
	var rot = Basis(X,PI/2)
	ring("gold",WHITE,c+Vector3(0,3.27,0.32),1.61,"hoop",rot)

func coral(pos,h,k):
	var id = "coral/coral_3f051742" if k%2 == 0 else "coral/coral_6987bd1a"
	prop(id,h,pos,k*0.64)


func gallery(e):
	var n = Node3D.new()
	e.node.add_child(n)
	start(n)
	var dy = e.b.y-e.a.y
	var h = maxf(0,dy)+5.4
	var low = minf(dy,0)
	var ink = world.rooms[e.j].ink
	var hole = e.lock in [1,4,5]
	for s in [-1,1]:
		block("black",Color.WHITE,Vector3(s*2.91,low-0.4,5.4),Vector3(0.4,1.8,10.8))
		block("glass",sea,Vector3(s*2.91,(low+h)*0.5,5.4),Vector3(0.4,h-low,10.8))
		for j in 5:
			var z = j*2.5+0.4
			block("black",WHITE,Vector3(s*2.69,(low+h)*0.5,z),Vector3(0.45,h-low,0.4))
			block("gold",WHITE,Vector3(s*2.49,(low+h)*0.5,z),Vector3(0.12,h-low,0.09))
			block("gold",WHITE,Vector3(0,h-0.2,z),Vector3(5.2,0.28,0.26))
		for y in [0.26,1.1,4.2]:
			bar("gold",WHITE,Vector3(s*2.55,y,0),Vector3(s*2.55,y+dy,10.8),0.13)
		bar("lit",ink,Vector3(s*2.52,0.46,0),Vector3(s*2.52,0.46+dy,10.8),0.065)
	block("mosaic",ink,Vector3(0,h+0.1,5.4),Vector3(5.8,0.3,11))
	lamp(Vector3(0,h-2.25,5.4),ink.lerp(Color.WHITE,0.55),3.4,10)
	if hole:
		for z in [0.85,9.95]:
			block("tile",WHITE,Vector3(0,-0.4,z),Vector3(5.4,0.8,1.7))
		block("water",WHITE,Vector3(0,-1.78,5.4),Vector3(5.8,0.2,10.3))
		if e.lock == 1:
			ring("gold",WHITE,Vector3(0,4.46,6),0.67,"rim",Basis(X,PI/2))
			ring("lit",MINT,Vector3(0,4.46,6),0.51,"rim",Basis(X,PI/2))
			bar("gold",WHITE,Vector3(0,4.94,6),Vector3(0,5.55,6),0.18)
		if e.lock == 4:
			for i in 6:
				block("lit",MINT,Vector3(0,0,i+2.8),Vector3(0.12,0.06,0.12),Basis(UP,PI/4))
	elif e.lock in [0,6,9]:
		block("tile",WHITE,Vector3(0,-0.4,1.55),Vector3(5.5,0.8,3.1))
		if e.lock != 9:
			block("tile",WHITE,Vector3(0,-0.4,5.4),Vector3(5.5,0.8,4.6))
		block("tile",ink,Vector3(0,dy-2.7,9.35),Vector3(5.5,5.4,3.3))
		block("lit",LIT,Vector3(0,dy-0.1,7.65),Vector3(5.45,0.12,0.12))
		if e.lock == 6:
			for i in range(-3,4):
				block("gold",WHITE,Vector3(0.69*i,dy/2,7.61),Vector3(0.38,dy,0.13))
	else:
		flooring(0,10.8,dy,"tile",WHITE)
		if e.lock == 3:
			disk("gold",WHITE,Vector3(0,0.05,2.45),1.5,0.1)
			ring("lit",LIT,Vector3(0,0.11,2.45),1.34)
	finish()
	if e.lift:
		start(e.lift)
		block("black",WHITE,Vector3.ZERO,Vector3(5.4,0.64,4.6))
		ring("lit",MINT,UP*0.34,1.55)
		for z in [-2.1,2.1]:
			block("gold",WHITE,Z*z+UP*0.31,Vector3(5.4,0.05,0.28))
		finish()
	if e.has("curtain"):
		start(e.curtain)
		for i in range(-6,7):
			block("gold",WHITE,X*i*0.39,Vector3(0.085,5.4,0.085))
		for i in [-1,1]:
			block("lit",MINT,UP*i*1.54,Vector3(5.5,0.08,0.08))
		finish()
	if e.deck:
		start(e.deck)
		if hole:
			block("mosaic",Color("79f6ff"),Vector3.ZERO,Vector3(5.5,0.44,7.4))
			for z in 9: block("lit",MINT,Vector3(0,0.22,-3.4+0.85*z),Vector3(5.5,0.03,0.06))
		else:
			flooring(0.3,7.7,dy,"tile",WHITE)
		finish()
		e.deck.hide()
	if e.door:
		var leaf = Node3D.new()
		e.door.add_child(leaf)
		e.leaf = leaf
		start(leaf)
		var dep = 1.45 if e.lock in [2,3] else 0.55
		block("mosaic",ink,Vector3.ZERO,Vector3(5.4,5.4,dep))
		for s in [-1,1]:
			var rot = Basis(X,PI/2)
			var pos = Vector3(0,0,s*(dep*0.5+0.04))
			disk("black",Color.WHITE,pos,1.64,0.08,48,rot)
			ring("gold",WHITE,pos,1.69,"rim",rot)
			ring("lit",LIT,pos+Z*s*0.04,1.27,"thin",rot)
			for j in 7:
				var a = j*TAU/7
				var p = pos+Vector3(sin(a),cos(a),s*0.09)
				block("gold",WHITE,p,Vector3(0.25,0.25,0.12),Basis(Z,PI/4-a))
			block("gold",WHITE,Vector3(0,s*2.42,0),Vector3(5.42,0.21,dep+0.14))
		finish()

func flooring(a,b,dy,mat,color):
	var rot = Basis(X,-atan2(dy,b-a))
	base = Transform3D(rot,Vector3(0,dy/2,(b+a)*0.5))
	var length = Vector2(b-a,dy).length()
	block(mat,color,Vector3(0,-0.24,0),Vector3(5.4,0.48,length))
	for x in [-2.15,2.15]:
		block("gold",WHITE,X*x,Vector3(0.15,0.035,length))
	if absf(dy)>0.5:
		for j in 19:
			block("wall",Color("827160"),Vector3(0,0.01,(j-9)*length/19),Vector3(5.3,0.035,0.09))
	base = Transform3D.IDENTITY

func shrine(m):
	var ink = MINT if m==7 else LIT
	disk("black",WHITE,UP*0.34,0.85,0.67,8)
	disk("gold",WHITE,UP*0.76,0.94,0.22,8)
	disk("lit",ink,UP*0.88,0.68,0.04)
	ring("lit",ink,UP*0.04,1.12)
	var n = prop("crystal/magical_glowing_crystals_76f78731",1.1,UP*1.25)
	beacons.append(n)
	lamp(UP*1.75,ink,2.5,5.1)
	var name = (world.plan.TOOLS + ["Pearl"])[m]
	var title = label(name.to_upper(),UP*2.72,0.39,ink)
	title.billboard = BaseMaterial3D.BILLBOARD_ENABLED

func sync():
	sleeve.pose(world)
	var p = world.hero.position
	if focus != world.here:
		if focus >= 0: shadows[focus].shadow_enabled = false
		focus = world.here
		shadows[focus].shadow_enabled = true
		var seen = world.rooms[focus].links
		for r in world.rooms:
			rooms[r.id].visible = r.id==focus or r.id in seen
		for e in world.edges:
			e.node.visible = focus==e.i or focus==e.j or ((e.i in seen or e.j in seen) and absf((e.mid-world.rooms[focus].p).dot(e.side))<1.0)
	for f in world.foes:
		var close = f.position.distance_squared_to(p)<340
		f.model.visible = close
		if close and f.bar:
			var gap = f.bar.global_position.distance_to(world.hero.camera.position)
			f.bar.mesh.set_instance_shader_parameter("size",Vector2(0.9,0.13)*minf(1,gap*0.32))
		f.model.process_mode = Node.PROCESS_MODE_INHERIT if close else Node.PROCESS_MODE_DISABLED
	for n in beacons:
		n.rotation.y = world.time*1.8
		n.position.y = 1.19+0.16*sin(world.time*2.6)
	for item in caps: item.crystal.visible = item.open
	for pair in fish:
		if pair[2]==focus:
			pair[0].position = pair[1]*Vector3(0,0.3*sin(world.time),sin(world.time*0.46)*2.1)
	for e in world.rooms[focus].links.values():
		if e.deck: e.deck.visible=e.solved
		if e.door and e.solved and e.door.visible:
			var u = clampf((world.time-e.motion)*2.8,0,1)
			e.leaf.position.y = 5.6*u
			if u>=1: e.door.hide()
		if e.has("curtain"): e.curtain.visible=not e.solved
	for k in world.scored:
		if k in world.reliquaries:
			world.reliquaries[k].node.hide()
	for pair in shields:
		pair[0].visible = pair[1].shield and pair[1].model.visible
		pair[0].rotation.y = world.time*1.8
	var trip = world.hero.travel
	cable.visible = trip and trip.edge.lock==1 or world.time<tether_end
	if cable.visible:
		var a = world.hero.position + UP
		var b = trip.edge.node.to_global(Vector3(0,4.46,6)) if trip else tether.position+UP*2.55
		cable.transform = Transform3D(Basis.looking_at(a-b).scaled_local(Vector3(1,1,a.distance_to(b))),a)


var tether_end = -1.0
var tether

func counter(keeper):
	tether = keeper
	tether_end = world.time+0.42

