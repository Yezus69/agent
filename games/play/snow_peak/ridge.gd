extends Node3D
const Terrain = preload("terrain.gd")
const Forge = preload("workshop.gd")
const Make = preload("res://kit/items_make.gd")
const UP := Vector3.UP
var game
var land
var r: RandomNumberGenerator
var env := Environment.new()
var sun := DirectionalLight3D.new()
var sky := ShaderMaterial.new()
var lamp := OmniLight3D.new()
var box
var bag
var goat
var wolves := []
var wanderer
var hoof := 0.0
var last_time := -1.0
var obscurers := []
var nearby := []
var around := Vector3(0,900,0)
var next_look := 0.0
var windflags := []
var boot := 0
var wood
var flame
var cairn
var litter
var cable
var track
var firepit
var pin
var avalanches := []
var glazes := []
var paper
var snow
var drag
var shadow

func setup(g,rng):
	game = g
	land = g.land
	r = rng
	track=preload("sound.gd").new()
	add_child(track)
	track.setup(g)
	_light()
	Terrain.new().make(self, land, r)
	for t in land.firs:
		model("ultimatenature/pinetree_snow_"+str(r.randi_range(1,4)),t-UP*0.14,r.randf_range(4,10),r.randf()*TAU)
	for t in land.stumps:
		model("ultimatenature/treestump_snow",t-UP*0.14,0.6)
	for i in 186:
		var s := r.randf_range(-4,land.end+5)
		var x: float = r.randf_range(14.6,21)*[-1,1][i%2]
		if s<9 or s>land.end-8 or s<land.timber and absf(x)<16: continue
		var h := r.randf_range(0.86,4.7)
		model("ultimatenature/rock_snow_"+str(r.randi_range(1,7)),land.pt(x,s)-UP*(h*0.29+maxf(0,absf(x)-17.6)*2.3),h,r.randf()*TAU)
	for k in [land.home,land.hut]:
		var dir: float = signf(land.hut.x) if k==land.hut else -land.side
		cabin(k+Vector3(dir*4.1,0,-1.6))
	box = model("fantasy_props_megakit/chest_wood",land.hut,0.84,PI)
	var page:=Make.new()
	page.color=Color("fff3ad")
	page.box("cloth",Transform3D(Basis(Vector3.RIGHT,0.44),Vector3(0,0.69,0)),Vector3(0.52,0.39,0.054))
	for k in 4:
		page.color=Color("98392b")
		page.box("paint",Transform3D(Basis(Vector3.RIGHT,0.44),Vector3(-0.01,0.78-0.056*k,0.074-0.027*k)),Vector3(0.34-0.03*k,0.021,0.018))
	paper=page.node()
	add_child(paper)
	paper.position=land.hut
	bag = model("backpack/red_backpack_95e44b7b",land.pack,0.7,PI)
	for d in game.dogs:
		wolves.append(model("ultimate_animated_animals/wolf",d.node.position,0.96))
	goat = model("goat/goat_80eb41d0",game.goat,1.13)
	wanderer = model("people/ranger_woman",land.tarn,1.68,PI)
	for w in land.walls:
		_pitches(w)
	for i in land.caches.size():
		var c = game.goal_nodes["food "+str(i)]
		var food = Lib.make("survival/backpack",0.62)
		c.add_child(food)
		food.rotation.y = PI
	for b in land.crossings:
		_fissures(b)
		for j in [-1,1]:
			pennant(land.pt(b.x+j*b.w,b.s-0.5),true)
			pennant(land.pt(b.x+j*b.w,b.s+b.length+0.5),true)
	pennant(land.den+Vector3(-2,0,-1.23),false)
	for i in 2:
		pennant(land.tops[i]+Vector3(-1.3,0,-2.1),land.tops[i]!=land.tarn if land.tint else land.tops[i]==land.tarn)
	_tracks()
	_decor()
	_camp()
	_course()
	_snow()
	_day()

func model(id:String,pos:Vector3,h:float,ang:=0.0):
	var m = Lib.make(id,h)
	add_child(m)
	m.position = pos
	m.rotation.y = ang
	if id.begins_with("ultimatenature/"):
		for mesh in m.find_children("*","MeshInstance3D",true,false):
			mesh.visibility_range_end=114 if h>3 else 54
			mesh.visibility_range_end_margin=5
	if h>1.9 and ("pinetree" in id or "rock_snow" in id):
		obscurers.append([m,pos,clampf(h*0.40,1.25,3.95),h,false])
	return m

func _light():
	var world := WorldEnvironment.new()
	add_child(world)
	sky.shader=preload("sky.gdshader")
	env.background_mode=Environment.BG_SKY
	env.sky = Sky.new()
	env.sky.radiance_size = Sky.RADIANCE_SIZE_32
	env.sky.sky_material = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 4.3
	env.tonemap_exposure = 1.12
	env.fog_enabled = true
	env.fog_sky_affect = 0.12
	env.fog_light_energy = 1.0
	env.fog_sun_scatter = 0.2
	env.fog_density = 0.0038+land.storm*0.0021
	env.adjustment_enabled = true
	env.adjustment_contrast = 1.1
	env.adjustment_saturation = 1.07
	world.environment=env
	add_child(sun)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 57
	sun.directional_shadow_blend_splits = true
	sun.shadow_normal_bias = 0.85
	sun.shadow_opacity = 0.88
	add_child(lamp)
	lamp.omni_range = 8.5
	lamp.light_color = Color("ffab57")
	lamp.light_specular = 0.3

func _day():
	var hour: float = game.hour
	var night := smoothstep(16.9,20.1,hour)*(1.0-smoothstep(27.5,31,hour))
	var orange := smoothstep(13.5,17.1,hour)*(1-smoothstep(17.2,19.8,hour))+0.64*smoothstep(27,31,hour)
	var rise := maxf(0.32,0.89-absf(hour-12)*0.085)
	sun.rotation = Vector3(-rise,0.93+land.rotation+0.07*(hour-7),0)
	sun.light_energy = lerpf(1.74,0.44,night)
	sun.light_color = Color("ffdfad").lerp(Color("ff9162"),orange).lerp(Color("8acfff"),night)
	env.ambient_light_color = Color("92bfff").lerp(Color("728bd8"),orange).lerp(Color("75a2e9"),night)
	env.ambient_light_energy = lerpf(0.78,0.46,night)
	env.fog_light_color = Color("aecff8").lerp(Color("ffad87"),orange).lerp(Color("274378"),night)
	sky.set_shader_parameter("night",night)
	sky.set_shader_parameter("phase",land.front+game.time*0.007)
	sky.set_shader_parameter("dusk",orange)
	sky.set_shader_parameter("disc",Vector3(0.4,0.26+rise*0.15,-1))
	lamp.light_energy = night*2.4+orange*0.6+0.25

func cabin(at:Vector3):
	var house=Forge.house(at.y<0.1)
	add_child(house)
	house.position=at
	obscurers.append([house,at,3.5,4.5,false])
	Make.lamp(self,at+Vector3(0,1.9,2.8),Color("ffb257"),5.0,1.52)
	Make.lamp(self,at+Vector3(-signf(at.x)*3.28,1.85,0),Color("ff9e3a"),4.8,1.1)

func _pitches(w):
	for j in 2:
		var way = w.ways[j]
		pennant(way[0].p+Vector3((1-2*j)*w.safe*1.5,0,0),j==0)
		for i in range(1,way.size()):
			var h = way[i]
			var big: bool = h.kind==1
			var ledge = model("ultimatenature/rock_snow_6",h.p+Vector3(0,-0.6,-0.17),0.59,r.randf_range(-0.24,0.24))
			ledge.scale = Vector3(2.9 if big else 1.35,1,2 if big else 1.15)
			if h.kind==2:
				var frost := StandardMaterial3D.new()
				glazes.append([frost,h])
				frost.albedo_color = Color("52e0fc")
				frost.emission_enabled = true
				frost.emission = Color("147cb5")
				for m in ledge.find_children("*","MeshInstance3D",true,false):
					m.material_override = frost

func pennant(at:Vector3,blue:bool):
	var m = Make.new()
	m.color = Color("562f2c")
	m.tube("wood",-0.16*UP,2.4*UP,0.048,7)
	m.color = Color("02e0d5") if blue else Color("ff4317")
	m.cut("cloth",2.12*UP,PackedVector2Array([Vector2(0,0.25),Vector2(0,-0.25),Vector2(0.92,-0.06)]),0.025,0.006)
	for y in [0.7,1.0,1.3]:
		m.tube("cloth",y*UP,(y+0.14)*UP,0.058,7)
	var pole = m.node()
	pole.position = at
	add_child(pole)
	windflags.append(pole)

func _tracks():
	var m = Make.new()
	m.color = Color("849fbc")
	for trail in land.paths:
		for j in trail.size()-1:
			var a: Vector3 = trail[j]
			var b: Vector3 = trail[j+1]
			var d := a.direction_to(b)
			var basis := Basis.looking_at(d)
			for i in int(a.distance_to(b)/0.68):
				var t := a+d*(0.68*i)+basis.x*(0.12 if i%2 else -0.12)
				t.y = land.ground(-t.z)+0.03
				m.box("stone",Transform3D(basis,t),Vector3(0.135,0.026,0.31),0.014)
	add_child(m.node())

func update_scene():
	if game.time-last_time>0.25:
		_day()
		last_time = game.time
	lamp.position = game.p+Vector3(0,2.32,0.78)
	Lib.play(box,"opened" if game.stage>=game.ASCEND else "idle")
	bag.visible = game.stage<=game.KEY
	var diff:Vector3=game.goat-goat.position
	diff.y=0
	if diff.length()>0.001:
		hoof+=diff.length()*3.9
		goat.rotation.y=lerp_angle(goat.rotation.y,atan2(-diff.x,-diff.z),0.32)
	goat.rotation.x=0.12*cos(hoof)*minf(diff.length()*18,1)
	goat.position=game.goat+UP*absf(sin(hoof))*minf(diff.length()*3.6,0.19)
	paper.visible=game.stage>=game.ASCEND
	_occlusion()
	_animate()
	for i in game.dogs.size():
		var d = game.dogs[i]
		var node = wolves[i]
		node.position = d.node.position
		node.rotation.y = d.heading
		if game.p.distance_to(node.position)<45:
			Lib.play(node,"attack1" if d.mode=="bite" else ("run" if d.v.length()>2 else ("walk" if d.v.length()>0.2 else "idle")))
	_update_props()
	track.update()
	for b in land.crossings:
		b.plank.visible = b.time<3.45-game.hard
		for i in b.cracks.size():
			b.cracks[i].visible = b.time>i*0.56

func sound(what):
	if track: track.play(what)
	if what in ["bell","take"]: Make.sparkle(self,game.p+UP,Color("ffdc55"),0.71)
	if what=="hit": Make.puff(self,game.p+UP,Color("ff5f46"),0.85)
	if what=="pick": Make.puff(self,game.p+Vector3(0.16,1.49,-0.52),Color("beeefe"),0.46)

func _decor():
	var letters = Make.new()
	for j in 2:
		var at: Vector3=land.tops[j]+Vector3(-1.3,2.59,-2.1)
		var color:=Color("ff9921") if (land.tops[j]==land.tarn)==(land.tint==1) else Color("00fcef")
		letters.color = Color("23354b")
		letters.tube("metal",at-UP*2.7,at+UP*1.2,0.108)
		letters.tube("metal",at+UP*0.98,at+UP*1.22,0.42,9,0.15)
		letters.color=color
		letters.tube("glow",at,at+UP*0.96,0.31,9)
		Make.lamp(self,at+UP*0.32,color,8.8,3)
	for i in 284:
		var s:=r.randf_range(1,land.end)
		var x:=r.randf_range(-17,17)
		var p:Vector3 = land.pt(x,s)
		if absf(s-land.timber)<6 or s<8 or p.distance_to(land.den)<5: continue
		var good:=true
		for w in land.walls:
			if s>w.lo-4 and s<w.hi+4: good=false
		for b in land.crossings:
			if s>b.s-0.5 and s<b.s+b.length+0.5: good=false
		for trail in land.paths:
			for k in trail.size()-1:
				if Geometry3D.get_closest_point_to_segment(p,trail[k],trail[k+1]).distance_to(p)<3.5: good=false
		if not good: continue
		var height:=r.randf_range(0.3,1.18)
		var id:="ultimatenature/rock_snow_"+str(r.randi_range(1,7))
		if s<land.walls[1].lo:
			id="ultimatenature/bush_snow_1"
			if i%4==0 and absf(x)>12 and s>12:
				id="ultimatenature/pinetree_snow_3"
				height=5.6
		model(id,p-UP*height*0.3,height,r.randf()*TAU)
	for w in land.walls:
		for way in w.ways:
			for h in way:
				var a:Vector3=h.p
				if h.kind==3:
					for i in 3:
						letters.color=Color("fa7e23")
						letters.box("paint",a+Vector3((i-1)*0.081,-0.144,0.275),Vector3(0.034,0.16,0.11))
				if h.kind==2:
					for i in 4:
						letters.color=Color("67dcfa")
						var stem:=a+Vector3(i*0.108-0.21,-0.22,0.205)
						letters.tube("shiny",stem,stem-UP*r.randf_range(0.32,0.7),0.098,6,0.003)
	add_child(letters.node())
	for a in land.slides:
		var bank:=Node3D.new()
		add_child(bank)
		avalanches.append(bank)
		var m:=Make.new()
		for i in 42:
			var pos:=Vector3(r.randf_range(-3,3),r.randf_range(0,1.85),r.randf_range(-3,3))
			m.color=Color("c8e7fe").lightened(r.randf_range(0,0.7))
			m.ball("stone",pos,r.randf_range(0.47,1.37),0.86,8)
		bank.add_child(m.node())
		Make.burst(bank,Vector3(0,0.96,0),{"once":false,"n":29,"speed":3.6,"fall":2.8,"life":1.1,"size":1.71,"spread":85,"color":Color("e5f5ff"),"glow":false})
		for j in [-1,1]:
			for x in [-12,-4,4,12]:
				var signpost:=Make.new()
				signpost.color=Color("543727")
				signpost.tube("wood",-0.22*UP,UP*1.41,0.048,6)
				signpost.color=Color("ff5b21")
				signpost.cut("paint",UP*1.32,PackedVector2Array([Vector2(-0.41,-0.235),Vector2(0.41,-0.235),Vector2(0,0.48)]),0.05)
				signpost.color=Color("33131a")
				signpost.box("paint",UP*1.45,Vector3(0.068,0.26,0.068))
				signpost.ball("paint",UP*1.196,0.044)
				var sign_node=signpost.node()
				sign_node.position=land.pt(x,a.s+j*3.8)
				add_child(sign_node)
	var bolt:=Make.new()
	bolt.color=Color("d4e1ed")
	bolt.tube("metal",Vector3.FORWARD*0.9,Vector3.BACK*0.2,0.047)
	bolt.color=Color("ff9c0a")
	bolt.ring("metal",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.BACK*0.2),0.124,0.036)
	pin=bolt.node()
	add_child(pin)
	var thread:=Make.new()
	thread.color=Color("ffb429")
	thread.tube("paint",Vector3.ZERO,UP,0.024,8)
	cable=thread.node()
	add_child(cable)

func _camp():
	cairn=Node3D.new()
	cairn.position=land.den
	add_child(cairn)
	var m:=Make.new()
	for j in 3:
		for i in 11:
			var a:=PI*1.04*i/10-PI*0.52
			var p:=Vector3(sin(a)*(2.51-j*0.17)+0.25,0.12+j*0.41,-cos(a)*(2.51-j*0.22)-0.24)
			m.color=Color("d9efff").darkened(r.randf_range(0,0.1))
			m.ball("cloth",p,0.81-j*0.06,0.73,9)
	cairn.add_child(m.node())
	firepit=land.den+Vector3(1.34,0,-0.53)
	wood=model("campfire/bonfire_lowpoly_5bfbb9ff",firepit,0.71)
	flame=Make.fire(self,firepit+0.27*UP,1.05,Color("ff741b"))
	Make.lamp(cairn,Vector3(0,2,0),Color("76a8f8"),5.5,1.4)
	var kettle:=Make.new()
	kettle.color=Color("334052")
	for i in 3:
		var a:=i*TAU/3
		kettle.tube("metal",Vector3(cos(a),0,sin(a))*0.9,UP*1.67,0.036,7)
	kettle.tube("metal",UP*1.73,UP*1.04,0.022)
	kettle.turned("metal",UP*0.79,[[0,0],[0.26,0],[0.33,0.05],[0.33,0.34],[0.39,0.37],[0.28,0.44],[0.11,0.49],[0.08,0.54],[0,0.55]])
	wood.add_child(kettle.node())

func _course():
	var start:Vector3=game.goal_nodes.chute.position
	var post=Forge.flag_pair(3.4,false)
	add_child(post)
	post.position=start
	for g in land.course:
		var pair=Forge.flag_pair(g.w,g.cleft)
		add_child(pair)
		pair.position=g.p
		pair.rotation.x=atan(land.height/land.end)
		for j in [-1,1]:
			var x:float=g.p.x+j*(g.w+0.49)
			var bank:float=land.channel(-g.p.z)
			for i in 4:
				var px:float=x+j*i*2.2
				if absf(px-bank)>10: break
				var p:Vector3=land.sled_at(px,-g.p.z+1.3*float(g.cleft))
				if g.cleft or -g.p.z>land.end*0.69:
					model("ultimatenature/rock_snow_1",p-UP*0.18,r.randf_range(1.1,3.0),r.randf()*TAU)
				else:
					model("ultimatenature/pinetree_snow_3",p-UP*0.12,r.randf_range(4.5,7.5),r.randf()*TAU)
	for s in range(13,land.end-10,5):
		for j in [-1,1]:
			var p:Vector3=land.sled_at(land.channel(s)+10*j,s)
			model("ultimatenature/pinetree_snow_4" if s<land.end*0.58 else "ultimatenature/rock_snow_4",p-UP*0.82,r.randf_range(4.1,8.5),r.randf()*TAU)
	litter=Forge.sled()
	add_child(litter)
	var rope:=Make.new()
	rope.color=Color("ffa333")
	for j in [-1.0,1.0]:
		rope.tube("cloth",Vector3(j*0.18,0.86,0.17),Vector3(j*0.37,0.38,0.82),0.028,6)
	drag=rope.node()
	game.body.add_child(drag)
	shadow=MeshInstance3D.new()
	shadow.mesh=PlaneMesh.new()
	shadow.mesh.size=Vector2(1.37,1.22)
	var mat:=ShaderMaterial.new()
	mat.shader=Shader.new()
	mat.shader.code="shader_type spatial; render_mode unshaded,depth_draw_never,cull_disabled; void fragment(){ ALBEDO=vec3(0.004,0.019,0.052); ALPHA=pow(clamp(1.0-length(UV-0.5)*2.0,0.,1.),1.6)*0.59; }"
	shadow.material_override=mat
	shadow.cast_shadow=0
	add_child(shadow)

func _snow():
	snow=GPUParticles3D.new()
	var mat:=ParticleProcessMaterial.new()
	mat.emission_shape=ParticleProcessMaterial.EMISSION_SHAPE_BOX
	mat.emission_box_extents=Vector3(14,7,14)
	mat.gravity=Vector3(0,-0.62,0)
	mat.direction=Vector3(0.15,-1,0)
	mat.spread=32
	mat.initial_velocity_min=1.5
	mat.initial_velocity_max=2.93
	mat.scale_min=0.25
	mat.scale_max=1.3
	snow.process_material=mat
	snow.lifetime=4.2
	snow.amount=1320+int(land.storm*1680)
	snow.visibility_aabb=AABB(Vector3(-32,-22,-32),Vector3(64,44,64))
	var q:=QuadMesh.new()
	q.size=Vector2(0.026,0.026)
	var material:=StandardMaterial3D.new()
	material.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
	material.billboard_mode=BaseMaterial3D.BILLBOARD_ENABLED
	material.albedo_color=Color("f4faff")
	q.material=material
	snow.draw_pass_1=q
	snow.cast_shadow=0
	snow.position=game.p+UP*6
	snow.preprocess=2
	add_child(snow)

func _update_props():
	snow.position=game.p+UP*6
	snow.process_material.gravity=Vector3(0.21+game.wind*1.72,-0.62,0.3)
	for i in avalanches.size():
		var q:Vector3 = game.goal_nodes["avalanche "+str(i)].position
		avalanches[i].visible = absf(q.x)<21
		avalanches[i].position = q
		avalanches[i].rotation.z=0.16*sin(game.time*9)
	wood.visible=game.stage>=game.FIRE or (game.stage==game.ASCEND and game.wall>=land.camp)
	cairn.visible=wood.visible or game.stage==game.LAY
	flame.visible=wood.visible and game.stage!=game.FIRE
	cable.visible=game.swing
	pin.visible=game.swing
	if game.swing:
		pin.position=game.anchored+UP*0.84
		var a:Vector3=game.p+UP*0.92+Vector3.BACK*0.3
		var d:Vector3=pin.position+Vector3.BACK*0.21-a
		if d.length()>0.0001:
			cable.transform=Transform3D(Basis(Quaternion(UP,d.normalized())).scaled_local(Vector3(1,d.length(),1)),a)
	drag.visible=game.stage in [game.LAUNCH,game.HOME,game.WON]
	litter.visible=game.stage>=game.LAUNCH
	if litter.visible:
		litter.rotation=Vector3(-atan(land.height/land.end) if game.stage==game.RIDE else 0.0,game.face,0)
		litter.position=game.p if game.stage==game.RIDE else game.p+Basis(UP,game.face).z*3.18
		wanderer.position=litter.position+litter.basis*Vector3(0,0.31,-1.12)
		wanderer.rotation=litter.rotation
	else: wanderer.position=game.goal_nodes.Tarn.position
	Lib.play(wanderer,"sit" if game.stage>game.SEARCH else "sleep")

func _occlusion():
	var cam:Vector3=game.eye.position
	var goal:Vector3=game.p+UP*1.1
	if game.time<next_look: return
	next_look=game.time+0.031
	if around.distance_squared_to(goal)>25:
		around=goal
		nearby.clear()
		for o in obscurers:
			if around.distance_squared_to(o[1])<484: nearby.append(o)
			elif o[4]:
				o[0].visible=true
				o[4]=false
	for o in nearby:
		var a:Vector3=o[1]
		var q:=Geometry3D.get_closest_point_to_segment(Vector3(a.x,cam.y,a.z),cam,goal)
		var hide:bool=Vector2(a.x-q.x,a.z-q.z).length()<o[2] and q.y>a.y-0.5 and q.y<a.y+o[3]+0.35 and (goal-cam).normalized().dot(a+UP*1.7-goal)<minf(o[2]*0.7,1.5)
		if hide!=o[4]:
			o[0].visible=not hide
			o[4]=hide
	for pole in windflags:
		if absf(pole.position.z-cam.z)>12: continue
		var near:Vector3=pole.position+UP*1.78+Vector3.RIGHT*0.22
		var cover:=near.distance_to(Geometry3D.get_closest_point_to_segment(near,cam,goal))<1.12
		pole.visible=not cover
		pole.rotation.y=0.23*sin(2.9*game.time+pole.position.z)+game.wind*0.23

func _animate():
	for c in glazes:
		if c[1].tested and not c[0].get_meta("clear",false):
			c[0].set_meta("clear",true)
			c[0].albedo_color=Color("ee7835") if c[1].kind==3 else Color("85b5bb")
			c[0].emission=Color("113854")
			Make.sparkle(self,c[1].p,Color("6debfb"),0.55)
	var s:float=-game.p.z
	var slope:float=land.ground(s+0.45)-land.ground(s-0.45)
	shadow.visible=game.path<0 and game.stage!=game.RIDE
	shadow.position=land.pt(game.p.x,s)+UP*0.053
	shadow.rotation.x=atan(slope/0.9)
	var steps:=floori(game.walked/0.87)
	if steps!=boot:
		boot=steps
		if game.stage==game.RIDE:
			if boot%3==0: Make.puff(self,game.p+game.body.basis.z*0.36,Color("c2e3fb"),0.45)
		elif game.path<0 and game.leap<=0 and boot%2==0:
			Make.puff(self,game.p+UP*0.09,Color("ceeaff"),0.28)

func _fissures(bridge):
	bridge.cracks = []
	for i in 4:
		var mark := Make.new()
		mark.color=Color("277099")
		var base:float=bridge.s+bridge.length*(0.15+0.22*i)
		var a:Vector3=land.pt(bridge.x-bridge.w,base)+UP*0.009
		for j in range(1,9):
			var to:Vector3=land.pt(bridge.x+bridge.w*(j/4.0-1),base+0.25*sin(j*7.67+i*2))+0.011*UP
			mark.tube("stone",a,to,0.026,4)
			if j%3==0:
				var tip:Vector3=land.pt(to.x+0.26,-to.z+0.48)+0.012*UP
				mark.tube("stone",to,tip,0.018,4,0.005)
			a=to
		var cracks=mark.node()
		bridge.plank.add_child(cracks)
		bridge.cracks.append(cracks)
