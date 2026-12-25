extends Node3D

const Make = preload("res://kit/items_make.gd")
const Marks = preload("res://kit/marks.gd")
const Score = preload("res://play/giant_tamer/score.gd")
const U := Vector3.UP
const O := Vector3.ZERO
const Ink := Color("282038")
const Red := Color("ca3529")
const Deep := Color("742033")
const Gold := Color("ffbf49")
const Rice := Color("ffe6af")
const Jade := Color("2ad5c2")
const Grain := "planks/japanese_cedar_planks_diff_toon"
const Stone := "stone_tiles/sandstone_cracks_diff_toon"
const Mat := "straw_mat/tatami_mat_borderless_diff_toon"
const Zenith := ["51b2cb","347fbb","598dba","405991","60295b","9869af","6aaf9d","4461a1","442552"]
const Fog := ["ffce99","ffe9b7","ffc187","bfeaff","ff8c57","ffbab1","fff4b3","ffa787","ff9376"]
const Cloth := ["cf4232","216783","ae512c","517aab","81263a","cc5281","438765","2a537e","af2946"]
const Ring := ["f1aa6c","eef0cc","ffb66a","99ebff","e47960","f1d6aa","d6d28d","cec4e0","ffba85"]
var g
var bells
var silhouette := ShaderMaterial.new()
var b
var r := RandomNumberGenerator.new()
var field
var hills
var k := 0
var rad := 10.0
var hero
var hare
var giant
var half
var bell
var pointer
var hud
var shade
var footprint
var sun := DirectionalLight3D.new()
var world := WorldEnvironment.new()
var danger
var wave
var echo
var tail
var gusts := []
var last := ""
var shake := 0.0
var masks := []
var surfaces := {}
var inlay = preload("res://play/giant_tamer/inlay.gd").new()
var core
var host
var burst
var bell_ring
var guide_ring
var edge_tints := []
var after_step := ""
var view_blockers := []

func init(game):
	g = game
	if AudioServer.get_driver_name()!="Dummy":
		bells = preload("res://play/giant_tamer/bells.gd").new()
		add_child(bells)
	add_child(world)
	add_child(sun)
	sun.light_energy = 1.94
	sun.shadow_enabled = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.directional_shadow_max_distance = 53
	sun.shadow_normal_bias = 1.6
	sun.shadow_bias = .035
	sun.light_angular_distance = .8
	sun.light_color = Color("fff0dd")
	sun.rotation_degrees = Vector3(-48,-36,0)
	hero = model(g.player,"ultimate_animated_characters/kimono_female",1.75)
	silhouette.shader = Shader.new()
	silhouette.shader.code = "
shader_type spatial;
render_mode unshaded,depth_draw_never,depth_test_disabled,shadows_disabled;
uniform sampler2D depth_tex : hint_depth_texture, repeat_disable, filter_nearest;
uniform float flash;
void fragment(){
	float z=textureLod(depth_tex,SCREEN_UV,0.).r;
	float scene=1./(z*INV_PROJECTION_MATRIX[2].w+INV_PROJECTION_MATRIX[3].w);
	float hidden=smoothstep(.77,.96,-VERTEX.z-scene);
	float rim=pow(1.-abs(dot(NORMAL,VIEW)),2.);
	ALBEDO=mix(vec3(.06,.88,.73)+.94*rim,vec3(1.,.79,.55),flash);
	ALPHA=max((.64+rim*.32)*hidden,flash);
}"
	for m in hero.find_children("*","MeshInstance3D",true,false):
		m.material_overlay = silhouette
	for bones in hero.find_children("*","Skeleton3D",true,false):
		var grip = preload("res://play/giant_tamer/grip.gd").new()
		grip.game = game
		bones.add_child(grip)
	var sash := Make.new()
	sash.color = Deep
	sash.turned("cloth",Vector3(0,.72,0),[[.196,-.06],[.22,-.04],[.225,.05],[.184,.08]],14)
	for i in [-1,1]:
		sash.color = Red
		sash.box("cloth",Transform3D(Basis(Vector3.BACK,i*.3),Vector3(.073*i,.642,.233)),Vector3(.093,.25,.04))
	sash.color = Gold
	sash.cut("gold",Vector3(0,.731,.262),Make.star(.086,.77,10),.045)
	attach(hero,sash.node(),"Abdomen",O)
	var layer := CanvasLayer.new()
	add_child(layer)
	hud = Score.new()
	hud.g = g
	layer.add_child(hud)

func attach(who,thing,slot: String,at: Vector3):
	for skeleton in who.find_children("*","Skeleton3D",true,false):
		var index: int = skeleton.find_bone(slot)
		if index<0: continue
		var bone := BoneAttachment3D.new()
		skeleton.add_child(bone)
		bone.bone_idx = index
		bone.add_child(thing)
		var bind: Transform3D = skeleton.global_transform*skeleton.get_bone_global_rest(index)
		thing.transform = bind.affine_inverse()*who.global_transform*Transform3D(Basis.IDENTITY,at)
		return
	put(who,thing,at)

func model(parent,id: String,h: float,at := O,rot := 0.0):
	var a := Lib.make(id,h)
	if id in [g.Models[0],g.Models[8]]:
		for child in a.find_children("*","MeshInstance3D",true,false):
			if child.name in ["Trident","Orc_Weapon"]: child.hide()
	parent.add_child(a)
	a.position = at
	a.rotation.y = rot
	return a

func put(parent,a,at := O,rot := 0.0):
	parent.add_child(a)
	a.position = at
	a.rotation.y = rot
	return a

func surface(id: String,scale_: float,tint := Color.WHITE) -> Material:
	var key := id+str(scale_)+str(tint)
	if not surfaces.has(key):
		var m := Lib.surface(id,null,scale_).duplicate()
		m.albedo_color = tint
		surfaces[key] = m
	return surfaces[key]

func mesh(parent,shape: Mesh,at := O,mat: Material = null):
	var n := MeshInstance3D.new()
	n.mesh = shape
	n.material_override = mat
	return put(parent,n,at)

func surface_box(parent,at: Vector3,size: Vector3,id: String,tint: Color):
	var bm := BoxMesh.new()
	bm.size = size
	return mesh(parent,bm,at,surface(id,3.6,tint))

func surface_disc(parent,at: Vector3,wide: float,high: float,id: String,tint: Color):
	var cyl := CylinderMesh.new()
	cyl.radial_segments = 64
	cyl.top_radius = wide
	cyl.bottom_radius = wide
	cyl.height = high
	return mesh(parent,cyl,at-U*high*.5,surface(id,5.0,tint))

func band(m,y: float,size: float,thick: float,col: Color,mat := "paint"):
	m.color = col
	m.turned(mat,O,[[size,y-.015],[size,y],[size-thick,y],[size-thick,y-.015]],64)

func halo(parent,wide: float,tint: Color):
	var m := Make.new()
	band(m,.038,wide,.08,tint,"glow")
	band(m,.039,wide-.14,.028,tint,"glow")
	return put(parent,m.node())

func begin():
	field = g.arena
	k = g.kind
	rad = g.radius
	r.seed = g.plan.seed
	hills = put(field,Node3D.new())
	gusts.clear()
	view_blockers.clear()
	edge_tints.clear()
	var env := Environment.new()
	env.background_mode = Environment.BG_SKY
	var sky := Sky.new()
	var sm := ProceduralSkyMaterial.new()
	sm.sky_top_color = Color(Zenith[k])
	sm.sky_horizon_color = Color(Fog[k])
	sm.ground_horizon_color = Color(Fog[k])
	sm.ground_bottom_color = Color(Zenith[k])
	sm.sky_curve = .28
	sm.sun_angle_max = 0
	sky.sky_material = sm
	env.sky = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("fff0ff") if k not in [4,8] else Color("eac2fa")
	env.ambient_light_energy = .50
	env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	env.fog_enabled = true
	env.fog_light_color = Color(Fog[k])
	env.fog_sky_affect = .05
	env.fog_mode = Environment.FOG_MODE_DEPTH
	env.fog_depth_begin = 9
	env.fog_depth_end = 112
	env.fog_density = .95
	env.fog_depth_curve = 1.16
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.0
	env.tonemap_white = 3.0
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.04
	env.adjustment_contrast = 1.05
	world.environment = env

func terrace(base,wide: float):
	var base_mat = surface_disc(base,U*.6,wide,.73,Stone,Color.WHITE)
	var tone := Color("9f8773") if k in [0,2,4,8] else Color("8494a2") if k in [3,7] else Color("9f9c70")
	base_mat.material_override = inlay.make(base_mat.material_override,wide,tone,Ink,9)
	var m := Make.new()
	m.color = Ink
	m.turned("stone",O,[[wide-.65,-18],[wide-.65,-.62],[wide,-.12]],24,true)
	band(m,.615,wide-.08,.19,Deep)
	band(m,.619,wide-.32,.055,Gold)
	for i in 20:
		m.base = Transform3D(Basis(U,i*TAU/20),O)
		m.color = Red
		m.box("wood",Vector3(0,-.47,wide-.43),Vector3(.36,1.4,.45))
		m.color = Gold
		m.box("gold",Vector3(0,-.2,wide-.43),Vector3(.44,.14,.5))
	put(base,m.node())

func bridge(base,w: float,length: float,bar: int):
	var m := Make.new()
	surface_box(base,O,Vector3(w,.44,length),Grain,Color("c1bfaa"))
	for i in ceili(length/.58):
		m.color = Color("663f41")
		m.box("wood",Vector3(0,.219,-length*.5+i*.58),Vector3(w,.012,.023))
	for side in [-1,1]:
		m.color = Red
		m.box("wood",Vector3(side*(w*.5-.13),.22,0),Vector3(.22,.07,length))
		m.color = Gold
		m.box("paint",Vector3(side*(w*.5-.32),.232,0),Vector3(.047,.015,length))
		for a in [-1,1]:
			m.color = Ink
			var p := Vector3(side*w*.5,.34,a*length*.39)
			m.box("wood",p,Vector3(.28,1.04,.28))
			m.color = Gold
			m.ball("gold",p+U*.55,.17)
		m.color = Deep
		m.box("wood",Vector3(side*w*.5,.68,0),Vector3(.14,.19,length*.8))
	if bar:
		var y := .64 if bar==1 else 2.24
		for side in [-1,1]:
			m.color = Deep
			var top := (1.42 if bar==1 else 3.45)
			var post := Vector3(side*w*.5,top*.5,0)
			m.box("wood",post,Vector3(.27,top,.28))
			m.color = Gold
			m.box("gold",post*Vector3(1,2,1),Vector3(.34,.14,.34))
		m.color = Red
		m.box("wood",U*y,Vector3(w+.22,.82 if bar==1 else 1.86,.51))
		for i in [-1,1]:
			m.color = Ink
			m.box("wood",U*(y+i*(.38 if bar==1 else .91)),Vector3(w+.41,.14,.62))
			m.color = Gold
			m.box("paint",U*(y+i*(.28 if bar==1 else .81)),Vector3(w+.35,.05,.61))
		for j in range(-1,2):
			m.color = Rice
			var at := Vector3(j*w*.3,y,.29)
			for s in [-1,1]:
				m.tube("glow",at+Vector3(.27*s,-.13 if bar==1 else .19,0),at+U*(.14 if bar==1 else -.15),.065,6)
	var frame = put(base,m.node())
	if bar: view_blockers.append([base,frame,2.54])

func floor_disc(wide: float):
	var ground: String = [Stone,Grain,"cracked ground","snow","rocky ground",Mat,Mat,Grain,Stone][k]
	var board = surface_disc(field,O,wide,1.1,ground,Color.WHITE)
	var tone := Color(["e6b878","b07d51","c78b5b","a1cbe6","b56950","e6b97d","baba75","af9572","d98446"][k])
	board.material_override = inlay.make(board.material_override,wide,tone,Color(Cloth[k]),k)
	var m := Make.new()
	band(m,.014,wide-.06,.12,Gold)
	band(m,.018,wide-.2,.72,Color(Cloth[k]))
	band(m,.021,wide-.94,.054,Rice)
	band(m,.022,wide-1.12,.07,Deep)
	band(m,.019,3.65,.16,Color(Cloth[k]))
	band(m,.023,3.44,.043,Rice)
	band(m,.026,1.74,.12,Color(Cloth[k]))
	for j in 48:
		m.base = Transform3D(Basis(U,j*TAU/48),O)
		var p := Vector3(0,.023,wide-.56)
		m.color = Rice if j%3==0 else Gold
		m.box("paint",Transform3D(Basis(U,PI*.25),p),Vector3(.29,.012,.29) if j%3==0 else Vector3(.14,.012,.14))
		if j%3==0:
			m.color = Color(Cloth[k])
			m.box("paint",Vector3(0,.016,2.32),Vector3(.18,.016,.75))
	put(field,m.node())

func plate(parent,pts: PackedVector3Array,i: int):
	var v := SurfaceTool.new()
	v.begin(Mesh.PRIMITIVE_TRIANGLES)
	for tri in [[1,5,3],[3,5,7],[0,1,3],[0,3,2],[3,7,6],[3,6,2],[6,7,5],[6,5,4]]:
		for j in tri: v.add_vertex(pts[j])
	v.generate_normals()
	var material := surface("snow" if k==3 else Stone,4,Color(Ring[k]).lerp(Color("8fb8c7"),.34)).duplicate()
	material.cull_mode = BaseMaterial3D.CULL_DISABLED
	mesh(parent,v.commit(),O,material)
	edge_tints.append([material,material.albedo_color])
	var m := Make.new()
	m.color = Color("628fa3") if k==3 else Deep
	var corner := pts[1].lerp(pts[5],.55)
	var joint := pts[1].lerp(pts[7],.39)
	m.tube("paint",corner,joint,.029,4)
	m.tube("paint",joint,pts[3].lerp(pts[7],.38),.024,4)
	m.tube("paint",joint,pts[3].lerp(pts[7],.81),.014,4)
	m.tube("paint",pts[1],pts[3],.035,5)
	m.color = Gold
	m.tube("gold",pts[3],pts[7],.07,6)
	put(parent,m.node())

func finish_stage():
	hare = model(g.guide,"sushirestaurantkit/rabbit",1.85,O,PI)
	model(g.stamp,"drum/djembe_african_instrument_c05369ad",1.03)
	bell = model(g.bell,"holiday_bits/bell",.9)
	guide_ring = halo(g.stamp,.92,Gold)
	bell_ring = halo(g.bell,.86,Gold)
	for loc in g.hazards+g.danger:
		var m := Make.new()
		for z in [1.25,1.06,.78,.42]: band(m,.044,z,.085,Ink)
		var vent = put(loc,m.node())
		var fire := Make.new()
		fire.color = Color("ff4817")
		for i in 9:
			fire.turned("glow",Vector3.BACK.rotated(U,i*2.4)*sqrt(i)*.31,[[.31,0],[.18,.64],[.02,1.0+r.randf()*.75]],6)
		gusts.append([loc,put(loc,fire.node()),halo(loc,1.28,Red)])
	shade = halo(field,.57,Jade)
	new_giant()
	landscape()

var terrain
func landscape():
	terrain = preload("res://play/giant_tamer/world.gd").new(self)

func new_giant():
	if is_instance_valid(echo): echo.free()
	if is_instance_valid(wave): wave.free()
	if is_instance_valid(danger): danger.free()
	b = g.bout
	giant = model(b.boss,g.Models[b.kind],b.height)
	if b.kind==5: half = model(b.twin,g.Models[b.kind],b.height)
	if b.kind==4: model(b.rock,"resource_bits/stone_chunks_small",.88)
	last = ""
	masks.clear()
	tail = null
	if b.kind==1:
		var m := Make.new()
		m.color = Color("e14986")
		m.tube("paint",U*1.23,Vector3(0,.88,1.94),.58,10,.26)
		m.color = Gold
		m.ball("gold",Vector3(0,.88,2.03),.36)
		tail = put(b.boss,m.node())
	if b.kind==2:
		var m := Make.new()
		for j in 11:
			m.color = Red if j%2 else Color("8e3434")
			m.box("wood",Vector3((j-5)*.57,1.35,0),Vector3(.54,2.7,.53))
		for s in [-1,1]:
			m.color = Ink
			m.box("wood",Vector3(s*3,1.57,0),Vector3(.4,3.14,.96))
			m.color = Gold
			m.box("gold",Vector3(s*3,2.87,0),Vector3(.49,.24,1.04))
			m.color = Deep
			m.box("wood",Vector3(0,1.42+s*1.16,0),Vector3(6.46,.26,.7))
		m.color = Gold
		m.cut("paint",Vector3(0,1.4,0),Make.star(1,.61,10),.64)
		m.color = Red
		m.cut("paint",Vector3(0,1.4,0),Make.circle(.55),.69)
		view_blockers.append([b.goal,put(b.goal,m.node()),3.15])
		b.goal.rotation.y = atan2(b.goal.position.x,b.goal.position.z)
	if b.kind==1:
		var m := Make.new()
		m.color = Ink
		m.turned("wood",O,[[1.03,0],[.93,.43],[.65,.52],[.65,3.21],[.9,3.34],[.78,3.54],[0,3.54]],12)
		m.color = Gold
		m.turned("gold",O,[[.78,.39],[.75,.69],[.74,3.14],[.8,3.21]],12)
		for i in 4:
			m.base = Transform3D(Basis(U,i*PI*.5),O)
			m.color = Deep
			m.cut("paint",Vector3(0,2,.69),Make.circle(.51,16),.16)
			m.color = Rice
			m.cut("glow",Vector3(0,2,.77),Make.star(.4,.64,8),.08)
		m.ball("glow",U*3.86,.52)
		view_blockers.append([b.goal,put(b.goal,m.node()),1.2])
		halo(b.goal,1.25,Gold)
	if b.kind==6:
		surface_disc(b.goal,U*.11,1.94,.11,Mat,Rice)
		var m := Make.new()
		m.color = Gold
		m.turned("cloth",O,[[1.84,.1],[1.95,.21],[1.8,.35],[1.54,.2],[1.4,.1]],48)
		m.color = Color("b12d42")
		m.ball("cloth",Vector3(0,.3,-.74),.82,.32)
		put(b.goal,m.node())
	if b.goal.visible: halo(b.goal,2.0 if b.kind==6 else 1.62,Gold)
	footprint = halo(b.boss,1.5,Red)
	pointer = halo(b.boss,.56,Jade)
	pointer.position.z = 2 if b.kind==1 else 1.38
	echo = halo(b.rock.get_parent(),1.58,Red)
	wave = halo(b.rock.get_parent(),1.0,Gold)
	if k==8: dawn()
	if b.kind in [0,8]:
		var knot := Make.new()
		knot.color = Gold
		knot.turned("cloth",O,[[.6,1.13],[.77,1.23],[.81,1.39],[.69,1.48]],24)
		knot.color = Rice
		knot.ball("glow",Vector3(0,1.31,.79),.24,.62)
		attach(giant,knot.node(),"Hips",Vector3(0,0,.06))
	if b.kind==3:
		var fur := Make.new()
		for i in 21:
			var y := 1.86+.39*(i/4)
			var x := (i%4-1.5)*.39+.09*sin(i*74.)
			fur.color = Color("bfd5ea") if i%2 else Color("ebe7ff")
			fur.turned("cloth",Vector3(x,y,1.03-.26*x*x+.09*sin(i)),[[.012,-.52],[.32,.17],[.22,.44],[0,.51]],7,true)
		attach(giant,fur.node(),"Torso",O)
	if b.part>0: impact(b.boss.position+U*1.4)
	danger = null

func dust(at: Vector3):
	Marks.burst(field,at,"dust",.64)

func impact(at: Vector3,hurt := false):
	if bells: bells.strike("thump",.55 if hurt else .86,-4)
	if not hurt: Marks.flash(giant)
	Marks.burst(field,at,"sparks",1.7,Red if hurt else Gold)
	Marks.burst(field,at,"stars",1.55)
	Marks.wave(field,at,3.1,.4,Gold,.17)
	shake = .23

func tick(dt: float):
	terrain.tick()
	silhouette.set_shader_parameter("flash",clampf((g.immunity-1.19)*7,0,.75))
	if bells: bells.tick(g,dt)
	hud.queue_redraw()
	var v: Vector3 = g.player.velocity
	var h: float = g.flat(v).length()
	var act := "idle"
	var rate := 1.0
	if not g.grounded: act = "jump" if v.y>0 else "fall"
	elif g.low: act = "slide"
	elif h>.3:
		act = "sprint" if h>4.5 else "run" if h>2.3 else "walk"
		rate = clampf(h/(3.7 if h>4.5 else 2.1 if h>2.3 else 1.2),.7,1.67)
	if b.mode=="spin" or (g.phase=="carry" or b.loaded()) and h<.52: act = "carry"
	if g.posing>0: act = g.gesture
	if g.phase=="win": act = "cheer"
	if b.mode=="climb": act = "climb"
	if g.phase=="lost": act = "die"
	
	if g.low and g.slide<=.15:
		hero.scale.y = 1
		hero.rotation.x = lerp_angle(hero.rotation.x,-1.19,dt*19)
		hero.position = hero.position.lerp(Vector3(0,.065,.85),dt*18)
		act = "walk" if h>.15 else "idle"
		rate = 1.58
	else:
		hero.rotation.x = lerp_angle(hero.rotation.x,0,dt*22)
		hero.position = hero.position.lerp(O,dt*19)
	Lib.play(hero,act,.11,rate)
	Lib.play(hare,"wave")
	var move: String = b.anim
	if b.mode=="climb": move = "idle"
	if g.phase in ["down","bell","carry","offering","win"]: move = "die"
	if b.kind==2 and b.mode=="finish": move = "hit"
	if b.kind==6 and b.mode in ["finish","bear","sleep"]: move = "sleep"
	Lib.play(giant,move,.13)
	if is_instance_valid(tail): tail.visible = b.mode!="finish" and g.phase!="down"
	if b.twin.visible:
		Lib.play(half,"run")
		b.twin.rotation.y = atan2(b.twin.position.z,-b.twin.position.x)
	if b.mode=="split": giant.rotation.y = atan2(b.boss.position.z,-b.boss.position.x)-b.boss.rotation.y
	else: giant.rotation.y = 0
	giant.rotation.z = b.roll
	giant.position.x = sin(b.roll)*b.height*.42
	giant.position.y = (1-cos(b.roll))*b.height*.28
	giant.scale = Vector3.ONE*(.62 if b.mode=="bear" else 1.0)
	if b.mode=="bear": giant.position.y -= .37
	if b.mode=="awake": giant.scale = Vector3.ONE*minf(1,.62+b.t*2)
	if b.mode=="finish" and b.kind==6: giant.position.y = .12
	if b.kind==2 and b.mode in ["flip","finish"]:
		giant.position.y = .0
	if b.mode=="lift": giant.position.y -= .28
	if b.mode=="climb":
		giant.rotation.z *= .4
		giant.position.x *= .42
	giant.visible = g.phase not in ["bell","carry","offering","win"]
	if g.phase in ["bell","carry","offering"]: b.boss.hide()
	bell_ring.visible = g.phase=="bell"
	guide_ring.visible = g.phase!="fight"
	for i in edge_tints.size():
		if g.broke[i]>=0:
			edge_tints[i][0].albedo_color = edge_tints[i][1].lerp(Color("ff4228"),.6+.36*cos(g.age*25))
	for item in view_blockers:
		if not is_instance_valid(item[0]): continue
		var far: float = Geometry3D.get_closest_point_to_segment(item[0].global_position+U*1.54,g.cam.position,g.player.position+U*1.3).distance_to(item[0].global_position+U*1.54)
		var near: bool = (item[0].global_position-g.player.position).dot(g.cam.position-g.player.position)>.3
		item[1].transparency = .8 if near and far<item[2] else 0
	shade.position = g.player.position
	if g.player.position.y>0 and g.player.position.z<rad: shade.position.y = 0
	footprint.visible = b.boss.position.y<.5 and g.phase=="fight"
	if b.mode=="spin" and fmod(g.age,.18)<dt:
		Marks.burst(field,b.boss.position+U*.86,"sparks",.54,Gold)
	if b.mode=="rush" and fmod(g.age,.12)<dt: dust(b.boss.position)
	if b.mode=="climb" and b.shake_at()>1.42 and fmod(g.age,.24)<dt:
		Marks.burst(field,b.boss.position+U*3,"dust",1.4)
	if g.slide>.1 and fmod(g.age,.11)<dt: dust(g.player.position)
	pointer.visible = b.mode in ["hunt","lash","rest"]
	if b.warn!=last:
		if is_instance_valid(danger): danger.queue_free()
		last = b.warn
		if last:
			danger = Marks.ground(field,{"drop":"circle","sweep":"cone","lane":"lane"}[last],b.mark,0,b.reach,3.1 if last=="lane" else 184.0)
	if last:
		danger.position = b.mark
		danger.rotation.y = b.boss.rotation.y
		danger.fill = b.fill
		if last=="lane":
			danger.mesh.scale.z = b.reach
			danger.mesh.position.z = -b.reach*.5
	wave.visible = b.wave>.1
	if wave.visible:
		wave.position = b.boss.position
		wave.scale = Vector3(b.wave,1,b.wave)
	echo.visible = b.echo_time>=0
	echo.position = b.echo
	if k==8: tick_dawn()
	if b.mode!=after_step:
		after_step = b.mode
		if b.mode=="dizzy": Marks.dizzy(b.boss,b.height,3.2,.74)
		if b.mode in ["lift","rock","spin","bear","half","climb"]: Marks.burst(field,g.player.position+U,"sparks",1.12,Jade)
		if b.mode=="sleep": Marks.say(b.boss,"z Z",2.1,Rice,1.9)
	for i in gusts.size():
		var f: float = g.vent(i if i<2 else i-2)
		gusts[i][1].scale.y = .025 if f<.73 else .93+.1*sin(g.age*31)
		gusts[i][2].visible = f>.46
	if k==1: hills.rotation.z = sin(g.age*2.1)*.115
	if shake>0:
		shake -= dt
		g.cam.position.y += sin(g.age*85)*shake*.6

func orb(ball,i):
	var m := Make.new()
	m.color = [Red,Jade,Deep][i]
	m.ball("shiny",O,.357)
	for j in 3:
		m.base = Transform3D(Basis(Vector3.RIGHT,PI*.5)*Basis(Vector3.FORWARD,j*PI/3),O)
		m.color = Gold
		m.turned("gold",O,[[.352,-.06],[.366,-.035],[.366,.035],[.352,.06]])
	m.color = Rice
	m.ball("glow",U*.35,.074)
	put(ball,m.node())
func dawn():
	core = put(b.boss,Node3D.new())
	var ring := Make.new()
	ring.color = Color("ff8537")
	ring.cut("glow",O,Make.star(3.25,.57,19),.11)
	ring.color = Deep
	ring.cut("paint",O,Make.circle(2.28,44),.16)
	ring.color = Color("ffaf35")
	ring.cut("glow",O,Make.circle(2.15,44),.22)
	ring.color = Color("ff7333")
	ring.cut("paint",O,Make.circle(1.81,40),.27)
	burst = put(core,ring.node(),Vector3(0,3.22,2.2))
	burst.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	host = model(core,g.Models[8],5.35)
	host.rotation.y = 0
	for i in 4:
		var which: int = g.order[i]
		var stamp = put(core,Node3D.new())
		var m := Make.new()
		m.color = Gold
		m.cut("gold",O,Make.star(.83,.87,12),.13)
		m.color = Color(Cloth[which])
		m.cut("paint",O,Make.circle(.69,24),.18)
		put(stamp,m.node())
		var carving = model(stamp,g.Models[which],1.17,Vector3(0,-.58,.21),PI)
		carving.scale.z = .48
		masks.append(stamp)

func tick_dawn():
	var ritual: bool = g.phase in ["rise","road","guide","entry"]
	var t: float = g.elapsed if g.phase=="rise" else (0.0 if ritual else 2.31)
	var f := smoothstep(.06,1.27,t)
	var dim := smoothstep(1.76,2.31,t)
	var final: bool = b.kind==8
	core.visible = g.phase not in ["win","down"]
	if ritual: core.global_position = O
	else: core.position = O
	core.rotation.y = PI+g.yaw-b.boss.rotation.y
	host.visible = ritual and t<2.27 and f>.03
	host.scale = Vector3.ONE*maxf(.01,f*(1.0-dim))
	burst.visible = f>.1 and (final or ritual)
	burst.scale = Vector3.ONE*maxf(.01,f*(1 if final else 1-dim))
	burst.rotation.z = g.age*.56
	Lib.play(host,"cast" if t<1.65 else "heavy")
	giant.visible = not ritual and g.phase!="win"
	if ritual:
		b.goal.hide()
	else:
		b.goal.visible = b.kind in [0,1,2,6]
	if final and not ritual:
		burst.scale *= .72
		burst.visible = b.mode in ["idle","jump"]
	for i in masks.size():
		var n = masks[i]
		n.visible = ritual or (i>=b.part and not final)
		var spin: float = i*PI*.5+g.age*.33+f*TAU
		var circle := Vector3(sin(spin),0,cos(spin))*3.85+U*.85
		var pos := Vector3((i%2*2-1)*2.65,2.45+(i/2)*1.9,-.58)
		n.position = circle.lerp(pos,f)
		n.rotation.y = PI+.25*sin(spin)
		if not ritual:
			n.position = Vector3((i%2*2-1)*(1.45+i*.21),b.height*.59+(i/2)*1.18+sin(spin)*.23,.6)
			n.scale = Vector3.ONE*.72
		if final and ritual: n.scale = Vector3.ONE*maxf(.02,1-dim)
	if g.phase=="win" and fmod(g.elapsed,.34)<.017:
		Marks.burst(field,g.player.position+U*1.3+Vector3.RIGHT*sin(g.elapsed*15)*2,"stars",1.5)

