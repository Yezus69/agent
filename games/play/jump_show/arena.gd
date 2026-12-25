extends Node3D

const Make = preload("res://kit/items_make.gd")
const INK := Color("272348")
const MILK := Color("fff4df")
const SUN := Color("ffbe1e")
const MELON := Color("ff335e")
const SEA := Color("18cdd9")
var crowd := ShaderMaterial.new()
var rng := RandomNumberGenerator.new()
var sky: ProceduralSkyMaterial
var env := Environment.new()
var booths := []
var props := []
var sun := DirectionalLight3D.new()
var wheel: Node3D
var blimps := []
var shore: MeshInstance3D
var mascot: Node3D
var mast: Vector3

func _ready():
	rng.seed = 885
	var world := WorldEnvironment.new()
	add_child(world)
	world.environment = env
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	sky = ProceduralSkyMaterial.new()
	env.sky.sky_material = sky
	sky.sky_curve = 0.28
	sky.sun_angle_max = 5
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_sky_contribution = 0.0
	env.fog_enabled = true
	env.fog_sky_affect = 0.06
	env.fog_light_energy = 0.88
	add_child(sun)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 42
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.shadow_blur = 1.2
	sun.rotation_degrees = Vector3(-49,-36,0)
	shore = MeshInstance3D.new()
	shore.mesh = PlaneMesh.new()
	shore.mesh.size = Vector2(2100,2100)
	shore.material_override = ShaderMaterial.new()
	shore.material_override.shader = preload("res://play/jump_show/sea.gdshader")
	add_child(shore)
	crowd.shader = preload("res://play/jump_show/crowd.gdshader")
	for i in range(3):
		booths.append(grandstand([MELON,SEA,SUN][i]))
	wheel = Lib.make("ferris_wheel/ferris_wheel_d41b44b6",37)
	add_child(wheel)
	mascot = Lib.make("whale/whale_c6e739fc",7.45)
	add_child(mascot)
	Lib.play(mascot,"swim",.1,.63)
	for i in 10:
		var b := Lib.make(["hot_air_balloon/hot_air_balloon_7dc8c30e","hot_air_balloon/balloon_7dab0b93","hot_air_balloon/hot_air_balloon_c7ebf5a3"][i%3],rng.randf_range(6,14))
		add_child(b)
		blimps.append(b)
	for i in 26:
		var cloud := Lib.make("medieval_hexagon/cloud_big",rng.randf_range(6,16))
		add_child(cloud)
		cloud.position = Vector3(0,rng.randf_range(11,34),-105).rotated(Vector3.UP,TAU*i/26)
		cloud.scale = Vector3(rng.randf_range(1.1,1.76),0.81,1.1)
	for i in 12:
		var n := Node3D.new()
		add_child(n)
		n.add_child(Make.once("bay island",func(m):
			m.color = Color("faac54")
			m.turned("paint",Vector3.ZERO,[[11,-3],[10,0],[8,1.25],[0,1.25]],12)
			m.color = Color("7ccc63")
			m.ball("paint",Vector3.UP,7,0.19,12)
		))
		for j in 3:
			var palm := Lib.make("ultimate_stylized_nature/palmtree_"+str(j+1),rng.randf_range(7,11))
			n.add_child(palm)
			palm.position = Vector3(0,1.9,4).rotated(Vector3.UP,2.25*j)
			palm.rotation.y = j*1.7
		props.append(n)

func grandstand(col: Color) -> Node3D:
	var n := Node3D.new()
	var m := Make.new()
	for j in 4:
		m.color = INK.lightened(.09*j)
		m.box("paint",Vector3(0,j*.93-0.24,1.26*j),Vector3(16.35,.48,1.42),.09)
		m.color = col if j%2==0 else MILK
		m.box("paint",Vector3(0,j*.93-.51,1.26*j-0.66),Vector3(16.4,.87,.17))
	m.color = col
	m.box("paint",Vector3(0,-1.2,0),Vector3(16.58,2.0,1.9),0.32)
	for i in 13:
		m.color = MILK if i%2 else col
		m.box("paint",Transform3D(Basis(Vector3.RIGHT,0.16),Vector3(i*1.26-7.56,5.9,3.5)),Vector3(1.265,.22,3.6),.08)
		m.box("paint",Vector3(i*1.26-7.56,5.96,1.74),Vector3(1.26,.53,.28),.12)
		if i%2==0:
			m.color = SUN if col!=SUN else MELON
			m.cut("paint",Vector3(i*1.26-7.56,-1.17,-.99),Make.star(.5,.57),.07)
	for i in [-7.8,7.8]:
		m.color = INK
		m.tube("paint",Vector3(i,-42,.1),Vector3(i,0,.1),.37,8)
		m.tube("paint",Vector3(i,-42,4),Vector3(i,6,4),.17,8)
		m.tube("paint",Vector3(i,-2,.1),Vector3(i,3,4),.14,8)
		m.color = MILK
		m.tube("paint",Vector3(i,.76,-.62),Vector3(i,3.65,3.5),.06,8)
		m.tube("paint",Vector3(i,-.52,-.62),Vector3(i,.8,-.62),.075,8)
	m.tube("paint",Vector3(-7.85,.73,-.62),Vector3(7.85,.73,-.62),.057,8)
	n.add_child(m.node())
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.mesh = fans()
	mm.instance_count = 16
	var node := MultiMeshInstance3D.new()
	node.multimesh = mm
	node.material_override = crowd
	node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	for row in 4:
		for block in 4:
			var t := Vector3(-5.72+3.83*block+(.16 if row%2 else -.16),.02+row*.93,1.26*row)
			mm.set_instance_transform(block+row*4,Transform3D(Basis(Vector3.UP,rng.randf_range(-.09,.09)),t))
	n.add_child(node)
	return n

func fans() -> ArrayMesh:
	var m := Make.new()
	for i in 4:
		var p := Vector3((i-1.5)*.96,.44,0)
		var tint: Color = [Color("b171ff"),Color("ff7885"),SUN,SEA,Color("78de7c")][rng.randi()%5]
		m.color = tint
		m.turned("paint",p,[[.28,-.44],[.428,-.12],[.416,.17],[.30,.39],[0,.43]],8)
		for s in [-1,1]:
			m.color = tint
			m.ball("paint",p+Vector3(s*.22,.4,0),.115,1.3,5)
			m.color = MILK
			m.tube("paint",p+Vector3(s*.31,-.1,0),p+Vector3(s*.46,.16+.15*(i%2),0),.092,5)
			m.color = INK
			m.box("paint",p+Vector3(s*.15,.085,-.37),Vector3(.081,.158,.079))
		m.color = MILK
		m.box("paint",p+Vector3(0,-.075,-.419),Vector3(.158,.09,.055))
	return m.mesh()

func layout(c, part: float):
	rng.seed = 723+c.flavor
	var late := smoothstep(.53,1.,part)
	var blue := Color("0a82d6").lerp(Color("231753"),late)
	var horizon := Color("baeaff").lerp(Color("ffa0a3"),late)
	sky.sky_top_color = blue
	sky.sky_horizon_color = horizon
	sky.ground_horizon_color = horizon
	sky.ground_bottom_color = horizon.darkened(.21)
	env.fog_density = .005 if not c.fog else .045
	env.fog_light_color = Color("a2dbfa").lerp(Color("b787cf"),late)
	env.ambient_light_color = Color("c2d5ff").lerp(Color("c1a7fc"),late)
	env.ambient_light_energy = .53
	sun.light_color = Color("fff2d3").lerp(Color("ffb07f"),late)
	sun.light_energy = 1.07 - late*.12
	shore.position = Vector3(0,c.sea,-42)
	shore.material_override.set_shader_parameter("shallow",Color("16edf5").lerp(Color("8a67de"),late))
	var bounds := AABB(c.start.position,Vector3.ZERO)
	for d in c.decks:
		bounds = bounds.expand(d.position+Vector3(d.size.x/2,0,d.size.y/2))
		bounds = bounds.expand(d.position-Vector3(d.size.x/2,0,d.size.y/2))
	var center := bounds.get_center()
	var extent := maxf(absf(bounds.end.x),absf(bounds.position.x))
	var count := ceili(bounds.size.z/18.)
	for side in [-1,1]:
		for i in count:
			if count>4 and (i*side+7+c.flavor)%4==0: continue
			var box: Node3D = booths[(i+side+1+c.flavor)%3].duplicate()
			c.add_child(box)
			var z := bounds.end.z-(i+.5)*18
			var nearest: float = 1e6
			var y := 0.0
			for d in c.decks:
				if absf(d.position.z-z)<nearest:
					nearest=absf(d.position.z-z)
					y = d.position.y
			if c.radius>0: y = 0
			y = maxf(y,c.sea+3.62)
			box.position = Vector3((extent+4.7)*side,y-1.25,z)
			box.rotation.y = side*PI/2
			if c.radius>0:
				for k in range(1,ceili(c.highest/8)):
					var above := box.duplicate()
					c.add_child(above)
					above.position.y += k*8
	for i in props.size():
		props[i].position = Vector3(0,c.sea,0)+Vector3(0,0,1).rotated(Vector3.UP,TAU*i/props.size())*Vector3(extent+24,1,23+bounds.size.z/2)+center*Vector3(1,0,1)
		if i%3==0: props[i].position.x += 7
	for i in blimps.size():
		blimps[i].position = Vector3((extent+rng.randf_range(9,28))*(-1 if i%2 else 1),rng.randf_range(5,17)+center.y,lerpf(bounds.position.z-18,bounds.end.z+15,i/10.0))
	wheel.position = Vector3(-16*c.sign_x,c.sea-1,bounds.position.z-26)
	wheel.rotation.y = c.sign_x*.36
	mascot.visible = c.water or c.flavor%2==0 or c.rivals.size()>0
	mast = Vector3(c.sign_x*(extent+6.7),center.y+11.5,bounds.position.z+6)
	mascot.rotation.y = c.sign_x*1.86

func _process(_dt):
	if mascot.visible:
		var t: float = fmod(get_parent().game.c.clock,TAU*10)
		mascot.position = mast+Vector3(0,sin(t*.9)*.73,7.5*sin(t*.2))
		mascot.rotation.z = sin(t*.68)*.14

func _exit_tree():
	for b in booths: b.free()

