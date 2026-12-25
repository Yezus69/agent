extends RefCounted
const P=preload("res://kit/place.gd")
const U=Vector3.UP
const SEASONS=[
	["e9cc72","647f43","f6c883","3e94ba","ffe6be","fff4cc","b3d2dc","ffe7b6","8c9eb3"],
	["b2d654","337763","ecc890","448cbd","fff6d0","fffdda","8ac6e3","fff6ce","869dc1"],
	["8dcdb1","285863","bea881","496492","ffcda0","f8927c","8e99c1","ffd3ad","9a8eac"],
	["9eb96b","2c6d65","c3ae8a","436c8b","cae0e0","dfe9ea","90a6be","ebdcca","8fa5bb"]]
var g
var a
var r
var place
var ground
var season
var grain
var horses := []
var motes

func setup(art):
	a=art
	g=a.g
	r=a.rng
	season=SEASONS[a.palette].map(func(v):return Color(v))
	place=P.new()
	g.add_child(place)
	place.start(r)
	ground=Lib.surface("grass/grass_ground_diff_painted",r,4)
	var noise=FastNoiseLite.new()
	noise.frequency=0.072
	noise.fractal_octaves=4
	grain=ImageTexture.create_from_image(noise.get_seamless_image(384,384))
	a.mats.wave.set_shader_parameter("grain",grain)
	sky()
	terrain()
	forest()
	meadow()
	flock()
	weather()

func sky():
	var env=WorldEnvironment.new()
	var e=Environment.new()
	var sky=Sky.new()
	var mat=ShaderMaterial.new()
	mat.shader=preload("res://play/silent_shrines/clouds.gdshader")
	mat.set_shader_parameter("grain",grain)
	var idx=3
	for key in ["high","low","puff","mist"]:
		mat.set_shader_parameter(key,season[idx])
		idx+=1
	sky.sky_material=mat
	sky.radiance_size=Sky.RADIANCE_SIZE_128
	e.background_mode=Environment.BG_SKY
	e.sky=sky
	e.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color=season[8].lightened(0.18)
	e.ambient_light_energy=0.72
	e.fog_enabled=true
	e.fog_mode=Environment.FOG_MODE_DEPTH
	e.fog_depth_begin=4
	e.fog_depth_end=225 if a.palette!=3 else 190
	e.fog_depth_curve=1.31
	e.fog_density=0.97
	e.fog_sky_affect=0.03
	e.fog_light_color=season[6]
	e.fog_light_energy=1.0
	e.fog_sun_scatter=0.16
	e.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	e.tonemap_white=4.1
	e.tonemap_exposure=1.19
	e.glow_enabled=true
	e.glow_intensity=0.36
	e.glow_bloom=0.019
	env.environment=e
	g.add_child(env)
	a.sun=DirectionalLight3D.new()
	g.add_child(a.sun)
	a.sun.rotation=Vector3([-0.66,-0.91,-0.52,-0.69][a.palette],r.randf_range(-2.1,-0.45),0)
	a.sun.light_color=season[7]
	a.sun.shadow_enabled=true
	a.sun.light_energy=[2.05,1.83,2.2,1.48][a.palette]
	a.sun.directional_shadow_max_distance=61
	a.sun.directional_shadow_mode=DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	a.sun.directional_shadow_split_1=0.29
	a.sun.shadow_opacity=0.92
	a.sun.shadow_normal_bias=1.1
	var rim=DirectionalLight3D.new()
	g.add_child(rim)
	rim.rotation=Vector3(-0.28,2.47,0)
	rim.light_color=Color("afdfff")
	rim.light_energy=0.47

func terrain():
	var v=PackedVector3Array()
	var ix=PackedInt32Array()
	var norm=PackedVector3Array()
	var colors=PackedColorArray()
	var land=g.land
	var N=land.N
	var h=land.heights
	for i in N:
		for j in N:
			var id=i*N+j
			v.append(Vector3(j*2-N+1,h[id],i*2-N+1))
			var n=U
			if i>0 and j>0 and i<N-1 and j<N-1:
				n=Vector3(h[id-1]-h[id+1],4,h[id-N]-h[id+N]).normalized()
			norm.append(n)
			colors.append(Color(minf(1,land.trail[id]/9.0),n.y,0))
			if i>0 and j>0:ix.append_array([id-N-1,id-N,id-1,id-1,id-N,id])
	var arr=[]
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX]=v
	arr[Mesh.ARRAY_NORMAL]=norm
	arr[Mesh.ARRAY_COLOR]=colors
	arr[Mesh.ARRAY_INDEX]=ix
	var m=ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arr)
	var material=ShaderMaterial.new()
	material.shader=preload("res://play/silent_shrines/meadow.gdshader")
	material.set_shader_parameter("ground",grain)
	material.set_shader_parameter("soil",ground.albedo_texture)
	material.set_shader_parameter("light_field",season[0])
	material.set_shader_parameter("deep_field",season[1])
	material.set_shader_parameter("trail",season[2])
	var n=a.mesh(g,land.base,m)
	n.material_override=material
	a.water(g,land.base,Vector2(330,330))

func scatter(key,list,shadow:=true,far:=0.0):
	var tree=Lib.make(key,1.0)
	for part in place._meshes(tree):
		var transforms=[]
		for t in list:transforms.append(t*part[1])
		var mesh:Mesh=part[0].mesh
		if part[0].get_surface_override_material_count()>0:
			mesh=mesh.duplicate()
			for j in mesh.get_surface_count():
				if part[0].get_surface_override_material(j):
					mesh.surface_set_material(j,part[0].get_surface_override_material(j))
		place.many(mesh,part[0].material_override,transforms,shadow,far)
	tree.free()

func trans(p,s):
	return Transform3D(Basis(U,TAU*r.randf()).scaled(Vector3.ONE*s),p)

func forest():
	var peaks=[]
	for pair in g.land.peaks:
		var p=g.land.base+pair[0]-U*8
		var h=pair[1]
		peaks.append(trans(p,h))
		peaks.append(trans(p+Vector3(r.randf_range(-26,26),-9,r.randf_range(-22,22)),h*0.92))
	scatter("ultimate_stylized_nature/rock_3",peaks,false)
	var trees=[[],[],[],[]]
	for obj in g.land.plants:
		trees[obj[0]].append(trans(obj[1],obj[2]))
	scatter(["ultimate_stylized_nature/mapletree_2","cherry_blossom_tree/cherry_blossoms_7d8cb01c","cherry_blossom_tree/cherry_blossoms_7d8cb01c","ultimate_stylized_nature/mapletree_1"][a.palette],trees[0])
	scatter(["ultimatenature/commontree_autumn_3","ultimate_modular_ruins/tree_2","ultimate_stylized_nature/mapletree_4","ultimatenature/commontree_4"][a.palette],trees[1])
	scatter("stylized_nature_megakit/rock_medium_2",trees[2])
	scatter("ultimate_stylized_nature/rock_3",trees[3])

func meadow():
	var grass=[]
	var flowers=[[],[]]
	var rock=[]
	var land=g.land
	var N=land.N
	var noise=FastNoiseLite.new()
	noise.seed=r.randi()%50000
	noise.frequency=0.095
	for i in 90000:
		var x=r.randf_range(-116,116)
		var z=r.randf_range(-116,116)
		var id=roundi((z+N-1)*0.5)*N+roundi((x+N-1)*0.5)
		var d=land.trail[id]
		if d>12 and i%5!=0:continue
		var p=land.on_ground(land.base+Vector3(x,0,z))
		if p.y<0.09 or p.y>22:continue
		if d<1.24:
			if r.randf()<0.09:rock.append(trans(p-U*0.06,r.randf_range(0.068,0.225)))
			continue
		if land.in_court(p,12.8):continue
		var shade=noise.get_noise_2d(x,z)
		if shade> -0.48:
			var size=r.randf_range(0.47,0.95)*(0.92+shade*0.55)
			grass.append(trans(p-U*0.1,size))
		if absf(shade)>0.26 and d<8.6 and r.randf()<0.41:
			flowers[int(shade>0)].append(trans(p-U*0.04,r.randf_range(0.24,0.56)))
	var mat=ShaderMaterial.new()
	mat.shader=preload("res://play/silent_shrines/grass.gdshader")
	mat.set_shader_parameter("root",season[1].darkened(0.19))
	mat.set_shader_parameter("tip",season[0].lightened(0.08))
	mat.set_shader_parameter("far",36.0)
	place.many(P.Land.tuft(r),mat,grass,false,42)
	scatter("ultimate_stylized_nature/flower_2_clump",flowers[0],false,42)
	scatter("ultimate_stylized_nature/flower_4_clump",flowers[1],false,42)
	scatter("stylized_nature_megakit/rock_medium_3",rock,false,32)

func flock():
	for p in g.land.pastures:
		for j in 2:
			var horse=Lib.make("ultimate_animated_animals/horse"+("_white" if j==1 else ""),1.86)
			g.add_child(horse)
			horse.position=g.land.on_ground(p+Vector3(j*2,0,j*1.4))
			horse.rotation.y=r.randf_range(-PI,PI)
			horses.append([horse,horse.position,0.0,Lib._player(horse),""])
			horse.hide()
			horses.back()[3].active=false

func weather():
	motes=MultiMeshInstance3D.new()
	var mm=MultiMesh.new()
	mm.transform_format=MultiMesh.TRANSFORM_3D
	mm.instance_count=370
	var q=QuadMesh.new()
	q.size=Vector2(0.018,0.45) if a.palette==3 else Vector2(0.093,0.046)
	mm.mesh=q
	var mat=ShaderMaterial.new()
	mat.shader=preload("res://play/silent_shrines/weather.gdshader")
	mat.set_shader_parameter("rain",a.palette==3)
	mat.set_shader_parameter("color",[Color("ffda75"),Color("ffcabb"),Color("fff994"),Color("c0dcfa")][a.palette])
	motes.material_override=mat
	for i in 370:
		mm.set_instance_transform(i,Transform3D(Basis.IDENTITY,Vector3(r.randf(),r.randf(),r.randf())*24))
	motes.multimesh=mm
	motes.extra_cull_margin=24
	motes.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	g.add_child(motes)

func step(dt):
	motes.position=g.body.position
	for h in horses:
		var n=h[0]
		var d=n.position.distance_squared_to(g.body.position)
		if d>1200:
			if n.visible:
				n.hide()
				h[3].active=false
			continue
		if not n.visible:
			h[3].active=true
			n.show()
		var v=n.position-g.body.position
		v.y=0
		if d<51:h[2]=2.0
		h[2]-=dt
		var speed=0
		if h[2]>0:speed=5.6
		elif n.position.distance_to(h[1])>2:
			speed=1.25
			v=h[1]-n.position
		if speed:
			n.rotation.y=lerp_angle(n.rotation.y,atan2(-v.x,-v.z),dt*4)
			var p=g.land.on_ground(n.position-n.basis.z*dt*speed)
			if p.y<0.25 or g.land.in_court(p,13):
				h[2]=0
				speed=0
			else:n.position=p
		var clip="run" if speed>3 else ("walk" if speed else "eat")
		if h[4]!=clip:
			h[4]=clip
			Lib.play(n,clip)
