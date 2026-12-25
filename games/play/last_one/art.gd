extends Node3D

const Make := preload("res://kit/items_make.gd")
const U := Vector3.UP
const R := Vector3.RIGHT
const F := Vector3.BACK
const WEAP := ["","fantasy_weapons_bits/spear_a","fantasy_weapons_bits/hammer_a","adventurers_2.0/bow_withstring","adventurers_2.0/crossbow_2handed","toonshootergamekit/pistol","toonshootergamekit/shotgun","zombieapocalypsekit/rifle"]
var land
var g
var rng := RandomNumberGenerator.new()
var wind: MeshInstance3D
var lock: Node3D
var socket: Node3D
var brass: Node3D
var batches := {}
var surfaces := {}
var box_meshes := {}
var light: DirectionalLight3D
var streaks := []
var wings := []
var dyes := ["ef5940","178d9b","e1a037","4850a7","3e9974"]

func build(map):
	land = map
	g = map.g
	rng.seed = int(land.sun_angle*65535)
	lighting()
	terrain()
	for p in land.props:
		model(self,p[1],p[0],p[2],p[3])
	for h in land.houses:
		home(h[0],h[1],h[2],h[3])
	for d in land.doors:
		door(d)
	bridge()
	woods()
	for n in g.loot:
		treasure(n)
	mast()

func lighting():
	var late: bool = land.season>0.72
	light = DirectionalLight3D.new()
	light.rotation = Vector3(-0.61 if late else -0.89,land.sun_angle,0)
	light.light_color = Color("ffcf91" if late else "ffedcf")
	light.light_energy = 2.2
	light.shadow_enabled = true
	light.directional_shadow_max_distance = 106
	light.directional_shadow_split_1 = 0.09
	light.directional_shadow_split_2 = 0.23
	light.directional_shadow_split_3 = 0.52
	light.shadow_bias = 0.039
	light.shadow_normal_bias = 0.78
	add_child(light)
	var world := WorldEnvironment.new()
	var e := Environment.new()
	world.environment = e
	e.background_mode = Environment.BG_SKY
	e.sky = Sky.new()
	var sky := ShaderMaterial.new()
	sky.shader = preload("res://kit/look_sky.gdshader")
	sky.set_shader_parameter("top",Color("275caf" if not late else "5e75c9"))
	sky.set_shader_parameter("side",Color("b5e6fa" if not late else "ffbf88"))
	sky.set_shader_parameter("sun_way",light.basis.z)
	sky.set_shader_parameter("cloud_lit",Color("fffaf3" if not late else "ffddaf"))
	sky.set_shader_parameter("cover",0.45)
	sky.set_shader_parameter("softness",0.13)
	e.sky.sky_material = sky
	e.sky.radiance_size = Sky.RADIANCE_SIZE_64
	e.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	e.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color = Color("afcdf9" if not late else "c2c0ed")
	e.ambient_light_energy = 0.81
	e.fog_enabled = true
	e.fog_light_color = Color("b6def5" if not late else "ffccb2")
	e.fog_density = 0.00255
	e.fog_sun_scatter = 0.14
	e.fog_sky_affect = 0.22
	e.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	e.tonemap_exposure = 1.08
	e.tonemap_white = 5.2
	e.adjustment_enabled = true
	e.adjustment_saturation = 1.18
	e.ssao_enabled = true
	e.ssao_radius = 1.25
	e.ssao_intensity = 2.1
	e.ssao_light_affect = 0.27
	get_viewport().msaa_3d = Viewport.MSAA_2X
	add_child(world)

func mesh(parent: Node, resource: Mesh, at: Vector3, mat: Material = null) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	n.mesh = resource
	n.position = at
	n.material_override = mat
	parent.add_child(n)
	return n

func model(parent: Node,id: String,p: Vector3,h := 0.0,angle := 0.0) -> Node3D:
	var n := Lib.make(id,h)
	if "window" in id:
		for part in n.find_children("*","MeshInstance3D",true,false):
			part.visibility_range_begin = 1.85
	n.position = p
	n.rotation.y = angle
	parent.add_child(n)
	return n

func terrain():
	var n: int = land.N
	var verts := PackedVector3Array()
	var norms := PackedVector3Array()
	var tint := PackedColorArray()
	var ix := PackedInt32Array()
	var heights: PackedFloat32Array = land.heights
	for j in n:
		for i in n:
			var k := i+n*j
			var p := Vector3(i*2-land.HALF,heights[k],j*2-land.HALF)
			verts.append(p)
			var slope := Vector3(heights[maxi(k-1,0)]-heights[mini(n*n-1,k+1)],4,heights[maxi(k-n,0)]-heights[mini(n*n-1,k+n)])
			norms.append(slope.normalized())
			var trail := 0.0
			for town in land.towns:
				var delta: Vector3 = (town-p).abs()
				var road := minf(delta.x,delta.z)
				var len := maxf(delta.x,delta.z)
				var a := Vector2(p.x,p.z)
				var c := Vector2(town.x,town.z)
				var b := Vector2(land.mast.x,land.mast.z)
				var road2 := a.distance_to(Geometry2D.get_closest_point_to_segment(a,c,b))
				trail = maxf(trail,1.0-smoothstep(0.5,3.5,road2))
				trail = maxf(trail,(1-smoothstep(18,27,len))*(1-smoothstep(1,5,road)))
				trail = maxf(trail,1-smoothstep(7,11,len))
			tint.append(Color(trail,0,0))
			if i<n-1 and j<n-1:
				ix.append(k)
				ix.append(k+1)
				ix.append(k+n+1)
				ix.append(k)
				ix.append(k+n+1)
				ix.append(k+n)
	for t in land.trees:
		var base := roundi(t[0].x*0.5)+n/2+n*(roundi(t[0].z*0.5)+n/2)
		for j in range(-1,2):
			for i in range(-1,2):
				var k := base+i+j*n
				tint[k].g = maxf(tint[k].g,1-verts[k].distance_to(t[0])*0.34)
	var data := []
	data.resize(Mesh.ARRAY_MAX)
	data[Mesh.ARRAY_VERTEX] = verts
	data[Mesh.ARRAY_INDEX] = ix
	data[Mesh.ARRAY_NORMAL] = norms
	data[Mesh.ARRAY_COLOR] = tint
	var m := ArrayMesh.new()
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,data)
	var mat := ShaderMaterial.new()
	mat.shader = preload("res://play/last_one/ground.gdshader")
	mat.set_shader_parameter("turf",Lib.surface("grass/grass_path_2_diff_toon").albedo_texture)
	mat.set_shader_parameter("grit",Lib.surface("sand/coast_sand_01_diff_toon").albedo_texture)
	mat.set_shader_parameter("meadow",Color("bad659" if land.season<0.7 else "d4bd66"))
	mat.set_shader_parameter("deep",Color("43945a" if land.season<0.7 else "81984e"))
	mesh(self,m,Vector3.ZERO,mat)
	var water := PlaneMesh.new()
	water.size = Vector2.ONE*1050
	var watermat := ShaderMaterial.new()
	watermat.shader = preload("res://play/last_one/sea.gdshader")
	watermat.set_shader_parameter("relief",ImageTexture.create_from_image(Image.create_from_data(n,n,false,Image.FORMAT_RF,heights.to_byte_array())))
	mesh(self,water,Vector3.ZERO,watermat).cast_shadow = 0
	var circle := CylinderMesh.new()
	circle.cap_top = false
	circle.cap_bottom = false
	circle.radial_segments = 144
	circle.height = 60
	var purple := ShaderMaterial.new()
	purple.shader = preload("res://play/last_one/wall.gdshader")
	wind = mesh(self,circle,U*25,purple)
	wind.cast_shadow = 0

func box(parent: Node,p: Vector3,s: Vector3,id: String,color := "ffffff",spin := 0.0):
	var key := id+color
	if not surfaces.has(key):
		var mat := Lib.surface(id,null,2.7).duplicate() as StandardMaterial3D
		mat.albedo_color = Color(color)
		surfaces[key] = mat
	if not box_meshes.has(s):
		var cube := BoxMesh.new()
		cube.size = s
		box_meshes[s] = cube
	var n := mesh(parent,box_meshes[s],p,surfaces[key])
	n.rotation.z = spin

func home(p: Vector3,turn: float,mill: bool,style: int):
	var n := Node3D.new()
	add_child(n)
	n.position = p
	n.rotation.y = turn
	var clay := "brick_wall/red_brick_diff_toon" if mill else "plaster/white_plaster_02_diff_toon"
	var wood := "planks/weathered_brown_planks_diff_toon"
	var roof := "roof_tiles/roof_slates_03_diff_toon" if mill or style==1 else "roof_tiles/clay_roof_tiles_02_diff_toon"
	var color: String = "d58b63" if mill else ["fff2c1","a3dbd7","fff0da","fbd898"][style]
	details(n,mill,style)
	box(n,Vector3.ZERO,Vector3(8.2,0.11,8.2),"planks/brown_planks_04_diff_toon","b88769")
	for side in [-1,1]:
		box(n,Vector3(side*4,1.55,0),Vector3(0.24,3.1,8.2),clay,color)
		for a in [-1,1]:
			box(n,Vector3(a*2.5,1.55,side*4),Vector3(3,3.1,0.24),clay,color)
			box(n,Vector3(a*4,1.55,side*4),Vector3(0.34,3.16,0.34),wood,"7e594b")
			box(n,Vector3(a*1.09,1.22,side*4),Vector3(0.2,2.48,0.36),wood,"856249")
			var window := model(n,"ultimatetexturedbuildings/window_roof",Vector3(2.52*a,0.9,side*4.2),1.45,PI if side>0 else 0.0)
			window.scale.x = 1.2
		box(n,Vector3(0,2.74,side*4),Vector3(2.04,0.75,0.24),clay,color)
		box(n,Vector3(0,2.48,side*4),Vector3(2.54,0.23,0.35),wood,"795543")
		box(n,Vector3(0,3.02,side*4),Vector3(8.6,0.3,0.4),wood,"734e3f")
		box(n,Vector3(side*4,3,0),Vector3(0.33,0.3,8.4),wood,"734e3f")
		if mill:
			continue
		box(n,Vector3(side*2.14,3.96,0),Vector3(4.82,0.28,8.98),roof,"ffffff",-side*0.41)
		var trim := Make.new()
		trim.color = Color("cb7742" if mill else "e5c795")
		trim.cut("wood",F*4*side,PackedVector2Array([Vector2(-4.1,3.1),Vector2(4.1,3.1),Vector2(0,4.88)]),0.24)
		n.add_child(trim.node())
	if mill:
		factory(n)
		return
	box(n,U*3.1,Vector3(8.3,0.22,8.3),wood)
	box(n,U*4.95,Vector3(0.35,0.28,9.1),roof)
	box(n,Vector3(-2,4.44,2.25),Vector3(0.75,1.95,0.8),"brick_wall/stacked_brick_wall_diff_toon","ac897a")
	box(n,Vector3(-2,5.41,2.25),Vector3(0.88,0.23,0.9),wood,"7a6355")

func door(d):
	var n := Node3D.new()
	d.base.add_child(n)
	n.rotation.y = d.turn
	box(n,U*1.18,Vector3(1.98,2.36,0.17),"planks/brown_planks_04_diff_toon","448990")
	var detail := Make.new()
	for side in [-1,1]:
		detail.color = Color("ffd279")
		detail.box("gold",Vector3(-0.71,1.04,0.12*side),Vector3(0.12,0.36,0.07))
		detail.cut("paint",Vector3(0,1.67,0.1*side),Make.star(0.29,0.48,4),0.025)
	n.add_child(detail.node())

func bridge():
	var p: Vector3 = land.lake+U*land.bridge_y
	var wood := "planks/weathered_brown_planks_diff_toon"
	box(self,p-U*0.14,Vector3(58,0.28,4),wood)
	for side in [-1,1]:
		for y in [0.4,1.0]:
			box(self,p+U*y+F*side*2,Vector3(50,0.12,0.13),wood,"936745")
		for i in range(-25,26,5):
			box(self,p+R*i+F*side*2-U*0.7,Vector3(0.28,3.9,0.28),wood,"846653")

func plant(id: String,p: Vector3,h: float,spin: float):
	if not batches.has(id):
		batches[id] = []
	var k: float = h/Lib.by_id[id].size[1]
	batches[id].append(Transform3D(Basis(U,spin).scaled(Vector3.ONE*k),p))

func woods():
	meadow()
	for t in land.trees:
		var p: Vector3 = t[0]
		var h: float = t[1]
		var tree: String = ["commontree","pinetree","birchtree"][t[3]%3]
		var autumn: bool = rng.randf()<land.season*0.6
		var id := tree+("_autumn_" if autumn else "_")+str(1+t[3]/3)
		if t[2]:
			id = "rock_moss_"+str(1+t[3]%3)
		plant("ultimatenature/"+id,p-U*h*(0.16 if t[2] else 0.05),h*1.1,rng.randf()*TAU)
		if rng.randf()<0.72:
			var bush: Vector3 = land.ground(p+land.polar(rng.randf()*TAU,rng.randf_range(1,2)))
			plant("ultimatenature/bushberries_1" if rng.randf()<0.36 else "ultimatenature/bush_2",bush-U*0.16,rng.randf_range(0.6,1.45),rng.randf()*TAU)
	for id in batches:
		var base := Lib.make(id)
		for part in base.find_children("*","MeshInstance3D",true,false):
			var tr := Transform3D.IDENTITY
			var root: Node = part
			while root!=base:
				tr = root.transform*tr
				root = root.get_parent()
			patches(part.mesh,batches[id],tr,66 if "flowers" in id else 0)
		base.free()
	batches.clear()


func treasure(n: Node3D):
	var a: Array = n.get_meta("gear")
	var tier: int = a[4]
	var height := 0.76
	if tier == 3:
		model(n,"survival/backpack",Vector3.ZERO,0.63)
	elif tier>0:
		model(n,"ultimaterpg/chest_closed",Vector3.ZERO,1.16 if tier==2 else 0.76,PI)
		if tier==1:
			model(n,"survival/bandages",Vector3(-0.62,0,0.18),0.29)
	else:
		var item := model(n,WEAP[a[0]],U*0.07)
		if a[0]<3:
			item.rotation.z = 1.48
			item.position += R*0.48
		elif a[0]>=5:
			item.rotation.x = PI*0.5
		model(n,"adventurers_2.0/shield_round",Vector3(0.35,0,0.28),0.55,0.7)
	var m := Make.new()
	m.color = Color("ffcd4b" if tier!=3 else "72fafa")
	m.cut("glow",Vector3.ZERO,Make.star(0.22,0.38,4),0.078)
	var star := m.node()
	n.add_child(star)
	star.position.y = height+0.58
	n.set_meta("star",star)

func dress(f):
	var kind: String = ["ranger","rogue_hooded","barbarian","mage","knight","rogue"][f.number%6]
	f.model = model(f,"adventurers_2.0/"+kind,Vector3.ZERO,1.71)
	var pack := model(f.model,"survival/backpack",Vector3(0,0.53,0.246),0.54,PI)
	pack.scale *= 0.9
	f.wing = sail(f.number%5)
	f.add_child(f.wing)
	Lib.play(f.model,"fall")

func sail(k: int) -> Node3D:
	if wings.size()>k:
		return wings[k].duplicate()
	var frame := Make.new()
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	mat.roughness = 0.8
	st.set_material(mat)
	for i in 16:
		var x := (i-8)*0.125
		for z in 6:
			var points := []
			for coord in [Vector2(0,0),Vector2(0,1),Vector2(1,1),Vector2(1,0)]:
				var a  : float = x+coord.x*0.125
				var b  : float = (z+coord.y)/6.0
				var y  : float = 3.32-0.92*a*a+0.22*sin(PI*b)+0.06*sin(a*PI*4)
				points.append(Vector3(2.46*a,y,(b-0.5)*(2.25-0.61*absf(a))+0.59*a*a))
			var cloth := Color(dyes[k])
			if i in [2,3,7,8,12,13]:
				cloth = Color("fff1c3")
			if z==5 or i==0 or i==15:
				cloth = Color("163254") if i%2==0 else Color("235266")
			for index in [0,2,1,2,0,3]:
				st.set_color(cloth.srgb_to_linear())
				st.add_vertex(points[index])
	frame.color = Color("3a3032")
	frame.tube("metal",Vector3(-0.66,1.88,0),Vector3(0.66,1.88,0),0.042)
	for side in [-1,1]:
		for z in [-1,1]:
			frame.tube("metal",Vector3(0.56*side,1.88,0),Vector3(2.4*side,2.44,0.59+z*0.76),0.016,5)
			frame.tube("metal",Vector3(0.56*side,1.88,0),Vector3(0.62*side,3.27,z*1.01),0.014,5)
		frame.tube("cloth",Vector3(0.2*side,0.85,0.25),Vector3(0.56*side,1.88,0),0.034,6)
		frame.tube("cloth",Vector3(0.56*side,1.88,0),Vector3(0.63*side,1.08,0),0.023,6)
		frame.tube("metal",Vector3(0.45*side,1.08,0),Vector3(0.72*side,1.08,0),0.042,7)
	var n := frame.node()
	st.generate_normals()
	mesh(n,st.commit(),Vector3.ZERO)
	wings.append(n)
	return n

func equip(f):
	if f.weapon:
		f.weapon.queue_free()
	f.equipped = f.hand
	if not f.hand:
		return
	var sk: Skeleton3D = f.model.find_children("*","Skeleton3D",true,false)[0]
	var side := "l" if f.hand==3 else "r"
	var idx := -1
	for i in sk.get_bone_count():
		var key := sk.get_bone_name(i).to_lower()
		if key.ends_with(side) and "hand" in key and "ik" not in key:
			idx = i
			if "slot" in key:
				break
	if idx<0:
		return
	var holder := BoneAttachment3D.new()
	sk.add_child(holder)
	holder.bone_idx = idx
	f.weapon = holder
	var item := model(holder,WEAP[f.hand],Vector3.ZERO)
	var rel: Transform3D = f.global_transform.affine_inverse()*sk.global_transform*sk.get_bone_global_rest(idx)
	var spin := [Vector3.ZERO,Vector3(-0.52,0,0),Vector3.ZERO,Vector3(PI/2,-PI/2,0),Vector3.ZERO,Vector3(0,-PI/2,0),Vector3(0,-PI/2,0),Vector3.ZERO]
	item.basis = rel.basis.inverse()*Basis.from_euler(spin[f.hand])
	item.position = rel.basis.inverse()*[Vector3.ZERO,Vector3(0,-0.57,0.34),Vector3(0,-0.17,0),Vector3.ZERO,Vector3(0,-0.06,-0.21),Vector3(0,-0.055,-0.09),Vector3(0,-0.05,-0.28),Vector3(0,-0.09,-0.19)][f.hand]

func streak(p: Vector3,q: Vector3):
	var m := Make.new()
	m.color = Color("ffce70")
	m.tube("glow",p,q,0.018,5)
	var n := m.node()
	add_child(n)
	streaks.append([g.elapsed+0.07,n])

func frame(_dt: float):
	var t: float = g.elapsed
	if is_instance_valid(lock):
		socket.rotation.z = lerp_angle(socket.rotation.z,PI*0.49 if g.fitted else 0.0,0.12)
		brass.visible = g.fitted

	wind.scale = Vector3(g.radius*2,1,g.radius*2)
	wind.position = g.center+U*25
	while streaks and streaks[0][0]<t:
		streaks.pop_front()[1].queue_free()
	for n in g.loot:
		var star: Node3D = n.get_meta("star")
		star.rotation.y = t*2.9
		star.position.y = 1.34+0.18*sin(t*3.8+n.position.x)
		star.visible = g.cam.position.distance_squared_to(n.position)>4
	for f in g.fighters:
		if f.hp<=0 and t>f.at_death+2.8:
			f.visible = false
			continue
		if f!=g.me:
			f.rotation.y = lerp_angle(f.rotation.y,f.face,0.24)
			if f.hp>0:
				var rest: float = 1.0-float((g.ticks+f.number*5)%9)/9.0
				f.model.position = f.basis.inverse()*(-f.velocity*0.15*rest)
				f.wing.position = f.model.position
		f.wing.visible = f.gliding
		f.model.visible = f!=g.me or g.spring>1.74
		if f.hand!=f.equipped:
			equip(f)
		var action := "idle"
		var speed := 1.0
		if f.hp<=0:
			action = "die"
		elif f.gliding:
			action = "fall"
			f.wing.rotation.z = sin(t*1.6+f.number)*0.08
		elif f.act_until>t:
			action = f.action
		elif f.healing:
			action = "eat"
		elif f==g.me and not f.is_on_floor():
			action = "jump" if f.velocity.y>0 else "fall"
		elif f==g.me and g.aim and f.hand>=3:
			action = "bow_aim" if f.hand == 3 else "rifle_aim"
		elif f.low:
			action = "sneak" if f.velocity.length()>0.1 else "crouch"
		elif f.velocity.length()>0.35:
			action = "sprint" if f.velocity.length()>6 else ("walk" if f.velocity.length()<3 else "run")
			speed = clampf(f.velocity.length()/(2 if action=="walk" else 5.2),0.65,1.65)
		Lib.play(f.model,action,0.09,speed)


func meadow():
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in 34:
		var a := i*2.4
		var dir := Vector3(cos(a),0,sin(a))
		var p := dir*sqrt(rng.randf())*0.68-U*0.09
		var w := dir.cross(U)*rng.randf_range(0.026,0.082)
		var h := rng.randf_range(0.42,1.14)
		var c := Color("a4d145").lerp(Color("ffdc69"),rng.randf()*0.64)
		for k in [p-w,p+w,p+U*h+dir*0.22]:
			st.set_color((c if k.y>0.0 else Color("3c853d")).srgb_to_linear())
			st.set_normal(U)
			st.add_vertex(k)
	var clump := st.commit()
	var mat := ShaderMaterial.new()
	mat.shader = preload("res://play/last_one/grass.gdshader")
	clump.surface_set_material(0,mat)
	var tufts := []
	for t in land.towns:
		for i in 28:
			var p: Vector3 = land.ground(t+land.polar(TAU*i/28.0,rng.randf_range(7.8,10.1)))
			var offset: Vector3 = (p-t).abs()
			if minf(offset.x,offset.z)<2.9 or land.grid.is_point_solid(land.cell(p)):
				continue
			tufts.append(Transform3D(Basis(U,i).scaled(Vector3(0.73,0.25,0.73)),p))
			if i%3==0:
				plant("ultimatenature/flowers",p-U*0.045,0.38,i)
	for p in land.grass:
		for i in 26:
			var at: Vector3 = land.ground(p+land.polar(i*2.4,sqrt(i/26.0)*2.52))
			tufts.append(Transform3D(Basis(U,i).scaled(Vector3(1,1.68,1)),at))
	for i in 11200:
		var p: Vector3 = land.polar(i*2.39996,sqrt(rng.randf())*155)
		p = land.ground(p)
		if p.y<1.0:
			continue
		var in_town := false
		for t in land.towns:
			if p.distance_squared_to(t)<575:
				in_town = true
				break
		if in_town:
			continue
		var h := rng.randf_range(0.19,0.49)
		tufts.append(Transform3D(Basis(U,rng.randf()*TAU).scaled(Vector3(0.82,h,0.82)),p))
		if i%10==0:
			plant("ultimatenature/flowers",p-U*0.055,h*1.3,i)
		if i%13==0:
			plant("ultimatenature/rock_3",p-U*0.1,rng.randf_range(0.15,0.5),i)
	patches(clump,tufts,Transform3D.IDENTITY,82)

func patches(source: Mesh, instances: Array, local: Transform3D, far: int):
	var tiles := {}
	var size := 48 if far else 155
	for tr: Transform3D in instances:
		var id := Vector2i(floori(tr.origin.x/size),floori(tr.origin.z/size))
		if not tiles.has(id):
			tiles[id] = []
		tiles[id].append(tr*local)
	if far==0:
		source = source.duplicate()
		for i in source.get_surface_count():
			var paint := source.surface_get_material(i) as StandardMaterial3D
			if paint:
				var leaf := paint.duplicate() as StandardMaterial3D
				leaf.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_DITHER
				leaf.distance_fade_min_distance = 2.8
				leaf.distance_fade_max_distance = 4.0
				source.surface_set_material(i,leaf)
	for id in tiles:
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.mesh = source
		mm.instance_count = tiles[id].size()
		var bounds := AABB(tiles[id][0].origin,Vector3.ZERO)
		for i in mm.instance_count:
			var tr: Transform3D = tiles[id][i]
			mm.set_instance_transform(i,tr)
			bounds = bounds.expand(tr.origin)
		mm.custom_aabb = bounds.grow(2.2 if far else 13)
		var multi := MultiMeshInstance3D.new()
		multi.multimesh = mm
		if far:
			multi.visibility_range_end = far
			multi.cast_shadow = 0
		add_child(multi)

func factory(n: Node3D):
	var metal := "plaster/concrete_layers_02_diff_toon"
	box(n,U*3.14,Vector3(8.65,0.22,8.65),metal,"98a2ae")
	box(n,Vector3(5.2,1.54,-3.3),Vector3(1.85,3.1,1.95),"brick_wall/red_brick_diff_toon","bf845c")
	var trim := Make.new()
	trim.color = Color("394359")
	trim.box("metal",Vector3(5.2,3.16,-3.3),Vector3(2.02,0.18,2.1))
	trim.box("metal",Vector3(5.2,0.15,-3.3),Vector3(1.95,0.34,2.05))
	for x in [4.44,5.96]:
		trim.tube("metal",Vector3(x,0,-4.29),Vector3(x,3.1,-4.29),0.088)
		trim.tube("metal",Vector3(x,3.04,-2.38),Vector3(x,0.01,3.51),0.12)
	trim.box("metal",Vector3(5.2,1.9,-4.29),Vector3(1.22,1.18,0.09))
	trim.color = Color("edab37")
	for i in 5:
		trim.box("paint",Vector3(5.2,1.51+i*0.19,-4.37),Vector3(0.99,0.072,0.12))
	trim.box("paint",Vector3(5.2,3.14,-4.37),Vector3(1.99,0.062,0.05))
	for i in 17:
		var at := Vector3(5.2,(i+0.5)*3.25/17.0,3.68-i*0.36)
		trim.color = Color("434b60")
		trim.box("metal",at,Vector3(1.82,0.19,0.38))
		trim.color = Color("fca531")
		trim.box("paint",at+F*0.17+U*0.08,Vector3(1.83,0.036,0.065))
	for a in [0.0,PI,-PI/2]:
		trim.base = Transform3D(Basis(U,a),Vector3.ZERO)
		trim.color = Color("3a4051")
		for i in range(-4,5,2):
			trim.box("metal",Vector3(i,3.72,4.09),Vector3(0.12,1.05,0.12))
		for y in [3.65,4.2]:
			trim.color = Color("ffb537")
			trim.box("paint",Vector3(0,y,4.09),Vector3(8.2,0.08,0.11))
	trim.base = Transform3D(Basis.IDENTITY,Vector3(-2.4,3.24,-1.58))
	for i in 6:
		trim.color = Color("bd3b25" if i%2 else "ebdec9")
		trim.tube("paint",U*i*1.05,U*(i+1)*1.05,0.84-i*0.05,12,0.79-i*0.05)
	trim.color = Color("343347")
	trim.tube("metal",U*6.27,U*6.59,0.66)
	n.add_child(trim.node())
	model(n,"toonshootergamekit/pipes",Vector3(-2.31,0,2.23),0.84,PI/2)

func details(n: Node3D,mill: bool,style: int):
	var wood := "planks/weathered_brown_planks_diff_toon"
	var color: String = ["b1373d","1e687c","527545","c05c1b"][style]
	var detail := Make.new()
	for side in [-1,1]:
		var pos := Vector3(4.19*side,1.5,0)
		if not mill or side<0:
			for x in [-1,1]:
				model(n,"ultimatetexturedbuildings/window_double_roof",pos+F*x*1.98-U*0.61,1.47,-side*PI/2)
		box(n,Vector3(side*4,0.26,0),Vector3(0.34,0.45,8.22),wood,"774b3a")
		for i in [-1,1]:
			box(n,Vector3(2.54*i,0.24,side*4),Vector3(2.88,0.35,0.34),wood,"784728")
			box(n,Vector3(2.58*i,0.88,side*4.12),Vector3(1.84,0.13,0.43),wood,"936f55")
			for j in 3:
				var p := Vector3(2.58*i+(j-1)*0.56,0.22,side*4.34)
				model(n,"ultimatenature/bushberries_1",p-U*0.26,rng.randf_range(0.51,0.84),j*1.6)
		detail.color = Color(color)
		detail.box("paint",Vector3(side*3.8,1.59,0),Vector3(0.12,2.98,0.27))
		detail.color = Color("773a27")
		detail.box("wood",Vector3(0,2.98,2.76*side),Vector3(7.85,0.26,0.3))
		var banner := model(n,"dungeon_remastered/banner_patterna_red" if mill else "dungeon_remastered/banner_patterna_blue",Vector3(3.78*side,0.54,0),2.18,side*PI/2)
		banner.scale.z = 0.62
	var lamp := OmniLight3D.new()
	lamp.position = U*2.55
	lamp.light_color = Color("ffc886")
	lamp.omni_range = 5.8
	lamp.light_energy = 1.65
	lamp.distance_fade_enabled = true
	lamp.distance_fade_begin = 20.0
	n.add_child(lamp)
	detail.color = Color("ffc260")
	detail.turned("glow",U*2.64,[[0.07,0.0],[0.16,0.1],[0.17,0.31]],8)
	detail.color = Color("623933")
	detail.tube("metal",U*2.93,U*3.07,0.26,10,0.12)
	n.add_child(detail.node())
	model(n,"furniture_bits/rug_rectangle_b",Vector3(0,0.062,0),0.084)


func mast():
	lock = Node3D.new()
	land.vault.add_child(lock)
	var trim := Make.new()
	for side in [-1,1]:
		var base: Vector3 = R*side*1.32-F*0.4
		trim.color = Color("463340")
		trim.box("wood",base+U*1.7,Vector3(0.19,3.4,0.19))
		trim.color = Color("ffc64b")
		for y in [0.24,0.38,2.79,3.1]:
			trim.box("gold",base+U*y,Vector3(0.25,0.099,0.25))
		model(self,"dungeon_remastered/banner_patterna_yellow",land.mast+base+U*1.34+F*0.14,1.69,PI)
	trim.color = Color("482c23")
	trim.box("wood",Vector3(0,3,-0.4),Vector3(3.5,0.16,0.2))
	trim.color = Color("ffda66")
	trim.cut("glow",Vector3(0,3,-0.26),Make.star(0.53,0.62,9),0.095)
	var frame := trim.node()
	frame.position = land.mast
	add_child(frame)
	socket = Node3D.new()
	socket.position = Vector3(0,0.62,0.609)
	lock.add_child(socket)
	var m := Make.new()
	m.color = Color("a87727")
	m.cut("gold",Vector3.ZERO,Make.gear(0.28,10),0.11)
	m.color = Color("271c33")
	m.cut("metal",F*0.06,Make.star(0.2,0.58,9),0.04)
	socket.add_child(m.node())
	var key := Make.new()
	key.color = Color("ffe146")
	key.cut("glow",F*0.1,Make.star(0.19,0.58,9),0.049)
	key.box("gold",F*0.18,Vector3(0.077,0.25,0.14))
	brass = key.node()
	socket.add_child(brass)

