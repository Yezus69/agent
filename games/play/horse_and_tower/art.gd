extends Node3D

var g
var l
var r = RandomNumberGenerator.new()
var env = Environment.new()
var sun = DirectionalLight3D.new()
var sky = ShaderMaterial.new()
var terrain = ShaderMaterial.new()
var stems = ShaderMaterial.new()
var water = ShaderMaterial.new()
var cube = BoxMesh.new()
var batches = {}
var sources = {}
var mats = {}
var frame = Transform3D.IDENTITY
var skin
var steed
var bow
var blade
var seat
var gate
const Marks=preload("res://kit/marks.gd")
var watches = []
var fabrics = []
var saddle
var riderLight
var red
var guest
var base_sun
const MAPLE = "ultimate_stylized_nature/mapletree_4"
const PINE = "stylized_nature_megakit/pine_5"
const ROCK = "stylized_nature_megakit/rock_medium_2"
const GOLD = Color("ffbd52")
const INK = Color("1d2430")

func paint(game):
	g=game
	l=g.land
	r.seed=l.seedling
	lighting()
	materials()
	landscape()
	mountains()
	for s in l.shrubs:
		prop(["ultimatenature/rock_5",ROCK,PINE,"ultimatenature/pinetree_4",MAPLE,"ultimatenature/birchtree_autumn_3"][s[0]],s[1]-Vector3.UP*(.25 if s[0]<2 else .09)*s[2],s[2],s[3])
	flush()
	farm()
	crossing()
	frontier()
	boards()
	for t in l.towers:
		watch(t)
	flush()
	skin = model(g.body,"rpg_characters/ranger",1.77)
	steed = model(g.mare,"ultimate_animated_animals/horse_white",2.04)
	bow = model(skin,"rpg_characters/ranger_bow",1.32,Vector3(0.3,0.38,0.28))
	bow.rotation = Vector3(0,PI/2,-0.54)
	tack()
	blade = model(skin,"rpg_characters/warrior_sword",0.85,Vector3(-0.38,0.8,-0.31))
	blade.visible=false
	seat.blade=blade
	guest=model(g.stranger,"rpg_characters/rogue",1.58)
	Lib.play(guest,"sit")
	characters()
	update(0.0)

func lighting():
	var w=WorldEnvironment.new()
	add_child(w)
	w.environment=env
	env.background_mode=Environment.BG_SKY
	env.sky = Sky.new()
	sky.shader = preload("res://play/horse_and_tower/heaven.gdshader")
	env.sky.sky_material=sky
	env.sky.radiance_size=Sky.RADIANCE_SIZE_32
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("b7d6ff")
	env.ambient_light_energy=0.63
	env.reflected_light_source=Environment.REFLECTION_SOURCE_DISABLED
	env.fog_enabled=true
	env.fog_light_color=Color("acdaec")
	env.fog_light_energy=1.0
	env.fog_density=0.0052
	env.fog_sky_affect=0.08
	env.fog_sun_scatter=0.16
	env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	env.tonemap_white=4.5
	env.tonemap_exposure=1.04
	env.adjustment_enabled=true
	env.adjustment_saturation=1.18
	env.adjustment_contrast=1.065
	add_child(sun)
	base_sun=Vector3(0.54*l.sign_x,0.58+l.style*0.13,-0.76).normalized()
	sun.basis = Basis.looking_at(-base_sun)
	sky.set_shader_parameter("sun",Vector3(base_sun.x,0.22,base_sun.z).normalized())
	sun.light_color=[Color("ffe3b2"),Color("ffd39a"),Color("ffeccb")][l.style]
	sun.light_energy=1.95
	sun.shadow_enabled=true
	sun.directional_shadow_max_distance=72
	sun.directional_shadow_mode=DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.shadow_normal_bias=1.6
	sun.shadow_bias=0.05

func materials():
	for pair in [["wall","stone_wall/rough_block_wall_diff_painted",3.55,"a79b8f"],["white","stone_wall/sandstone_blocks_05_diff_painted",3.2,"f1d9ac"],["wood","planks/weathered_brown_planks_diff_painted",2.2,"aa7654"],["floor","planks/brown_planks_07_diff_painted",2.25,"efc79a"],["dark","planks/wood_table_worn_diff_painted",1.8,"533738"]]:
		var m = Lib.surface(pair[1],null,pair[2]).duplicate()
		m.albedo_color=Color(pair[3])
		mats[pair[0]]=m
	for pair in [["red","b5261d"],["teal","09636b"],["black","222434"],["brass","eea739"],["rope","c6985b"],["blue","345265"],["fire","ffbc36"]]:
		var m = StandardMaterial3D.new()
		m.albedo_color=Color(pair[1])
		m.roughness=0.68
		if pair[0]=="fire":
			m.emission_enabled=true
			m.emission=GOLD
			m.emission_energy_multiplier=1.6
		mats[pair[0]]=m
	terrain.shader=preload("res://play/horse_and_tower/country.gdshader")
	stems.shader=preload("res://play/horse_and_tower/stems.gdshader")
	water.shader=preload("res://play/horse_and_tower/current.gdshader")
	stems.set_shader_parameter("wind",l.wind*0.25)
	terrain.set_shader_parameter("sand",Lib.surface("grass/grass_path_2_diff_painted").albedo_texture)
	terrain.set_shader_parameter("straw",[Color("eab745"),Color("e6b050"),Color("d4cc5b")][l.style])
	terrain.set_shader_parameter("meadow",[Color("7f9346"),Color("939443"),Color("469757")][l.style])

func model(parent,id,h,p=Vector3.ZERO):
	var n = Lib.make(id,h)
	parent.add_child(n)
	n.position=p
	return n

func mesh(parent,shape,mat=null):
	var n = MeshInstance3D.new()
	n.mesh=shape
	n.material_override=mat
	parent.add_child(n)
	return n

func batch(id,shape,mat,xform):
	if not batches.has(id): batches[id]=[shape,mat,[]]
	batches[id][2].append(frame*xform)

func prop(id,p,h,yaw=0.0):
	if not sources.has(id):
		var n=Lib.make(id)
		var pieces=[]
		for part in n.find_children("*","MeshInstance3D",true,false):
			var at=part
			var tr=Transform3D.IDENTITY
			while at!=n:
				tr=at.transform*tr
				at=at.get_parent()
			pieces.append([part.mesh,part.material_override,tr])
		sources[id]=[Lib.size(n).y,pieces]
		n.free()
	var data=sources[id]
	var tr=Transform3D(Basis(Vector3.UP,yaw).scaled(Vector3.ONE*h/data[0]),p)
	for piece in data[1]:
		batch(piece[0],piece[0],piece[1],tr*piece[2])

func box(id,p,size,yaw=0.0):
	batch(id,cube,mats[id],Transform3D(Basis(Vector3.UP,yaw)*Basis.from_scale(size),p))

func beam(id,a,b,width,depth=0.0):
	var v=b-a
	var base=Basis.looking_at(v,Vector3.RIGHT if abs(v.normalized().y)>0.99 else Vector3.UP)
	batch(id,cube,mats[id],Transform3D(base*Basis.from_scale(Vector3(width,width if not depth else depth,v.length())),a.lerp(b,0.5)))

func flush():
	for key in batches:
		var data=batches[key]
		multi(data[0],data[1],data[2])
	batches.clear()

func multi(shape,mat,transforms,colors=[]):
	var n=MultiMeshInstance3D.new()
	var mm=MultiMesh.new()
	mm.mesh=shape
	mm.transform_format=MultiMesh.TRANSFORM_3D
	mm.use_custom_data=not colors.is_empty()
	mm.instance_count=transforms.size()
	for i in transforms.size():
		mm.set_instance_transform(i,transforms[i])
		if colors: mm.set_instance_custom_data(i,colors[i])
	n.multimesh=mm
	n.material_override=mat
	add_child(n)
	return n

func landscape():
	var st=SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var path=PackedFloat32Array()
	path.resize(l.grid.size())
	var w=l.STRIDE
	for e in l.roads:
		var rect = Rect2(e[0],Vector2.ZERO).expand(e[1]).grow(6)
		for j in range(maxi(0,floori((rect.position.y+150)/2)),mini(151,ceili((rect.end.y+150)/2))):
			for i in range(maxi(0,floori((rect.position.x+186)/2)),mini(w,ceili((rect.end.x+186)/2))):
				var u=Vector2(i*2-186,j*2-150)
				var d=u.distance_to(Geometry2D.get_closest_point_to_segment(u,e[0],e[1]))
				var k=j*w+i
				path[k]=maxf(path[k],1-smoothstep(0.7,3.5,d))
	for j in 151:
		for i in w:
			var k=j*w+i
			var p=Vector3(i*2-186,l.grid[k],j*2-150)
			var gravel = maxf(smoothstep(1.4,4.0,abs(l.grid[k]-l.ground(p.x+2,p.z))),smoothstep(11,9,abs(p.x-l.gorge)))
			if p.z< -64 and p.z> -97 and abs(p.x)<42: gravel=maxf(gravel,0.55+r.randf()*0.3)
			var wet=0.0
			for b in l.bogs:
				wet=maxf(wet,smoothstep(12,5,Vector2(p.x-b.x,p.z-b.z).length()))
			st.set_color(Color(path[k],wet,gravel))
			st.add_vertex(p)
			if i<w-1 and j<150:
				for a in [k,k+1,k+w,k+1,k+w+1,k+w]: st.add_index(a)
	st.generate_normals()
	mesh(self,st.commit(),terrain)
	for piece in [[l.river,-1.28,0,13,300],[l.gorge,-13.5,0,24,300],[l.farm.x,-1.05,l.brook,29,3.4]]:
		var plane=PlaneMesh.new()
		plane.size=Vector2(piece[3],piece[4])
		plane.subdivide_width=6
		plane.subdivide_depth=36
		mesh(self,plane,water).position=Vector3(piece[0],piece[1],piece[2])
	grass(path)

func grass(path):
	var st=SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for k in 22:
		var p=Vector3(r.randf_range(-1,1),-0.09,r.randf_range(-1,1))
		var h=r.randf_range(0.24,0.66)
		var c=Vector3(r.randf_range(-0.09,0.12),h,0.07)
		var b=Vector3(r.randf_range(0.03,0.095),0,0).rotated(Vector3.UP,k*1.3)
		for side in [-1,1,0]:
			st.set_uv(Vector2(0,1 if side==0 else 0))
			st.set_color(Color("fff2a5") if side==0 else Color("958443"))
			st.set_normal(Vector3.UP)
			st.add_vertex(p+(c if side==0 else b*side))
	var m = st.commit()
	for x in range(-180,180,36):
		for z in range(-144,144,36):
			var pos=[]
			var cols=[]
			for k in 740:
				var p = Vector3(x+r.randf()*36,0,z+r.randf()*36)
				var v = path[roundi((p.z+150)/2)*l.STRIDE+roundi((p.x+186)/2)]
				if v>0.48 or abs(p.x-l.gorge)<13 or abs(p.x-l.river)<7 or abs(p.z-l.brook)<2 and abs(p.x-l.farm.x)<16: continue
				var scale = 0.58+r.randf()*0.67+sin(p.x*0.22)*sin(p.z*0.19)*0.2
				var color=[Color("ffce77"),Color("ffa852"),Color("fbf5ac")][l.style].lerp([Color("97b572"),Color("c79848"),Color("71be78")][l.style],smoothstep(-1,1,sin(p.x*0.26)+cos(p.z*0.23)))
				pos.append(Transform3D(Basis.from_scale(Vector3(1.2,scale,1.2)),l.on(p)))
				cols.append(color)
			var n=multi(m,stems,pos,cols)
			n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			n.visibility_range_end=69

func mountains():
	var st=SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for j in 3:
		var last=[]
		var n=142+90*j
		for i in n+1:
			var a=TAU*i/n
			var h=48.+j*18.+28.*sin(7*a+0.9*j)*cos(5*a)+17.*sin(15*a)+r.randf_range(-7,10)
			var base=228.+56*j+13*sin(13*a)
			var row=[]
			for k in 7:
				var y= -32+(h+32)*k/6
				var p=Vector3(base+k*10+r.randf_range(-11,12),y,0).rotated(Vector3.UP,a+0.004*k)
				if i==n: p=first_row[k]
				row.append(p)
				if i>0 and k>0:
					for u in [last[k-1],p,last[k],last[k-1],row[k-1],p]:
						st.set_color(Color("eedad0") if u.y>91 else Color("355970").lerp(Color("a1acbd"),smoothstep(6,96,u.y)))
						st.add_vertex(u)
			if i==0: first_row=row
			last=row
	st.generate_normals()
	var m=StandardMaterial3D.new()
	m.cull_mode=BaseMaterial3D.CULL_DISABLED
	m.vertex_color_use_as_albedo=true
	mesh(self,st.commit(),m).cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
var first_row

func farm():
	prop("farmbuildings/towerwindmill",l.sites[0]-Vector3.UP*0.47,14,PI*0.75)
	prop("farmbuildings/smallbarn",l.sites[1]-Vector3.UP*0.5,6.5,PI*0.35)
	prop("medieval_hexagon/building_destroyed",l.sites[2]-Vector3.UP*0.95,5,1.5)
	prop("survival/tent",l.sites[3]-Vector3.UP*0.1,2.6)
	for i in 2:
		var prev
		for j in range(15):
			var p=l.on(l.farm+Vector3(5*(i*2-1),0,-j*3+3))
			post(p,1.38)
			if prev:
				for y in [0.5,1.0]: beam("wood",prev+Vector3.UP*y,p+Vector3.UP*y,0.125)
			prev=p
	var a=l.on(Vector3(l.farm.x-5,0,l.rail))+Vector3.UP*0.88
	var b=l.on(Vector3(l.farm.x+5,0,l.rail))+Vector3.UP*0.88
	var m=BoxMesh.new()
	m.size=Vector3(a.distance_to(b),0.25,0.2)
	gate=mesh(self,m,mats.wood)
	gate.position=a.lerp(b,0.5)
	gate.rotation.z=atan2(b.y-a.y,10)
	for i in 14:
		var p=l.on(l.farm+Vector3((7+r.randf()*6)*(-1 if i%2 else 1),0,-r.randf_range(4,24)))
		prop("hay_bale/hay_bale_4d3a767e",p-Vector3.UP*0.16,1.1,r.randf()*PI)

func post(p,h):
	box("dark",p+Vector3.UP*(h*0.5-0.16),Vector3(.18,h+.32,.18))
	box("brass",p+Vector3.UP*(h-.1),Vector3(.2,.09,.2))

func crossing():
	for i in 56:
		var x=l.gorge-14+i*0.5
		box("floor",Vector3(x,l.bridge(x)-.1,l.span),Vector3(.46,.2,4.9))
	for side in [-1,1]:
		var prev
		for i in 15:
			var x=l.gorge-14+i*2
			var p=Vector3(x,l.bridge(x),l.span+side*2.26)
			var h=1.28+pow(abs(x-l.gorge)/14.0,3)*1.74
			post(p,h)
			if prev:
				beam("rope",prev,p+Vector3.UP*h,.14)
				beam("rope",prev-Vector3.UP*.56,p+Vector3.UP*(h-.56),.08)
			prev=p+Vector3.UP*h


func cloth(parent,p,width,length,flag=true,color=Color("d52619")):
	var st=SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in 20:
		for z in [Vector2(0,0),Vector2(1,0),Vector2(0,1),Vector2(1,1),Vector2(0,1),Vector2(1,0)]:
			var u=(i+z.y)/20.0
			var v=(z.x-.5)*width
			st.set_uv(Vector2(z.x,u))
			st.set_normal(Vector3(0,0.75,0.65))
			st.add_vertex(Vector3(0,v-.35*u,0) if flag else Vector3(v,-v*.36,0.017+u*.24))
	var m=ShaderMaterial.new()
	m.shader=preload("res://play/horse_and_tower/cloth.gdshader")
	m.set_shader_parameter("flag",flag)
	m.set_shader_parameter("tint",color)
	m.set_shader_parameter("reach",length)
	m.set_shader_parameter("wind",l.sign_x)
	var n=mesh(parent,st.commit(),m)
	n.position=p
	n.custom_aabb=AABB(Vector3(-7,-4,-3),Vector3(14,8,8))
	fabrics.append(m)
	return n

func tack():
	red=cloth(skin,Vector3(-0.08,1.21,.22),.185,.5,false)
	seat=preload("res://play/horse_and_tower/seat.gd").new()
	skin.find_children("*","Skeleton3D",true,false)[0].add_child(seat)
	seat.mantle=red
	seat.quiver=model(skin,"adventurers_1.0/quiver",.71,Vector3(-.19,.60,.19))
	seat.quiver.rotation.z=.48
	for i in 2: seat.reins.append(mesh(skin,BoxMesh.new(),mats.dark))
	steed.scale=Vector3(1.22,1,1.13)
	saddle=Node3D.new()
	g.mare.add_child(saddle)
	saddle.position=Vector3(0,1.31,.08)
	for k in [-1,1]:
		var mesh1=BoxMesh.new()
		mesh1.size=Vector3(.06,.37,.89)
		var cap=mesh(saddle,mesh1,mats.red)
		cap.position=Vector3(k*.324,-.08,.06)
		cap.rotation.z=-k*.16
		var trim=BoxMesh.new()
		trim.size=Vector3(.08,.05,.97)
		mesh(saddle,trim,mats.brass).position=Vector3(k*.305,-.245,.06)
		for j in [-1,1]:
			var strap=BoxMesh.new()
			strap.size=Vector3(.072,.40,.08)
			mesh(saddle,strap,mats.dark).position=Vector3(.341*k,-.08,j*.34)
	var leather=BoxMesh.new()
	leather.size=Vector3(.72,.18,.77)
	mesh(saddle,leather,mats.dark)
	riderLight=OmniLight3D.new()
	g.body.add_child(riderLight)
	riderLight.omni_range=6
	riderLight.light_energy=.8
	riderLight.light_color=Color("ffce8b")
	riderLight.position=Vector3(0,2.76,1.45)

func watch(t):
	frame=Transform3D(Basis(Vector3.UP,t.yaw),t.base)
	var s=t.s
	var h=t.h
	var tint=["red","teal","blue"][t.kind]
	var stone=["wall","white","wall"][t.kind]
	box(stone,Vector3(0,1.85,0),Vector3(9,5.7,7.2))
	for pair in [[.25,9.55,7.75],[.64,9.32,7.46],[4.37,9.5,7.68]]:
		box("white",Vector3(0,pair[0],0),Vector3(pair[1],.29,pair[2]))
	for x in [-4.35,-2.3,2.3,4.35]:
		beam("dark",Vector3(x,2.84,3.48),Vector3(x,4.75,5.84),.28)
		box("dark",Vector3(x,4.53,4.82),Vector3(.24,.34,2.89))
	for x in [-1,1]:
		for i in 7:
			box("white" if i%3!=0 else "wall",Vector3(x*4.16,.98+i*.55,3.54),Vector3(.86,.51,.48))
		box("black",Vector3(x*2.35,2.5,3.615),Vector3(.27,1.37,.04))
		box("white",Vector3(x*2.35,1.81,3.65),Vector3(.57,.16,.26))
		prop("medieval_village_megakit/prop_vine1",Vector3(3.78*x,1.0,3.89),3.4,PI)
		prop("medieval_village_megakit/prop_vine2",Vector3(2.98*x,2.36,3.72),2.1,PI)
	box("floor",Vector3(0,4.82,-.22),Vector3(10.1,.36,7.8))
	for d in [-1,1]:
		box("wood",Vector3(3.17*d,4.82,4.94),Vector3(3.82,.36,2.52))
		box("dark",Vector3(3.17*d,4.74,6.1),Vector3(3.88,.47,.28))
		for i in 4:
			post(Vector3(d*(1.4+i*1.14),5,6.08),1.05)
		for y in [5.45,5.92]:
			box("wood",Vector3(3.12*d,y,6.08),Vector3(3.52,.13,.14))
		prop("rpg_tools_bits/lantern",Vector3(1.4*d,6.05,6.08),.46)
	box(stone,Vector3(-1.65*s,h*.5+2.5,-.48),Vector3(5.62,h-5,6.54))
	box(stone,Vector3(2.91*s,h*.5+2.5,-3.43),Vector3(3.42,h-5,.65))
	box("wood",Vector3(3*s,h*.5+2.5,-.89),Vector3(2.1,h-5,.22))
	for i in 5:
		var a=Vector3(-1.75*s,5.45+(h-6)*i/4.,2.78)
		box("dark",a,Vector3(5.91,.21,.28))
		if i>0 and i<4:
			for x in [-3.32,.12]:
				box("black",Vector3(x*s,a.y+.9,2.814),Vector3(.44,1.32,.14))
				box("white",Vector3(x*s,a.y+.26,2.93),Vector3(.8,.17,.36))
	box(tint,Vector3(-1.54*s,h-3.67,2.995),Vector3(1.77,6.8,.13))
	for d in [-1,1]:
		box("brass",Vector3(-1.54*s+d*.78,h-3.67,3.08),Vector3(.058,6.8,.06))
		for j in [-1,1]:
			beam("brass",Vector3(-1.54*s,h-4+j*.89,3.12),Vector3(-1.54*s+.62*d,h-4,3.12),.13)
	box("fire",Vector3(-1.54*s,h-4,3.125),Vector3(.29,.42,.08))
	for x in [-1,1]:
		for z in [-1,1]:
			box("dark",Vector3(x*4.45,h*.5+2.5,z*3.36),Vector3(.43,h-5,.43))
			for y in [5.38,h-1.2]:
				box("brass",Vector3(x*4.45,y,z*3.36),Vector3(.49,.29,.49))
		for i in range(5,h,3):
			box("dark",Vector3(x*4.46,i,-0.08),Vector3(.28,.21,7.15))
			if x==s:
				beam("wood",Vector3(x*4.46,i,-3.33),Vector3(x*4.46,minf(i+3,h),3.33),.2)
		box("wood",Vector3(x*4.56,h-.58,0),Vector3(.68,.42,8.5))
		box("wood",Vector3(0,h-.58,x*3.66),Vector3(10.6,.42,.68))
		for i in [-4,-2,0,2,4]:
			beam("dark",Vector3(i,h-1.87,x*3.12),Vector3(i,h-.38,x*4.43),.32)
	box("floor",Vector3(-1.75*s,h-.22,0),Vector3(7.1,.44,8.9))
	box("floor",Vector3(4.77*s,h-.22,0),Vector3(1.07,.44,8.9))
	for z in [-1,1]:
		var depth=1.4 if z>0 else 3.1
		box("floor",Vector3(3*s,h-.22,z*(4.45-depth*.5)),Vector3(2.54,.44,depth))
		for x in [-1,1]:
			box(stone,Vector3(x*4.86,h+.51,z*4.02),Vector3(.95,1.05,.89))
			box("white",Vector3(x*4.86,h+1.09,z*4.02),Vector3(1.03,.16,.98))
			for i in 2:
				box(stone,Vector3(x*(2.2+i*1.42),h+.38,z*4.02),Vector3(.91,.8,.78))
			box(stone,Vector3(x*4.84,h+.28,z*1.8),Vector3(.79,.58,4.37))
		box("dark",Vector3(0,h-.35,z*4.4),Vector3(10.6,.47,.28))
		box("brass",Vector3(0,h-.24,z*4.56),Vector3(10.6,.09,.06))
	for i in [-1,1]:
		post(Vector3(-4.14*s,h,2.8*i),4.9 if i>0 else 3.7)
	cloth(self,frame*Vector3(-4.14*s,h+3.96,2.8),1.47,4.1,true,mats[tint].albedo_color)
	cloth(self,frame*Vector3(-4.14*s,h+2.98,-2.8),.92,2.9,true,mats[tint].albedo_color)
	for i in 12:
		var a=TAU*i/12
		box("black",Vector3(1,h+.21,0).rotated(Vector3.UP,a),Vector3(.23,.4,.55),a)
		box("brass",Vector3(1,h+.43,0).rotated(Vector3.UP,a),Vector3(.25,.08,.59),a)
	prop("survival/bonfire",Vector3(0,h,.0),.58)
	box("dark",Vector3(-2.84*s,h+.28,1.78),Vector3(.96,.56,.96))
	box("floor",Vector3(-2.84*s,h+.55,1.78),Vector3(1,.09,1))
	for d in [-1,1]:
		box("brass",Vector3(-2.84*s+.36*d,h+.31,1.78),Vector3(.078,.59,.998))
	prop("rpg_tools_bits/lantern",Vector3(-3.78*s,h,1.86),.64)
	prop("fantasy_props_megakit/rope_2",Vector3(-2.84*s,h,2.69),.2)
	machinery(t)
	frame=Transform3D.IDENTITY
	flush()


func machinery(t):
	if t.kind==0:
		for i in 3:
			prop("medieval_village_megakit/prop_vine1",Vector3((i-1)*.74,.06,3.92),4.8,PI)
		for d in [-1,1]:
			box("wood",Vector3(d*.6,2.6,4),Vector3(.15,5.25,.16))
		for i in 16:
			box("brass" if i%3==0 else "wood",Vector3(0,i*.305+.28,4.08),Vector3(1.35,.125,.18))
	elif t.kind==1:
		for i in 14:
			if i in [6,7]: continue
			box("wall",Vector3(0,(i+.5)*.35,8.18-i*.31),Vector3(2.28,.35,.42))
		for d in [-1,1]:
			beam("wood",Vector3(d*1.05,0,8.39),Vector3(d*1.05,4.86,3.98),.22)
	else:
		for d in [-1,1]:
			box("dark",Vector3(d*1.25,3.75,4.83),Vector3(.26,7.6,.28))
			beam("rope",Vector3(d*.92,0,4.76),Vector3(d*.92,7.47,4.76),.07)
		box("dark",Vector3(0,7.43,4.8),Vector3(3.48,.29,.34))
		prop("wheel/wagon_wheel_522bf736",Vector3(0,6.9,5.22),1.02)
	var crane=BoxMesh.new()
	crane.size=Vector3(2.55,.26,2.64)
	var platform=mesh(self,crane,mats.floor)
	platform.basis=frame.basis
	var x=3*t.s
	for d in [-1,1]:
		box("wood",Vector3(x+d*.56,(t.h+6)*.5,-.44),Vector3(.16,t.h-4,.18))
	for i in range(ceili((t.h-4.9)*3.15)):
		box("brass" if i%5==0 else "floor",Vector3(x,i*.315+5.2,-.413),Vector3(1.27,.105,.15))
	x=1.14*t.s
	box("dark",Vector3(x,5.58,3.36),Vector3(1.61,1.16,.64))
	box("wood",Vector3(x,6.14,3.36),Vector3(2.04,.13,.81))
	var tool
	match t.kind:
		0:
			tool=model(self,"wheel/wagon_wheel_522bf736",1.43,frame*Vector3(x,5.42,3.93))
			tool.rotation.y=t.yaw
		1:
			tool=model(self,"fantasy_props_megakit/rope_1",.22,frame*Vector3(x,6.22,3.38))
			for d in [-1,1]:
				var egg=SphereMesh.new()
				egg.radius=.145
				egg.height=.415
				mesh(tool,egg,mats.white).position=Vector3(.2*d,.21,0)
		2:
			post(Vector3(x-.89*t.s,5,3.46),2.62)
			box("wood",Vector3(x,7.54,3.46),Vector3(2.22,.22,.3))
			tool=model(self,"bell/bell_528a4d85",1.12,frame*Vector3(x,6.38,3.55))
	x=3*t.s
	var bar=BoxMesh.new()
	bar.size=Vector3(2.67,.25,.2)
	var lock=mesh(self,bar,mats.red)
	lock.position=frame*Vector3(x,5.91,2.01)
	lock.basis=frame.basis
	var lamp=OmniLight3D.new()
	add_child(lamp)
	lamp.position=frame*Vector3(x,6.85,4.31)
	lamp.omni_range=6
	lamp.light_color=Color("ff9e45")
	lamp.light_energy=2.2
	var pot=model(self,"ultimate_modular_ruins/pot1",.67,t.pitchpot+Vector3.UP*.61)
	if t.kind==1:
		box("wood",Vector3(-3.3*t.s,5.45,3.45),Vector3(1.24,.9,.82))
		box("brass",Vector3(-3.3*t.s,5.94,3.45),Vector3(1.34,.1,.92))
		prop("rpg_tools_bits/lantern",Vector3(-4.22*t.s,5,3.79),.64)
	beam("dark",Vector3(-4*t.s,7.7,4.8),Vector3(-5.85*t.s,7.7,4.8),.25)
	beam("dark",Vector3(-4.52*t.s,6.54,3.43),Vector3(-5.46*t.s,7.71,4.83),.21)
	var cord=BoxMesh.new()
	cord.size=Vector3(.073,2.95,.073)
	var tether=mesh(self,cord,mats.rope)
	tether.position=frame*Vector3(-5.58*t.s,6.32,4.81)
	var cap=BoxMesh.new()
	cap.size=Vector3(2.5,.17,4.43)
	var hatch=mesh(self,cap,mats.wood)
	hatch.transform=frame*Transform3D(Basis.IDENTITY,Vector3(x,t.h-.08,.85))
	var fire=Marks.flame(t.fire,3.4)
	fire.position.y=.34
	watches.append({"t":t,"platform":platform,"tool":tool,"bar":lock,"flame":fire,"pot":pot,"tether":tether,"hatch":hatch})

func update(dt):
	weather(dt)
	animate(dt)
	var v=g.body.velocity.length()
	var mv=g.mare.velocity.length()
	var riding=g.ride
	var clip="run" if mv>5 else ("walk" if mv>.2 else "idle")
	if g.drink: clip="eat"
	Lib.play(steed,clip,.14,clampf(mv/8.6,.88,1.52))
	var bob=.045*sin(g.time*13.7) if mv>4 else 0.0
	skin.position=Vector3(0,1.1+bob,-.09) if riding else Vector3.ZERO
	seat.mounted=riding
	seat.loose=g.shoot
	seat.slash=g.swing
	for rein in seat.reins: rein.visible=riding and g.shoot<.34 and g.swing<=0.

	saddle.position.y=1.32+bob
	var pose="sit" if riding else ("sneak" if g.crouch else ("run" if v>.25 else "idle"))
	if g.climb:
		pose="climb"
		if g.climb.kind=="ascent" and g.t.kind==2: pose="idle"
		if g.climb.kind=="ascent" and g.t.kind==1:
			pose="idle" if g.gap else ("jump" if g.leaping else "run")
	if g.step_name in ["pitch","nest"]: pose="carry"
	if g.dead>0: pose="die"
	elif g.hand>0: pose="pick"
	elif g.swing>.1 and not riding: pose="attack1"
	elif g.shoot>.47 and not riding: pose="shoot"
	Lib.play(skin,pose,.1)
	gate.visible=not g.unlatched
	crossing_gate.visible=not l.toll_open
	column.position=Vector3(l.sign_x*lerpf(148,22,clampf(g.time/g.limit,0,1)),27.43,-153)
	stems.set_shader_parameter("clock",g.time)
	water.set_shader_parameter("clock",g.time)
	for fab in fabrics: fab.set_shader_parameter("clock",g.time)
	red.material_override.set_shader_parameter("reach",.18+minf(v,12)*.099)
	for m in watches:
		var t=m.t
		m.flame.visible=t.lit
		m.bar.visible=not t.used
		m.hatch.visible=not (g.t==t and (g.step_name in ["tool","ladder","nest"] or (g.climb and g.climb.kind=="ascent")))
		m.tether.visible=not t.used
		m.pot.visible=not t.oil and not (t==g.t and g.step_name=="pitch")
		if t.kind==1:
			if t.used: m.tool.position=l.pt(t,-3.3*t.s,6.0,3.45)
			elif t==g.t and g.step_name=="nest":
				m.tool.position=g.body.position+Vector3.UP*1.02-g.body.basis.z*.49
			else: m.tool.position=l.pt(t,1.14*t.s,6.22,3.38)
		elif t.kind==0:
			if t.used and m.tool.rotation.z<2: m.tool.rotation.z+=dt*4
		elif t.bell and g.ringing>0:
			m.tool.rotation.x=sin(g.ringing*14)*g.ringing*.18
		m.platform.visible=t.kind==2 or t.used or (g.t==t and g.step_name!="road" and not g.climb)
		var h=5.0
		if t.kind==2 and not t.used:
			h=clampf(g.body.position.y-t.base.y,0,5) if g.t==t and (g.climb or g.step_name=="tool") else 0.0
		m.platform.position=l.pt(t,0,h-.13,4.87)


var mobs=[]
var guest_seat
var flare
var shower
var early=0.0
var evening=0.0
var dust=0.
var plume=[]
var eagles=[]
var hand_pot
var crossing_gate
var descent
func characters():
	descent=mesh(self,BoxMesh.new(),mats.rope)
	for e in g.foes:
		var knight=e.role=="captain"
		var wolf=e.role=="wolf"
		var id="ultimate_animated_animals/wolf" if wolf else ("ultimate_animated_characters/knight_golden_male" if knight else ("ultimate_animated_characters/knight_male" if e.role in ["chief","keeper","sentry"] else "rpg_characters/rogue"))
		var skin2=model(e.unit,id,1.08 if wolf else 1.8)
		var enemy={"e":e,"n":skin2,"ridden":null,"mode":"","victim":false,"glow":false,"last":0}
		if e.mount:
			enemy.ridden=model(e.unit,"ultimate_animated_animals/horse",2.02)
			enemy.ridden.scale.x=1.28
			skin2.position.y=1.26
			cloth(skin2,Vector3(.03,1.24,.26),.48,1.,false,Color("472b56"))
		if not wolf:
			model(skin2,"rpg_characters/warrior_sword",1.3,Vector3(-.42,.74,-.22)).rotation.x=-.56
		enemy.bar=Marks.bar(e.unit,e.h+.29,1.32)
		mobs.append(enemy)
	escort_mount=model(g.scout,"ultimate_animated_animals/horse",1.91)
	escort_skin=model(g.scout,"rpg_characters/rogue",1.64,Vector3(0,1.17,.13))
	model(escort_skin,"rpg_characters/ranger_bow",1.16,Vector3(.35,.55,-.32))
	Lib.play(escort_skin,"sit")
	guest_seat=model(g.mare,"rpg_characters/rogue",1.36,Vector3(0,1.31,.65))
	Lib.play(guest_seat,"sit")
	hand_pot=model(skin,"ultimate_modular_ruins/pot1",.37,Vector3(-.26,.9,-.41))
	for t in l.towers:
		if t.kind==1:
			var eagle=model(self,"eagle/white_eagle_animation_fast_fly_30203bf3",.89)
			Lib.play(eagle,"fly")
			eagles.append([eagle,t])
		var mat=ShaderMaterial.new()
		mat.shader=preload("res://play/horse_and_tower/smoke.gdshader")
		mat.set_shader_parameter("wind",l.wind)
		var transforms=[]
		var order=[]
		for k in 29:
			transforms.append(Transform3D.IDENTITY)
			order.append(Color(k/29.,0.,0.))
		var n=multi(QuadMesh.new(),mat,transforms,order)
		n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.position=t.bowl
		n.custom_aabb=AABB(Vector3(-15,0,-10),Vector3(30,30,20))
		plume.append([n,t])
	var rain=BoxMesh.new()
	rain.size=Vector3(.012,.52,.012)
	var mat=StandardMaterial3D.new()
	mat.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.albedo_color=Color(.76,.91,1,.38)
	mat.transparency=BaseMaterial3D.TRANSPARENCY_ALPHA
	var transforms=[]
	for i in 480:
		transforms.append(Transform3D(Basis(Vector3.BACK,l.sign_x*.31),Vector3(r.randf_range(-10,10),r.randf_range(-12,12),r.randf_range(-10,10))))
	shower=multi(rain,mat,transforms)
	shower.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	flare=OmniLight3D.new()
	g.body.add_child(flare)
	flare.position.y=2
	flare.light_color=GOLD
	flare.omni_range=4

func animate(dt):
	for f in ford_lights: f.visible=g.current==0
	descent.visible=not g.climb.is_empty() and g.climb.kind=="rope"
	if descent.visible:
		var a=l.pt(g.t,0,g.t.h+.25,4.51)
		var b=g.body.position+Vector3.UP*1.34
		descent.transform=Transform3D(Basis.looking_at(b-a)*Basis.from_scale(Vector3(.077,.077,b.distance_to(a))),a.lerp(b,.5))
	if g.scout.visible: Lib.play(escort_mount,"run" if g.scout.position.distance_to(g.body.position)>5.1 and not g.climb else "idle")
	guest_seat.visible=g.guest
	hand_pot.visible=g.step_name=="pitch" or g.hand>0 and g.step_name in ["spark","down"]
	hand_pot.rotation.z=-maxf(0,g.hand)*2
	red.visible=not (g.climb and g.climb.kind=="ladder")
	blade.visible=g.swing>0 or (not g.ride and g.step_name in ["road","duel"])
	blade.rotation.x=clampf(g.swing*7-3,-2.6,.44) if g.swing>0 else -.72
	if g.shoot>.43: bow.rotation=Vector3(0,1.57,.15)
	var turn=wrapf(g.fights.look-g.body.rotation.y,-PI,PI) if g.shoot>.45 or g.swing>.14 else 0.
	seat.aim=rotate_toward(seat.aim,turn if g.ride else 0.,dt*14)
	skin.rotation.y=rotate_toward(skin.rotation.y,turn if not g.ride else 0.,dt*14)
	if g.shoot>.43:
		bow.position=Vector3(.22,.19 if g.ride else .62,-.38).rotated(Vector3.UP,seat.aim)
		bow.rotation.y+=seat.aim
	else:
		bow.position=Vector3(.25,.19 if g.ride else .57,.295).rotated(Vector3.UP,seat.aim)
		bow.rotation=Vector3(0,1.57+seat.aim,-.52)
	bow.visible=not g.climb and g.step_name in ["road","duel"]
	skin.rotation.x=lerpf(skin.rotation.x,-.16 if g.ride and g.body.velocity.length()>9 else 0.,dt*7)
	flare.light_energy=g.flash*4
	dust-=dt
	if dust<=0 and g.ride and g.body.velocity.length()>6 and g.body.grounded:
		dust=.22
		var splash=g.zone in ["ford","brook","bog"]
		Marks.burst(self,g.body.position+g.body.basis.z*.54+Vector3.UP*(.28 if splash else .05),"splash" if splash else "dust",.62 if splash else .36)
	for pair in eagles:
		var a=g.time*1.26
		var radius=12 if pair[1].used else 5
		if g.step_name=="nest" and pair[1]==g.t:
			var strike=sin((g.time-g.nest_time)*.698)
			pair[0].position=g.body.position+Vector3(sin(a)*3*strike,1.4+strike*5,cos(a)*4*strike)
			continue
		pair[0].position=pair[1].base+Vector3(sin(a)*radius,9+sin(a*2)*.6,cos(a)*radius+3)
		pair[0].rotation=Vector3(.04,-a-PI*.5,-.26)
	for mob in mobs:
		var e=mob.e
		if mob.victim: continue
		var pos=e.unit.position
		var far=pos.distance_squared_to(g.body.position)
		var wolf=e.role=="wolf"
		var seen=far<76*76 and (not wolf or g.dusk>.58)
		if seen!=mob.n.visible:
			mob.n.visible=seen
			if mob.ridden: mob.ridden.visible=seen
			for m in e.unit.find_children("*","AnimationPlayer",true,false): m.active=seen
		mob.bar.visible=seen and e.near and e.hp>0 and far<26*26 and e.role!="captain"
		if not seen: continue
		var fast=e.vel.length()
		var move="run" if fast>2.2 else ("walk" if fast>.26 else "idle")
		if mob.ridden:
			Lib.play(mob.ridden,move,.18,clampf(fast/7,.87,1.44))
			move="sit"
		if e.role=="sentry" and e.chase<=0: move="sleep"
		if e.state=="strike": move="shoot" if e.kind=="bow" else "attack1"
		if e.state=="wind": move="aim" if e.kind=="bow" else "block"
		if e.hit>0: move="hit"
		if e.hp<=0:
			mob.victim=true
			move="die"
			if mob.ridden:
				Lib.play(mob.ridden,"die")
				mob.n.position.y=.21
		if mob.mode!=move:
			mob.mode=move
			Lib.play(mob.n,move,.11)
			if e.state=="wind": Marks.say(e.unit,"!",e.h+.62,Color("ff562f"),e.dur)
			if move=="hit": Marks.flash(mob.n)
		if mob.glow!=(e.state=="wind"):
			mob.glow=not mob.glow
			Marks.glow(mob.n,Color("ff3412"),.71 if mob.glow else 0.)
		mob.bar.fill=float(e.hp)/e.life

func weather(dt):
	early=move_toward(early,1. if g.storm>0 else 0.,dt*.6)
	evening=move_toward(evening,g.dusk,dt*.17)
	var cloudiness=maxf(early,evening*.67)
	var flash=0.0
	if early>.65 and fmod(g.time,7.1)<.14: flash=1.4
	if cloudiness>0:
		sky.set_shader_parameter("rain",early)
		sky.set_shader_parameter("late",evening)
		env.fog_light_color=Color("acdaec").lerp(Color("71859f"),early).lerp(Color("cc8991"),evening)
		env.fog_density=.0051+.004*early
		env.ambient_light_energy=.63-.09*cloudiness+flash
		sun.light_energy=1.95-1.46*cloudiness
		sun.light_color=[Color("ffe3b2"),Color("ffd39a"),Color("ffeccb")][l.style].lerp(Color("ffc280"),evening)
		terrain.set_shader_parameter("wet",early)
	shower.visible=early>.15
	if shower.visible: shower.position=g.body.position+Vector3(0,4.-fmod(g.time*18.,8.),0)
	for p in plume:
		var n=p[0]
		n.visible=p[1].lit
		if n.visible: n.material_override.set_shader_parameter("clock",g.time)

var column
var escort_mount
var escort_skin
var marchers=[]
var ford_lights=[]
func frontier():
	var s=l.sign_x
	var keep=Vector3(4*s,26,-162)
	prop("castle/castle_3d_344f00a7",keep-Vector3.UP*1.4,43,.1)
	var high=Vector3(0,27,-151)
	box("wall",high+Vector3(s*96,-13,0),Vector3(156,26,9))
	box("white",high+Vector3(s*96,.18,0),Vector3(157,.44,9.45))
	for i in 26:
		box("wall",high+Vector3(s*(19+i*6),.5,4.25),Vector3(4,.85,.65))
		if i%4==0:
			box("white",high+Vector3(s*(19+i*6),-3,4.25),Vector3(2,10,3))
	for i in 9:
		prop("house/cartoon_house_9eacb59c",high+Vector3(s*(12+i%3*9),-1.,-6-i/3*9),r.randf_range(5.25,6.31),r.randf_range(-.3,.3))
	for i in range(-25,42,5):
		box("wall",high+Vector3(i,-9,-12),Vector3(5.2,17,32))
	column=Node3D.new()
	add_child(column)
	for i in 12:
		var soldier=model(column,"ultimate_animated_characters/knight_male",2.,Vector3(s*int(i/3)*3,0,i%3*1.68))
		soldier.rotation.y=s*PI*.5
		Lib.play(soldier,"walk")
		marchers.append(soldier)
		if i%3==0:
			var pole=BoxMesh.new()
			pole.size=Vector3(.11,4.62,.11)
			mesh(soldier,pole,mats.dark).position=Vector3(-.46,2.31,0)
			cloth(soldier,Vector3(-.46,3.75,0),1.53,2.8,true,Color("522343"))
	for i in 2:
		var c=l.camps[i]
		var axis=(l.towers[1 if i==0 else -1].foot-c).normalized()
		axis.y=0
		var side=axis.rotated(Vector3.UP,PI*.5)*8.
		for k in [-1,1]:
			var p=l.on(c+side+axis*3.75*k)
			prop("survival/tent",p-Vector3.UP*.34,2.45,atan2(side.x,side.z))
			prop("fantasy_props_megakit/barrel",l.on(p-side.normalized()*2),1.08)
		var fire=l.on(c+side*.6)
		prop("survival/bonfire",fire-Vector3.UP*.13,.47)
		var n=Node3D.new()
		add_child(n)
		n.position=fire
		Marks.flame(n,1.25)
		var p=l.on(c+side)
		post(p,4.3)
		cloth(self,p+Vector3.UP*3.45,1.38,2.88,true,Color("622f48"))
	for d in [-1,1]:
		for i in 74:
			var z=r.randf_range(-137,137)
			var x=l.gorge+d*r.randf_range(8.7,10.9)
			var h=r.randf_range(7.6,19)
			if abs(z-l.span)<6: continue
			prop("ultimate_stylized_nature/rock_4",Vector3(x,r.randf_range(1,5)-h,z),h,r.randf()*PI)
		for i in 120:
			var z=r.randf_range(-136,136)
			var x=l.river+d*r.randf_range(5.2,9.4)
			if abs(z-l.ford)<5: continue
			var p=l.on(Vector3(x,0,z))
			p.y=maxf(-2.16,p.y-.31)
			prop(ROCK,p,r.randf_range(.5,2.3),r.randf()*PI)
		for side in [-1,1]:
			var p=l.on(Vector3(l.river+d*8,0,l.ford+side*4.7))
			post(p,3.8)
			cloth(self,p+Vector3.UP*3.16,.78,1.94,true,Color("147983"))
			for i in 3:
				prop(ROCK,p+Vector3(0,-.3,side*i),1.1,r.randf()*PI)
			var a=l.on(Vector3(l.gorge+d*14.4,0,l.span+side*2.8))
			box("wall",a+Vector3.UP*1.66,Vector3(1.1,3.68,1.14))
			for y in [.4,2.95,3.6]:
				box("white",a+Vector3.UP*y,Vector3(1.41,.36,1.42))
			prop("rpg_tools_bits/lantern",a+Vector3.UP*3.78,.79)
		var a=l.on(Vector3(l.gorge+d*14.4,0,l.span))
		box("dark",a+Vector3.UP*3.35,Vector3(.54,.5,6.2))
		var p=l.on(Vector3(l.gorge+d*14.4,0,l.span))
		for i in 12:
			var off=Vector3(d*3+r.randf()*6*d,0,(r.randf()*6+4)*(-1 if i%2==0 else 1))
			prop(ROCK,l.on(p+off)-Vector3.UP*.31,r.randf_range(.77,2.08),r.randf()*PI)
	var stop=BoxMesh.new()
	stop.size=Vector3(.35,.38,9.85)
	var rail=mesh(self,stop,mats.teal)
	rail.position=l.on(Vector3(l.river-s*8,0,l.ford))+Vector3.UP
	ford_lights.append(rail)
	var m=BoxMesh.new()
	m.size=Vector3(.29,.38,5.45)
	crossing_gate=mesh(self,m,mats.red)
	crossing_gate.position=l.on(Vector3(l.gorge+s*14.41,0,l.span))+Vector3.UP*1.25
	for a in l.shrubs:
		if a[0]<2 or r.randf()>.55: continue
		var p=l.on(a[1]+Vector3(1.84,0,1.47))
		prop("stylized_nature_megakit/bush_common_flowers" if r.randf()<.31 else "stylized_nature_megakit/bush_common",p-Vector3.UP*.12,r.randf_range(.57,1.67),r.randf()*PI)
	for i in 8:
		var p=l.on(Vector3(l.ridge.x+(-1 if i%2 else 1)*r.randf_range(6,9),0,l.ridge.z+i*4))
		prop("ultimate_stylized_nature/rock_4",p-Vector3.UP*2.38,r.randf_range(5.5,12.9),r.randf()*PI)
	for d in [-1,1]:
		var p=l.on(l.farm+Vector3(5*d,0,-7))
		post(p,3.95)
		cloth(self,p+Vector3.UP*3.31,.89,1.93)
		for i in range(9):
			var h=i*2.78
			prop("stylized_nature_megakit/bush_common_flowers",l.on(l.farm+Vector3(d*5.82,0,-h))-Vector3.UP*.08,r.randf_range(.6,1.23),h)


func signboard(at,title,yaw,mat):
	var p=l.on(at)
	post(p,2.23)
	var y=Vector3.UP*1.72
	box(mat,p+y,Vector3(2.61,.71,.17),yaw)
	box("brass",p+y+Vector3.UP*.34,Vector3(2.65,.047,.19),yaw)
	for side in [0,PI]:
		var text=Label3D.new()
		add_child(text)
		text.text=title
		text.font=Lib.font("fonts/pirataone-regular")
		text.font_size=64
		text.pixel_size=.008
		text.outline_size=8
		text.modulate=Color("ffe8b1")
		text.rotation.y=yaw+side
		text.position=p+y+Vector3(0,0,.098).rotated(Vector3.UP,yaw+side)
		text.visibility_range_end=43

func boards():
	signboard(l.gate+Vector3(l.sign_x*14,0,11.26),"Rill Ford",-.77*l.sign_x,"teal")
	signboard(l.gate+Vector3(-l.sign_x*14,0,11.26),"Toll",.77*l.sign_x,"dark")
	if l.towers.size()>3:
		signboard(l.ridge+Vector3(3,0,31),"Snowcap",-.4,"blue")
	signboard(l.on(Vector3(l.river+l.sign_x*18,0,l.ford+3.8)),"Reed",-PI*.5*l.sign_x,"teal")
	for t in l.towers:
		signboard(l.pt(t,4.2*t.s,0,10.9),t.title,t.yaw-.38*t.s,["red","teal","blue"][t.kind])

func burst(t):
	for i in 3:
		Marks.burst(self,t.bowl+Vector3.UP*(.61+i*.63),"sparks",1.7,GOLD)
	Marks.wave(self,t.bowl+Vector3.UP*.13,4.6,.63,GOLD,.16)

func blaze(n):
	Marks.flame(n,2.3)
	Marks.burst(self,n.position+Vector3.UP*.65,"sparks",1.5,GOLD)
	var smut=CylinderMesh.new()
	smut.radial_segments=10
	smut.top_radius=.48
	smut.bottom_radius=1.38
	smut.height=.24
	mesh(n,smut,mats.dark).position.y=.01
	for i in [-1,1]:
		var tuft=Marks.flame(n,1.27,GOLD,false)
		tuft.position=Vector3(.76*i,.04,-.4*i)

