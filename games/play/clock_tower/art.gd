extends Node3D
const Make = preload("res://kit/items_make.gd")
const Marks = preload("res://kit/marks.gd")
const UP := Vector3.UP
const FLAT := Vector3(1,0,1)
const GOLD := Color("f9bb51")
const IRON := Color("313349")
const BRASS := Color("c47936")
const IVORY := Color("fff1ae")
var g
var r := RandomNumberGenerator.new()
var hue := 0
var tile: Material
var stone: Material
var wood: Material
var surface: Material
var crown: Node3D
var roof_step := 0
var spinners := []
var gizmos := []
var boss_state := ""
var target
var light
var brooch: MeshInstance3D
var blob
var mat_cache := {}
var audio = preload("chimes.gd").new()
var unit := BoxMesh.new()

func setup(game, initial: int, tint: int):
	g = game
	add_child(audio)
	r.seed = initial
	hue = tint
	unit.size = Vector3.ONE
	get_viewport().msaa_3d=Viewport.MSAA_2X
	var we := WorldEnvironment.new()
	var env := Environment.new()
	we.environment = env
	add_child(we)
	env.background_mode = Environment.BG_SKY
	env.sky = Lib.sky(["pure/kloppenheim_02_puresky","pure/qwantani_dusk_2_puresky","pure/qwantani_moon_noon_puresky"][tint])
	env.background_energy_multiplier = [0.56,0.24,0.68][tint]
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = [Color("aec4ff"),Color("dac8ff"),Color("adcaff")][tint]
	env.ambient_light_energy = 0.64
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.1
	env.fog_enabled = true
	env.fog_light_color = [Color("8289bd"),Color("b789a9"),Color("6a82b3")][tint]
	env.fog_light_energy = 0.59
	env.fog_density = 0.0095
	env.fog_sky_affect = 0.23
	env.fog_aerial_perspective = 0.45
	env.fog_height = -7
	env.fog_height_density = 0.11
	env.ssao_enabled = true
	env.ssao_radius = 1.2
	env.ssao_intensity = 2.8
	env.glow_enabled = true
	env.glow_intensity = 0.65
	env.glow_bloom = 0.024
	env.adjustment_enabled = true
	env.adjustment_contrast = 1.13
	env.adjustment_saturation = 1.04
	var sun := DirectionalLight3D.new()
	sun.light_color = [Color("ffe8ba"),Color("ffcf9b"),Color("ffedcd")][tint]
	sun.light_energy = 1.64
	sun.light_specular = 0.42
	sun.rotation = Vector3(-0.68,0.55+2.25*tint,0)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 48.0
	add_child(sun)
	tile = Lib.surface(["stone_tiles/large_grey_tiles_diff_painted","stone_tiles/rock_tile_floor_diff_painted","stone_tiles/granite_tile_04_diff_painted"][hue],null,4.5)
	stone = Lib.surface(["stone_wall/stone_brick_wall_001_diff_painted","stone_wall/rough_block_wall_diff_painted","stone_wall/rustic_stone_wall_02_diff_painted"][hue],null,4.0)
	wood = Lib.surface("planks/weathered_brown_planks_diff_painted",null,3.6)
	surface = Lib.surface("metal/metal_plate_diff_painted",null,2.3)

func put(parent: Node3D, n: Node3D, p: Vector3, rot:=Basis.IDENTITY):
	parent.add_child(n)
	n.transform=Transform3D(rot,p)
	return n

func prop(parent: Node3D,id: String,tall: float,at: Vector3,rot:=Basis.IDENTITY) -> Node3D:
	var n: Node3D = put(parent,Lib.make(id,tall),at,rot)
	if "lantern" in id or "chain" in id or "banner" in id:
		for m in n.find_children("*","MeshInstance3D",true,false):
			m.visibility_range_begin = 1.45
			m.visibility_range_begin_margin = 0.22
	return n

func mat(c: Color, type:="metal") -> Material:
	var key := str(c)+type
	if mat_cache.has(key): return mat_cache[key]
	var m := StandardMaterial3D.new()
	m.albedo_color = c
	m.roughness = 0.42 if type=="metal" else 0.84
	m.metallic = 0.38 if type=="metal" else 0.0
	if type=="lit":
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = 2.0
	if type=="shade":
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat_cache[key] = m
	return m

func block(parent: Node3D, p: Vector3, size: Vector3, m: Material, rot:=Basis.IDENTITY) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	n.mesh = unit
	n.material_override = m
	put(parent,n,p,rot.scaled_local(size))
	return n

func lamp(at: Vector3, c: Color, strength: float, reach: float) -> OmniLight3D:
	var l := OmniLight3D.new()
	add_child(l)
	l.position = at
	l.light_energy = strength*0.73
	l.light_specular = 0.18
	l.light_color = c
	l.omni_range = reach
	l.omni_attenuation = 1.25
	l.distance_fade_enabled = true
	l.distance_fade_begin = 17.0
	l.distance_fade_length = 7.0
	return l

func section(t: Transform3D) -> Node3D:
	return put(self,Node3D.new(),t.origin,t.basis)

func floor_piece(t: Transform3D, w: float, length: float, kind: String, trim: bool):
	var n := section(t)
	var planks := kind in ["outer","bridge","bob"]
	var surf := wood if planks else (surface if kind=="steam" else tile)
	block(n,Vector3(0,-0.33+(0.031 if planks else 0.0),0),Vector3(w,0.63,length),surf)
	block(n,Vector3(0,-0.59,0),Vector3(w+0.08,0.15,length),mat(IRON))
	if trim:
		var edge := maxf(0.3,length-(2.25 if kind=="outer" else 0.03))
		for side in [-1,1]:
			var x: float = side*(w*0.5-0.085)
			block(n,Vector3(x,-0.12,0),Vector3(0.23,0.32,edge),mat(IRON))
			block(n,Vector3(x,0.039,0),Vector3(0.128,0.024,edge),mat(GOLD))
			block(n,Vector3(x*0.84,0,0),Vector3(0.045,0.03,edge),mat(BRASS))
	if kind=="stairs":
		if t.origin.y>g.LEVEL*3: spiral(n,w,length)
		var y := -t.basis.z.y*length
		var steps := ceili(y/0.22)
		var dz := length/steps
		var fix := Basis(Vector3.RIGHT,-asin(-t.basis.z.y))
		for j in steps:
			var at := Vector3(0,-0.14,length*0.5-dz*(j+0.5))
			block(n,at,Vector3(w-0.4,0.28,dz+0.02),tile,fix)
			block(n,at+fix*Vector3(0,0.11,dz*0.5),Vector3(w-0.45,0.055,0.055),mat(GOLD if j%4==0 else BRASS),fix)
	if kind=="court":
		var inset := Make.once("ct_hall",func(m):
			m.color=IRON
			m.turned("metal",Vector3.ZERO,[[0,0],[2.5,0],[2.5,0.012],[0,0.012]],48)
			m.color=GOLD
			m.ring("gold",Vector3.ZERO,2.4,0.057,48)
			m.ring("gold",Vector3.ZERO,1.52,0.033,48)
			m.cut("gold",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*0.02),Make.star(1.26,0.28,8),0.022)
			for j in 24:
				var b := Basis(UP,j*PI/12)
				m.box("gold",Transform3D(b,b*Vector3(0,0.025,2.02)),Vector3(0.12,0.04,0.44 if j%3==0 else 0.22))
		)
		n.add_child(inset)

func court(a: Vector3,d: Vector3,j: int,i: int):
	var n := section(Transform3D(Basis.looking_at(-a*FLAT),a))
	var post := Make.once("ct_foot",func(m):
		m.color=IRON
		m.turned("metal",Vector3.ZERO,[[0,-4.2],[0.92,-4.2],[1.6,-2.1],[3.55,-0.85],[3.62,-0.47],[0,-0.47]],8,true)
		m.color=GOLD
		m.ring("gold",-UP,3.18,0.08,16)
	)
	if j==4:
		post.scale.y=0.27
		post.position.y=-0.42
	n.add_child(post)
	var diagonal := Make.once("ct_spur",func(m):
		m.color=IRON
		m.tube("metal",Vector3(0,-0.9,1.5),Vector3(0,-2.6,6.1),0.42,8)
		m.color=BRASS
		m.tube("gold",Vector3(0,-2.6,5.76),Vector3(0,-0.58,5.76),0.28,8)
	)
	n.add_child(diagonal)
	for side in [-1,1]:
		prop(n,"holiday_bits/lantern",1.75,Vector3(2.4*side,0,2.66))
		lamp(n.transform*Vector3(side*2.6,1.7,2.7),Color("ff9948"),4,5.6)
	if j<4:
		var mark := Make.once("ct_arrow",func(m):
			m.color=Color("ffd660")
			for k in 2:
				for s in [-1,1]:
					m.box("glow",Transform3D(Basis(UP,-s*0.58),Vector3(s*0.34,0.04,-k*0.44)),Vector3(0.88,0.035,0.18))
		)
		put(self,mark,a+d*3.22,Basis.looking_at(d))

func shell(rad: float):
	var height := 54.0
	var base := -44.0
	for j in 4:
		var side: Vector3 = g.corner(j)
		var p := side*(rad+6.65)
		var turret := section(Transform3D(Basis(UP,j*PI/2),p))
		block(turret,UP*((height+base)*0.5),Vector3(6.0,height-base,6.0),stone)
		for k in range(-2,7):
			var jn := k*8.5
			block(turret,UP*jn,Vector3(6.65,0.65,6.65),mat(IRON))
			block(turret,UP*(jn-0.22),Vector3(6.75,0.105,6.75),mat(BRASS))
			for sign_ in [-1,1]:
				var base_p := Vector3(sign_*2.62,jn+4.14,sign_*2.62)
				block(turret,base_p,Vector3(1.15,7.72,1.15),tile)
				block(turret,base_p-UP*3.57,Vector3(1.42,0.45,1.42),mat(BRASS))
		prop(turret,"medieval_hexagon/building_tower_a_blue",11.0,UP*53.5)
		var normal =  (g.corner(j)+g.corner(j+1)).normalized()
		var foot := section(Transform3D(Basis.looking_at(normal),normal*(rad+5.6)))
		block(foot,UP*(-24.3),Vector3(rad*2.0,39.6,2.7),stone)
		for k in 4:
			var c := Vector3((k-1.5)*rad*0.41,-5.8,0.8)
			block(foot,c-11*UP,Vector3(2.7,24,4),tile)
			prop(foot,"ultimate_modular_ruins/arch_round_roundcolumn",13.8,c-UP*13)
	city(rad)

func city(rad: float):
	var city_floor := -30.0
	block(self,UP*(city_floor-1),Vector3(300,2,300),stone)
	for k in 7:
		var distance := rad+19+k*14
		var n := floori(TAU*distance/13.6)
		for j in n:
			var p := Vector3.BACK.rotated(UP,TAU*(j+0.5*r.randf())/n)*distance
			if maxf(absf(p.x),absf(p.z))<rad+11: continue
			var tall := r.randf_range(12,22)+k*2
			var tip := r.randf()<0.28
			var model: String = ["building_home_b_blue","building_home_a_red","building_church_blue","building_tavern_blue"][r.randi()%4]
			if tip:
				tall+=r.randf_range(6,17)+k*1.5
				model="building_tower_a_blue" if j%2 else "building_tower_b_red"
			elif k>=2: continue
			prop(self,"medieval_hexagon/"+model,tall,p+UP*city_floor,Basis(UP,PI*j*0.5))

func pinion(root: Node3D, p: Vector3, size: float, rate: float):
	var n := prop(root,"gear/simple_gear_48c52f2e",size,p-UP*size*0.5)
	var pivot =  put(root,Node3D.new(),p)
	n.reparent(pivot)
	spinners.append([pivot,rate])
	return pivot

func gallery(a: Vector3,b: Vector3,_d: Vector3,out: Vector3,kind: String,i: int):
	var mid := (a+b)*0.5
	var outer := kind in ["aviary","broken","gust"]
	var p =  mid*FLAT+UP*i*g.LEVEL+out*(-0.85 if outer else 6.1)
	var wall := section(Transform3D(Basis.looking_at(out if not outer else -out),p))
	var length := ((a-b)*FLAT).length()
	var width := length-(13.0 if outer else -8.0)
	var span := width/(3 if outer else 5)
	var dy: float = mid.y-p.y
	var feet := dy-0.38
	block(wall,Vector3(0,3.98,0),Vector3(width,16.97,1.48),stone)
	for level in [feet-0.12,feet+5.35]:
		block(wall,UP*level,Vector3(width+0.18,0.55,2.2),mat(IRON))
		block(wall,UP*(level+0.17),Vector3(width+0.21,0.095,2.37),mat(GOLD))
	for k in (range(-1,2) if outer else range(-2,3)):
		var z := 0.83
		var at := Vector3(k*span,feet,z)
		var arch := prop(wall,"ultimate_modular_ruins/arch_gothic_roundcolumn",5.65,at)
		arch.scale.x = (span+0.42)/Lib.size(arch).x
		var c := at+Vector3(0,2.64,0.23)
		if k==0 or (k==-2 and kind=="stairs"):
			clock_window(wall,c,0.86 if outer else 1.05)
		elif abs(k)==2 or kind in ["works","gears","pistons"]:
			var size := minf(3.2,span*0.47)
			pinion(wall,c,size,(1 if k==0 else -1)*0.45)
			pinion(wall,c+Vector3(size*0.6,-size*0.48,0.02),size*0.58,(1 if k!=0 else -1)*0.79)
		else:
			var flag =  "banner_patternc_"+["yellow","blue","red"][i]
			prop(wall,"dungeon_remastered/"+flag,3.46,at+Vector3(0,1.12,0.24),Basis(UP,PI))
			block(wall,at+Vector3(0,4.62,0.18),Vector3(2.4,0.095,0.16),mat(BRASS))
		for side in [-1,1]:
			var x: float = k*span+side*span*0.39
			block(wall,Vector3(x,4.0,0.81),Vector3(0.21,16.8,0.27),mat(BRASS))
			if side>0 or k==-1:
				var socket := Vector3(x,feet+2.4,1.38)
				prop(wall,"halloween_bits/lantern_standing",0.92,socket)
				block(wall,socket-UP*0.13,Vector3(0.9,0.26,1.48),mat(IRON))
				lamp(wall.transform*(socket+UP*0.43+Vector3.BACK*0.35),Color("ff9f45"),5.7,7.2)
		if kind in ["stairs","works","pistons","gears"] or abs(k)>1 or outer: continue
		var brace := at+Vector3(0,-1.65,3.15)
		block(wall,brace,Vector3(0.57,0.62,7.7),mat(IRON),Basis(Vector3.RIGHT,-0.32))
		block(wall,brace-UP*0.28,Vector3(0.45,0.15,7.6),mat(GOLD),Basis(Vector3.RIGHT,-0.32))
	if not outer and kind not in ["vault","gallery"]:
		var at: Vector3 = mid*FLAT-out*4.77+UP*(i*g.LEVEL)
		var n := section(Transform3D(Basis.looking_at(out),at))
		block(n,UP*4,Vector3(1.6,17,1.8),stone)
		for level in [-4.38,12.3]:
			block(n,Vector3(0,level,-5.4),Vector3(1.41,0.53,10.9),mat(IRON))
			block(n,Vector3(0,level-0.16,-5.4),Vector3(1.5,0.09,11.0),mat(GOLD))
		for height in [dy-0.28,dy+4.65]:
			block(n,UP*height,Vector3(2.0,0.53,2.2),mat(IRON))
			block(n,UP*(height+0.25),Vector3(2.1,0.085,2.3),mat(GOLD))
		var hanger := Vector3(0,dy+2.65,-1.22)
		prop(n,"halloween_bits/lantern_hanging",1.32,hanger)
		block(n,hanger+Vector3(0,1.35,0.16),Vector3(0.26,0.12,0.95),mat(BRASS))
		lamp(n.transform*(hanger+UP*0.3+Vector3.FORWARD*0.15),Color("ffbb65"),4.0,7.6)


func wheel(body: Node3D, rad: float, piston: bool):
	var item := Make.once("ct_wheel"+str(piston),func(m):
		m.color=BRASS
		m.cut("gold",Transform3D(Basis(Vector3.RIGHT,PI*0.5),-0.34*UP),Make.gear(2.78,16,0.14),0.55,0.04)
		m.color=IRON
		m.turned("metal",Vector3.ZERO,[[0,-0.08],[2.28,-0.08],[2.21,-0.024],[0,-0.024]],48)
		m.color=GOLD
		m.ring("gold",-UP*0.06,2.27,0.086,48)
		m.ring("gold",-UP*0.02,1.22,0.056,48)
		for j in 8:
			var b := Basis(UP,j*PI/4)
			m.box("gold",Transform3D(b,b*Vector3(0,-0.014,1.68)),Vector3(0.23,0.064,0.91))
		m.color=Color("ffb944") if not piston else Color("7ff7ff")
		m.cut("glow",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.ZERO),Make.gear(0.73,8,0.29),0.035)
		m.color=IRON
		m.tube("metal",-UP*6.6,-UP*0.31,0.86)
		m.color=GOLD
		for j in 4:
			m.ring("gold",-UP*(0.73+j*1.22),0.86,0.11)
	)
	body.add_child(item)
	item.scale = Vector3(rad/2.45,1,rad/2.45)
	if body==g.elevator: return
	var pos:=body.position
	var out := Vector3(signf(pos.x),0,0) if absf(pos.x)>absf(pos.z) else Vector3(0,0,signf(pos.z))
	var mount := Make.once("ct_pump",func(m):
		m.color = IRON
		m.turned("metal",Vector3.ZERO,[[0,-0.52],[0.84,-0.52],[1.23,-0.26],[1.23,0.1],[1.06,0.22],[1.06,1.73],[1.2,1.74],[1.22,2.02],[0,2.02]])
		m.box("metal",Vector3(0,-0.12,-3.35),Vector3(1.02,0.72,7.25))
		m.color=BRASS
		for y in [0.1,0.5,1.55,2.0]:
			m.ring("gold",UP*y,1.11,0.11)
		m.tube("gold",Vector3(0,0,-1.12),Vector3(0,1.73,-6.5),0.22)
	)
	put(self,mount,pos-UP*6.56,Basis.looking_at(out))

func hoist(body: Node3D):
	wheel(body,3.1,true)
	for a in 4:
		var p := Vector3.RIGHT.rotated(UP,a*PI/2)*3.12
		for j in 22:
			prop(self,"mixed_bag_1/chain_hanging_a",2.8,p+UP*(j*2.68-2))
		block(self,p+UP*57,Vector3(0.52,1.25,6.8),mat(IRON),Basis(UP,PI*0.5+a*PI/2))

func station(h: Dictionary, at: Vector3):
	var root := section(Transform3D(Basis.looking_at(h.face),at))
	for s in [-1,1]:
		block(root,Vector3(2.63*s,2.6,0),Vector3(0.66,5.2,0.76),stone)
	block(root,UP*5.2,Vector3(6.2,0.75,1.0),mat(IRON))
	for j in 9:
		block(h.gate,Vector3((j-4)*0.56,0,0),Vector3(0.12,5.2,0.14),mat(BRASS))
	for j in 3:
		prop(root,"mixed_bag_1/chain_hanging_a",1.55,Vector3(1.94,1.66+j*1.37,1.57))
	block(root,Vector3(1.94,5.35,0.98),Vector3(0.65,0.65,1.82),mat(BRASS))
	pinion(root,Vector3(0,5.2,0.62),2.3,0.28)
	var crest := Make.new()
	crest.color=g.HUES[h.level]
	crest.ring("glow",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3(1.94,1.66,1.57)),0.36,0.075)
	crest.ring("glow",Vector3(0,0.04,2.1),1.38,0.055,40)
	root.add_child(crest.node())
	var latch = Make.new()
	latch.color=BRASS
	latch.cut("gold",Vector3(0,0,0.19),Make.gear(0.93,12,0.22),0.18)
	latch.color=IRON
	latch.cut("metal",Vector3(0,0,0.31),Make.circle(0.63),0.12)
	latch.color=g.HUES[h.level]
	latch.cut("glow",Vector3(0,0,0.39),Make.shape(["sun","moon","diamond"][h.level],0.43),0.06)
	h.gate.add_child(latch.node())
	lamp(h.hook.position+UP*1.8,g.HUES[h.level],4,6)

func weight(h: Dictionary,i: int):
	var n: Node3D = h.weight
	var m := Make.new()
	m.color = GOLD
	m.turned("gold",Vector3.ZERO,[[0,0],[0.5,0],[0.6,0.15],[0.54,0.26],[0.45,1.1],[0.56,1.2],[0.5,1.4],[0,1.4]])
	m.color=g.HUES[i]
	m.turned("gem",Vector3.ZERO,[[0.6,0.33],[0.55,0.43],[0.51,0.98],[0.56,1.05]])
	m.color=GOLD
	m.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),UP*1.6),0.32,0.09)
	var body := m.node()
	n.add_child(body)
	h.token = body
	var case_ := section(Transform3D(Basis.looking_at(h.heading),n.position-UP*0.07))
	var trim := Make.new()
	trim.color=IRON
	trim.box("metal",UP*0.09,Vector3(1.62,0.18,1.55))
	for x in [-1,1]:
		for z in [-1,1]:
			trim.color=BRASS
			trim.box("gold",Vector3(x*0.68,0.91,z*0.62),Vector3(0.14,1.77,0.14))
		trim.color=IRON
		trim.box("metal",Vector3(0,0.34,0.69*x),Vector3(1.43,0.42,0.09))
		trim.color=g.HUES[i]
		trim.box("glow",Vector3(0,0.55,0.70*x),Vector3(1.46,0.048,0.13))
	case_.add_child(trim.node())
	h.lid_node = put(case_,Node3D.new(),Vector3(0,1.84,0.71))
	block(h.lid_node,Vector3(0,0.11,-0.71),Vector3(1.62,0.24,1.58),mat(IRON))
	for x in [-1,1]:
		block(h.lid_node,Vector3(x*0.48,0.125,-0.71),Vector3(0.13,0.27,1.59),mat(GOLD))
	var l := lamp(n.position+UP*1.75,g.HUES[i],4.0,6)
	l.reparent(n)
	gizmos.append(body)

func player(h):
	var n := prop(h,"adventurers_2.0/rogue_hooded",1.73,Vector3.ZERO)
	var sk: Skeleton3D = n.find_children("*","Skeleton3D",true,false)[0]
	for j in sk.get_bone_count():
		var name_ := sk.get_bone_name(j).to_lower()
		if "hand" in name_ and ("right" in name_ or name_.ends_with(".r") or name_.ends_with("_r")):
			var rest := n.global_transform.affine_inverse()*sk.global_transform*sk.get_bone_global_rest(j)
			var a := BoneAttachment3D.new()
			sk.add_child(a)
			a.bone_idx=j
			var b := rest.basis.inverse()*Basis(Vector3.RIGHT,-PI/2)
			prop(a,"ultimaterpg/hammer_double_golden",1.13,b*Vector3.DOWN*0.23,b)
			break
	var badge := Make.new()
	badge.color=Color("884427")
	badge.cut("metal",Vector3.ZERO,Make.circle(0.22,24),0.095)
	badge.color=GOLD
	badge.cut("gold",Vector3.BACK*0.05,Make.gear(0.21,10,0.2),0.055,0.008)
	badge.color=IRON
	badge.cut("metal",Vector3.BACK*0.086,Make.circle(0.135,20),0.033,0.007)
	badge.color=IVORY
	badge.cut("glow",Vector3.BACK*0.11,Make.star(0.122,0.38,4),0.021,0.002)
	brooch=badge.node()
	put(h,brooch,Vector3(0,0.64,0.39),Basis(Vector3.RIGHT,-0.14))
	light=lamp(h.position,Color("ffdb91"),1.65,5)
	return n

func enemy(f):
	if f.boss:
		regulator(f)
		return prop(f,"cyberpunkgamekit/robot_enemy_large",3.85,Vector3.ZERO)
	if f.flying: return prop(f,"ultimate_monsters/pigeon_2555",0.9,Vector3.ZERO)
	return prop(f,"cyberpunkgamekit/robot_enemy",1.54,Vector3.ZERO)

func dial(n):
	var m := Make.new()
	m.color=BRASS
	m.cut("gold",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*-0.51),Make.gear(8.99,48,0.09),0.84,0.04)
	m.color=IRON
	m.turned("metal",Vector3.ZERO,[[0,-0.13],[8.24,-0.13],[8.24,0.0],[0,0.0]],96)
	m.color=GOLD
	for s in [1.6,4.7,5.0,6.83,7.9,8.25]:
		m.ring("gold",-UP*0.02,s,0.07,80)
	m.cut("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),UP*0.02),Make.star(4.36,0.3,12),0.045)
	for j in 60:
		var b := Basis(UP,j*PI/30)
		m.color=IVORY if j%5==0 else BRASS
		m.box("glow" if j%5==0 else "gold",Transform3D(b,b*Vector3(0,0.024,7.36)),Vector3(0.14,0.044,0.83 if j%5==0 else 0.38))
		if j%5==0:
			var lab := Label3D.new()
			lab.font=Lib.font("fonts/cinzel-variable")
			lab.text=["XII","XI","X","IX","VIII","VII","VI","V","IV","III","II","I"][j/5]
			lab.font_size=96
			lab.pixel_size=0.014
			lab.modulate=IVORY
			put(n,lab,b*Vector3(0,0.05,-5.93),b*Basis(Vector3.RIGHT,-PI/2))
	n.add_child(m.node())
	target = Marks.ground(self,"circle",n.position,0.0,2.15)
	target.visible=false
	for j in 8:
		var b := Basis(UP,j*PI/4)
		var p: Vector3 = n.position+b*Vector3(0,-1.0,6.3)
		block(self,p-UP*6,Vector3(0.65,12,0.84),mat(IRON),b)
		var brace := Make.once("ct_cage",func(maker):
			maker.color=BRASS
			maker.tube("gold",Vector3(0,0,1.1),Vector3(0,-4.6,-0.8),0.24)
			maker.tube("gold",Vector3(0,-4.6,-0.8),Vector3(0,-4.6,1.1),0.19)
		)
		put(self,brace,p,b)

func detour(n):
	var m := Make.new()
	m.color=Color("53ff9b")
	m.turned("gem",UP*1.1,[[0,-0.53],[0.41,0.1],[0.28,0.36],[0,0.54]],6,true)
	m.color=IVORY
	m.ring("gold",UP*0.07,0.9,0.055)
	n.add_child(m.node())
	var l := lamp(n.position+UP,Color("51ff94"),3,3.5)
	l.reparent(n)

func hazard(t):
	if t.type=="bob":
		for side in [-1,1]:
			block(t.node,Vector3(side*3,2.42,0),Vector3(0.32,5.7,0.54),mat(IRON))
			block(t.node,Vector3(side*3,4.3,0),Vector3(0.48,0.13,0.66),mat(GOLD))
		block(t.node,UP*5.14,Vector3(6.8,0.44,0.65),mat(BRASS))
		var pivot: Node3D = put(t.node,Node3D.new(),UP*5.05)
		var m := Make.new()
		m.color=GOLD
		m.box("gold",-UP*2.05,Vector3(0.19,4.1,0.24))
		m.cut("gold",-UP*4.15,Make.gear(0.98,16,0.11),0.58)
		for side in [-1,1]:
			m.color=IRON
			m.cut("metal",Vector3(0,-4.15,side*0.31),Make.circle(0.75,32),0.09)
			m.color=Color("ff5128")
			m.cut("glow",Vector3(0,-4.15,side*0.38),Make.star(0.66,0.46,6),0.056)
		pivot.add_child(m.node())
		t.pivot = pivot
	elif t.type=="steam":
		t.grate = block(t.node,UP*0.087,Vector3(3.6,0.064,1.27),mat(Color("ff502a"),"lit"))
		for k in 12:
			block(t.node,Vector3((k-5.5)*0.3,0.09,0),Vector3(0.185,0.12,1.35),mat(IRON))
		for side in [-1,1]: block(t.node,Vector3(0,0.12,side*0.71),Vector3(3.96,0.19,0.14),mat(BRASS))
		t.plume = 0
	else:
		t.stream = []
		for k in 14:
			var gust := block(t.node,Vector3(0,0.4,0),Vector3(1.2+k%4*0.32,0.042,0.038),mat(Color("aff5ff87"),"shade"))
			t.stream.append(gust)

func move_trap(t,phase,cycle):
	if t.type=="bob":
		t.pivot.rotation.z=asin(3.2*phase/4.15)
		var eye: Vector3=t.pivot.to_local(g.view.position)
		t.pivot.visible = eye.distance_to(Vector3(0,clampf(eye.y,-4.15,0.0),0))>1.28
	elif t.type=="steam":
		t.grate.visible=phase>-0.3
		if phase>0.53 and t.plume<g.clock and g.hero.position.distance_to(t.at)<18:
			t.plume=g.clock+0.075
			for k in 3:
				var p: Vector3 = t.node.transform*Vector3((k-1)*1.1,0.25,0)
				Marks.burst(self,p,"smoke",1.4,Color("fff2ce"))
	else:
		for k in t.stream.size():
			t.stream[k].global_position=t.at+t.edge*(fposmod(cycle*6.8+k*3.26,8)-4)+UP*(0.2+0.28*(k%7))+t.node.basis.z*(k*0.74-4.7)

func relax(f):
	Marks.glow(f.model,Color(),0)
	f.remove_meta("alarm")

func warn(f):
	audio.sound("note",-13,1.78)
	f.set_meta("alarm",true)
	Marks.say(f,"!",2.0,Color("ff5825"))
	Marks.glow(f.model,Color("ff4126"),0.82)

func battle(f):
	var double_hit: bool = f.hp*2<=f.full
	target.visible = f.mode=="warn" and (f.index%2 or double_hit)
	target.position = f.mark
	target.fill=clampf(f.beat/0.36,0.0,1.0)
	if f.mode=="strike" and f.wave>0 and f.wave<0.17:
		Marks.wave(self,f.position,9.5,9.5/(6.8+Yard.hard*2),Color("ff642b"),0.9)
	if f.mode!=boss_state:
		boss_state=f.mode
		if f.mode=="strike":
			audio.sound("thud",-4)
			if f.index%2 or double_hit: Marks.burst(self,f.mark,"sparks",2.6,Color("ff5522"))
			Marks.glow(f.model,Color(),0)
		elif f.mode=="warn":
			audio.sound("bell",-7,1.25)
			Marks.glow(f.model,Color("ff4326"),0.6)
		elif f.mode=="rest": Marks.glow(f.model,Color("21e5cf"),0.42)


func take(h):
	audio.sound("bell" if h.hung else "note",-8,1.2+h.level*0.2)
	if h.taken and not h.latched and not h.has("cargo"):
		h.cargo = h.token.duplicate()
		put(g.hero,h.cargo,Vector3(0,0.48,0.35))
		h.cargo.scale = Vector3.ONE*0.39
	if h.latched and h.has("cargo"): h.cargo.visible=false
	Marks.burst(self,g.hero.position+UP,"stars",1.5,g.HUES[h.level])

func hurt(model):
	audio.sound("clash",-9,0.87)
	Marks.flash(model)
	Marks.burst(self,model.global_position+UP,"sparks")

func finish():
	shadow()

func animate(_dt):
	ground_shadow()
	audio.music(g)
	if crown:
		crown.visible=g.boss.hp>0
		crown.rotation.y=g.clock*(1.55 if g.boss.hp*2<=g.boss.full else 0.6)
	brooch.visible = g.hero.dodge<0.5 and not g.hero.dead
	brooch.position.z=0.39+0.07*clampf(g.hero.speed.length()/5,0,1)
	for house in g.houses:
		if house.taken and not house.latched: brooch.visible=false
	light.position = g.hero.position+UP*2.5+g.view.basis.z*1.7
	for a in gizmos: a.rotation.y = g.clock*1.6
	for pair in spinners: pair[0].rotation.z = g.clock*pair[1]
	for h in g.houses:
		if h.lid>0: h.lid_node.rotation.x = h.lid*1.83

func clock_window(parent: Node3D,at: Vector3,scale_: float):
	var n := Make.once("ct_face",func(m):
		m.color=GOLD
		m.cut("gold",Vector3.ZERO,Make.gear(2.02,28,0.08),0.25)
		m.color=IRON
		m.cut("metal",Vector3.BACK*0.14,Make.circle(1.77,48),0.13)
		m.color=BRASS
		m.cut("gold",Vector3.BACK*0.21,Make.star(1.03,0.36,12),0.03)
		for size in [1.13,1.7]:
			m.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.BACK*0.21),size,0.04,56)
		m.color=IVORY
		for j in 60:
			var b := Basis(Vector3.BACK,TAU*j/60)
			m.box("glow",Transform3D(b,b*Vector3(0,1.47,0.24)),Vector3(0.094 if j%5==0 else 0.035,0.33 if j%5==0 else 0.14,0.04))
		m.color=GOLD
		for a in [PI/30,PI/6]:
			var b := Basis(Vector3.BACK,a)
			var length := 1.5 if a<0.2 else 0.98
			m.box("gold",Transform3D(b,b*Vector3(0,length*0.38,0.33)),Vector3(0.105,length*1.2,0.1))
		m.ball("gold",Vector3.BACK*0.34,0.16)
	)
	put(parent,n,at)
	n.scale = Vector3.ONE*scale_

func shadow():
	blob=MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2(1.8,1.8)
	blob.mesh=plane
	var m:= ShaderMaterial.new()
	m.shader=Shader.new()
	m.shader.code="""shader_type spatial;
render_mode unshaded,depth_draw_never;
void fragment(){
	float r=length(UV-0.5)*2.0;
	ALBEDO=vec3(0.015,0.005,0.025);
	ALPHA=0.72*(1.-smoothstep(0.23,1.,r));
}"""
	blob.material_override=m
	blob.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(blob)

func ground_shadow():
	var p: Vector3=g.hero.position+UP*0.52
	var hit:=get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p,p-UP*6.4,1))
	blob.visible=not hit.is_empty()
	if not hit: return
	var norm: Vector3=hit.normal
	blob.position=hit.position+UP*0.125
	blob.basis=Basis(Quaternion(UP,norm)) if norm.y>0.1 else Basis.IDENTITY
	blob.scale*=1.0-clampf(p.distance_to(hit.position)*0.08,0.0,0.5)

func spiral(n: Node3D,w: float,length: float):
	var end := n.transform*Vector3(0,0,-length*0.5)
	var radial := (end*FLAT).normalized()
	var pier := end+radial*(w*0.5+0.64+(1.34 if roof_step>=12 else 0.0))
	var base := 46.4
	var post := section(Transform3D(Basis.looking_at(radial),pier))
	var drop := end.y-base
	block(post,Vector3(0,-drop*0.5,0),Vector3(0.91,drop,0.95),stone)
	for height in [-1.7,-0.7,0.5]:
		block(post,UP*height,Vector3(1.21,0.32,1.21),mat(IRON))
		block(post,UP*(height+0.13),Vector3(1.23,0.08,1.23),mat(GOLD))
	block(post,Vector3(0,-0.8,1.5),Vector3(0.84,0.48,3.75),mat(IRON))
	if roof_step%2==0:
		prop(post,"halloween_bits/lantern_standing",1.18,UP*0.67)
		lamp(pier+UP*1.15+radial*-0.7,Color("ffab48"),4,5.8)
	else:
		prop(post,"dungeon_remastered/banner_patternc_red",2.5,Vector3(0,-3.2,0.61),Basis(UP,PI))
	var rail_x := (w*0.5-0.04)*signf(n.basis.x.dot(radial))
	var rail := block(n,Vector3(rail_x,0.72,0),Vector3(0.125,0.14,length-0.34),mat(BRASS))
	rail.visibility_range_begin=1.0
	for k in 5:
		block(n,Vector3(rail_x,0.36,(length-0.52)*(0.25*k-0.5)),Vector3(0.093,0.75,0.093),mat(IRON))
	roof_step+=1

func regulator(f):
	var m := Make.new()
	m.color=BRASS
	m.turned("gold",Vector3.ZERO,[[0.72,3.35],[1.04,3.5],[1.08,3.63],[0.84,3.69],[0.69,3.79],[0.69,4.0],[0,4.0]],24)
	m.color=IRON
	m.ring("metal",UP*3.8,0.74,0.095)
	m.color=GOLD
	m.cut("gold",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*4.01),Make.gear(1.12,12,0.18),0.22)
	for j in 6:
		var b := Basis(UP,j*PI/3)
		m.color=IRON
		m.tube("metal",b*Vector3(0,3.87,0.7),b*Vector3(0,4.47,0.96),0.116,8,0.072)
		m.color=Color("ffaf4c")
		m.ball("glow",b*Vector3(0,4.5,0.96),0.133)
	m.color=Color("ff6d36")
	m.turned("gem",UP*4,[[0.45,0],[0.43,0.25],[0,0.84]],8,true)
	crown=m.node()
	f.add_child(crown)
	for side in [-1,1]:
		var rot := Basis(UP,side*PI*0.5)
		var p := Vector3(side*1.45,2.37,0)
		var e := Make.new()
		e.color=IRON
		e.tube("metal",Vector3(-side*0.64,0,0),Vector3(side*0.19,0,0),0.49)
		e.color=GOLD
		e.cut("gold",Transform3D(rot,Vector3.ZERO),Make.gear(0.77),0.26)
		e.color=Color("fd7a35")
		e.ball("gem",Vector3(side*0.25,0,0),0.28)
		put(f,e.node(),p)

