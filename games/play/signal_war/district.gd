extends Node3D
var rng := RandomNumberGenerator.new()
var town
var base := Transform3D.IDENTITY
var mats := {}
var batches := {}
var clumps := {}
var ground: Color
var plaster := ["f5c477","e99363","ecb89c","78b8b2","d78868","eddaaa"]
var boards := ["346279","2b716d","9f3832","468c96","598358"]
const INK := Color("29364b")
const WOOD := Color("6e3f32")
const SILL := Color("ffe2aa")
const RED := Color("c44430")
const STONE := Color("948175")

func pick(a: Array):
	return a[rng.randi()%a.size()]

func texture(k: String, name_: String, size: float):
	var m: StandardMaterial3D = Lib.surface(name_,null,size).duplicate()
	m.vertex_color_use_as_albedo = true
	m.vertex_color_is_srgb = true
	mats[k] = m

func face(a: Vector3,b: Vector3,c: Vector3,d: Vector3,tone: Color,k := "paint"):
	if not batches.has(k):
		batches[k] = [PackedVector3Array(),PackedVector3Array(),PackedColorArray(),PackedInt32Array()]
	var data: Array = batches[k]
	var n: Vector3 = base.basis*((c-a).cross(b-a)).normalized()
	var i: int = data[0].size()
	for p in [a,b,c,d]:
		data[0].append(base*p)
		data[1].append(n)
		data[2].append(tone)
	data[3].append_array(PackedInt32Array([i,i+1,i+2,i,i+2,i+3]))

func box(pos: Vector3,size: Vector3,col: Color,k := "paint",rot := Basis.IDENTITY):
	var x := rot.x*size.x/2
	var y := rot.y*size.y/2
	var z := rot.z*size.z/2
	for v in [[x,y,z],[y,z,x],[z,x,y]]:
		var a: Vector3 = v[0]
		var b: Vector3 = v[1]
		var c: Vector3 = v[2]
		for s in [-1,1]:
			var q: Vector3 = pos+a*s
			face(q-b-c*s,q-b+c*s,q+b+c*s,q+b-c*s,col,k)

func beam(a: Vector3,b: Vector3,w: float,tone: Color):
	var v := b-a
	box((a+b)*0.5,Vector3(w,w,v.length()),tone,"paint",Basis.looking_at(v,Vector3.RIGHT if absf(v.normalized().y)>0.99 else Vector3.UP))

func prop(id: String,at: Vector3,h: float,yaw := 0.0):
	if not clumps.has(id):
		clumps[id] = []
	clumps[id].append(base*Transform3D(Basis(Vector3.UP,yaw).scaled(Vector3.ONE*h),at))

func finish():
	for k in batches:
		var m := ArrayMesh.new()
		var data: Array = batches[k]
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = data[0]
		a[Mesh.ARRAY_NORMAL] = data[1]
		a[Mesh.ARRAY_COLOR] = data[2]
		a[Mesh.ARRAY_INDEX] = data[3]
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,a)
		var node := MeshInstance3D.new()
		node.mesh = m
		node.material_override = mats[k]
		add_child(node)
	batches.clear()
	for id in clumps:
		var orig := Lib.make(id,1.0)
		add_child(orig)
		for piece in orig.find_children("*","MeshInstance3D",true,false):
			var mm := MultiMesh.new()
			mm.transform_format = MultiMesh.TRANSFORM_3D
			mm.mesh = piece.mesh
			if "tree" in id or "bush" in id:
				mm.mesh = piece.mesh.duplicate()
				for j in mm.mesh.get_surface_count():
					var leaves: StandardMaterial3D = piece.get_active_material(j).duplicate()
					leaves.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_DITHER
					leaves.distance_fade_min_distance = 1.65
					leaves.distance_fade_max_distance = 2.85
					mm.mesh.surface_set_material(j,leaves)
			mm.instance_count = clumps[id].size()
			for i in mm.instance_count:
				mm.set_instance_transform(i,clumps[id][i]*piece.global_transform)
			var node := MultiMeshInstance3D.new()
			node.multimesh = mm
			add_child(node)
		orig.free()
	clumps.clear()

func build(g, seed_: int):
	town = g.town
	rng.seed = seed_
	var flat := StandardMaterial3D.new()
	flat.vertex_color_use_as_albedo = true
	flat.vertex_color_is_srgb = true
	flat.cull_mode = BaseMaterial3D.CULL_DISABLED
	flat.roughness = 0.94
	mats.paint = flat
	texture("stone","cobblestones/cobblestone_floor_08_diff_toon",3.15)
	texture("brick","brick_wall/red_brick_diff_toon",2.5)
	texture("wall","plaster/white_plaster_02_diff_toon",3.5)
	ground = Color(pick(["e4bb85","daaa7b","e7bc98"]))
	var road := ShaderMaterial.new()
	road.shader = preload("road.gdshader")
	road.set_shader_parameter("pave",mats.stone.albedo_texture)
	mats.road = road
	box(Vector3(0,-0.61,0),Vector3(116,1.21,116),ground,"road")
	for lot in town.lots:
		building(lot)
	for b in town.breaks:
		base = Transform3D(Basis(Vector3.UP,0 if b[1] else PI/2),b[0])
		if b[2]<1.5:
			prop("toonshootergamekit/sack_trench",Vector3.ZERO,1.15)
			prop("toonshootergamekit/debris_papers",Vector3(-0.5,0.008,1.0),0.004,0.54)
		else:
			box(Vector3(0,0.95,0),Vector3(2.6,1.9,0.65),Color("eca774"),"brick")
			for j in 5:
				box(Vector3(j*0.52-1.04,1.91,0),Vector3(0.49,0.16,0.73),STONE.lightened(rng.randf()*0.25))
			box(Vector3(0,1.17,0),Vector3(1.4,0.66,0.68),Color("31656a"))
			for s in [-1,1]:
				box(Vector3(s*0.28,1.2,0),Vector3(0.48,0.12,0.7),SILL,"paint",Basis(Vector3.BACK,-s*0.53))
	base = Transform3D.IDENTITY
	for way in town.roads:
		var a: Vector3 = town.sites[way[0]]
		var b: Vector3 = town.sites[way[1]]
		if rng.randf()<0.42 and (a+b).distance_to(town.bridge*2)>7:
			var e := a.direction_to(b).cross(Vector3.UP)*4.1
			var p := (a+b)*0.5+Vector3.UP*rng.randf_range(4.7,6.0)
			flags(p-e,p+e)
		for j in 8:
			var p := a.lerp(b,rng.randf())
			p += a.direction_to(b).cross(Vector3.UP)*rng.randf_range(-3.4,3.4)
			box(p+Vector3.UP*0.012,Vector3(rng.randf_range(0.06,0.26),0.018,0.09),pick([STONE,SILL,WOOD]).lightened(0.14),"paint",Basis(Vector3.UP,rng.randf()*PI))
		if rng.randf()<0.28:
			prop("toonshootergamekit/debris_papers_a4f3",(a+b)*0.5+Vector3.UP*0.012,0.0025,rng.randf()*TAU)
	base = Transform3D(Basis.IDENTITY,town.bridge)
	for i in 21:
		box(Vector3((i-10)*0.394,0.0,0),Vector3(0.387,0.21,2.58),WOOD.lightened(rng.randf()*0.28))
	for s in [-1,1]:
		box(Vector3(0,-0.19,1.24*s),Vector3(8.4,0.32,0.19),INK)
		for i in 6:
			box(Vector3((i-2.5)*1.6,0.45,1.24*s),Vector3(0.126,1.03,0.1),WOOD)
		box(Vector3(0,0.98,1.24*s),Vector3(8.35,0.09,0.126),RED)
		box(Vector3(0,0.65,1.24*s),Vector3(8.35,0.056,0.06),SILL)
	base = Transform3D.IDENTITY
	valley()
	finish()

func flags(a: Vector3,b: Vector3):
	for p in [a,b]:
		beam(Vector3(p.x,0,p.z),p+Vector3.UP*0.24,0.1,WOOD)
	var prev := a
	for i in range(1,18):
		var point := a.lerp(b,i/17.0) - Vector3.UP*0.86*sin(PI*i/17.0)
		beam(prev,point,0.029,INK)
		var toe := (prev+point)*0.5 - Vector3.UP*rng.randf_range(0.34,0.62)+Vector3(0.06,0,0.11)
		face(prev.lerp(point,0.12),prev.lerp(point,0.88),toe,toe,pick([RED,Color("ffd048"),Color("359ba6"),SILL]))
		prev = point

func building(lot: Array):
	var p: Vector3 = lot[0]
	var w: float = lot[1]
	var l: float = lot[2]
	var h: float = lot[3]
	var kind: int = lot[4]
	var tint := Color(pick(plaster))
	var shutter := Color(pick(boards))
	base = Transform3D(Basis.IDENTITY,p)
	box(Vector3(0,-0.065,0),Vector3(w+1.1,0.17,l+1.1),Color("ffe3bc"),"stone")
	for s in [-1,1]:
		for j in range(1,6):
			if kind==0 and lot[5]==s:
				continue
			var v := Vector3(s*(w/2+0.46),0,l*(j/6.0-0.5))
			if rng.randf()<0.46:
				prop("ultimatenature/bush_1",v,rng.randf_range(0.4,1.1))
			else:
				prop("ultimatenature/grass_2",v,rng.randf_range(0.2,0.42))
	if kind==1:
		for s in [-1,1]:
			var height := 1.2 if s==1 else 3.2
			base = Transform3D(Basis(Vector3.UP,PI if s<0 else 0.0),p+Vector3.BACK*s*(l/2-0.45))
			box(Vector3.UP*height/2,Vector3(w,height,0.9),Color("ecc6ab"),"brick")
			box(Vector3.UP*height*0.28,Vector3(w+0.02,height*0.56,0.92),tint,"wall")
			for i in int(w/0.5):
				var x := -w/2+0.25+i*0.5
				var count := int(1+cos(i*0.4)*1.8+rng.randf()*1.6)
				for row in count:
					box(Vector3(x,height+0.12+row*0.25,0),Vector3(0.485,0.239,0.84),pick([tint,RED,STONE]))
			prop("toonshootergamekit/debris_pile",Vector3(-0.6,0.026,-1.18),0.16)
			prop("ultimatenature/bush_2",Vector3(w/2,0,-0.4),1.06)
			if s<0:
				prop("ultimatenature/commontree_autumn_2",Vector3(-w/2,0,-0.75),7.2)
			else:
				if l>7:
					prop("toonshootergamekit/broken_car",Vector3(0,0,-1.32),1.15,PI/2)
		return
	box(Vector3.UP*h/2,Vector3(w,h,l),tint,"wall")
	box(Vector3.UP*0.45,Vector3(w+0.16,0.9,l+0.16),Color("debfa4"),"stone")
	box(Vector3.UP*h,Vector3(w+0.33,0.17,l+0.33),SILL)
	if kind==0:
		var run := minf(l,6.2)
		for j in 16:
			var step := float(j+1)/16
			box(Vector3(lot[5]*(w/2+1.1),h*step/2,l/2-run*(step-1.0/32)),Vector3(2,h*step,run/16.0),Color("efca9c"),"stone")
		box(Vector3(0,h+0.12,0),Vector3(w+0.16,0.09,l+0.16),Color("d99572"),"brick")
		for s in [-1,1]:
			for i in int(w):
				if rng.randf()<0.16:
					box(Vector3(i-w/2+0.52,h+0.4,s*(l/2-0.09)),Vector3(0.97,0.6,0.36),Color.WHITE,"brick")
					continue
				var v := Vector3(i-w/2+0.52,h+0.47,s*(l/2-0.09))
				box(v,Vector3(0.98,0.7,0.34),tint,"wall")
				box(v+Vector3.UP*0.38,Vector3(1,0.12,0.42),SILL)
	elif kind==2:
		for i in int(w*1.8):
			var v := Vector3(-w/2+i*0.54+0.27,h,0)
			var ch := 1.5+sin(i*0.75)*1.45+rng.randf()
			box(v+Vector3(0,ch/2,-l/2+0.24),Vector3(0.53,ch,0.48),tint,"brick")
		for i in 5:
			var v := Vector3(-w/2+(i+0.5)*w/5,h,0)
			beam(v+Vector3(0,rng.randf()*2,-l/2),v+Vector3(0,0,l*rng.randf_range(-0.2,0.5)),0.16,WOOD)
	else:
		var roof: Color = pick([Color("ba4e37"),Color("863e2b"),Color("396071")])
		for s in [-1,1]:
			var pitch := 0.36
			var rot := Basis(Vector3.RIGHT,s*pitch)
			box(Vector3(0,h+l/4*tan(pitch),s*l/4),Vector3(w+0.84,0.24,l/(2*cos(pitch))+0.76),roof,"paint",rot)
			for j in int(w*2):
				box(Vector3(j*0.5-w*0.5+0.2,h+l/4*tan(pitch)+0.13,s*l/4),Vector3(0.064,0.084,l/(2*cos(pitch))+0.68),roof.lightened(0.09),"paint",rot)
			var a := Vector3(w/2*s,h,-l/2)
			var b := Vector3(w/2*s,h+l/2*tan(pitch),0)
			var c := Vector3(w/2*s,h,l/2)
			face(a,b,c,c,tint)
		var chimney := Vector3(w*0.23,h+l*0.18,0.1)
		box(chimney,Vector3(0.8,3,0.76),Color.WHITE,"brick")
		box(chimney+Vector3.UP*1.55,Vector3(1,0.22,0.94),INK)
	for side in 4:
		var normal := Basis(Vector3.UP,side*PI/2)
		if kind==0 and normal.z.x*lot[5]>0.5:
			continue
		var wide := w if side%2==0 else l
		base = Transform3D(normal,p+normal.z*(l/2 if side%2==0 else w/2))
		front(wide,h,shutter,kind)
		if side==0 and not (kind==0 and lot[5]>0):
			prop(pick(["ultimatenature/birchtree_2","ultimatenature/birchtree_autumn_3"]),Vector3(wide/2-0.24,0,0.9),rng.randf_range(4.9,7.6))

func front(w: float,h: float,shutter: Color,kind: int):
	var count := maxi(1,roundi(h/3))
	var cols := 2 if w<7.5 else 3
	for level in count:
		var y := level*3.0
		if level>0:
			box(Vector3(0,y,0),Vector3(w+0.12,0.16,0.17),SILL)
		for j in cols:
			var x := w*((j+0.5)/cols-0.5)
			var door := j==0 and level==0
			var v := Vector3(x,1.54+y,0.04)
			if door:
				box(Vector3(x,1.21,0.07),Vector3(1.58,2.42,0.17),SILL)
				box(Vector3(x,1.11,0.18),Vector3(1.28,2.22,0.14),WOOD)
				for i in 5:
					box(Vector3(x+i*0.25-0.5,1.1,0.255),Vector3(0.235,2.13,0.035),shutter)
				box(Vector3(x+0.38,1.04,0.34),Vector3(0.16,0.12,0.12),SILL)
				continue
			box(v,Vector3(1.29,1.56,0.1),SILL)
			box(v+Vector3.BACK*0.057,Vector3(1.06,1.36,0.12),INK)
			box(v+Vector3(0,-0.74,0.12),Vector3(1.48,0.17,0.36),SILL)
			if level==1 and kind==3:
				balcony(v,shutter)
			elif kind in [0,4] and j==cols-1:
				flowers(v)
			if kind==2 and rng.randf()<0.7:
				for s in [-1,1]:
					beam(v+Vector3(-0.57,0.54*s,0.17),v+Vector3(0.54,-0.52*s,0.17),0.16,WOOD)
			else:
				box(v+Vector3(0,0.08,0.14),Vector3(1.09,0.06,0.04),SILL)
				box(v+Vector3(0,0,0.14),Vector3(0.06,1.38,0.04),SILL)
				for s in [-1,1]:
					var q := v+Vector3(0.76*s,0,0.088)
					box(q,Vector3(0.42,1.42,0.085),shutter)
					for a in [-1,1]:
						box(q+Vector3(0,a*0.46,0.062),Vector3(0.41,0.1,0.07),shutter.darkened(0.38))
	if kind!=2 and rng.randf()<0.55:
		var cloth: Color = pick([RED,shutter,Color("ff941c")])
		for i in 11:
			var x := (i-5)*(w-0.8)/11
			var tone := SILL if i%2 else cloth
			box(Vector3(x,2.6,0.72),Vector3((w-0.8)/11+0.002,0.09,1.61),tone,"paint",Basis(Vector3.RIGHT,0.32))
			box(Vector3(x,2.23,1.46),Vector3((w-0.8)/11,0.25,0.08),tone)
	else:
		if h>3 and kind!=2:
			placard(-w*0.5+w*0.5/cols,shutter)
		for j in 7:
			box(Vector3(rng.randf_range(-w/2,w/2),rng.randf_range(0.96,h-0.2),0),Vector3(0.41,0.19,0.041),Color("b5664d"))
	if kind==2:
		prop("toonshootergamekit/debris_pile",Vector3(0,0.02,0.8),0.13)

func balcony(v: Vector3,tint: Color):
	var p := v+Vector3(0,-1.26,0.39)
	box(p,Vector3(1.99,0.14,0.96),WOOD)
	for j in 8:
		box(p+Vector3(j*0.27-0.945,0.42,0.42),Vector3(0.075,0.84,0.08),tint.darkened(0.3))
	box(p+Vector3(0,0.84,0.42),Vector3(2.03,0.12,0.13),SILL)
	for s in [-1,1]:
		beam(p+Vector3(0.9*s,0,-0.38),p+Vector3(0.9*s,0.8,0.44),0.1,tint)
		box(p+Vector3(0.95*s,0.84,0),Vector3(0.13,0.12,0.92),SILL)

func flowers(v: Vector3):
	var foot := v+Vector3(0,-0.77,0.28)
	box(foot,Vector3(1.32,0.25,0.39),RED)
	box(foot+Vector3.UP*0.1,Vector3(1.37,0.06,0.42),Color("e6884e"))
	for j in 3:
		prop("ultimatenature/bush_1",foot+Vector3((j-1)*0.418,0.06,0),0.294,0.3*j)
		for i in 3:
			var s := Vector3((j-1)*0.418+(i-1)*0.12,0.24+sin(j*5+i)*0.082,0.22)
			box(foot+s,Vector3(0.11,0.096,0.086),pick([Color("ffbe32"),Color("fb4964"),Color("ffeac8")]),"paint",Basis(Vector3.BACK,i*0.42))

func placard(x: float,tone: Color):
	var v := Vector3(x,2.65,0.095)
	box(v,Vector3(1.9,0.54,0.18),WOOD)
	box(v+Vector3.BACK*0.091,Vector3(1.8,0.46,0.06),tone.darkened(0.4))
	box(v+Vector3.BACK*0.14,Vector3(0.47,0.31,0.05),SILL)
	for s in [-1,1]:
		beam(v+Vector3(0,0,0.18),v+Vector3(s*0.22,0.13,0.18),0.031,RED)
		for j in 3:
			box(v+Vector3(s*(0.5+j*0.055),j*0.107-0.095,0.135),Vector3(0.37+j*0.04,0.064,0.06),Color("ffb333"))

func valley():
	for side in 4:
		var rot := Basis(Vector3.UP,side*PI/2)
		var p: Vector3 = (town.point(0,0)+town.point(4,4))*0.5
		var w: float = (town.xs[-1]-town.xs[0] if side%2==0 else town.zs[-1]-town.zs[0])+10.0
		var depth: float = (town.zs[-1]-town.zs[0] if side%2==0 else town.xs[-1]-town.xs[0])+10.0
		base = Transform3D(rot,p+rot.z*depth*0.5)
		box(Vector3(0,1.2,0.36),Vector3(w+1,2.4,0.72),Color("decdb9"),"stone")
		box(Vector3(0,2.45,0.36),Vector3(w+1,0.2,0.82),SILL)
		for j in 4:
			var x := w*(j-1.5)/4
			box(Vector3(x,1.4,-0.04),Vector3(1.23,1.83,0.11),RED if j%2 else Color("276f84"))
			for s in [-1,1]:
				beam(Vector3(x,1.64,-0.114),Vector3(x+s*0.45,1.26,-0.114),0.105,SILL)
				beam(Vector3(x,1.1,-0.114),Vector3(x+s*0.45,0.72,-0.114),0.105,SILL)
		for i in int(w/3):
			var x := i*3-w/2
			var h := rng.randf_range(3.7,10.0)
			prop("ultimatenature/pinetree_3",Vector3(x,0,2.8),h,rng.randf()*TAU)
			if i%4==1:
				prop("ultimatenature/bush_2",Vector3(x,0,-0.46),1.35)
				box(Vector3(x,1.42,0.18),Vector3(0.76,2.84,1.04),SILL)
		if side%2==1:
			prop("farmbuildings/watertower",Vector3(0,0,6),16.0)
		else:
			prop("medieval_hexagon/building_windmill_red",Vector3(15,0,6),15.0)
	base = Transform3D.IDENTITY
	for i in 32:
		var p := Vector3.BACK.rotated(Vector3.UP,TAU*i/32)*rng.randf_range(76,108)
		var peak := p+Vector3.UP*rng.randf_range(16,54)
		var col := Color("627089").lightened(rng.randf()*0.18)
		for j in 7:
			var a := p+Vector3.BACK.rotated(Vector3.UP,TAU*j/7)*35
			var b := p+Vector3.BACK.rotated(Vector3.UP,TAU*(j+1)/7)*35
			var u := a.lerp(peak,0.7+0.13*(j%2))
			var v := b.lerp(peak,0.7+0.13*((j+1)%2))
			face(a,b,v,u,col)
			face(u,v,peak,peak,Color("ffe5d4"))
	prop("hot_air_balloon/hot_air_balloon_7dc8c30e",Vector3(31,18,-49),10.0)

