extends RefCounted

const M = preload("res://kit/items_make.gd")
const U = Vector3.UP
const Z = Vector3.ZERO
var g
var v
var l
var r := RandomNumberGenerator.new()
var batches := {}
var trails := PackedFloat32Array()
var doors := []
var sun := DirectionalLight3D.new()
var env := Environment.new()
var barrier
var snare
var headers := []

func build(view):
	v = view
	g = v.g
	l = g.land
	r.seed = l.rngseed
	_day()
	_surface()
	_structure()
	_gardens()
	_districts()
	_fair()
	_groves()
	for id in batches:
		_batch(id,batches[id])

func _day():
	var world := WorldEnvironment.new()
	world.environment = env
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	var mat := ShaderMaterial.new()
	mat.shader = preload("res://play/runaway_park/sky.gdshader")
	env.sky.sky_material = mat
	env.sky.radiance_size = Sky.RADIANCE_SIZE_64
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("b5d8ff")
	env.ambient_light_energy = 0.82
	env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	env.fog_enabled = true
	env.fog_light_color = Color("a0e2f5")
	env.fog_light_energy = 1.0
	env.fog_density = 0.0023
	env.fog_sky_affect = 0
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 4.0
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.18
	env.adjustment_contrast = 1.07
	sun.rotation = Vector3(-0.96,r.randf_range(-3.14,3.14),0)
	sun.light_color = Color("fff1cb")
	sun.light_energy = 1.28
	sun.shadow_enabled = true
	sun.shadow_bias = 0.05
	sun.directional_shadow_max_distance = 40.0
	sun.directional_shadow_blend_splits = true
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	v.add_child(world)
	v.add_child(sun)
	v.get_viewport().screen_space_aa = Viewport.SCREEN_SPACE_AA_FXAA

func _surface():
	var n:int = l.HALF*2+1
	trails.resize(n*n)
	for road in l.paths:
		var a:Vector3 = road[0]
		var b:Vector3 = road[1]
		var h := (b-a).slide(U)
		for x in range(floori(minf(a.x,b.x))-4,ceili(maxf(a.x,b.x))+5):
			for z in range(floori(minf(a.z,b.z))-4,ceili(maxf(a.z,b.z))+5):
				var p := (Vector3(x,0,z)-a).slide(U)
				var d := (p-h*clampf(h.dot(p)/h.length_squared(),0,1)).length()
				var k:int = (z+l.HALF)*n+x+l.HALF
				trails[k] = maxf(trails[k],clampf(1.07-(0.55 if p.length()<19 and a.length()<19 else 0.32)*d,0,1))
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	var verts := PackedVector3Array()
	var ns := PackedVector3Array()
	var col := PackedColorArray()
	var idx := PackedInt32Array()
	var h:PackedFloat32Array = l.ground
	for z in n:
		for x in n:
			var k := z*n+x
			var p := Vector3(x-l.HALF,h[k],z-l.HALF)
			verts.append(p)
			ns.append(Vector3(h[maxi(0,k-1)]-h[mini(k+1,n*n-1)],2,h[maxi(0,k-n)]-h[mini(n*n-1,k+n)]).normalized())
			col.append(Color(maxf(trails[k],clampf(1.8-p.length()*.25,0,1)),0,0))
			if x<n-1 and z<n-1:
				idx.append_array([k,k+1,k+n,k+1,k+n+1,k+n])
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_NORMAL] = ns
	arr[Mesh.ARRAY_COLOR] = col
	arr[Mesh.ARRAY_INDEX] = idx
	var mesh := ArrayMesh.new()
	mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arr)
	var mat := ShaderMaterial.new()
	mat.shader = preload("res://play/runaway_park/meadow.gdshader")
	mat.set_shader_parameter("pond",l.lake)
	mat.set_shader_parameter("turf",Color(["64aa45","4aa15d","90af37"][l.season]))
	mat.set_shader_parameter("sunlit",Color(["c3db54","a6dd50","e6bb50"][l.season]))
	_mesh(mesh,mat,Z).cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var water := PlaneMesh.new()
	water.size = Vector2(18,18)
	var wet := ShaderMaterial.new()
	wet.shader = preload("res://play/runaway_park/water.gdshader")
	_mesh(water,wet,l.lake-U*0.43)

func _mesh(mesh,mat,p):
	var n := MeshInstance3D.new()
	n.mesh = mesh
	n.material_override = mat
	n.position = p
	v.add_child(n)
	return n

func prop(id:String,p:Vector3,h:float,angle:=0.0,stretch:=Vector3.ONE):
	if not batches.has(id):
		batches[id] = []
	batches[id].append(Transform3D(Basis(U,angle).scaled_local(stretch*h),p))

func _batch(id:String,points:Array):
	var base := Lib.make(id,1.0)
	var patch := id=="ultimatecrops/grass_2" or id=="ultimatenature/flowers"
	var cells := {}
	var width := 34.0 if patch else 74.0
	for t in points:
		var cell := Vector2i.ZERO
		if points.size()>90:
			cell = Vector2i(roundi(t.origin.x/width),roundi(t.origin.z/width))
		if not cells.has(cell):
			cells[cell] = []
		cells[cell].append(t)
	for child in base.find_children("*","MeshInstance3D",true,false):
		var x := Transform3D.IDENTITY
		var node = child
		while node!=base:
			x = node.transform*x
			node = node.get_parent()
		for row in cells.values():
			var mult := MultiMesh.new()
			mult.transform_format = MultiMesh.TRANSFORM_3D
			mult.mesh = child.mesh
			mult.instance_count = row.size()
			for k in row.size():
				mult.set_instance_transform(k,row[k]*x)
			var ins := MultiMeshInstance3D.new()
			ins.multimesh = mult
			ins.material_override = child.material_override
			if patch:
				ins.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				ins.visibility_range_end = 50
			v.add_child(ins)
	base.free()
	batches[id] = []

func _add(m,p:=Z,b:=Basis.IDENTITY,parent=null):
	var n = m.node()
	n.transform = Transform3D(b,p)
	(parent if parent else v).add_child(n)
	return n

func _box(m,c,p,size,b:=Basis.IDENTITY,stuff:="wood"):
	m.color = Color(c)
	m.box(stuff,Transform3D(b,p),size)

func _rail(m,x:float,z:float,w:float,turn:=0.0,h:=1.0):
	var old:Transform3D = m.base
	m.base = old*Transform3D(Basis(U,turn),Vector3(x,0,z))
	var count := ceili(w/2.5)
	for j in count+1:
		var p := Vector3(w*(float(j)/count-.5),0,0)
		_box(m,"975133",p+U*.62*h,Vector3(.22,1.3*h,.22))
		_box(m,"ffdca1",p+U*1.24*h,Vector3(.27,.12,.27))
	for y in [.4,.89]:
		_box(m,"dc9254",Vector3(0,y*h,.02),Vector3(w,.19,.14))
	m.base = old

func _lodges():
	for k in 6:
		var door:Node3D = g.home[k]
		var tint := Color(g.COLORS[k])
		var m := M.new()
		for s in [-1,1]:
			_rail(m,3.12*s,0,3.25)
			_rail(m,4.76*s,-2.8,5.6,PI/2)
			_box(m,"764632",Vector3(1.55*s,1.52,0),Vector3(.33,3.1,.33))
			_box(m,"ffebbd",Vector3(1.55*s,2.23,0),Vector3(.42,.25,.42))
			_box(m,tint,Vector3(1.55*s,1.82,0),Vector3(.36,.58,.36))
			_box(m,"ffcc62",Vector3(1.55*s,.28,0),Vector3(.4,.52,.4))
		_rail(m,0,-5.6,9.52)
		_add(m,Z,Basis.IDENTITY,door)
		m = M.new()
		_box(m,"ffebc1",Vector3(0,2.72,0),Vector3(4.15,.97,.36))
		_box(m,tint,Vector3(0,2.72,.18),Vector3(3.98,.83,.1))
		for s in [-1,1]:
			_box(m,tint.darkened(.22),Vector3(0,3.38,.42*s),Vector3(4.55,.18,1.05),Basis(Vector3.RIGHT,s*.4))
			m.color = Color("fff4d2")
			m.cut("paint",Vector3(s*1.6,2.7,.25),M.star(.24),.12)
		var top = _add(m,Z,Basis.IDENTITY,door)
		headers.append(top)
		var label := Label3D.new()
		label.font = v.bold
		label.font_size = 66
		label.pixel_size = .011
		label.outline_size = 12
		label.modulate = Color("fffae4")
		label.outline_modulate = Color("542733")
		label.text = g.HOMES[k]
		label.position = Vector3(0,2.72,.27)
		top.add_child(label)
		var gate := M.new()
		for i in 9:
			_box(gate,"f9d39b" if i%2 else "f6bd81",Vector3((i+.5)*.3,.68,0),Vector3(.257,1.25,.1))
		for y in [.3,1.05]:
			_box(gate,tint,Vector3(1.35,y,.07),Vector3(2.75,.15,.12))
		_box(gate,tint,Vector3(1.35,.68,.08),Vector3(2.58,.14,.11),Basis(Vector3.BACK,.31))
		gate.color = Color("ffcf42")
		gate.ball("gold",Vector3(2.43,.86,.21),.14)
		doors.append(_add(gate,Vector3(-1.35,0,0),Basis.IDENTITY,door))
		var p:Vector3 = door.position-door.basis.z*8.35
		var id:String = ["red","blue","yellow","green"][k%4]
		prop("medieval_hexagon/building_home_a_"+id,l.land(p)-U*.26,5.6,door.rotation.y+PI)
		for s in [-1,1]:
			var q:Vector3 = door.position+door.basis*Vector3(s*3.7,0,-4.1)
			prop("ultimatenature/pinetree_3",q-U*.12,r.randf_range(4,7),r.randf()*TAU)
			prop("ultimatecrops/bushberries_4",q+door.basis.z*2.5,.95,r.randf()*6)
			prop("ultimatenature/flowers",door.position+door.basis*Vector3(s*2.6,0,.53),.4)

func _structure():
	_lodges()
	var st := M.new()
	for a in l.blocks:
		st.base = Transform3D(a.b,a.p)
		match a.kind:
			"rail":
				_rail(st,0,0,20,PI/2)
			"hedge":
				var w:float = maxf(a.s.x,a.s.z)
				var b:Basis = a.b.rotated(U,0 if a.s.x>1 else PI/2)
				for i in ceili(w/1.5):
					var p:Vector3 = a.p+b.x*w*((i+.5)/ceilf(w/1.5)-.5)
					prop("forest_nature/bush_2_b_color1",p-U*.13,2.62,b.get_euler().y,Vector3(.56,1,.41))
				_box(st,"387848",U*1.02,a.s*.9)
			"tree":
				prop("ultimatecrops/apple_4",a.p-U*.06,6.8)
			"roof":
				_box(st,"f0bd74",U*1.48,a.s-U*.25)
				_box(st,"9d4431",U*3.05,a.s*Vector3(1.03,.09,1.05))
				for i in 3:
					var x := (i-1)*5
					_box(st,"78432e",Vector3(x,1.28,4.54),Vector3(3.98,2.2,.14))
					for s in [-1,1]:
						_box(st,"406770",Vector3(x+s*.98,1.52,4.62),Vector3(1.85,1.5,.1))
					for j in 9:
						_box(st,"fff4da" if j%2 else g.COLORS[i],Vector3(x+(j-4)*.5,2.58,5),Vector3(.5,.16,1.36),Basis(Vector3.RIGHT,.37),"cloth")
			"ramp":
				for i in 18:
					var p := Vector3(0,.145,(i-8.5)*a.s.z/18)
					_box(st,"d18953" if i%2 else "bd6c45",p,Vector3(4.8,.32,a.s.z/18))
				for s in [-1,1]:
					_rail(st,s*2.36,0,a.s.z,PI/2,.75)
	_add(st)
	var rail := M.new()
	for i in 16:
		_box(rail,"fff9da" if i%2 else "e94c32",Vector3(.25+i*.5,0,0),Vector3(.5,.28,.19))
	barrier = _add(rail,Vector3(-4,1.07,0),Basis.IDENTITY,g.turnstile)
	var m := M.new()
	for s in [-1,1]:
		_box(m,"df372e",Vector3(4*s,.62,0),Vector3(.48,1.28,.5))
		_box(m,"ffd351",Vector3(4*s,1.29,0),Vector3(.56,.24,.58))
	_add(m,Z,Basis.IDENTITY,g.turnstile)
	_stall()
	_burrows()

func _stall():
	var m := M.new()
	_box(m,"de914c",U*.46,Vector3(2.6,.91,1.25))
	for s in [-1,1]:
		_box(m,"78422a",Vector3(1.2*s,1.1,-.48),Vector3(.17,2.25,.17))
	for i in 9:
		_box(m,"fff6c2" if i%2 else "ef4040",Vector3((i-4)*.34,2.2,0),Vector3(.34,.15,2.1),Basis(Vector3.RIGHT,.17),"cloth")
		_box(m,"fff6c2" if i%2 else "ef4040",Vector3((i-4)*.34,1.86,1),Vector3(.34,.36,.12))
	_add(m,Vector3(0,0,-.65),Basis.IDENTITY,g.stall)
	for i in 10:
		prop("ultimatefood/apple",g.stall.position+g.stall.basis*Vector3(i%5*.47-.94,.92,-.89+i/5*.51),.45)

func _burrows():
	for p in g.pins:
		var m := M.new()
		m.color = Color("593a35")
		m.turned("wood",Z,[[.02,.03],[1.05,.03],[1.23,.013]])
		m.color = Color("bd7740")
		m.ring("clay",Z,1.1,.18,12)
		_add(m,Z,Basis.IDENTITY,p)
	for piece in g.parts:
		var m := M.new()
		match g.parts.find(piece):
			0:
				for i in 7:
					var p := Vector3(0,.19,0).rotated(Vector3.BACK,i*TAU/7)
					m.color = Color("ffd359") if i%2 else Color("b27a2d")
					m.tube("wood",p-Vector3.RIGHT*.62,p+Vector3.RIGHT*.62,.114,7)
				m.color = Color("d54434")
				for s in [-1,1]:
					m.ring("cloth",Transform3D(Basis(Vector3.BACK,PI/2),Vector3(.34*s,0,0)),.291,.063)
			1:
				m.color = Color("d6833f")
				m.ball("wood",Z,.4)
				m.color = Color("ffda6c")
				for i in 5:
					m.ring("wood",U*(i-2)*.14,sqrt(.17-pow((i-2)*.14,2)),.045)
			2:
				m.color = Color("b25f35")
				m.turned("wood",Z,[[0,-.36],[.31,-.36],[.57,.24],[.54,.24],[.3,-.3],[0,-.3]])
				m.color = Color("ffdf6a")
				for i in 4:
					m.ring("wood",U*(i*.14-.18),.39+i*.06,.035)
		_add(m,Z,Basis.IDENTITY,piece)
	var weave := M.new()
	for i in 15:
		var p := Vector3(1.2,0,0).rotated(U,TAU*i/15.0)
		weave.color = Color("b76534")
		weave.tube("wood",p,p*.68+U*1.53,.044,6)
	weave.color = Color("f7c856")
	for i in 6:
		weave.ring("wood",U*(.06+i*.28),1.19-i*.07,.042)
	snare = _add(weave)
	snare.hide()

func _gardens():
	for i in 6:
		var d = l.ds[i]
		for s in [-1,1]:
			var q:Vector3 = -d.b.z*11+d.b.x*s*4.5
			prop("ultimatenature/bush_1",q,.92)
			prop("ultimatenature/flowers",q+d.b.z,.42)
			for j in 4:
				var p:Vector3 = l.at(i,s*(17+r.randf()*4),r.randf_range(-11,10))
				prop("ultimatenature/pinetree_3",l.land(p)-U*.12,r.randf_range(5,10))
		for j in 3:
			var p:Vector3 = l.at(i,12-12*j,-15)
			var id:String = ["blue","green","red","yellow"][r.randi()%4]
			var yaw:float = d.b.get_euler().y+PI
			if i==0 and j==1 or i==1 and j!=1:
				prop("farmbuildings/bigbarn",l.land(p)-U*.27,6.1,yaw)
			elif i in [2,3] and j!=2:
				prop("ultimatenature/rock_moss_3",l.land(p)-U*.45,4.9,yaw)
			else:
				prop("medieval_hexagon/building_home_b_"+id,l.land(p)-U*.34,7.2,yaw)
	for i in 12:
		var p:Vector3 = l.lake+Vector3(6.8,-.46,0).rotated(U,r.randf()*TAU)
		prop("medieval_hexagon/waterlily_a",p,.10)
	for i in 3:
		var p:Vector3 = l.at(3,-17+i*7,-10)
		prop("ultimatenature/willow_3",p,r.randf_range(6.2,8.7),r.randf()*TAU)

func _fair():
	var m := M.new()
	var fall := Vector3(0,3.9,0)
	var first:Basis = l.ds[0].b
	m.base = Transform3D(first,U*.015)
	m.color = Color("fff0ad")
	for i in 12:
		var p := Vector3(2.48,0,0).rotated(U,TAU*i/12.0)
		m.cut("paint",Transform3D(Basis(Vector3.RIGHT,PI/2),p),M.star(.235),.018,.004)
	m.color = Color("268c87")
	m.turned("stone",Z,[[2.04,0],[1.99,.012],[0,.012]],40)
	m.color = Color("fff0ad")
	m.ball("paint",Vector3(0,.015,.36),.87,.012)
	for i in [-1,1]:
		m.ball("paint",Vector3(.59*i,.019,.61),.52,.018)
		m.ball("paint",Vector3(1.19*i,.019,-.29),.36,.026)
		m.ball("paint",Vector3(.49*i,.019,-1.04),.395,.027)
	for j in 6:
		var d = l.ds[j]
		var b:Basis = d.b
		var p:Vector3 = -b.z*14.6
		m.base = Transform3D(b,p)
		for s in [-1,1]:
			var q := Vector3(s*3.1,0,0)
			_box(m,"8f563b",q+U*2.22,Vector3(.19,4.46,.19))
			_box(m,"fff5c5",q+U*1.1,Vector3(.22,2.2,.22))
			m.color = Color("ffbc3b")
			m.ball("paint",q+U*4.51,.19)
			m.turned("stone",q,[[.42,0],[.31,.45],[.31,.64],[0,.66]],8)
			for h in 7:
				var root:Vector3 = p+b*Vector3(s*(2.75+r.randf_range(-.51,.5)),0,1+r.randf()*3)
				prop("ultimatenature/flowers",root,.25+r.randf()*.42,r.randf_range(0,6.28))
			var bed:Vector3 = p+b*Vector3(s*2.98,0,2.5)
			prop("ultimatenature/bush_2",bed,.77)
			prop("ultimatenature/bush_2",bed+b.z*.8,.62)
			_box(m,"b16742",Vector3(s*2.24,.12,2.3),Vector3(.14,.27,4))
		var label := Label3D.new()
		label.text = g.PLACES[j]
		label.font = v.bold
		label.font_size = 52
		label.pixel_size = .0125
		label.modulate = Color("fff6c5")
		label.outline_size = 13
		label.outline_modulate = Color("193347")
		var arch := M.new()
		_box(arch,"6f3f27",Vector3(0,3.54,0),Vector3(4.52,.96,.19))
		_box(arch,"276765",Vector3(0,3.54,.086),Vector3(4.34,.82,.07))
		for s in [-1,1]:
			_box(arch,"714330",Vector3(s*2.7,3.51,0),Vector3(.91,.22,.17))
		var prev := Vector3(-3.1,4.44,0)
		for i in 14:
			var next := Vector3(-3.1+(i+1)*6.2/14,4.44-.33*sin(PI*(i+1)/14.0),0)
			arch.color = Color("6e3c28")
			arch.tube("wood",prev,next,.022,5)
			arch.color = Color(["ff5444","ffda4d","fef2c7","2ab9ba"][i%4])
			arch.cut("cloth",(next+prev)/2,PackedVector2Array([Vector2(-.198,0),Vector2(.198,0),Vector2(0,-.38)]),.023,.004)
			prev = next
		var header = _add(arch,p,b)
		label.position = Vector3(0,3.53,.16)
		label.basis = Basis.IDENTITY
		header.add_child(label)
		headers.append(header)
	_add(m)

func _peaks():
	var s := SurfaceTool.new()
	s.begin(Mesh.PRIMITIVE_TRIANGLES)
	s.set_smooth_group(-1)
	for i in 42:
		var p := Vector3(129+r.randf()*29,-8,0).rotated(U,i*TAU/42)
		var h := r.randf_range(30,60)
		var w := r.randf_range(23,55)
		var top := p+Vector3(r.randf_range(-7,7),h,r.randf_range(-6,6))
		var edge := []
		var snow := []
		var tone := Color("365882").lerp(Color("669fa6"),r.randf()).srgb_to_linear()
		for j in 9:
			var q := p+Vector3.RIGHT.rotated(U,TAU*j/9)*r.randf_range(w*.54,w)
			edge.append(q)
			snow.append(top.lerp(q,r.randf_range(.11,.31)))
		for j in 9:
			var k := (j+1)%9
			s.set_color(tone)
			for q in [edge[j],snow[j],edge[k],edge[k],snow[j],snow[k]]:
				s.add_vertex(q)
			s.set_color(Color("effeff").srgb_to_linear() if h>47 else tone*1.04)
			for q in [snow[j],top,snow[k]]:
				s.add_vertex(q)
	s.generate_normals()
	var mat := StandardMaterial3D.new()
	mat.vertex_color_use_as_albedo = true
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	_mesh(s.commit(),mat,Z)

func _groves():
	var ids := ["ultimatenature/pinetree_4","ultimatenature/pinetree_2","ultimatenature/birchtree_2","ultimatenature/commontree_5","ultimatenature/commontree_autumn_1"]
	for pair in l.trees:
		var type := r.randi_range(0,4 if l.season==2 else 3)
		prop(ids[type],pair[0]-U*.28,pair[1],r.randf()*TAU)
		prop("ultimatenature/bush_2",l.land(pair[0]+Vector3(.87,0,.27))-U*.19,r.randf_range(.9,1.76),r.randf()*TAU)
	for pair in l.stones:
		prop("ultimatenature/rock_moss_2",pair[0]-U*.3,pair[1],r.randf()*TAU)
	for k in 6800:
		var p := Vector3(r.randf_range(-98,98),0,r.randf_range(-98,98))
		var distance := p.length()
		var i:int = (roundi(p.z)+l.HALF)*(l.HALF*2+1)+roundi(p.x)+l.HALF
		if trails[i]>.36 or distance<9:
			continue
		var space := 999.0
		for d in l.ds:
			space = minf(space,d.p.slide(U).distance_squared_to(p))
		p = l.land(p)
		if p.distance_to(l.lake)<8:
			continue
		var ang := r.randf_range(0,6.28)
		if distance<79 and distance>11:
			if k%5==1:
				prop("ultimatenature/flowers",p-U*.03,r.randf_range(.17,.51),ang)
			else:
				prop("ultimatecrops/grass_2",p-U*.035,r.randf_range(.18,.41),ang)
	_peaks()
	for i in 6:
		var p := Vector3(83,r.randf_range(17,28),0).rotated(U,i*PI/3+0.45)
		prop("hot_air_balloon/hot_air_balloon_7dc8c30e" if i%2 else "hot_air_balloon/balloon_7dab0b93",p,15)

func _districts():
	var m := M.new()
	for i in 6:
		var d = l.ds[i]
		m.base = Transform3D(d.b,d.p)
		match i:
			0:
				for j in 16:
					for k in 2:
						_box(m,"fff7d1" if (j+k)%2 else "394657",Vector3(j*.5-3.75,.012,k*.5+6.67),Vector3(.5,.023,.5),Basis.IDENTITY,"paint")
				for s in [-1,1]:
					for k in 6:
						var p := Vector3(5*s,0,9.5-k*3.8)
						_box(m,"ffd895",p+U*1.8,Vector3(.112,3.6,.112))
						_box(m,"ff4934" if k%2 else "ffc429",p+Vector3(.83*s,3.0,0),Vector3(1.54,1.01,.067),Basis(Vector3.BACK,.11*s),"cloth")
						m.color = Color("fff7c2")
						m.cut("paint",p+Vector3(.83*s,3.0,.04),M.star(.38),.08)
			1:
				for j in 5:
					prop("ultimatecrops/apple_4",l.at(1,j*6-12,-8),r.randf_range(4.7,6),r.randf()*6)
				for j in 12:
					var p:Vector3 = l.at(1,-9,0)+Vector3(r.randf_range(1.1,4.4),0,0).rotated(U,j*2.4)
					prop("ultimatefood/apple",p,.26,r.randf()*6)
			2:
				for j in 22:
					var p:Vector3 = l.at(2,-10,0)+Vector3(6.7,0,0).rotated(U,j*.22-.95)
					prop("ultimatenature/rock_moss_2",p-U*.27,r.randf_range(.64,1.49),r.randf()*6)
					prop("ultimatenature/bush_2",p,.66,r.randf()*6)
			3:
				for j in 7:
					_box(m,"c78643" if j%2 else "bd703f",Vector3(-9,.054,5.5+j*.56),Vector3(3.1,.15,.55))
				for s in [-1,1]:
					for j in 2:
						var p := Vector3(-9+1.36*s,.58,5.6+j*3.11)
						m.color = Color("99532e")
						m.tube("wood",p-U*2.16,p,.18,8)
						m.color = Color("f7bb62")
						m.ring("wood",p-U*.17,.17,.03)
				for j in 18:
					var p:Vector3 = l.at(3,-9,0)+Vector3(8.7,0,0).rotated(U,j*.16-.66)
					prop("ultimatecrops/grass_3",l.land(p)-U*.07,r.randf_range(.54,1.2),r.randf()*TAU)
			4:
				for j in 3:
					var x := (j-1)*5.0-9
					_box(m,"d6633e",Vector3(x,3.14,-1.46),Vector3(4.8,.16,8.8))
					for k in 4:
						_box(m,"ffb55c",Vector3(x+k*1.2-1.8,3.21,-1.46),Vector3(.065,.03,8.6))
					_box(m,"f8d598",Vector3(x-1.54,3.99,-5.31),Vector3(.84,1.76,.81))
					_box(m,"8e4534",Vector3(x-1.54,4.81,-5.31),Vector3(1.02,.25,1.04))
			5:
				for a in l.blocks:
					if a.kind!="hedge": continue
					for j in int(maxf(a.s.x,a.s.z)):
						var p:Vector3 = a.p+a.b*Vector3((a.s.x-1)*r.randf_range(-.5,.5),2.34,(a.s.z-1)*r.randf_range(-.5,.5))
						prop("ultimatenature/flowers",p,.54,r.randf()*6)
		for s in [-1,1]:
			for j in 8:
				var q:Vector3 = l.land(l.at(i,16*s,r.randf_range(-10,10)))
				prop("ultimatecrops/bushberries_4",q-U*.05,r.randf_range(.66,1.64),r.randf()*TAU)
	_add(m)
