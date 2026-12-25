extends Node3D

const N = "ultimate_stylized_nature/"
const M = "stylized_nature_megakit/"
const Make = preload("res://kit/items_make.gd")
const BANKS = [
	["62ae48","a9d44d","348653"],
	["59b345","c4d956","2c7750"],
	["8db333","cbe052","558d3e"],
	["72bc4b","d3de58","36865c"],
	["8db757","ffcd65","528664"]]
var g
var land
var rng: RandomNumberGenerator
var sun := DirectionalLight3D.new()
var env := Environment.new()
var props := {}
var meadow := 0

func build(game,r):
	g=game
	land=g.land
	rng=r
	
	meadow=r.randi_range(0,2)
	var w:=WorldEnvironment.new()
	env.background_mode=Environment.BG_COLOR
	env.background_color=Color("82d7e8")
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("dcf2ff")
	env.ambient_light_energy=0.55
	env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	env.tonemap_white=2.25
	env.tonemap_exposure=0.99
	env.adjustment_enabled=true
	env.adjustment_contrast=1.06
	env.adjustment_saturation=1.05
	env.fog_enabled=true
	env.fog_mode=Environment.FOG_MODE_DEPTH
	env.fog_depth_begin=16
	env.fog_depth_end=52
	env.fog_depth_curve=1.65
	env.fog_light_color=Color("85dfec")
	env.fog_light_energy=0.86
	w.environment=env
	add_child(w)
	add_child(sun)
	sun.shadow_enabled=true
	sun.directional_shadow_max_distance=28
	sun.directional_shadow_mode=DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.shadow_blur=1.35
	sun.light_angular_distance=0.0
	sun.shadow_bias=0.032
	sun.shadow_normal_bias=0.75
	sun.rotation=Vector3(-0.96,g.yaw+1.1,0)
	daylight()
	var plane := MeshInstance3D.new()
	var water := ShaderMaterial.new()
	water.shader=preload("res://play/five_bridges/river.gdshader")
	var banks := PackedVector3Array()
	for i in 5:
		var c:Vector2=land.hub[i]
		banks.append(Vector3(c.x,c.y,land.radius[i]))
		terrace(i)
		plant(i)
		border(i)
		flush()
	water.set_shader_parameter("banks",banks)
	plane.mesh=PlaneMesh.new()
	plane.mesh.size=Vector2(260,260)
	plane.material_override=water
	plane.position=Vector3(0,-0.62,-32)
	plane.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(plane)
	for i in 60:
		var v:Vector2=g.home+g.normal*34.0+Vector2.from_angle(TAU*i/60.)*rng.randf_range(65,69)
		sow(M+"rock_medium_2",Vector3(v.x,-4,v.y),r.randf_range(9,12))
		sow("ultimate_modular_ruins/tree_"+str(r.randi_range(1,3)),Vector3(v.x,3,v.y),r.randf_range(9,16))
	flush()

func daylight():
	var t:float=g.left/g.duration
	var dusk:=1.0-smoothstep(0,0.21,t)
	var dawn:=smoothstep(0.84,1.1,t)
	sun.rotation.x=-0.99+0.59*dusk+0.3*dawn
	sun.light_color=Color("fff1c9").lerp(Color("ff9158"),dusk).lerp(Color("ffd79a"),dawn)
	sun.light_energy=1.34-0.41*dusk
	env.ambient_light_color=Color("c6dffe").lerp(Color("b8a3dd"),dusk)
	env.ambient_light_energy=0.62-0.25*dusk
	env.fog_light_color=Color("9de3ed").lerp(Color("ffa288"),dusk)

func trail(p:Vector2,i:int) -> float:
	var hub: Vector2=land.hub[i]
	var d:=p.distance_to(hub)-(1.9 if i==0 else 0.65)
	for e in land.exits[i]:
		var dir:Vector2=e.dir if i==e.a else -e.dir
		var q:=p-hub
		if q.dot(dir)>0:
			d=minf(d,absf(q.cross(dir)+0.52*sin(q.dot(dir)*0.54)))
	for s in g.sites:
		if s.zone==i and s.kind in ["pin","food","bell"]:
			d=minf(d,p.distance_to(Geometry2D.get_closest_point_to_segment(p,hub,s.p))+0.34)
	return d

func terrace(i:int):
	var mesh:=SurfaceTool.new()
	mesh.begin(Mesh.PRIMITIVE_TRIANGLES)
	var hub:Vector2=land.hub[i]
	var radius:float=land.radius[i]
	var count:=112
	var rings:=35
	for k in rings+4:
		for j in count:
			var a:=TAU*j/count
			var r:float=radius*minf(1,float(k)/rings)
			var wave:=0.19*sin(a*9.0+i)+0.23*cos(a*5.0+land.phase[i])+0.08*sin(a*17.0)
			r+=wave*smoothstep(radius-2,radius,r)
			if k>rings: r+=[0,0.14,0.27,0.49][k-rings]
			var p:=hub+Vector2.from_angle(a)*r
			var v:Vector3=land.at(p,i)
			if k>rings: v.y=[0,-0.14,-0.43,-1.4][k-rings]
			mesh.set_uv(Vector2(trail(p,i),r))
			mesh.add_vertex(v)
			if k>0:
				var u:=(k-1)*count+j
				var w:=(k-1)*count+(j+1)%count
				for id in [u,u+count,w+count,u,w+count,w]: mesh.add_index(id)
	mesh.generate_normals()
	var m:=MeshInstance3D.new()
	m.mesh=mesh.commit()
	var mat:=ShaderMaterial.new()
	mat.shader=preload("res://play/five_bridges/turf.gdshader")
	var colors:Array=BANKS[meadow if i==0 else i]
	mat.set_shader_parameter("grass",Color(colors[0]))
	mat.set_shader_parameter("bright",Color(colors[1]))
	mat.set_shader_parameter("shadows",Color(colors[2]))
	m.material_override=mat
	add_child(m)

func near_bridge(p:Vector2,i:int,limit:float) -> bool:
	for e in land.exits[i]:
		if p.distance_to(Geometry2D.get_closest_point_to_segment(p,e.u,e.v))<limit: return true
	return false

func plant(i:int):
	var hub:Vector2=land.hub[i]
	var radius:float=land.radius[i]
	var tint:=rng.randi_range(2,5)
	var other:=2 if tint!=2 else rng.randi_range(3,5)
	for k in 1550:
		var v:=Vector2.from_angle(rng.randf()*TAU)
		var dist:=radius*sqrt(rng.randf())
		var p:=hub+v*dist
		var at:Vector3=land.at(p,i)
		var d:=trail(p,i)
		if k<190:
			var wet:=hub+v*(radius+rng.randf_range(0.35,3.3))
			if near_bridge(wet,i,1.88): continue
			var side:=Vector3(wet.x,-0.665,wet.y)
			if k<39:
				sow("ultimatenature/lilypad" if k%4==0 else "medieval_hexagon/waterlily_a",side,rng.randf_range(0.09,0.17))
			elif k<80 and side.distance_to(at)<4.0:
				sow("medieval_hexagon/waterplant_c",side-Vector3.UP*0.16,rng.randf_range(0.85,1.86))
			else:
				var b:=hub+v*(radius+rng.randf_range(-0.1,1.46))
				sow(M+"pebble_round_"+str(k%3+1),Vector3(b.x,-0.79,b.y),rng.randf_range(0.18,0.46))
		elif d<0.85:
			if k%4==0: sow(M+"pebble_round_4",at-Vector3.UP*0.032,rng.randf_range(0.03,0.09))
		elif dist<radius-0.24:
			var patch:=sin(p.x*1.45)+sin(p.y*1.8)+cos(p.x*1.1+p.y*2.)
			var rim:=dist>radius-2.3
			if d>1.9 and rim and k%11==0:
				var h:=rng.randf_range(0.66,1.6)
				if k%2==0:
					sow(N+"bush_flowers",at-Vector3.UP*0.18,h)
				else: sow("ultimate_platformer/bush",at-Vector3.UP*0.17,h)
			elif d>1.6 and k%47==0 and patch>0.12:
				sow("ultimatecrops/mushroom_"+str(2+k%2),at-Vector3.UP*0.12,rng.randf_range(0.6,1.18))
			elif (patch>0.56 or rim) and k%3==0:
				sow(N+"flower_"+str(tint if k%3==0 else other)+"_clump",at-Vector3.UP*0.06,rng.randf_range(0.44,0.93))
			else:
				sow(N+"grass_small",at-Vector3.UP*0.05,rng.randf_range(0.22,0.47))
	for j in 11:
		var v:=Vector2.from_angle(j*TAU/11.+i*1.3)
		var p:=hub+v*(radius-0.5)
		if near_bridge(p,i,3.3): continue
		var h:=rng.randf_range(1.4,3.2)
		sow(M+"flower_4_group" if j%2 else M+"flower_3_group",land.at(p,i)-Vector3.UP*0.25,h)
		if j%4==1:
			sow("ultimate_platformer/tree_fruit" if i%2==0 else "ultimate_modular_ruins/tree_2",land.at(p,i)-Vector3.UP*0.28,rng.randf_range(3.5,5.2))

func border(i:int):
	var hub:Vector2=land.hub[i]
	var radius:float=land.radius[i]
	var best:=0.0
	var angle:=0.0
	for j in 18:
		var a:=j*TAU/18.+i
		var v:=Vector2.from_angle(a)
		var d:=trail(hub+v*(radius-1.2),i)
		if d>best:
			best=d
			angle=a
	var count:=mini(8,int(best*1.12))
	if i==0:
		var bank:Vector2=land.rocks[0][0][0]
		angle=(bank-hub).angle()+.05
		count=6
		radius=7.0
	var m:=Make.new()
	var prev:=Vector3.ZERO
	for j in count:
		var a:=angle+(j-.5*(count-1))*1.26/radius
		var p:=hub+Vector2.from_angle(a)*(radius-.48)
		if near_bridge(p,i,2.4): break
		if i==0 and p.distance_to(g.bridges[1-g.side].start)<2.25: break
		var at:Vector3=land.at(p,i)
		var h:=rng.randf_range(.72,1.12)
		m.color=Color("ae5c31")
		m.tube("wood",at-Vector3.UP*.23,at+Vector3.UP*h,.128,8,.113)
		m.color=Color("edbc7e")
		m.tube("wood",at+Vector3.UP*(h-.12),at+Vector3.UP*h,.123,8)
		if j>0:
			m.color=Color("e28a49")
			for y in [.28,.61]: m.tube("wood",prev+Vector3.UP*y,at+Vector3.UP*y,.087,8)
		prev=at
		if j%2==0:
			sow(M+"flower_3_group",at-Vector3.UP*.1,rng.randf_range(.8,1.5))
	if m.parts: add_child(m.node())
	if i==0:
		var spot:Vector2=hub+(land.rocks[0][0][0]-hub).normalized().rotated(.67)*4.6
		if near_bridge(spot,i,6.) or spot.distance_to(g.bridges[1-g.side].start)<3.2: return
		sow("medieval_hexagon/wheelbarrow",land.at(spot,i)-Vector3.UP*.05,.78)
	else:
		var rim:=hub+Vector2.from_angle(angle)*(radius-.54)
		if near_bridge(rim,i,3.3): return
		var h:=rng.randf_range(3.,4.5)
		var tool:=Lib.make("rpg_tools_bits/trowel",h)
		tool.position=land.at(rim,i)+Vector3.UP*(h*.75)
		tool.rotation=Vector3(PI-.25,1.2+i,.12)
		add_child(tool)

func sow(id:String,pos:Vector3,tall:float):
	if not props.has(id): props[id]=[]
	props[id].append(Transform3D(Basis(Vector3.UP,rng.randf()*TAU).scaled(Vector3.ONE*tall),pos))

func flush():
	for id in props:
		var entry:Node3D=Lib.make(id,1.0)
		for inst in entry.find_children("*","MeshInstance3D",true,false):
			var t:Transform3D=inst.transform
			var parent:Node3D=inst.get_parent()
			while parent!=entry:
				t=parent.transform*t
				parent=parent.get_parent()
			var mm:=MultiMesh.new()
			mm.transform_format=MultiMesh.TRANSFORM_3D
			mm.mesh=inst.mesh
			mm.instance_count=props[id].size()
			var rows: Array=props[id]
			for k in rows.size(): mm.set_instance_transform(k,rows[k]*t)
			var batch:=MultiMeshInstance3D.new()
			batch.multimesh=mm
			if id.contains("grass") or id.contains("pebble") or id.contains("waterlily") or id.contains("clump") or id.contains("lilypad"): batch.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(batch)
		entry.free()
	props.clear()
