extends RefCounted

var land
var r: RandomNumberGenerator
var owner: Node3D
var earth := ShaderMaterial.new()
var v := PackedVector3Array()
var n := PackedVector3Array()
var tint := PackedColorArray()

func face(a: Vector3,b: Vector3,c: Vector3,color: Color):
	var normal := (c-a).cross(b-a).normalized()
	if normal.y<0:
		normal = -normal
		var temp:=b
		b=c
		c=temp
	v.push_back(a); v.push_back(b); v.push_back(c)
	for i in 3:
		n.push_back(normal)
		tint.push_back(color)

func quad(a: Vector3,b: Vector3,c: Vector3,d: Vector3,color:=Color.WHITE):
	face(a,b,c,color)
	face(a,c,d,color)

func bake(parent: Node3D, cast := true):
	if v.is_empty(): return
	var m := ArrayMesh.new()
	var surfaces := []
	surfaces.resize(Mesh.ARRAY_MAX)
	surfaces[Mesh.ARRAY_VERTEX] = v
	surfaces[Mesh.ARRAY_NORMAL] = n
	surfaces[Mesh.ARRAY_COLOR] = tint
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,surfaces)
	var stone := MeshInstance3D.new()
	stone.mesh = m
	stone.material_override = earth
	if not cast: stone.cast_shadow = 0
	parent.add_child(stone)
	v.clear(); n.clear(); tint.clear()

func make(scene, data, rng):
	owner = scene
	r = rng
	land = data
	earth.shader = preload("earth.gdshader")
	earth.set_shader_parameter("snow",Lib.surface("snow/snow_01_diff").albedo_texture)
	earth.set_shader_parameter("rock",Lib.surface("rock_cliff/seaside_rock_diff").albedo_texture)
	var prev := []
	var chute := []
	for s in range(-20,land.end+15):
		var b := {}
		for part in land.crossings:
			if s>part.s and s<=part.s+part.length: b = part
		var row := []
		for j in range(-12,13):
			var x := j*1.6
			var rough := r.randf_range(-0.055,0.027)
			var q: Vector3 = land.pt(x,s)
			q.y += rough
			if land.ground(s+0.2)-q.y>0.2 or q.y-land.ground(s-0.2)>0.2:
				q.z -= r.randf_range(0.44,0.82)
				q.y += r.randf_range(-0.19,0.19)
				q.x += r.randf_range(-0.44,0.44)
			if absf(x)>17.5: q.y -= maxf(0,absf(x)-18)*3.0*smoothstep(8,14,minf(s,land.end-s))
			if prev and j>-12 and not b:
				var i := j+12
				quad(prev[i-1],prev[i],q,row[-1],Color.WHITE*r.randf_range(0.91,1.0))
			row.append(q)
		if b:
			for j in [-1,1]:
				var e: Vector3 = land.pt(b.x+j*b.w,s)
				var f: Vector3 = land.pt(b.x+j*b.w,s-1)
				quad(f,e,e+Vector3.DOWN*1.4,f+Vector3.DOWN*1.4,Color("267598"))
			if b.s+1==s or b.s+b.length==s: _icefall(row if s>b.s+1 else prev)
		prev = row
		var run := []
		for j in range(-7,8):
			var x: float = land.channel(s)+j*1.55
			var q: Vector3 = land.sled_at(x,s)
			q.y += maxf(absf(j)-5.5,0)*r.randf_range(1.35,2.5)*smoothstep(5,16,minf(s,land.end-s))+r.randf_range(-0.075,0.015)
			if chute and j>-7:
				quad(chute[j+6],chute[j+7],q,run[-1])
			run.append(q)
		if chute:
			for k in [0,14]:
				var a:Vector3=chute[k]
				var b1:Vector3=run[k]
				var out:=Vector3(-1 if k==0 else 1,0,0)
				var high:float=land.ground(s)
				var skirt:=Vector3.DOWN*absf(high-b1.y)+Vector3.DOWN*14+out*0.8
				quad(a,b1,b1+skirt,a+skirt,Color("b6c9ef"))
		if s<=14 or s>=land.end-15:
			var left:float=land.side*14
			var right:float=land.side*50
			var a:Vector3=land.pt(left,s)-Vector3.UP*0.09
			var b1:Vector3=land.pt(right,s)-Vector3.UP*0.09
			var c:Vector3=land.pt(right,s-1)-Vector3.UP*0.09
			var d:Vector3=land.pt(left,s-1)-Vector3.UP*0.09
			var cut:=smoothstep(9,14,minf(s,land.end-s))*5.0
			var low:=smoothstep(9,14,minf(s-1,land.end-s+1))*5.0
			quad(d-Vector3.UP*low,c-Vector3.UP*low,b1-Vector3.UP*cut,a-Vector3.UP*cut)
		chute = run
		if s%35==0: bake(scene)
	bake(scene)
	for part in land.crossings:
		var node := Node3D.new()
		scene.add_child(node)
		part.plank = node
		for y in int(part.length):
			var f: Vector3 = land.pt(part.x,part.s+y)
			var t: Vector3 = land.pt(part.x,part.s+y+1)
			var across: Vector3 = Vector3.RIGHT*part.w
			quad(f-across,f+across,t+across,t-across,Color("a5f3ff"))
		bake(node)
	_horizon()

func _icefall(row):
	for i in range(1,row.size()):
		var a: Vector3 = row[i-1]
		var b: Vector3 = row[i]
		quad(a,b,b+Vector3.DOWN*42,a+Vector3.DOWN*42,Color("2392ba"))

func peak(at: Vector3, high: float, span: Vector2, rings: int, sides: int, spread: float, shade: Color):
	var prev := []
	var slant := r.randf_range(-0.38,0.38)*span.x
	var profile := []
	for j in sides: profile.append(r.randf_range(0.73,1.24))
	for i in range(rings+1):
		var t := float(i)/rings
		var row := []
		var radius := pow(1-t,spread)
		for j in sides+1:
			var a := float(j)/sides*TAU
			var ridge: float = radius*profile[j%sides]*r.randf_range(0.84,1.1)
			var h := high*(t+r.randf_range(-0.31,0.31)*(1-t)/rings)
			var pos := at+Vector3(slant*t+sin(a)*span.x*ridge,h,cos(a)*span.y*ridge)
			if j==sides: pos = row[0]
			if i==rings: pos=at+Vector3(slant,high,0)
			if i and j:
				var col := shade*r.randf_range(0.82,1.0)
				if i==rings: face(prev[j-1],prev[j],pos,col)
				else: quad(prev[j-1],prev[j],pos,row[j-1],col)
			row.append(pos)
		prev=row

func _horizon():
	for j in [-1,1]:
		for s in range(-30,land.end+70,15):
			var x: float = (r.randf_range(78,96) if j==land.side else r.randf_range(43,65))*j
			var at: Vector3 = land.pt(x,s)
			var size := r.randf_range(24,55)
			peak(at-Vector3.UP*48, size*1.36, Vector2(18,26),6,12,0.7,Color("ccd6ff"))
		bake(owner,false)
	for i in 83:
		var ang := TAU*i/83
		var far := r.randf_range(120,200)
		var at := Vector3(sin(ang)*far,-84,cos(ang)*(land.end*0.5+far)-land.end*0.5)
		var high: float = land.ground(-at.z)+r.randf_range(101,168)
		peak(at, high,Vector2(86,84),12,20,0.68,Color.WHITE)
		if i%15==0: bake(owner,false)
	bake(owner,false)
	for w in land.walls:
		_crag(w)
		for j in [-1,1]:
			for i in 6:
				var pos: Vector3 = land.pt(j*r.randf_range(18.2,22.0),w.lo+r.randf_range(-3,2))
				peak(pos-Vector3.UP*4,r.randf_range(9,21),Vector2(r.randf_range(1.1,2.5),r.randf_range(2,4)),6,8,0.33,Color("bfc8ff"))
		bake(owner,false)

func _crag(w):
	var grade:float=(w.hi-w.lo)/(land.ground(w.hi)-land.ground(w.lo))
	var stone := Color("a7a7c7").lerp(Color("d2b3a2"),r.randf())
	for i in range(-14,15):
		var x := i*1.26
		var away := 100.0
		for way in w.ways:
			for h in way: away=minf(away,absf(h.p.x-x))
		var out := smoothstep(2.65,5.18,away)
		var pos:Vector3=land.pt(x,w.lo)
		var radius:=r.randf_range(0.68,1.9)
		var height:float=land.ground(w.hi)-pos.y
		var extrude:=out*r.randf_range(0.09,2.72)
		var y:float=-1.85
		while y<height:
			var h:=r.randf_range(1.1,4.25)
			var size:=Vector3(radius,h,r.randf_range(0.38,0.65)+extrude)
			var cap:=r.randf()<0.27 or y+h>height
			if y+h>height: h=height-y+out*r.randf_range(0.12,0.42)
			size.y=h
			var foot:=pos+Vector3(r.randf_range(-0.54,0.54),y,-y*grade-0.83)
			slab(foot,size,stone*r.randf_range(0.68,1.25),grade,cap)
			y+=h
		if out>0.47:
			for j in 3:
				var q := pos + Vector3(r.randf_range(-0.8,0.8),-0.61,r.randf_range(0.1,2.1))
				slab(q,Vector3(radius,r.randf_range(0.86,2.65),1.2),stone,0.14,true)
	for way in w.ways:
		for h in way:
			var big:bool=h.kind==1
			var x:=1.26 if big else 0.68
			var cap:Vector3=h.p
			slab(cap+Vector3(0,-0.73,-0.48),Vector3(x,0.68,0.73),Color("c9d9f6"),0.05,true)
			if not big:
				slab(cap+Vector3(0.15,0.15,-0.62),Vector3(0.44,0.24,0.49),stone,0.0,false)
	bake(owner)

func slab(p:Vector3,size:Vector3,color:Color,slope:float,cap:bool):
	var prev := []
	var seedx:=r.randf_range(-0.33,0.33)*size.x
	var seedy:=r.randf_range(-0.18,0.18)
	var profile:=[Vector2(-0.94,-0.42),Vector2(-1,0.42),Vector2(-0.68,0.91),Vector2(0.42,1),Vector2(0.9,0.61),Vector2(1,-0.45),Vector2(-0.94,-0.42)]
	for k in 3:
		var row:=[]
		var t:float=[0.0,0.79,1.0][k]
		for j in profile.size():
			var a:Vector2=profile[j]*r.randf_range(0.84,1.09)
			if k==2: a*=0.8
			var dy:float=t*size.y+a.x*seedy*minf(1.0,size.y)
			var pos:=p+Vector3(size.x*a.x+seedx*t,dy,size.z*a.y-slope*dy)
			if j==profile.size()-1: pos=row[0]
			if k and j:
				var tint_:Color=Color("d5e4ff") if cap and k==2 else color*r.randf_range(0.76,1.1)
				quad(prev[j-1],prev[j],pos,row[j-1],tint_)
			row.append(pos)
		prev=row
	for i in range(1,5):
		face(prev[0],prev[i],prev[i+1],Color.WHITE if cap else color)
