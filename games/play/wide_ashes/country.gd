extends "res://kit/place.gd"

const STEP := 1.5
const HALF := 108
const N := HALF * 2 + 1
const UP := Vector3.UP
const REGIONS := ["The Saffron Wood", "Stillwater", "Hollow Crown"]
const ROCK := "ultimate_stylized_nature/rock_"
const TREE := "stylized_nature_megakit/"
var g
var heights := PackedFloat32Array()
var trail := PackedFloat32Array()
var base := PackedFloat32Array()
var claim := PackedFloat32Array()
var places := []
var caves := []
var fields := []
var pools := []
var noise := FastNoiseLite.new()
var start_at := Vector3(0, 5, 0)
var gate := Vector3(0,5,-10)
var ladder_foot: Vector3
var ladder_head: Vector3
var lowered := false
var ladder_art: Node3D
var grass_tone: float

func lay(game, rng: RandomNumberGenerator):
	g = game
	start(rng, {"style":"painted"})
	noise.seed = r.randi()
	noise.frequency = 0.025
	noise.fractal_octaves = 3
	grass_tone = r.randf()
	heights.resize(N*N)
	trail.resize(N*N)
	claim.resize(N*N)
	trail.fill(99.0)
	for iz in N:
		var z := (iz-HALF)*STEP
		for ix in N:
			var x := (ix-HALF)*STEP
			var p := Vector2(x,z)
			var t := noise.get_noise_2d(x,z)
			var edge := smoothstep(130,158,p.length())
			heights[iz*N+ix] = 1.0 + 10*t + 7*noise.get_noise_2d(x*0.4,z*0.4) - edge*45
	base = heights.duplicate()
	var order := [0,1,2]
	var offset := r.randf_range(-0.27,0.27)
	for i in 3:
		var land: int = order.pop_at(r.randi()%order.size())
		var angle := offset + PI/3 + i*TAU/3 + r.randf_range(-0.15,0.15)
		var d := Vector3.FORWARD.rotated(UP,angle)
		var s := d.cross(UP) * (1 if r.randf()<0.5 else -1)
		var dist := r.randf_range(91,102) + 13*Yard.hard
		var turn := r.randf_range(-17,21)
		var camp := d*(dist*0.56) + s*r.randf_range(-10,9)
		camp.y = [2.0,0.0,1.0][land]
		var seat := d*dist + s*turn
		seat.y = [r.randf_range(5,10),-0.85,16.0][land]
		var u := flat(seat-camp).normalized()
		var v := u.cross(UP)*signf(s.dot(u.cross(UP)))
		var p := {"id":land,"d":d,"u":u,"v":v,"seat":seat,"camp":camp,"bend":d*29+s*r.randf_range(-6,9)+UP*r.randf_range(0,5)}
		places.append(p)
		if land==2:
			ladder_foot = camp+u*10
			ladder_head = camp+u*17+UP*14
			p.detour = camp+u*11+v*r.randf_range(23,28)+UP*7
			_stamp(seat-u*8,26,11,false)
			_stamp(ladder_head+u*6,9,3,false)
			_stamp(ladder_foot-u*6,7,2,false)
		if land==1:
			_stamp(seat-u*18-UP*1.82,26,12,false)
			pools.append(seat-u*18)
		if land==0:
			_stamp(seat,20,14,false)
	_stamp(start_at+Vector3.FORWARD*4,15,18,false)
	base = heights.duplicate()
	claim.fill(0.0)
	for i in 3:
		var p = places[i]
		var nxt = places[(i+1)%3]
		var mid: Vector3 = flat(p.d+nxt.d).normalized() * r.randf_range(36,56)
		mid.y = r.randf_range(-3,5)
		var axis := flat(nxt.camp-p.camp).normalized()
		var a := mid-axis*10
		var b := mid+axis*10
		var tag := "pass"+str(i)
		if i==0 or i==2 and r.randf()<0.5:
			caves.append({"at":mid,"dir":axis,"tag":tag})
			_stamp(mid,11,6,false)
		else:
			fields.append({"at":mid,"dir":axis,"tag":tag})
		_path([p.camp,a,mid,b,nxt.camp],["camp"+str(p.id),tag+"a",tag,tag+"b","camp"+str(nxt.id)],2.0)
	for p in places:
		var k := str(p.id)
		var u: Vector3 = p.u
		var v: Vector3 = p.v
		var a: Vector3 = p.camp
		var b: Vector3 = p.seat
		_stamp(a,6,8,false)
		_stamp(b,14,9,false)
		if p.d.z<0:
			var turn := start_at+Vector3(signf(p.bend.x)*14,0,-3)
			_path([start_at,turn,p.bend,a],["origin","out"+k,"hill"+k,"camp"+k],2.7)
		else:
			_path([start_at,p.bend,a],["origin","hill"+k,"camp"+k],2.7)
		match p.id:
			0:
				p.fork = a.lerp(b,0.52)+v*r.randf_range(6,15)
				_path([a,p.fork,b],["camp0","copse","seat0"],2.3)
				_path([a,a.lerp(b,0.5)-v*13,b],["camp0","brake","seat0"],1.7)
			1:
				var isle: Vector3 = pools[0]+v*r.randf_range(8,13)
				isle.y = -1.15
				p.isle = isle
				_path([a,a.lerp(isle,0.56)+v*4,isle,b],["camp1","bank","isle","seat1"],2.4)
			2:
				var top: Vector3 = a+u*26+v*22+UP*14
				p.rim = top
				_path([a,p.detour,top,b],["camp2","elbow","rim","seat2"],2.4)
				_path([a,ladder_foot],["camp2","foot"],2.0)
				_path([ladder_head,b],["head","seat2"],2.0)
				Yard.road("foot","head","climb",func():return lowered)
	_path([start_at,gate+Vector3.BACK*2],["origin","gate"],3.0)
	for p in places:
		if p.id==2: _cliffs(p)
	_floor_mesh()
	_buildings()
	done(false)

func _path(points:Array, names:Array, wide:float):
	var prev := ""
	for i in points.size():
		var a: Vector3 = points[maxi(0,i-1)]
		var b: Vector3 = points[i]
		var n := maxi(1,ceili(a.distance_to(b)/10.5))
		var c := maxi(1,ceili(a.distance_to(b)))
		for j in c+1:
			_stamp(a.lerp(b,float(j)/c),wide,6,true)
		for j in range(1,n+1):
			var id: String = names[i] if j==n else names[i-1]+"_"+names[i]+"_"+str(j)
			if not Yard.spots.has(id):
				Yard.spot(id,a.lerp(b,float(j)/n),2.7)
			if prev: Yard.road(prev,id)
			prev = id

func _stamp(p: Vector3, rad:float, fade:float, road:bool):
	var sz := rad+fade
	for iz in range(maxi(0,floori((p.z-sz)/STEP)+HALF),mini(N,ceili((p.z+sz)/STEP)+HALF+1)):
		var z := (iz-HALF)*STEP-p.z
		for ix in range(maxi(0,floori((p.x-sz)/STEP)+HALF),mini(N,ceili((p.x+sz)/STEP)+HALF+1)):
			var dist := Vector2((ix-HALF)*STEP-p.x,z).length()
			if dist>=sz: continue
			var k := iz*N+ix
			if road:
				if dist-rad>=trail[k]: continue
				trail[k] = dist-rad
			var f := 1.0-smoothstep(rad,sz,dist)
			heights[k] = lerpf(heights[k] if not road else base[k],p.y,f)
			if not road: base[k] = heights[k]
			claim[k] = maxf(claim[k],f)

func flat(p: Vector3) -> Vector3:
	return Vector3(p.x,0,p.z)

func key(p:Vector3) -> int:
	return clampi(roundi(p.z/STEP)+HALF,0,N-1)*N+clampi(roundi(p.x/STEP)+HALF,0,N-1)

func on(p:Vector3) -> Vector3:
	var x := clampf(p.x/STEP+HALF,0,N-1.01)
	var z := clampf(p.z/STEP+HALF,0,N-1.01)
	var k := floori(z)*N+floori(x)
	var a := x-floorf(x)
	var b := z-floorf(z)
	if a+b<=1.0:
		p.y = heights[k]*(1-a-b)+heights[k+1]*a+heights[k+N]*b
	else:
		p.y = heights[k+N+1]*(a+b-1)+heights[k+N]*(1-a)+heights[k+1]*(1-b)
	return p

func _floor_mesh():
	var verts := PackedVector3Array()
	var index := PackedInt32Array()
	var colors := PackedColorArray()
	var normals := PackedVector3Array()
	for z in N:
		for x in N:
			var k := x+z*N
			var p := Vector3((x-HALF)*STEP,heights[k],(z-HALF)*STEP)
			verts.append(p)
			if x<N-1 and z<N-1:
				index.append_array(PackedInt32Array([k,k+1,k+N,k+1,k+N+1,k+N]))
			if not seen: continue
			var norm := Vector3(heights[maxi(0,k-1)]-heights[mini(k+1,N*N-1)],2*STEP,heights[maxi(0,k-N)]-heights[mini(k+N,N*N-1)]).normalized()
			normals.append(norm)
			colors.append(Color(clampf(0.36-trail[k]*0.45,0,1),0.5+noise.get_noise_2d(p.z*2,p.x*2)*0.5,1.0-smoothstep(18,46,p.distance_to(pools[0]))))
	var arr := []
	arr.resize(Mesh.ARRAY_MAX)
	arr[Mesh.ARRAY_VERTEX] = verts
	arr[Mesh.ARRAY_INDEX] = index
	if seen:
		arr[Mesh.ARRAY_NORMAL] = normals
		arr[Mesh.ARRAY_COLOR] = colors
	var land := ArrayMesh.new()
	land.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,arr)
	shape(land.create_trimesh_shape(),Transform3D.IDENTITY)
	if seen:
		var view := MeshInstance3D.new()
		view.mesh = land
		var mat := ShaderMaterial.new()
		mat.shader = preload("res://play/wide_ashes/field.gdshader")
		mat.set_shader_parameter("stones",Lib.surface("cobblestones/mossy_cobblestone_diff_painted").albedo_texture)
		mat.set_shader_parameter("dust",Lib.surface("grass/withered_grass_diff_painted").albedo_texture)
		mat.set_shader_parameter("basalt",Lib.surface("rock_cliff/rock_06_diff_painted").albedo_texture)
		mat.set_shader_parameter("ochre",grass_tone)
		view.material_override = mat
		add_child(view)

func _buildings():
	for p in places:
		var u: Vector3 = p.u
		var v: Vector3 = p.v
		var a: Vector3 = p.camp
		var b: Vector3 = p.seat
		g.fire(on(a-v*1.7),p.id)
		g.lord(b,p.id)
		g.sentry(p.bend,p.id)
		if p.id==2:
			g.sentry(p.detour,3)
			_fort(p)
		if p.id==0:
			g.sentry(p.fork,0)
			_grove(p)
		if p.id==1: _marsh(p)
		_watch(p)
	for c in caves:
		_cave(c)
	g.fire(start_at+Vector3(-2,0,-1),-1)
	_gateway()
	_scatter()
	if seen:
		_skyline()
		_meadow()

func poisoned(at:Vector3) -> bool:
	return flat(at-pools[0]).length()<25 and at.y < -1.65 


const BRICK := "castle_wall/medieval_blocks_03_diff_painted*#8d8886"
const DARK := "rock_cliff/rock_06_diff_painted*#5a565a"
const CORNICE := "castle_wall/medieval_blocks_03_diff_painted*#c6a374"
const WOOD := "old wood planks*#7b5740"

func _banner(a:Vector3,dir:Vector3,color:Color,length:=3.5):
	var side := dir.cross(UP)
	beam(a-side*0.16,a+side*1.8,0.09,0.09,WOOD)
	if not seen: return
	var mesh := PlaneMesh.new()
	mesh.orientation = PlaneMesh.FACE_Z
	mesh.size = Vector2(1.4,length)
	mesh.subdivide_depth = 14
	mesh.subdivide_width = 8
	var banner := MeshInstance3D.new()
	var cloth := ShaderMaterial.new()
	cloth.shader = preload("res://play/wide_ashes/standard.gdshader")
	cloth.set_shader_parameter("hue",color)
	banner.mesh = mesh
	banner.material_override = cloth
	add_child(banner)
	banner.position = a+side*0.98-UP*(length*0.5)
	banner.rotation.y = atan2(dir.x,dir.z)

func _gateway():
	prop("stone_arch/ruin_arch_var1_aa24db29",gate-UP*0.45,0,9.6,"none")
	for j:int in [-1,1]:
		var side := Vector3.RIGHT*j
		var p := gate+side*3.2
		pillar(p-UP,9.4,1.3,BRICK,0)
		pillar(p+side*1.4-UP,6.4,1.1,DARK)
		turned(p,[[1.05,8.4],[0.69,8.9],[0.31,10.4],[0,11.4]],CORNICE,4,false)
		_banner(p+UP*6+Vector3.BACK,Vector3.FORWARD*j,Color("8a1923"),5.2)
		for i in 3:
			var a := p+side*(3.4+i*2.1)
			a = on(a)-UP*2
			pillar(a,7.4-i*1.7,1.45,BRICK,0)
		var brazier := p+Vector3.BACK*2.4
		turned(brazier,[[0.76,-0.4],[0.6,0.4],[0.32,0.6],[0.31,1.4],[0.74,1.7],[0.8,1.91]],CORNICE,8)
		flame(brazier+UP*1.84,1.6)
		lamp(brazier+UP*2.4,Color("ff8437"),1.7,5.4)
		for i in 5:
			var at := on(p+side*(2.5+r.randf()*4)+Vector3.BACK*r.randf_range(-1,2))
			prop(TREE+"rock_medium_2",at-UP*0.32,r.randf()*TAU,r.randf_range(0.45,1.27),"none")
		for i in 17:
			var a := i*PI/17
			var b := (i+1)*PI/17
			var origin := gate+UP*11
			beam(origin+Vector3(j*sin(a),cos(a),0)*4.5,origin+Vector3(j*sin(b),cos(b),0)*4.5,0.88,0.47,DARK)
	g.gate_body = StaticBody3D.new()
	g.gate_body.position = gate
	add_child(g.gate_body)
	var col := CollisionShape3D.new()
	var slab := BoxShape3D.new()
	slab.size = Vector3(5.6,7.4,0.43)
	col.shape = slab
	col.position = UP*3.7
	g.gate_body.add_child(col)

func _watch(p:Dictionary):
	var dir:Vector3 = flat(p.bend).normalized()
	var side := dir.cross(UP)
	var a: Vector3 = p.bend
	var n := 1.0 if p.id!=1 else -1.0
	side *= n
	var right := a+side*4.1
	var left := a-side*4.1
	var h := r.randf_range(7,11)
	wall(left-UP*3,right-UP*3,h+3,1.3,{"right":BRICK,"trim":CORNICE,"top":true},[{"at":4.1,"wide":6.4,"high":h+1,"arch":true}])
	for j:int in [-1,1]:
		var b := a+side*4.4*j
		pillar(b-UP*4,h+4.55,1.55,DARK,0)
		if j==1:
			_banner(b+UP*(h-0.9)-dir,dir*n,Color("923028"))
			for k in 3:
				var t := side*(1.8+k*2.1)
				var v := on(b+t)-UP*2.0
				pillar(v,7.1-k*1.25,1.3,BRICK)
		else:
			beam(b+UP*(h-0.2),b-side*5+UP*(h-0.2),1.6,1.2,BRICK)
			pillar(b-side*5-UP*6,h+6,1.6,BRICK,0)
	var q:Vector3 = p.camp-p.v*4.3
	var best := -INF
	for i in 14:
		var candidate:Vector3 = p.camp+Vector3.RIGHT.rotated(UP,TAU*i/14)*5.2
		var free := trail[key(candidate)] - candidate.distance_to(q)*0.12
		if free>best:
			best = free
			q = candidate
	prop(TREE+"deadtree_1",on(q)-UP*0.2,r.randf()*TAU,7.5,"trunk")
	var post := on(p.camp-p.v*3.7)
	beam(post-UP*0.35,post+UP*4.6,0.16,0.16,WOOD)
	_banner(post+UP*4.45,p.v,Color("b43e22"),2.6)
	for i in 3:
		var t: Vector3 = a+dir*(1.0+i*0.22)+side*(i-1)*1.15
		g.cask(on(t))
	if Yard.hard>0.45 or r.randf()<0.55:
		var ambush = g._foe(on(a+dir*2.2-side*4),[3,4,5][p.id])
		ambush.hidden_ambush = true
		ambush.rotation.y = atan2(-side.x,-side.z)

func _cave(c:Dictionary):
	var a:Vector3 = c.at
	var dir:Vector3 = c.dir
	var side := dir.cross(UP)
	for i in range(-3,4):
		var b := a+dir*i*2.4
		for j:int in [-1,1]:
			var p := b+side*5*j
			beam(p-UP*3,p+UP*6-side*j,3.8,3.8,DARK,true)
			prop(ROCK+str(1+r.randi()%3),p-UP*1.8,r.randf()*TAU,6,"none")
		var y := r.randf_range(4.7,5.8)
		beam(b+side*4.6+UP*y,b-side*4.6+UP*y,3.1,2.5,DARK,true)
		prop(ROCK+str(1+r.randi()%3),b+UP*(y-1),r.randf()*TAU,5+r.randi()%5,"none")
		if i in [-2,2]:
			lamp(b+side*2+UP*1.6,Color("61cdeb"),2.8,7.5)
			flame(b+side*2+UP*1.1,0.9)
			pillar(b+side*2-UP,2.1,0.6,CORNICE)
	var w = g.vault(a-side*1.4,on(a+dir*4.6+side*1.2),c.tag,dir)
	w.hidden_ambush = true

func _grove(p:Dictionary):
	var b:Vector3 = p.seat
	for i in 17:
		var dir := p.u.rotated(UP,i*TAU/17) as Vector3
		var t := on(b+dir*r.randf_range(12.5,17.4))
		if dir.dot(-p.u)>0.65 or trail[key(t)]<1: continue
		prop(TREE+("deadtree_2" if i%3==1 else "twistedtree_2"),t-UP*0.45,r.randf()*TAU,9+r.randi()%3*3,"trunk")
	for i in 165:
		var t:Vector3 = b-p.u*r.randf_range(-19,60)+p.v*r.randf_range(-34,34)
		if trail[key(t)]<2 or flat(t-b).length()<14 or t.distance_to(p.camp)<6: continue
		var species := "ultimate_stylized_nature/mapletree_4" if i%3 else TREE+"commontree_3"
		prop(species,on(t)-UP*0.32,r.randf()*TAU,6.5+2.1*(i%3),"trunk")
	for i in 6:
		var a:Vector3 = b+p.u*10+p.v*(i-2.5)*2.25
		pillar(a-UP*2,4+r.randi()%6,0.9,BRICK)

func _marsh(p:Dictionary):
	var a:Vector3 = pools[0]
	var b:Vector3 = p.seat
	if seen:
		var surface_view := MeshInstance3D.new()
		var plane := PlaneMesh.new()
		plane.size = Vector2.ONE*50
		var mat := ShaderMaterial.new()
		mat.shader = preload("res://play/wide_ashes/lake.gdshader")
		surface_view.mesh = plane
		surface_view.material_override = mat
		surface_view.position = a
		surface_view.position.y = -1.65
		add_child(surface_view)
	for i in 50:
		var t: Vector3 = a+p.u*r.randf_range(-23,25)+p.v*r.randf_range(-27,27)
		if flat(t-b).length()<12 or trail[key(t)]<1.5: continue
		prop(TREE+"deadtree_2",on(t)-UP*0.44,r.randf()*TAU,6+i%3*3,"trunk")
	for j:int in [-1,1]:
		for i in 6:
			var t:Vector3 = b+p.v*j*11+p.u*(i-3)*4
			if trail[key(t)]>1: pillar(on(t)-UP,3+r.randi()%7,1.25,BRICK)
		var tower_at := on(b+p.u*17+p.v*j*8)-UP*3
		prop("tower/tower_4106fe83",tower_at,0,18,"trunk")
	prop("stone_arch/stone_arch_e9d3c7d0",b+p.u*11-UP*0.42,atan2(p.u.x,p.u.z),8.2,"none")
	for j:int in [-1,1]: block(b+p.u*11+p.v*j*3.1,Vector3(1.25,5,1.25))

func _fort(p:Dictionary):
	var b:Vector3 = p.seat
	var u:Vector3 = p.u
	var v:Vector3 = p.v
	for j:int in [-1,1]:
		var a := b+v*12*j
		for i:int in [0,1,2,3]:
			var t:Vector3 = a+u*(10-i*5.4)
			if minf(trail[key(t-u*2.6)],minf(trail[key(t+u*2.6)],trail[key(t)]))<1: continue
			var h := 4.0+r.randi()%4+maxf(0,5-i*2.5)
			wall(t+u*2.7-UP*7,t-u*2.7-UP*7,h+7,1.8,{"right":BRICK,"trim":DARK,"top":true},[{"at":2.7,"sill":h+3,"wide":1.1,"high":2.8,"arch":true}])
			battlement(t+u*2.7+UP*h,t-u*2.7+UP*h,CORNICE,1.2)
		var tower_at := b+u*11+v*11*j
		prop("tower/ancient_tower_c518e788",tower_at-UP*7,0,25)
		var t := b+u*12+v*5*j
		pillar(t-UP*5,18,2.2,DARK,0)
		_banner(t-u*1.3+UP*10,u*j,Color("771635"),7)
	wall(b+u*12+v*10-UP*5,b+u*12-v*10-UP*5,15,2,{"right":BRICK,"trim":CORNICE,"top":true},[{"at":10,"wide":6.3,"high":13.5,"arch":true}])
	for i in 10:
		var t:Vector3 = p.detour+v*3.6+u*(i-5)*2.6
		if trail[key(t)]<0.75: continue
		pillar(on(t)-UP*2,3.6,0.7,BRICK)
	_chainway(u,v)

func _chainway(u:Vector3,v:Vector3):
	var low := ladder_foot
	var high := ladder_head+UP*0.25-u*0.63
	for j:int in [-1,1]:
		var a := low+v*j*1.45
		var b := high+v*j*1.45
		beam(a-UP,b+UP,0.5,0.48,WOOD,true)
		beam(b-UP*9,b+UP*2,0.46,0.5,WOOD,true)
		beam(a-UP,a+UP*3.9,0.44,0.44,WOOD,true)
		flame(b+UP*1.95,0.65)
	var lever = g.object(high,"Ladder winch",Vector3(2,2,2))
	beam(high+UP*2.2-v*1.52,high+UP*2.2+v*1.52,0.35,0.35,WOOD)
	beam(high-UP*0.22,high+u*3.8-UP*0.22,2.86,0.38,WOOD,true)
	for side:int in [-1,1]:
		beam(high+v*side*1.31+UP,high+u*3.8+v*side*1.31+UP,0.14,0.16,WOOD)
	ladder_art = Node3D.new()
	lever.add_child(ladder_art)
	ladder_art.basis = Basis(u.cross(UP),(high-low).normalized(),u.cross(UP).cross((high-low).normalized()))
	if not seen: return
	var maker := preload("res://kit/items_make.gd").new()
	maker.color = Color("8b633c")
	for j:int in [-1,1]:
		maker.tube("wood",Vector3(j*0.59,0,0),Vector3(j*0.59,-15.6,0),0.08)
	for i in 39:
		maker.tube("wood",Vector3(-0.65,-i*0.41,0),Vector3(0.65,-i*0.41,0),0.073)
	ladder_art.add_child(maker.node())
	ladder_art.scale.y = 0.1


func _flush_props():
	var groups := {}
	for p in _props.values():
		var id:String = p.entry.id
		if not groups.has(id): groups[id] = {"entry":p.entry,"tall":1.0,"at":[]}
		for t:Transform3D in p.at:
			groups[id].at.append(t.scaled_local(Vector3.ONE*p.tall))
	_props = groups
	super._flush_props()

func _scatter():
	for i in 570:
		var t := Vector3(r.randf_range(-132,132),0,r.randf_range(-132,132))
		t = on(t)
		if t.y< -10 or t.length()<17 or trail[key(t)]<3.8 or claim[key(t)]>0.8: continue
		if i%4==0:
			var k := "ultimate_stylized_nature/birchtree_4" if i%3==0 else TREE+"deadtree_1"
			prop(k,t-UP*0.35,r.randf()*TAU,5+i%3*2.3,"trunk")
		else:
			var h := 1.35+i%5*1.13
			prop(ROCK+str(1+i%4),t-UP*0.34*h,r.randf()*TAU,h,"none")
			var s := CylinderShape3D.new()
			s.radius = h*(0.14 if i%4==3 else 0.25)
			s.height = h*0.84
			shape(s,Transform3D(Basis(),t+UP*h*0.16))
	for row in fields:
		for j:int in [-1,1]:
			var dir:Vector3 = row.dir
			var side := dir.cross(UP)
			for i in 6:
				var q := on(row.at+side*j*7+dir*(i-3)*4.0)
				if trail[key(q)]<1: continue
				pillar(q-UP*2,5+r.randi()%8,1.3,BRICK)
		var lateral: Vector3 = row.dir.cross(UP)
		g.vault(on(row.at+lateral*1.65),on(row.at-lateral*1.45),row.tag,row.dir)
		for side: int in [-1,1]:
			var pillar_at := on(row.at+lateral*side*4)-UP
			pillar(pillar_at,10.3,1.2,DARK)
			_banner(pillar_at+UP*8.8,row.dir*side,Color("165063"),5)

func _skyline():
	for j in 2:
		var points := []
		for i in 230:
			var a := i*TAU/230
			var d := Vector3.FORWARD.rotated(UP,a)
			var h := 32+noise.get_noise_2d(140*d.x,140*d.z)*38+q.randf_range(-8,8)+j*15
			points.append(d*(192.0+j*60+q.randf_range(-10,10))+UP*h)
		for i in points.size():
			var l:Vector3 = points[i-1]
			var m:Vector3 = points[i]
			var bottom := flat(l)*0.78-UP*37
			var b := flat(m)*0.78-UP*37
			quad(DARK,b,bottom,l,m)

func _meadow():
	var blade := SurfaceTool.new()
	blade.begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in 13:
		var p := Vector3(q.randf_range(-0.63,0.63),-0.085,q.randf_range(-0.63,0.63))
		var d := Vector3.RIGHT.rotated(UP,i*2.3999)
		var w := q.randf_range(0.037,0.078)
		blade.add_vertex(p-d*w)
		blade.add_vertex(p+d*w)
		blade.add_vertex(p+UP*q.randf_range(0.26,0.68)+d*q.randf_range(-0.23,0.23))
	var clump := blade.commit()
	var mat := ShaderMaterial.new()
	mat.shader = preload("res://play/wide_ashes/reed.gdshader")
	var list := []
	var colours := PackedColorArray()
	for i in 43000:
		var p := Vector3(q.randf_range(-130,130),0,q.randf_range(-130,130))
		if p.length()>131: continue
		var k := key(p)
		var f := noise.get_noise_2d(p.z*2,p.x*2)*0.5+0.54
		var marsh := flat(p-pools[0]).length()<28
		var a := clampf((trail[k]+1.6)*0.62,0.05,1)
		p = on(p)
		if absf(heights[k]-p.y)>0.46: continue
		if i%29==1 and a>0.3:
			prop(TREE+"rock_medium_3",p-UP*0.11,f*11,0.21+i%4*0.087,"none")
		if a<0.14 or f<0.19: continue
		if p.distance_to(g.lords[0].home)<10 or p.distance_to(g.lords[1].home)<12 or p.distance_to(g.lords[2].home)<12: a *= 0.48
		if p.distance_to(gate)<6.7: a *= 0.65
		var scale_ := (0.56+f+q.randf()*0.54)*a
		if marsh:
			if p.y< -1.65 and f<0.76: continue
			scale_ *= 1.25 if p.y>=-1.65 else 2.25
		list.append(Transform3D(Basis(Vector3.UP,TAU*f).scaled(Vector3.ONE*scale_),p))
		var tint := Color("a96930").lerp(Color("f9d67d"),f)
		if marsh: tint = Color("47654d").lerp(Color("bbcc54"),f)
		colours.append(tint)
	many(clump,mat,list,false,52,colours)


func _cliffs(p:Dictionary):
	var u:Vector3 = p.u
	var v:Vector3 = p.v
	for iz in N:
		for ix in N:
			var k := iz*N+ix
			var pos := Vector3((ix-HALF)*STEP,0,(iz-HALF)*STEP)
			var gap := pos-ladder_foot
			var x := gap.dot(u)
			var z := absf(gap.dot(v))
			if x>0 and x<9 and z<8:
				var y := lerpf(ladder_foot.y,ladder_head.y,clampf((x-2.8)/3.9,0,1))
				heights[k] = lerpf(y,heights[k],smoothstep(3,8,z))
			if trail[k]<1.6: continue
			gap = pos-p.detour
			var drop := Vector2(maxf(0,absf(gap.dot(u))-12),gap.dot(v)-10).length()
			if drop<7:
				heights[k] = lerpf(heights[k],-24,(1.0-smoothstep(3,7,drop))*smoothstep(1.6,4.8,trail[k]))

func many(mesh:Mesh, m:Material, list:Array, shadow:=true, far:=0.0, colours:=PackedColorArray()):
	if not seen: return
	if m==null and mesh.get_surface_count()>0 and mesh.surface_get_material(0) is BaseMaterial3D:
		mesh = mesh.duplicate()
		for i in mesh.get_surface_count():
			var mat := mesh.surface_get_material(i)
			if not mat is BaseMaterial3D: continue
			var soft := ShaderMaterial.new()
			soft.shader = preload("res://play/wide_ashes/scenery.gdshader")
			soft.set_shader_parameter("coat",mat.albedo_texture)
			soft.set_shader_parameter("tint",mat.albedo_color)
			soft.set_shader_parameter("painted",float(mat.vertex_color_use_as_albedo))
			soft.set_shader_parameter("cut",0.44 if mat.transparency else 0.0)
			mesh.surface_set_material(i,soft)
	var group := {}
	var coloured := colours.size()>0
	var cell := 32.0 if coloured else 72.0
	for i in list.size():
		var pos:Vector3 = list[i].origin
		var id := Vector2i(floori(pos.x/cell),floori(pos.z/cell))
		if not group.has(id): group[id] = []
		group[id].append(i)
	for indices in group.values():
		var mm := MultiMesh.new()
		mm.transform_format = MultiMesh.TRANSFORM_3D
		mm.use_colors = coloured
		mm.mesh = mesh
		mm.instance_count = indices.size()
		var data := PackedFloat32Array()
		for index in indices:
			var t:Transform3D = list[index]
			var b := t.basis
			var p := t.origin
			data.append_array(PackedFloat32Array([b.x.x,b.y.x,b.z.x,p.x,b.x.y,b.y.y,b.z.y,p.y,b.x.z,b.y.z,b.z.z,p.z]))
			if coloured:
				var c := colours[index]
				data.append_array(PackedFloat32Array([c.r,c.g,c.b,c.a]))
		mm.buffer = data
		var n := MultiMeshInstance3D.new()
		n.multimesh = mm
		n.material_override = m
		if not shadow: n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		if far>0: n.visibility_range_end = far
		add_child(n)

