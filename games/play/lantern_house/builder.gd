extends Node3D

var r: RandomNumberGenerator
var q := RandomNumberGenerator.new()
var seen := not Lib.dark
var spots := {}
var roads := []
var chunks := {}
var batches := {}
var terrain := StaticBody3D.new()

func start(generator):
	r = generator
	q.seed = r.randi()
	add_child(terrain)

func spot(key,p,radius) -> String:
	spots[key] = {"at":p,"radius":radius}
	return key

func road(a,b,how:="walk",opening:=Callable()):
	roads.append({"a":a,"b":b,"how":how,"open":opening,"both":true})

func shape(c,trans):
	var key := terrain.create_shape_owner(terrain)
	terrain.shape_owner_add_shape(key,c)
	terrain.shape_owner_set_transform(key,trans)

func zone(kind,p,size):
	var area := Area3D.new()
	area.add_to_group("zone")
	area.set_meta("kind",kind)
	area.set_meta("top",p.y+size.y)
	area.collision_layer = 16
	area.collision_mask = 0
	area.monitoring = false
	if kind=="ladder":
		area.add_to_group("climb")
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = size
	area.add_child(c)
	area.position = p+Vector3.UP*size.y/2
	add_child(area)

func quad(mat,a:Vector3,b:Vector3,c:Vector3,d:Vector3):
	var cell := Vector3i((a/30).floor())
	if not chunks.has(cell):
		chunks[cell] = {}
	var group: Dictionary = chunks[cell]
	if not group.has(mat):
		var maker := SurfaceTool.new()
		maker.begin(Mesh.PRIMITIVE_TRIANGLES)
		maker.set_material(mat)
		group[mat] = maker
	var out: SurfaceTool = group[mat]
	var n := (b-a).cross(d-a).normalized()
	out.set_normal(n)
	var t := Vector3.RIGHT if absf(n.x)<0.9 else Vector3.BACK
	var tx := n.cross(t).cross(n).normalized()
	out.set_tangent(Plane(tx,1.0))
	out.set_color(Color.WHITE)
	out.add_vertex(a)
	out.add_vertex(d)
	out.add_vertex(b)
	if c!=d:
		out.add_vertex(b)
		out.add_vertex(d)
		out.add_vertex(c)

func box(p,sz,mat,yaw:=0.0,_skip:="",solid:=true):
	prism(Transform3D(Basis(Vector3.UP,yaw),p+Vector3.UP*sz.y/2),sz,mat,solid)

func prism(tr: Transform3D,sz: Vector3,mat,solid):
	if solid:
		var b := BoxShape3D.new()
		b.size = sz
		shape(b,tr)
	if not seen:
		return
	var x := tr.basis.x*sz.x/2
	var y := tr.basis.y*sz.y/2
	var z := tr.basis.z*sz.z/2
	var p := tr.origin
	quad(mat,p-x-y+z,p+x-y+z,p+x+y+z,p-x+y+z)
	quad(mat,p+x-y-z,p-x-y-z,p-x+y-z,p+x+y-z)
	quad(mat,p-x+y+z,p+x+y+z,p+x+y-z,p-x+y-z)
	quad(mat,p-x-y-z,p+x-y-z,p+x-y+z,p-x-y+z)
	quad(mat,p+x-y+z,p+x-y-z,p+x+y-z,p+x+y+z)
	quad(mat,p-x-y-z,p-x-y+z,p-x+y+z,p-x+y-z)

func beam(a:Vector3,b:Vector3,w,h,mat,solid:=false):
	if not solid and not seen:
		return
	var dir := b-a
	var tr := Transform3D(Basis.looking_at(dir,Vector3.RIGHT if absf(dir.normalized().y)>0.9999 else Vector3.UP),(a+b)*0.5)
	prism(tr,Vector3(w,h,dir.length()),mat,solid)

func turned(p:Vector3,profile,mat,count,solid:=true,cap:=true):
	if solid:
		var c := CylinderShape3D.new()
		c.height = profile[-1][1]-profile[0][1]
		c.radius = profile[-1][0]
		shape(c,Transform3D(Basis.IDENTITY,p+Vector3.UP*(profile[-1][1]-c.height/2)))
	if not seen:
		return
	for i in count:
		var a := Vector3.BACK.rotated(Vector3.UP,TAU*i/count)
		var b := Vector3.BACK.rotated(Vector3.UP,TAU*(i+1)/count)
		var last: Vector3 = p+Vector3.UP*profile[0][1]
		var w: float = profile[0][0]
		for j in range(1,profile.size()):
			var v: float = profile[j][0]
			var here: Vector3 = p+Vector3.UP*profile[j][1]
			quad(mat,last+a*w,last+b*w,here+b*v,here+a*v)
			w = v
			last = here
		if cap:
			quad(mat,last,last+a*w,last+b*w,last+b*w)

func stairs(a:Vector3,b:Vector3,w:float,mat,opts):
	var z := b.z-a.z
	var h := b.y-a.y
	var n := ceili(h/0.19)
	for i in n:
		var foot := a+Vector3(0,0,z*(i+0.5)/n)
		box(foot,Vector3(w,h*(i+1)/n,z/n),mat,0,"",false)
	var slope := ConvexPolygonShape3D.new()
	var pts := PackedVector3Array()
	for dir in [-1,1]:
		var off: Vector3 = Vector3.RIGHT*w*0.5*dir
		pts.append(off+Vector3(0,-0.1,-0.18))
		pts.append(off+Vector3(0,h,z-0.18))
		pts.append(off+Vector3(0,h,z))
		pts.append(off+Vector3(0,-0.1,z))
		railing([a+off,b+off],opts.rails)
	slope.points = pts
	shape(slope,Transform3D(Basis.IDENTITY,a))

func railing(line,mat):
	var a: Vector3 = line[0]
	var b: Vector3 = line[1]
	var n := ceili(a.distance_to(b)/0.38)
	beam(a+Vector3.UP,b+Vector3.UP,0.16,0.14,mat,true)
	beam(a+Vector3.UP*0.14,b+Vector3.UP*0.14,0.12,0.13,mat)
	for j in n+1:
		var p := a.lerp(b,float(j)/n)
		var w := 0.15 if j%5==0 else 0.075
		box(p,Vector3(w,1.02,w),mat,0,"",false)

func ladder(p,h,out,mat):
	var side: Vector3 = out.cross(Vector3.UP)*0.36
	var point: Vector3 = p+out*0.06
	for s in [-1,1]:
		var a: Vector3 = point+side*s
		beam(a,a+Vector3.UP*(h+0.6),0.09,0.09,mat)
	for i in int(h*3):
		var a := point+Vector3.UP*(0.18+i*0.33)
		beam(a-side,a+side,0.08,0.08,mat)
	zone("ladder",p+out*0.13,Vector3(0.83,h,0.26))

func prop(id,p,yaw,h,_physics):
	if not batches.has(id):
		batches[id] = []
	batches[id].append(Transform3D(Basis(Vector3.UP,yaw).scaled(Vector3.ONE*h),p))

func glow(color,strength):
	var m := StandardMaterial3D.new()
	m.emission_enabled = true
	m.emission = color
	m.emission_energy_multiplier = strength
	return m

func lamp(p,c,energy,radius,shadows:=false):
	var n := OmniLight3D.new()
	n.omni_range = radius
	n.light_color = c
	n.light_energy = energy
	n.shadow_enabled = shadows
	n.position = p
	add_child(n)

func done(_publish):
	for key in chunks:
		var chunk := ArrayMesh.new()
		for batch in chunks[key].values():
			batch.commit(chunk)
		var mesh := MeshInstance3D.new()
		mesh.mesh = chunk
		add_child(mesh)
	chunks.clear()
	for id in batches:
		var source := Lib.make(id,1)
		for part in source.find_children("*","MeshInstance3D",true,false):
			var tr := Transform3D.IDENTITY
			var at = part
			while at!=source:
				tr = at.transform*tr
				at = at.get_parent()
			var group := MultiMesh.new()
			group.transform_format = MultiMesh.TRANSFORM_3D
			group.mesh = part.mesh
			group.instance_count = batches[id].size()
			for i in group.instance_count:
				group.set_instance_transform(i,batches[id][i]*tr)
			var prop_set := MultiMeshInstance3D.new()
			prop_set.multimesh = group
			prop_set.material_override = part.material_override
			if not prop_set.material_override and part.mesh.get_surface_count()==1:
				prop_set.material_override = part.get_surface_override_material(0)
			add_child(prop_set)
		source.free()
	batches.clear()

