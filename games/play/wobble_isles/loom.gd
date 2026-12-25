extends RefCounted

const Y=Vector3.UP
var mats:Dictionary
var bins:={}
var base:=Transform3D.IDENTITY

func _init(m:Dictionary):
	mats=m

static func materials()->Dictionary:
	var out:={}
	for name in ["ink","shine","grass","plank","cobble","check","patch","wave","scene"]:
		var m:=StandardMaterial3D.new()
		m.vertex_color_use_as_albedo=true
		m.vertex_color_is_srgb=true
		m.cull_mode=BaseMaterial3D.CULL_DISABLED
		m.specular_mode=BaseMaterial3D.SPECULAR_DISABLED
		m.diffuse_mode=BaseMaterial3D.DIFFUSE_LAMBERT_WRAP
		if name in ["shine","scene"]: m.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
		if name not in ["ink","shine"]:
			m.albedo_texture=load("res://play/wobble_isles/"+name+".res")
			m.texture_filter=BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
		out[name]=m
	return out

func tri(c:Color,a:Vector3,b:Vector3,d:Vector3,tex:="ink",u:=Vector2.ZERO,v:=Vector2.RIGHT,w:=Vector2.ONE):
	if not bins.has(tex):
		var s:=SurfaceTool.new()
		s.begin(Mesh.PRIMITIVE_TRIANGLES)
		s.set_material(mats[tex])
		bins[tex]=s
	var mesh:SurfaceTool=bins[tex]
	mesh.set_normal((base.basis*((d-a).cross(b-a))).normalized())
	mesh.set_color(c)
	mesh.set_uv(u)
	mesh.add_vertex(base*a)
	mesh.set_uv(v)
	mesh.add_vertex(base*b)
	mesh.set_uv(w)
	mesh.add_vertex(base*d)

func quad(c:Color,a:Vector3,b:Vector3,d:Vector3,e:Vector3,tex:="ink",u:=1.0,v:=1.0):
	tri(c,a,b,d,tex,Vector2.ZERO,Vector2(u,0),Vector2(u,v))
	tri(c,a,d,e,tex,Vector2.ZERO,Vector2(u,v),Vector2(0,v))

func box(c:Color,at:Vector3,size:Vector3,tex:="ink",turn:=Basis.IDENTITY,repeat:=1.0):
	var prev:=base
	base*=Transform3D(turn,at)
	size*=0.5
	for i in 3:
		var a:=Vector3.ZERO
		var b:=Vector3.ZERO
		var d:=Vector3.ZERO
		a[i]=size[i]
		b[(i+1)%3]=size[(i+1)%3]
		d[(i+2)%3]=size[(i+2)%3]
		for q in [-1.0,1.0]:
			var e:Vector3=q*a
			var f:Vector3=b*q
			quad(c,e-f+d,e+f+d,e+f-d,e-f-d,tex,repeat,repeat)
	base=prev

func beam(c:Color,a:Vector3,b:Vector3,w:float,h:=-1.0,tex:="ink"):
	var delta:=b-a
	box(c,(a+b)*0.5,Vector3(w,h if h>0 else w,delta.length()),tex,Basis(Quaternion(Vector3.BACK,delta.normalized())))

func drum(c:Color,at:Vector3,r:float,s:float,h:float,n:=12,tex:="ink",cap:=true,scale:=1.0):
	for i in n:
		var a:=Vector3.RIGHT.rotated(Y,TAU*i/n)
		var b:=Vector3.RIGHT.rotated(Y,TAU*(i+1)/n)
		var p:=at+a*r
		var q:=at+b*r
		var l:=at+Y*h+a*s
		var m:=at+Y*h+b*s
		quad(c,l,m,q,p,tex,scale)
		if cap and s>0:
			tri(c,at+Y*h,m,l,tex,Vector2.ZERO,Vector2(b.x,b.z)*scale,Vector2(a.x,a.z)*scale)

func ring(c:Color,at:Vector3,r:float,w:float,n:=24,tex:="ink"):
	drum(c,at,r,r-w,0.0,n,tex,false)

func oval(c:Color,at:Vector3,dimensions:Vector3,n:=10,tex:="ink",turn:=Basis.IDENTITY):
	var prev:=base
	base*=Transform3D(turn.scaled_local(dimensions),at)
	var rows:=maxi(n/2,4)
	for j in rows:
		var a:=PI*j/rows-PI*0.5
		var b:=PI*(j+1)/rows-PI*0.5
		drum(c,Vector3(0,sin(a),0),cos(a),cos(b),sin(b)-sin(a),n,tex,false)
	base=prev

func hang(node:Node3D,at:=Vector3.ZERO)->MeshInstance3D:
	var obj:=MeshInstance3D.new()
	var mesh:=ArrayMesh.new()
	for k in bins:
		bins[k].commit(mesh)
	obj.mesh=mesh
	node.add_child(obj)
	obj.position=at
	return obj

