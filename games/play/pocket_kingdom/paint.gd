extends RefCounted

const U = Vector3.UP
var parts := {}
var frame := Transform3D.IDENTITY
var hue := Color.WHITE
var spacing := 1.0

func quad(a,b,c,d,col,tex="grain",repeat_size:=2.8,shade:=0.0):
	if not parts.has(tex):
		parts[tex]=[PackedVector3Array(),PackedColorArray(),PackedVector2Array(),PackedInt32Array()]
	var z:Array=parts[tex]
	var n:int=z[0].size()
	var color:Color=col if col is Color else Color(col)
	color*=hue
	var low:=color.darkened(shade)
	var more:=1.0/(repeat_size*spacing)
	var sx:float=a.distance_to(b)*more
	var sy:float=a.distance_to(d)*more
	z[0].append_array(PackedVector3Array([frame*a,frame*b,frame*c,frame*d]))
	z[1].append_array(PackedColorArray([color,color.darkened(shade*0.22),low,low]))
	z[2].append_array(PackedVector2Array([Vector2.ZERO,Vector2(sx,0),Vector2(sx,sy),Vector2(0,sy)]))
	z[3].append_array(PackedInt32Array([n,n+1,n+2,n,n+2,n+3]))

func box(p:Vector3,s:Vector3,col,tex:="grain",rep:=3.0,rot:=Basis.IDENTITY,shade:=0.17):
	var color:Color=col if col is Color else Color(col)
	var a:=rot.x*s.x/2
	var b:=rot.y*s.y/2
	var c:=rot.z*s.z/2
	var vs:=[p+b-a-c,p+b+a-c,p+b+a+c,p+b-a+c]
	quad(vs[0],vs[1],vs[2],vs[3],color,tex,rep,shade*0.6)
	quad(vs[3]-2*b,vs[2]-2*b,vs[1]-2*b,vs[0]-2*b,color.darkened(0.44),tex,rep)
	for i in 4:
		var j:=(i+1)%4
		quad(vs[i],vs[j],vs[j]-b*2,vs[i]-b*2,color.darkened([0.15,0.08,0.03,0.21][i]),tex,rep,shade)

func tube(a:Vector3,b:Vector3,r:float,col,sides:=8,end:=-1.0,tex:="grain"):
	var color:Color=col if col is Color else Color(col)
	var v:=a.direction_to(b)
	var x:=v.cross(Vector3.RIGHT if absf(v.x)<0.8 else Vector3.UP).normalized()
	var w:=x.cross(v)
	var j:=x
	for i in sides:
		var angle:=TAU*(i+1)/sides
		var k:=x*cos(angle)+w*sin(angle)
		var top:float=r if end<0 else end
		quad(b+j*top,b+k*top,a+k*r,a+j*r,color.darkened((0.5-0.5*cos(angle))*0.23),tex,3.0,0.2)
		quad(b,b+j*top,b+k*top,b,color)
		quad(a,a+k*r,a+j*r,a,color.darkened(0.35))
		j=k

func oval(p:Vector3,s:Vector3,col,n:=9):
	var color:Color=col if col is Color else Color(col)
	for i in n:
		var a:=TAU*i/n
		var b:=TAU*(i+1)/n
		var x:=Vector3(cos(a),0,sin(a))*s
		var y:=Vector3(cos(b),0,sin(b))*s
		for k in 4:
			var v:=PI*(k+1)/4
			var w:=PI*k/4
			quad(p+x*sin(w)+U*s.y*cos(w),p+y*sin(w)+U*s.y*cos(w),p+y*sin(v)+U*s.y*cos(v),p+x*sin(v)+U*s.y*cos(v),color.darkened(0.11*k+0.055*(cos(b)+1)), "grain",2,0.09)

func finish(parent,mat):
	if parts.is_empty(): return
	var mesh:=ArrayMesh.new()
	for k in parts:
		var ar:=[]
		ar.resize(Mesh.ARRAY_MAX)
		ar[Mesh.ARRAY_VERTEX]=parts[k][0]
		ar[Mesh.ARRAY_COLOR]=parts[k][1]
		ar[Mesh.ARRAY_TEX_UV]=parts[k][2]
		ar[Mesh.ARRAY_INDEX]=parts[k][3]
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,ar)
		mesh.surface_set_material(mesh.get_surface_count()-1,mat[k])
	var inst:=MeshInstance3D.new()
	inst.mesh=mesh
	inst.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(inst)
	parts.clear()
	frame=Transform3D.IDENTITY

