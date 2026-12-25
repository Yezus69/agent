extends RefCounted
const C := preload("res://play/glass_ball/craft.gd")
const Make := C.Make
const KINDS := ["garden","roof","stairs","rail","cut","pipe","ice","sand","tilt","magnet","wheel","climb","drum","wind","water","table","tube"]
const N := 12
const UP := Vector3.UP

var track
var deck := Make.new()
var trim := Make.new()
var mat: ShaderMaterial

func build(parent, t, color: Color):
	track = t
	mat = C.material(preload("res://play/glass_ball/road.gdshader"),{"china":Lib.surface("marble/marble_01_diff_painted").albedo_texture,"roof":Lib.surface("roof_tiles/clay_roof_tiles_02_diff_painted").albedo_texture,"silk":color})
	if t.id == 10:
		table()
	else:
		for l in t.lines:
			slice(l,color)
	C.instance(parent,deck.mesh(),mat)
	parent.add_child(trim.node())

func strip(m,a: Vector3,b: Vector3,c: Vector3,d: Vector3,uv: Rect2,ink: Color,ink_end: Color,normal := Vector3.ZERO):
	var p: Dictionary = m._part("paint")
	var i: int = p.v.size()
	var n := normal
	if n == Vector3.ZERO:
		n = (b-a).cross(d-a).normalized()
		if n.y < 0: n = -n
	m.color = ink
	m._v(p,Transform3D.IDENTITY,a,n,uv.position)
	m._v(p,Transform3D.IDENTITY,b,n,Vector2(uv.end.x,uv.position.y))
	m.color = ink_end
	m._v(p,Transform3D.IDENTITY,c,n,uv.end)
	m._v(p,Transform3D.IDENTITY,d,n,Vector2(uv.position.x,uv.end.y))
	m._quad(p,i,i+1,i+2,i+3)

func slice(l: Dictionary, color: Color):
	var i: int = l.i
	var j: int = track.next_i(i)
	var e: Dictionary = track.lines[j]
	var sa: Vector3 = track.axis(i)
	var sb: Vector3 = track.axis(j)
	var a: Vector3 = l.a
	var b: Vector3 = l.b
	var index := KINDS.find(l.type)
	if index==16: index = 5
	var start := Color(index/20.,float(i%N)/N,0)
	var end := Color(index/20.,float(i%N+1)/N,0)
	var steps := 10 if l.bank+e.bank>0 else 4
	var lift := UP*0.06 if l.type == "cut" else Vector3.ZERO
	if l.type=="stairs":
		for step in 4:
			var a0: float = [0.,.4,.5,.9][step]
			var a1: float = [.4,.5,.9,1.][step]
			var p0: Vector3 = a.lerp(b,a0)+UP*track.step_offset(l,a0)
			var p1: Vector3 = a.lerp(b,a1)+UP*track.step_offset(l,a1)
			var s0: Vector3 = (sa*l.w).lerp(sb*e.w,a0)
			var s1: Vector3 = (sa*l.w).lerp(sb*e.w,a1)
			strip(deck,p0-s0,p0+s0,p1+s1,p1-s1,Rect2(-1,i*2+2*a0,2,(a1-a0)*2),start,end)
		steps=0
	for k in steps:
		var u := float(k)*2/steps-1
		var v := float(k+1)*2/steps-1
		strip(deck,a+sa*l.w*u+UP*l.bank*u*u+lift,a+sa*l.w*v+UP*l.bank*v*v+lift,b+sb*e.w*v+UP*e.bank*v*v+lift,b+sb*e.w*u+UP*e.bank*u*u+lift,Rect2(u,l.s,v-u,l.len),start,end)
	for side in [-1,1]:
		var w: Vector3 = a+sa*side*l.w+UP*l.bank
		var x: Vector3 = b+sb*side*e.w+UP*e.bank
		var outward: Vector3 = l.side*side
		var ra: Vector3 = sa*side
		var rb: Vector3 = sb*side
		if l.type == "tilt":
			strip(deck,w,w-UP*.49,x-UP*.49,x,Rect2(1,0,.05,0),start,end,outward)
			continue
		strip(trim,w,w-UP*.29,x-UP*.29,x,Rect2(),C.GOLD,C.GOLD,outward)
		strip(trim,w-UP*.29,w-ra*.29-UP*.86,x-rb*.29-UP*.86,x-UP*.29,Rect2(),C.INK,C.INK,outward-UP*.35)
		strip(trim,w-ra*.29-UP*.86,w-ra*.4-UP*.99,x-rb*.4-UP*.99,x-rb*.29-UP*.86,Rect2(),color,color,outward)
		if l.rail:
			var high := .51 if l.type != "pipe" else .25
			var base := .17
			var c := C.RED if l.type=="roof" else color
			strip(trim,w-ra*base,w-ra*base+UP*high,x-rb*base+UP*high,x-rb*base,Rect2(),c,c,-outward)
			strip(trim,w+UP*high,w,x,x+UP*high,Rect2(),c,c,outward)
			strip(trim,w-ra*base+UP*high,w+UP*high,x+UP*high,x-rb*base+UP*high,Rect2(),C.MILK if i%3!=0 else C.GOLD,C.MILK if i%3!=0 else C.GOLD,UP)
			if i%3==0:
				trim.color = C.GOLD
				trim.ball("gold",w-ra*.085+UP*high,.14,1,8)
	strip(trim,a-sa*(l.w-.4)-UP*.99,a+sa*(l.w-.4)-UP*.99,b+sb*(e.w-.4)-UP*.99,b-sb*(e.w-.4)-UP*.99,Rect2(),C.INK,C.INK,-UP)

func table():
	var r: float = track.arena_radius()
	var p: Vector3 = track.origin
	var data: Dictionary = deck._part("paint")
	deck.color = Color(.75,0,0)
	deck._v(data,Transform3D.IDENTITY,p,UP,Vector2.ZERO)
	for i in 97:
		var u := Vector2.from_angle(TAU*i/96)
		deck._v(data,Transform3D.IDENTITY,p+Vector3(u.x,0,u.y)*r,UP,u)
		if i>0: deck._tri(data,0,i,i+1)
	trim.color = C.GOLD
	trim.turned("gold",p,[[r-.6,-1.12],[r,-.27],[r,0]],80)
	trim.color = C.INK
	trim.turned("paint",p,[[1,-6],[r*.76,-1.9],[r-.34,-.65]],64)
	trim.color = C.RED
	trim.ring("paint",p-UP*.32,r-.09,.19,80)

