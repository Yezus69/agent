extends "res://kit/items_make.gd"
const U=Vector3.UP
const GOLD=Color("e7aa4c")
const BRASS=Color("9a5428")
const MARBLE=Color("d8d2b3")
const BLUE=Color("175366")
const BLACK=Color("102433")
const LIGHT=Color("72ffe4")
const INK=Color("123545")
const FLAG=Color("d73523")
const GLINT=Color("fff1a2")

func add(parent,p:=Vector3.ZERO):
	var n=node()
	parent.add_child(n)
	n.position=p
	return n

func at(p:Vector3,axis:=Vector3.RIGHT,angle:=PI/2):
	return Transform3D(Basis(axis,angle),p)

func band(p,r,w,c:=GOLD,vertical:=false):
	color=c
	ring("gold" if c==GOLD else "glow",at(p) if vertical else p,r,w,36)

func jewel(p:Vector3,r:float,c:=LIGHT,depth:=0.16):
	color=c
	cut("glow",p,PackedVector2Array([Vector2(0,r*1.44),Vector2(r,0),Vector2(0,-r*1.44),Vector2(-r,0)]),depth)

func line(a,b,width,c:=GOLD):
	color=c
	tube("gold" if c==GOLD else "metal",a,b,width,8)

func bar(p,size,c:=BLUE):
	color=c
	box("stone" if c==MARBLE else ("gold" if c==GOLD else "paint"),p,size,0.055)

func wheel(p,r,tone,studs:=12):
	var o=base
	base=base*Transform3D(Basis.IDENTITY.scaled(Vector3.ONE*r),p)
	band(Vector3.ZERO,1,0.075,GOLD,true)
	band(Vector3.ZERO,0.89,0.025,tone,true)
	for j in studs:
		var a=j*TAU/studs
		var v=Vector3(sin(a),cos(a),0)
		bar(at(v*1.02,Vector3.BACK,-a),Vector3(0.108,0.29 if j%3==0 else 0.155,0.205),GOLD)
		if j%3==0:line(v*1.11,v*1.29,0.022,tone)
	base=o

func pillar(p:Vector3,h:float,r:float,tone:Color):
	var o=base
	base=base*Transform3D(Basis.IDENTITY.scaled(Vector3(r,h,r)),p)
	color=INK
	turned("stone",Vector3.ZERO,[[1.24,-0.17],[1.24,0.09],[1.1,0.13],[0.85,0.15],[0.78,0.81],[1.13,0.85],[1.13,0.9],[0.62,0.94],[0,0.94]],8,true)
	color=MARBLE
	turned("stone",Vector3.ZERO,[[0.91,0.22],[0.82,0.79],[0.9,0.8]],8,true)
	color=GOLD
	for y in [0.13,0.2,0.79,0.865]:
		var rad=1.18 if y==0.865 or y==0.13 else 1
		turned("gold",Vector3.ZERO,[[rad,y-0.013],[rad,y+0.013],[rad*0.62,y+0.022]],8,true)
	color=BLUE
	turned("metal",Vector3.ZERO,[[0.66,0.92],[0.36,1.02],[0.055,1.21]],8,true)
	color=tone
	ball("glow",U*1.04,0.31,0.11,8)
	for j in 4:
		var a=PI*(j*0.5+0.125)
		var v=Vector3(sin(a),0,cos(a))
		line(v*0.84+U*0.26,v*0.76+U*0.765,0.055,BRASS)
	base=o

func seal_disk(p,r,tone):
	wheel(p,r,tone)
	jewel(p,0.38*r,tone)
	for j in 4:
		var a=PI/2*j
		var v=Vector3(sin(a),cos(a),0)
		line(p+v*r*0.51,p+v*r*0.82,0.04*r)

func rosette(p,r,tone):
	band(p,r,0.042,GOLD)
	band(p,r*0.9,0.025,tone)
	for i in 12:
		var a=TAU*i/12
		var v=Vector3(sin(a),0,cos(a))
		bar(at(p+v*r*0.77,U,a+PI/4),Vector3(0.115*r,0.035,0.115*r),GOLD)
