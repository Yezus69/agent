extends RefCounted

const U=Vector3.UP
const X=Vector3.RIGHT
const Z=Vector3.BACK
const WHITE="fff4d8"
const GOLD="ffbb26"
const RED="e63a35"
const CREAM="ffe293"
const DARK="412039"
const WOOD="a25436"
const SEA="158e99"
var a
var b
var m
var k:int
var r:RandomNumberGenerator
var placed=[]
var which=0
var start:Vector3
var ice="c7efff"

func setup(art,map):
	a=art
	b=art.b
	r=art.rng
	m=map
	k=m.kind
	start=m.start
	which=r.randi_range(0,3)
	var sky:Vector3=m.pads[m.goal].p
	var field:Vector3=(m.start+sky).slide(U)/2
	if k in [0,3,5]:
		b.box(field-9*U,Vector3(140,2.4,140),["96bc40","","","e5f4ff","","633366"][k],"turf",14)
	if k in [2,4]:
		b.box(sky.slide(U)-8*U,Vector3(184,1,184),"ce4777" if k==2 else "fd5538","wave",10)
		if k==2:
			b.box(sky.slide(U)+U*34,Vector3(184,2,184),"432e68","brick",12)
		for j in 4:
			var axis=Basis(U,PI/2*j)
			var extent=42.0
			for pad in m.pads:
				extent=maxf(extent,(sky-pad.p).dot(axis.z)+pad.w*0.5+14)
			var wall:Vector3=sky.slide(U)-axis.z*extent+U*12
			b.box(wall,Vector3(190,44,3),"594178" if k==2 else "7e4752","brick" if k==2 else "steel",8,axis)
			for i in range(-4,5):
				var p=wall+axis.x*i*10+axis.z*2
				b.tube(p-20*U,p+23*U,3,["765485","874365","745581"][posmod(i,3)] if k==2 else DARK,7,2.4,"brick" if k==2 else "steel")
				if k==2: b.tube(p+21*U,p+U*r.randf_range(-4,12)+axis.z*2,r.randf_range(2.2,5.8),"463664",6,0.15)
				else:
					for y in [0,10]:
						b.box(p+U*y,Vector3(11,1.1,4.8),"d78c43","steel",4,axis)
	for j in range(1,m.goal+1):
		var q:Vector3=m.pads[j].p
		var v:Vector3=(q-m.pads[j-1].p).slide(U).normalized()
		var out:Vector3=U.cross(v)*m.side
		var w:float=m.pads[j].w
		var corner:bool=j in [m.cross,m.cut,m.goal] or j<m.goal and (m.pads[j+1].p-q).slide(U).normalized().dot(v)<0.5
		if j!=m.lift_at:
			if (not corner and j%3!=0) or j==m.goal:
				var base=q+out*(w*0.5-0.33)
				b.frame=Transform3D(Basis.looking_at(out),base)
				border(w,j)
				b.frame=Transform3D.IDENTITY
			if j in [m.cut,m.cross] or j==m.goal-1:
				var root=q+(out+v)*(0.39*w)
				pennant(root,v)
		var ext:float=r.randf_range(10,16)
		var first=q+out*ext+v*r.randf_range(-2.4,2.4)
		if far_enough(first,5.3):
			setpiece(first,out,j)
		if j%2==0 or k in [1,2,4]:
			var second=q+out*(ext+10)+v*r.randf_range(2,10)
			if far_enough(second,6.5):
				setpiece(second,out,j+1)
	for j in range(24):
		var near:Vector3=sky.slide(U)+Vector3.FORWARD.rotated(U,j*TAU/24)*r.randf_range(19,49)
		if far_enough(near,4.5): setpiece(near,sky.direction_to(near).slide(U).normalized(),j)
	for j in [m.goal,m.outpost,m.target]:
		var data:Dictionary=m.pads[j]
		var t:float=data.w*0.5-0.68
		for s in [-1,1]:
			pennant(data.p+m.along*t+m.outer*t*s,m.outer*s)
		if j==m.goal: summit(data.p)
	if k in [0,5]:
		var inner:Vector3=sky+m.along*14
		if far_enough(inner,5.9): setpiece(inner,m.along,1)
	b.frame=Transform3D.IDENTITY
	b.finish(m,a.mat)

func far_enough(p:Vector3,radius):
	for q in m.pads:
		var diff:Vector3=(q.p-p).abs()
		if maxf(diff.x,diff.z)<q.w*0.5+radius: return false
	if Geometry3D.get_closest_point_to_segment(p.slide(U),m.cannon.position.slide(U),m.pipe.slide(U)).distance_to(p.slide(U))<radius+1: return false
	for other in placed:
		if (p-other).slide(U).length()<radius+4: return false
	placed.append(p)
	return true

func setpiece(q:Vector3,out:Vector3,j:int):
	var v=Basis.looking_at(out)
	var p:Vector3=q.slide(U)
	var y:float=maxf(0,q.y)
	b.frame=Transform3D(v,p)
	match k:
		0: 
			mound(U*y,6.1)
			if j%3==1: windmill(y+4.0)
			else: a.sprite(m,"tree"+str(j%2),p+U*(y+3.65),7)
		1:
			if j%4==1: boat()
			else: villas(y+2.75,j)
		2:
			crystals(y)
		3:
			var tall:float=r.randf_range(6,24)+y
			b.tube(U*-9,U*(tall-8),7.3,"71a4ce",7,4.55,"brick")
			b.tube(U*(tall-8),U*tall,4.66,"e8f8ff",7,0.32,"turf")
			b.tube(U*-8,U*(y-1.6),4.2,"c4e5ff",7,3.9,"turf")
			for s in [-1,1]:
				a.sprite(m,"fir",p+(v.z+v.x*s)*3.2+U*(y-2.1),r.randf_range(7.4,12.2))
		4:
			press(y,j)
		5:
			b.tube(U*-8,U*y,4.45,"573c62",7,3.72,"brick")
			b.tube(U*y,U*(y+0.38),3.92,"91b347",7,3.86,"turf")
			if j%2==0: chapel(y)
			else:
				tree(U*y)
				a.sprite(m,"tree2",p+U*y-v.z*2.1,6.3)
		6:
			tower(y,j)
	b.frame=Transform3D.IDENTITY

func pennant(p:Vector3,dir:Vector3):
	var c:String=[GOLD,"ff4456","a882ff","dd2a67",GOLD,"801fa0","ec4285"][k]
	b.tube(p,p+3.2*U,0.09,WOOD,6)
	b.oval(p+U*3.22,Vector3.ONE*0.19,GOLD,6)
	b.tube(p+U*3.07,p+U*3.07+dir*1.22,0.04,CREAM,5)
	var top=p+U*3.01+dir*0.09
	b.quad(top,top+dir*1.1,top+dir*1.1-U*1.52,top-U*1.52,c,"paper",2.8,0.26)
	var forward=dir.cross(U)
	for s in [-1,1]:
		var mid=top+dir*0.55-U*0.75+forward*s*0.02
		b.quad(mid+U*0.47,mid+dir*0.32,mid-U*0.47,mid-dir*0.32,CREAM)

func summit(p:Vector3):
	var color:String=[CREAM,"fba76d","bb5cd8","adefff",GOLD,"ceb1de","edb3c2"][k]
	for j in 18:
		var u=X.rotated(U,j*TAU/18)
		var v=X.rotated(U,(j+1)*TAU/18)
		var q=p+U*0.019
		b.quad(q+u*4.9,q+v*4.9,q+v*4.47,q+u*4.47,color)
		b.quad(q+u*4.38,q+v*4.38,q+v*4.22,q+u*4.22,DARK)
		if j%2:
			b.quad(q+u*3.65,q+v*3.65,q+(v+u)*1.6,q+(v+u)*1.6,color)

func border(w:float,j:int):
	if k==2:
		for i in 4:
			var p=X*(i-1.5)*0.8
			var h=U*r.randf_range(0.45,1.83)+X*0.29
			b.tube(p,p+h,0.38,["54dbff","f476fa"][i%2],5,0.14)
			b.tube(p+h,p+h*1.3,0.14,WHITE,5,0)
		return
	var col:String=["bf7433",WHITE,"ad72e9","a96339","ffbc39","595466","d96575"][k]
	for i in [-1,0,1]:
		var p=X*w*0.39*i
		b.tube(p,p+U*1.03,0.17,col,7,0.14)
		b.tube(p+U*0.89,p+U*1.09,0.21,DARK,7)
		b.oval(p+1.11*U,Vector3(0.205,0.13,0.205),ice if k==3 else GOLD,6)
	var end=X*w*0.39
	for yy in [0.36,0.81]:
		b.box(U*yy,Vector3(end.x*2,0.15,0.12),col,"plank")
	if k==5:
		for i in range(-5,6):
			var pos=X*w*0.065*i
			b.tube(pos,pos+U*1.19,0.042,DARK,5)
			b.tube(pos+U*1.19,pos+U*1.41,0.087,"bb8ed0",5,0)
	if k==1 and j%2:
		for i in range(-2,3):
			var x=i*w*0.142
			b.box(Vector3(x,2.91,0),Vector3(w*0.143,0.15,1.05),RED if i%2 else WHITE,"grain",3,Basis(X,-0.28))
			b.box(Vector3(x,2.77,-0.51),Vector3(w*0.143,0.38,0.11),RED if i%2 else WHITE)
		for s in [-1,1]: b.tube(end*s,end*s+3*U,0.08,WOOD,6)

func mound(p:Vector3,h:float):
	b.tube(p.slide(U)-U*8,p+U*(h-3),6.21,"b56632",9,4.82,"brick")
	b.tube(p+U*(h-3),p+U*(h-2.1),4.96,"eeae44",9,5.35,"brick")
	b.tube(p+U*(h-2.1),p+U*(h-1.68),5.42,"86ad3c",9,5.22,"turf")
	b.tube(p+U*(h-1.68),p+U*(h-1.53),5.25,"aedb4b",9,4.35,"turf")

func windmill(y):
	b.tube(U*y,U*(y+7),2.68,WHITE,8,1.85,"brick")
	b.tube(U*(y+7),U*(y+10),2.75,RED,8,0.11,"plank")
	var p=U*(y+5)+Z*2.61
	for i in 4:
		var basis=Basis(Z,i*PI/2+0.41)
		b.box(p+basis.x*2.61,Vector3(5.6,0.19,0.19),WOOD,"grain",3,basis)
		b.box(p+basis.x*3.4+basis.y*0.51,Vector3(4.1,1.03,0.14),CREAM,"plank",3,basis)
	b.oval(p,Vector3.ONE*0.64,GOLD)
	
func villas(y,j):
	var roof:String=[RED,SEA,"ee8840","b02745"][posmod(j+which,4)]
	b.box(U*(y/2-0.5),Vector3(7.9,y+1,6.54),"b26845","brick",4)
	b.box(U*y,Vector3(8.4,0.45,7.13),WHITE,"brick")
	b.box(U*(y+2.9),Vector3(6,5.4,5.26),"ffdc91","paper",4)
	for s in [-1,1]:
		var p=U*(y+5.66)+Z*2.63*s
		b.quad(p-X*3,p+U*2,p+U*2,p+X*3,CREAM)
		b.box(U*(y+6.56)+X*s*1.72,Vector3(4.49,0.42,6.39),roof,"plank",3,Basis(Z,-s*0.57))
		for x in [-1.35,1.35]:
			b.box(Vector3(x,y+4,2.66*s),Vector3(1.53,1.62,0.2),SEA)
			b.box(Vector3(x,y+4,2.79*s),Vector3(0.89,1.31,0.15),DARK)
			b.box(Vector3(x,y+4,2.9*s),Vector3(0.14,1.3,0.18),WHITE)
		b.box(Vector3(0,y+1.51,s*2.7),Vector3(1.55,2.66,0.2),WOOD,"plank")
		b.box(Vector3(s*3.11,y+3,0),Vector3(0.24,2.88,1.63),SEA,"plank")
		b.tube(Vector3(3.2*s,-0.5,3.25),Vector3(3.2*s,y+1.35,3.25),0.32,WOOD)
	b.box(Vector3(2,y+6,-1.31),Vector3(0.88,4.8,0.9),WHITE,"brick")

func boat():
	b.oval(Vector3.ZERO,Vector3(2.3,1.6,4.52),WOOD,8)
	b.tube(U,U*10,0.17,WOOD)
	var p=U*9.74
	b.quad(p,p-X*4.2-U*6.7,p-X*0.25-U*6.6,p,WHITE)
	b.quad(p,p+X*3.2-U*4.7,p+X*0.18-U*4.5,p,RED)
	b.oval(U*10,Vector3.ONE*0.31,GOLD)

func crystals(y):
	b.tube(-8*U,U*y,4.5,"775090",8,3.72,"brick")
	for j in range(-2,3):
		var h=r.randf_range(5,17)
		var c:String=["57e5e1","d087ff","ec509a"][r.randi()%3]
		var p=U*y+X*j*1.24+Z*r.randf_range(-2,2)
		var v=Vector3(j,h,1)
		b.tube(p,p+v,1.38,c,5,0.96,"paper")
		b.tube(p+v,p+v*1.18,0.96,Color(c).lightened(0.36),5,0)

func press(y,j):
	var p=U*(y+3)
	b.tube(-U*8,p,4.5,"884442",8,3.9,"steel")
	b.tube(p,p+U,4.3,WOOD,8,4.19)
	for s in [-1,1]:
		var q=p+X*s*1.73
		var size=2+j%3
		for i in size:
			b.tube(q+U*i*3,q+U*(i+1)*3,1.51,"af5140" if i%2 else "ebad6a",8,1.42,"brick")
		b.tube(q+U*size*3,q+U*(size*3+0.9),1.75,DARK,8,1.75,"steel")
	var wheel=Node3D.new()
	wheel.position=b.frame*(U*y+Z*4.31)
	wheel.basis=b.frame.basis
	m.add_child(wheel)
	var maker=a.P.new()
	maker.tube(-Z*0.32,Z*0.39,2.71,"e9782b",12)
	maker.tube(Z*0.41,Z*0.51,1.81,DARK,10)
	maker.tube(Z*0.52,Z*0.85,0.79,GOLD,7)
	for i in 12:
		var basis=Basis(Z,PI*i/6)
		maker.box(basis.x*2.88,Vector3(1,0.86,0.61),GOLD,"steel",3,basis)
	maker.finish(wheel,a.mat)
	a.whirl.append(wheel)

func tree(p):
	b.tube(p,p+6.5*U,0.77,"4f3049",6,0.24,"plank")
	for j in 4:
		var x=Vector3.FORWARD.rotated(U,j*1.64)*3+U*2.3
		var q=p+U*(1.6+j)
		b.tube(q,q+x,0.38,"4f3049",6,0.25)
		b.tube(q+x,q+x+U*2,0.25,"4f3049",6,0.03)
		b.tube(q+x*0.66,q+x*0.59+U*1.65,0.18,"4f3049",6,0.03)

func chapel(y):
	b.tube(U*y,U*(y+6.61),3.12,"796382",8,2.78,"brick")
	b.tube(U*(y+6.61),U*(y+13),3.59,"5b3566",8,0.24,"plank")
	b.oval(U*(y+13),Vector3.ONE*0.48,"9bebda")
	for i in 8:
		var basis=Basis(U,i*PI/4+PI/8)
		var p=U*(y+4)+basis.z*2.8
		b.box(p,Vector3(1.02,2.32,0.26),DARK,"grain",3,basis)
		b.box(p+basis.z*0.16,Vector3(0.64,1.97,0.24),"f7d58b","grain",3,basis)

func tower(y,j):
	var p=U*y
	for i in 3:
		var radius=4.2-i*0.69
		b.tube(-U*10 if i==0 else p,p+U*3.37,radius,["ffacc0","fff0b3","9fd6ff"][i],9,radius,"paper")
		p+=U*3.37
		b.tube(p,p+U*0.57,radius+0.32,"fffbed",9)
		p+=U*0.57
	b.tube(p,p+U*5,3.34,"cf3664" if j%2 else "8b389e",9,0.19,"plank")
	b.oval(p+U*5,Vector3.ONE*0.55,GOLD)
	for i in 5:
		b.oval(X.rotated(U,i*PI*0.4)*4,Vector3(5,2,5),"fff2fa")

