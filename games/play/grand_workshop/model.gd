extends "res://kit/items_make.gd"

const INK = "203040"
const DEEP = "142034"
const CREAM = "fff0c8"
const BRASS = "ffbf58"
const COPPER = "ba5b32"
const MINT = "59efe0"
const WHITE = "fff9e6"
const SUN = "ff733d"
const AZURE = "2c7390"
const NUT = "674033"
const U = Vector3.UP
const Z = Vector3.BACK
const X = Vector3.RIGHT
const O = Vector3.ZERO

func v(x,y,z):
	return Vector3(x,y,z)

func rot(p,a,axis=Z):
	return Transform3D(Basis(axis,a),p)

func block(c,p,size,mat="paint",r=.018):
	color=Color(c)
	box(mat,p,size,r)

func shaft(c,a,b,r,mat="metal",sides=12):
	color=Color(c)
	tube(mat,a,b,r,sides)

func disk(c,p,r,t=.04,mat="metal",sides=24):
	color=Color(c)
	var d=minf(t*.25,.008)
	turned(mat,rot(p,PI/2,X),[[0,-t/2],[r-d,-t/2],[r,d-t/2],[r,t/2-d],[r-d,t/2],[0,t/2]],sides)

func rim(c,p,r,t=.01,mat="gold"):
	color=Color(c)
	ring(mat,rot(p,PI/2,X),r,t,28)

func oval(c,p,rs,mat="paint",sides=16):
	color=Color(c)
	ball(mat,Transform3D(Basis.from_scale(rs),p),1.,1.,sides)

func plate(c,p,points,thick,mat="paint",bevel=.004):
	color=Color(c)
	cut(mat,p,PackedVector2Array(points),thick,bevel)

func bolt(p,size=.016):
	disk(BRASS,p,size,size*.55,"gold",8)
	block(NUT,rot(p+Z*size*.31,.65),v(size*1.29,size*.21,.002),"metal",.0003)

func cog(p,r,t,n,c=BRASS):
	plate(c,p,gear(r,n),t,"gold")
	disk(COPPER,p+Z*.5*t,r*.62,t*.18)
	disk(INK,p+Z*.6*t,r*.54,t*.2)
	rim(BRASS,p+Z*.61*t,r*.62,.038*r)
	for i in 3:
		block(c,rot(p+Z*.68*t,PI*i/3),v(r*1.32,r*.115,t*.27),"gold",.002)
	disk(CREAM,p+Z*.79*t,r*.26,t*.25,"paint")
	bolt(p+Z*t*.96,r*.162)

func badge(p,r,c=BRASS):
	disk(DEEP,p,r,r*.25)
	rim(c,p+Z*r*.13,r*.91,r*.05)
	plate(c,p+Z*r*.2,star(r*.72,.41,4),r*.09,"gold")

func part(k,n,pet,dye):
	var enamel=["e15339","f0b631","2f9eae","9bb85b"][n-1]
	match k:
		0:
			color=Color("c57938")
			turned("wood",O,[[0,-.152],[.093,-.152],[.19,-.11],[.233,-.02],[.243,.12],[.187,.213],[0,.213]],24)
			color=Color(INK)
			turned("metal",O,[[0,.075],[.252,.075],[.238,.14],[.187,.207],[0,.21]],24)
			for h in [-.069,.08,.135]:
				color=Color(BRASS)
				ring("gold",U*h,.213 if h<0 else .243,.012)
			for s in [-1,1]:
				oval(INK,v(.115*s,-.138,.07),v(.084,.044,.127),"metal")
				for i in 3: oval(BRASS,v(.115*s+(i-1)*.044,-.146,.165),v(.026,.032,.052),"gold",10)
				for j in n: bolt(v(.198*s,.012,.123)+U*(j-1)*.029,.012)
			disk(DEEP,Z*.202,.17,.044)
			rim(BRASS,Z*.229,.157,.014)
		1:
			disk(INK,O,.163,.104)
			for i in 3+n: rim(enamel,Z*(.012+i*.017),.151,.012,"shiny")
			rim(BRASS,Z*.098,.162,.014)
			disk(MINT,Z*.104,.13,.012,"glow")
			for s in [-1,1]: bolt(v(.134*s,0,.112))
		2: cog(O,.127+.008*n,.047,6+2*n)
		3,4:
			var s = -1 if k==3 else 1
			var length=.47+.05*n
			var end=v(s*length,.16,0)
			var cap=[Vector2(0,-.04),Vector2(0,.06),Vector2(s*.29,.19),Vector2(end.x,.23),Vector2(s*length*.93,.1),Vector2(s*.18,-.10)]
			plate(INK,O,cap,.065)
			for i in 4:
				var x=length*(.28+.185*i)
				var y=.025*i-.065
				var joint=v(s*x,.062+i*.034,.04)
				var tip=v(s*(x+.125),y-.11+i*.043,.04)
				if pet==1: tip.y+=.09
				if pet==2: tip.x+=s*.064
				var dir=joint-tip
				var b=Basis(Z,-atan2(dir.x,dir.y))
				color=Color(CREAM if (i+1)%3 else enamel)
				ball("paint",Transform3D(b.scaled_local(v(.08,dir.length()*.67,.033)),(joint+tip)*.5),1.,1.,12)
				bolt(joint+Z*.036,.012)
			shaft(BRASS,v(0,.03,.064),end+v(0,.036,.064),.023,"gold")
			badge(Z*.078,.084,enamel)
		5:
			var wide = .29 if pet==0 else .256
			oval(enamel,O,v(wide,.213,.217),"paint",24)
			oval(INK,Z*.056,v(wide*1.02,.175,.224),"shiny",24)
			for s in [-1,1]:
				var p = v(s*.126,.017,.213)
				var rad=.091+.006*n
				disk(BRASS,p,rad+.022,.06,"gold")
				disk(CREAM,p+Z*.032,rad+.006,.04,"paint")
				disk(DEEP,p+Z*.051,rad*.89,.037,"shiny")
				var e=p+Z*.074-X*.012*s
				oval(MINT,e,v(.031,.052,.016),"glow")
				oval(WHITE,e+v(-.017,.026,.016),v(.014,.015,.008),"glow",10)
				for j in 3:
					block(SUN,rot(p+v(s*(.036+j*.019),-.086,.049),-.17),v(.009,.027,.005))
			if pet==0: plate(BRASS,v(0,-.055,.285),[Vector2(-.052,.034),Vector2(.052,.034),Vector2(0,-.06)],.093,"gold")
			else: oval(SUN,v(0,-.05,.287),v(.037,.028,.024),"shiny")
		6:
			if pet==2:
				for s in [-1,1]:
					base=rot(v(s*.128,.12,0),-s*.28)
					oval(enamel,O,v(.071,.21,.067))
					oval(CREAM,Z*.044,v(.046,.165,.025))
				base=Transform3D.IDENTITY
				disk(BRASS,v(0,.04,.067),.103,.076,"gold")
				rim(COPPER,v(0,.04,.106),.076)
				badge(v(0,.04,.12),.053)
			elif pet==1:
				for s in [-1,1]:
					var a=v(s*.167,.20,0)
					shaft(INK,X*s*.065,a,.017)
					oval(BRASS,a,v(.049,.053,.049),"gold")
				color=Color("ffdd7c")
				turned("glow",O,[[0,-.04],[.106,-.04],[.1,.136],[0,.136]])
				shaft(enamel,U*.136,U*.18,.116,"paint")
				for i in 6:
					var a=v(.103*cos(i*PI/3),0,.103*sin(i*PI/3))
					shaft(BRASS,a,a+U*.15,.009,"gold",6)
			else:
				color=Color(enamel)
				turned("paint",O,[[0,-.018],[.152,-.018],[.201,.065],[.172,.094],[0,.1]],24)
				oval(INK,v(0,.002,.159),v(.195,.023,.12),"metal")
				badge(v(0,.053,.177),.057)
			shaft(BRASS,-U*.034,U*.003,.187,"gold",24)
			for j in n: bolt(v((j-(n-1)*.5)*.031,-.012,.185),.009)
		7:
			shaft(enamel,-U*.146,U*.146,.076,"shiny")
			for s in [-1,1]: shaft(BRASS,U*.111*s,U*.18*s,.084,"gold")
			for i in n: block(CREAM,v(0,.061-i*.041,.077),v(.089,.019,.012))
		8:
			shaft(BRASS,-X*.133,X*.045,.022,"gold")
			for i in 2: block(BRASS,v(-.123+i*.045,-.023,0),v(.025,.075,.04),"gold")
			for i in [-1,1]:rim(BRASS,v(.085,i*.036,0),.046,.014)
			disk(SUN,v(.075,0,0),.024,.032,"gem")

