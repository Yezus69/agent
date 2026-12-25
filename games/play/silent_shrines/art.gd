extends RefCounted
const M=preload("res://play/silent_shrines/carving.gd")
const Marks=preload("res://kit/marks.gd")
const U=Vector3.UP
const F=Vector3.BACK
const X=Vector3.RIGHT
const TONES=[Color("ff8241"),Color("50ffe3"),Color("ae94ff"),Color("fff478")]
const FLAGS=[Color("e63d20"),Color("10899c"),Color("7a4298"),Color("e38718")]
var g
var rng=RandomNumberGenerator.new()
var palette:int
var mats={}
var keeper
var emblem
var sun
var nature=preload("res://play/silent_shrines/nature.gd").new()
var cords=[]
var glove
var crown
var ray
var beam
var arc=[]
var gems=[]
var sentries=[]
var dawn
var guard
var storm
var arrest
var gusts=[]
var grazing=0.0

func start(game,r):
	g=game
	rng.seed=r.randi()
	palette=r.randi_range(0,3)
	if Lib.dark:return
	M.style="painted"
	mats.tile=Lib.surface("stone_tiles/large_grey_tiles_diff_painted",rng,4)
	mats.stone=Lib.surface("stone_tiles/rock_tile_floor_diff_painted",rng,3)
	mats.wave=ShaderMaterial.new()
	mats.wave.shader=preload("res://play/silent_shrines/lake.gdshader")
	for m in ["trim","door","ice","rim","beam","tower","plate","tray","gold"]:
		var mat=mats.tile.duplicate()
		mat.albedo_color=Color({"trim":"235269","door":"145266","ice":"73e1fc","rim":"e5983d","beam":"995132","tower":"a99381","plate":"b96930","tray":"54869a","gold":"ffc85a"}[m])
		mats[m]=mat
	mats.ice.emission_enabled=true
	mats.ice.emission=Color("36a0dd")
	mats.ice.emission_energy_multiplier=0.55
	mats.gold.emission_enabled=true
	mats.gold.emission=Color("ffe474")

func box(n,at,size,key):
	if key=="none":return
	var m=BoxMesh.new()
	m.size=size
	m.material=mats[key]
	var piece=mesh(n,at,m)
	if key=="ice":
		var b=M.new()
		for y in [-1.45,1.44,1.25]:
			for j in 4:
				var d=F.rotated(U,PI/2*j)
				b.bar(b.at(U*y+d*1.62,U,PI/2*j),Vector3(3.3,0.075,0.09),Color("dbffff"))
		b.rosette(U*1.575,1.25,M.LIGHT)
		b.add(n)
	if key=="beam":
		var b=M.new()
		for side in [-1,1]:
			b.bar(Vector3(side*(size.x/2-0.12),size.y/2,0),Vector3(0.2,0.04,size.z),M.GOLD)
			b.bar(Vector3(0,size.y/2,side*(size.z/2-0.12)),Vector3(size.x,0.04,0.2),M.GOLD)
		b.rosette(U*(size.y/2+0.016),1.1,M.GLINT)
		b.add(n)
	return piece

func mesh(parent,at,m):
	var node=MeshInstance3D.new()
	node.mesh=m
	node.position=at
	parent.add_child(node)
	return node

func marble(n):
	if Lib.dark:return
	var b=M.new()
	b.color=Color("ad411e")
	b.ball("clay",Vector3.ZERO,0.49)
	b.band(Vector3.ZERO,0.475,0.031,M.GLINT)
	for s in [-1,1]:
		b.band(s*U*0.184,0.446,0.025,M.GOLD)
	b.add(n)

func core(n,sphere):
	if Lib.dark:return
	var b=M.new()
	if sphere:
		b.color=M.BLUE
		b.ball("metal",Vector3.ZERO,0.488)
		for i in 3:
			b.base=Transform3D(Basis(X,PI*i/2) if i<2 else Basis(F,PI/2),Vector3.ZERO)
			b.band(Vector3.ZERO,0.48,0.043)
			b.band(U*0.094,0.479,0.018,M.LIGHT)
	else:
		b.color=M.BLUE
		b.box("metal",Vector3.ZERO,Vector3.ONE*1.16,0.094)
		for i in 6:
			b.base=Transform3D(Basis(U,i*PI/2) if i<4 else Basis(X,PI/2 if i==4 else -PI/2),Vector3.ZERO)
			for j in 4:
				b.bar(Vector3(0,0.49,0.586),Vector3(1.07,0.085,0.042),M.GOLD)
				b.base.basis=b.base.basis*Basis(F,PI/2)
			b.band(F*0.584,0.305,0.036,M.LIGHT,true)
			b.jewel(F*0.6,0.131)
	b.add(n)

func water(parent,p,size):
	var n=Node3D.new()
	parent.add_child(n)
	n.position=p
	if not Lib.dark:
		var plane=PlaneMesh.new()
		plane.size=size
		plane.material=mats.wave
		mesh(n,Vector3.ZERO,plane)
	return n

func flag(parent,pos,w,h,tone):
	var plane=PlaneMesh.new()
	plane.orientation=PlaneMesh.FACE_Z
	plane.size=Vector2(w,h)
	plane.subdivide_depth=9
	plane.subdivide_width=3
	var mat=ShaderMaterial.new()
	mat.shader=preload("res://play/silent_shrines/silk.gdshader")
	mat.set_shader_parameter("dye",tone)
	plane.material=mat
	mesh(parent,pos-U*h/2,plane)

func door(n,w,h,depth):
	var b=M.new()
	for dir in [-1,1]:
		b.base=Transform3D(Basis(U,PI if dir<0 else 0),F*(depth*dir/2))
		for x in [-0.46,-0.4,0.4,0.46]:
			b.bar(Vector3(x*w,0,0),Vector3(w*0.032,h,0.17),M.GOLD if absf(x)>0.43 else M.INK)
		for y in [-0.45,0.45]:
			b.bar(U*h*y,Vector3(w,0.22,0.2),M.BRASS)
		for i in 4:
			b.bar(b.at(F*0.03,F,PI/4+i*PI/2),Vector3(w*0.93,0.112,0.12),M.GOLD)
		b.color=M.BLACK
		b.tube("metal",F*0.06,F*0.214,h*0.386,32)
		b.wheel(F*0.24,h*0.324,M.GLINT)
		b.band(F*0.23,h*0.174,0.06,M.GOLD,true)
		b.jewel(F*0.28,h*0.104,Color("ff6439"))
	b.add(n)

func court(c):
	if Lib.dark:return
	var b=M.new()
	var tone=TONES[c.index]
	var h=2.45 if c.elevated else 0.0
	door(c.gate,4.7,3.62,0.36)
	for s in [-1,1]:
		var x=6.55*s
		var crest=Vector3(x,h,-6.4)
		b.pillar(crest,6.35+c.kind%3,0.85,tone)
		b.line(crest+U*5.66,crest+U*5.66-X*s*2.25,0.08)
		flag(c,crest+U*5.67-X*s*1.52,1.3,3.15,FLAGS[c.index])
		b.pillar(Vector3(s*2.72,h,-5.78),4.5,0.46,tone)
		b.bar(Vector3(4.6*s,h+2.13,-5.76),Vector3(4.7,0.22,0.71),M.MARBLE)
		b.bar(Vector3(4.6*s,h+1.84,-5.43),Vector3(4.7,0.085,0.15),M.GOLD)
		b.bar(Vector3(s*7.14,1.08,0),Vector3(0.6,0.12,20.25),M.MARBLE)
		b.bar(Vector3(s*7.14,0.92,0),Vector3(0.56,0.09,20.25),M.GOLD)
		for z in [-9.64,0,6.4,9.64]:
			b.pillar(Vector3(s*7.1,0,z),1.95 if z!=9.64 else 3.4,0.47,tone)
		for width in [5.92,6.32]:
			b.bar(Vector3(width*s,0.02,5.6),Vector3(0.09,0.03,8.72),M.BLUE)
		b.bar(Vector3(s*4.67,h+0.42,-5.4),Vector3(4.5,0.31,0.14),M.BLUE)
		b.wheel(Vector3(s*4.67,h+1.15,-5.391),0.59,tone)
		b.jewel(Vector3(s*4.67,h+1.15,-5.39),0.24,tone)
		b.bar(Vector3(x,0.028,9.82),Vector3(1.3,0.068,0.34),M.GOLD)
	b.add(c)
	b=M.new()
	b.bar(Vector3(0,h+4.0,-5.74),Vector3(6.4,0.48,0.72),M.INK)
	b.bar(Vector3(0,h+4.31,-5.74),Vector3(7.15,0.14,0.95),M.GOLD)
	b.bar(Vector3(0,h+4.55,-5.74),Vector3(6.77,0.35,1.24),M.BLUE)
	c.lintel=b.add(c)
	b=M.new()
	b.rosette(Vector3(0,h+0.024,-8),1.56,tone)
	for s in [-1,1]:
		b.bar(Vector3(6.62*s,0.017,3.54),Vector3(0.34,0.043,12.85),M.INK)
		for j in 8:
			b.bar(b.at(Vector3(6.62*s,0.046,9.48-1.62*j),U,PI*0.25),Vector3(.18,.026,.18),M.GOLD)
		for j in 3:
			b.bar(b.at(Vector3(s*(1.52+j*0.46),0.02,8.34),U,PI/4),Vector3(0.22,0.031,0.22),M.GOLD)
		b.bar(Vector3(s*3.8,0.019,8.34),Vector3(2.04,0.029,0.063),M.BLUE)
		b.bar(Vector3(s*3.8,0.019,8.51),Vector3(1.82,0.029,0.044),M.BRASS)
		if c.kind in [0,1,7]:
			b.pillar(Vector3(s*5.25,h,-9.35),8.8,1.05,tone)
			b.wheel(Vector3(s*5.25,h+6.47,-8.42),1.15,tone)
		elif c.kind in [3,6]:
			b.pillar(Vector3(s*3.4,h,-9.65),6.36,0.74,tone)
			b.bar(Vector3(s*4.84,h+5.75,-8.42),Vector3(3.53,0.32,0.44),M.GOLD)
		else:
			b.pillar(Vector3(s*3.2,h,-9.6),4.1,0.58,tone)

	b.rosette(U*0.017+F*8.34,1.31,tone)
	b.pillar(Vector3(0,h,-10.08),7.25,0.72,tone)
	b.wheel(Vector3(0,h+8.92,-9.63),2.86,tone,24)
	b.add(c)
	var halo=M.new()
	halo.band(Vector3.ZERO,2.5,0.12,tone,true)
	halo.jewel(Vector3.ZERO,0.94,tone,0.56)
	c.halo=halo.add(c,Vector3(0,h+8.92,-9.62))
	var seal=M.new()
	seal.seal_disk(Vector3.ZERO,0.71,tone)
	seal.add(c.seal,U*1.28)
	instrument(c,tone)

func instrument(c,tone):
	var b=M.new()
	var gold=M.GLINT
	match c.kind:
		0:
			b.rosette(U*0.09,1.48,gold)
			b.add(c.mover)
		1:
			b.rosette(U*0.18+X*c.goal.x,1.23,gold)
			b.add(c.mover)
			b=M.new()
			b.line(Vector3(0,0.36,-0.72),Vector3(0,0.36,2.93),0.4)
			b.add(c)
		2:
			b.band(c.goal+U*0.4,1.42,0.092,gold)
			b.color=M.BLUE
			b.turned("metal",c.goal,[[0.44,-3.4],[0.43,-1.5],[1.37,-0.52],[1.44,-0.34]],24,true)
			b.add(c)
		3:
			b.color=M.BRASS
			b.tube("metal",-F*0.12,F*0.12,1.72,40)
			b.wheel(F*0.16,1.62,gold,24)
			b.band(F*0.16,1.12,0.08,M.GOLD,true)
			b.band(F*0.17,0.77,0.044,gold,true)
			b.color=M.GOLD
			b.ball("gold",F*0.12,0.47)
			b.add(c.mover,U*1.5)
			b=M.new()
			for s in [-1,1]:
				b.line(c.goal+X*s*0.8+U,c.goal+X*s*0.8+U*2.45,0.055)
				b.line(c.goal+X*s*2.25-U*4.4,c.goal+X*s*2.25+U*2.48,0.18,M.INK)
			b.bar(c.goal+U*2.55,Vector3(5.2,0.18,0.34),M.GOLD)
			b.add(c)
		4,5:
			for i in 8:
				b.base=Transform3D(Basis(F,i*PI/4),Vector3.ZERO)
				b.line(Vector3.ZERO,U*2.14,0.075)
				b.color=FLAGS[c.index]
				b.cut("paint",U*1.5,PackedVector2Array([Vector2(-0.12,-0.81),Vector2(0.23,-0.5),Vector2(0.73,0.44),Vector2(0,0.68)]))
				b.line(U*1.75,U*1.75+X*0.46,0.041)
			b.wheel(Vector3(0,0,0.14),2.15,gold)
			b.wheel(F*0.22,0.39,gold)
			b.jewel(F*0.32,0.24)
			b.add(c.mover)
			b=M.new()
			b.pillar(c.center-U*2.42-F*0.46,2.6,0.37,tone)
			for j in 4:
				b.color=gold
				b.cut("glow",b.at(c.center+F*0.13+U*2.53+X*(j-1.5)*0.47,F,-c.side*PI/2),M.arrow(0.24))
			if c.kind==5:
				b.seal_disk(c.goal,0.88,gold)
				for i in [-1,1]:
					b.line(c.goal+X*1.56*i-U*3.5,c.goal+X*1.56*i+U*0.25,0.093)
			b.add(c)
		6:
			b.color=Color("85b7ef")
			b.tube("shiny",-F*0.09,F*0.09,1.41,32)
			b.wheel(F*0.09,1.47,M.LIGHT)
			b.wheel(-F*0.09,1.47,M.LIGHT)
			b.add(c.mover)
			b=M.new()
			b.line(c.center-U*2.42,c.center,0.16)
			b.seal_disk(c.goal,1.0,gold)
			b.line(c.goal-U*2.43,c.goal,0.12)
			b.line(c.center+F*6,c.center,0.054,M.GOLD)
			b.line(c.center+F*6,c.center+F*6-U*2.42,0.066,M.INK)
			b.color=gold
			b.ball("glow",c.center+F*6,0.23)
			b.add(c)
			c.shaft=rod(gold,0.054)
		7:
			b.rosette(Vector3(c.goal.x,0.164,-2.42),1.24,gold)
			b.add(c.board)
		8:
			b.pillar(Vector3(0,-2.13,-2.4),1.88,0.84,tone)
			b.add(c)

func complete(c):
	if not Lib.dark:c.halo.hide()

func sentry(n):
	if Lib.dark:return
	var b=M.new()
	b.color=M.INK
	b.ball("metal",Vector3.ZERO,0.58)
	b.wheel(F*0.33,0.53,Color("ff6942"))
	b.color=Color("ff482a")
	b.ball("glow",F*0.48,0.263)
	b.band(F*0.61,0.24,0.043,M.GOLD,true)
	b.line(-U*0.48,-U*0.84,0.082)
	var wings=M.new()
	for i in 4:
		wings.base=Transform3D(Basis(U,i*PI/2),Vector3.ZERO)
		wings.line(X*0.38,X*0.8+U*0.27,0.057)
		wings.color=M.BRASS
		wings.cut("metal",X*0.72,PackedVector2Array([Vector2(-0.13,0.42),Vector2(0.28,0.46),Vector2(0.08,-0.36),Vector2(-0.09,-0.52)]))
		wings.line(X*0.55+U*0.39,X*1.04+U*0.41,0.066)
		wings.jewel(X*0.79+F*0.11+U*0.18,0.071,Color("ff5933"))
	sentries.append([b.add(n,U),wings.add(n,U)])

func boss(k):
	if Lib.dark:return
	keeper=Lib.make("golem/low_poly_rock_golem_f523dae0",6)
	k.node.add_child(keeper)
	keeper.rotation.y=PI
	var seal=M.new()
	seal.seal_disk(Vector3.ZERO,1.72,M.GLINT)
	for i in 4:
		var angle=i*PI/2+PI/4
		seal.jewel(Vector3(sin(angle),cos(angle),0)*1.12,0.19,TONES[i])
	dawn=seal.add(g,k.mid+U*2.7)
	dawn.hide()
	var b=M.new()
	b.seal_disk(Vector3.ZERO,1.03,Color("ff7939"))
	emblem=b.add(k.node,Vector3(0,2.86,1.3))
	door(k.gate,7,6,0.58)
	b=M.new()
	b.band(U*0.06,3.85,0.15)
	b.band(U*4.94,3.85,0.15)
	for j in 14:
		var v=F.rotated(U,j*TAU/14)
		var t=j*TAU/14
		b.bar(b.at(v*3.68+U*2.49,U,t),Vector3(1.53,4.9,0.32),M.INK)
		b.bar(b.at(v*3.87+U*2.55,U,t),Vector3(0.75,4.4,0.061),M.BLUE)
		b.line(v*3.94+U*0.71,v*3.94+U*4.45,0.055,M.GOLD)
		b.base=Transform3D(Basis(U,t),v*4.02)
		b.jewel(U*2.7,0.22,M.GLINT)
		b.base=Transform3D.IDENTITY
	guard=b.add(g,k.mid)
	guard.hide()
	b=M.new()
	for j in 7:
		var t=j*TAU/7
		b.base=Transform3D(Basis(U,t),F.rotated(U,t)*3.66)
		b.wheel(Vector3.ZERO,0.91,Color("fc6a34"),6)
		b.jewel(Vector3.ZERO,0.22,Color("ff6439"))
	for j in [-1,1]:
		b.base=Transform3D.IDENTITY
		b.band(U*j*1.12,3.64,0.056,Color("ff8051"))
	storm=b.add(g,k.mid)
	storm.hide()
	b=M.new()
	for s in [-1,1]:
		b.pillar(X*s*4.28,8,1.02,M.GLINT)
		b.pillar(X*s*7.29-F*2,4.7,0.82,M.LIGHT)
		b.bar(X*s*3.8+U*6.04,Vector3(3.8,0.35,1.5),M.GOLD)
		b.line(X*s*4.3+U*6.62,X*s*7.76+U*6.62,0.092)
		flag(g,g.gate+X*s*6.48+U*6.5,1.8,5.3,M.FLAG)
	b.bar(U*6.28,Vector3(10.72,0.46,1.11),M.INK)
	b.bar(U*6.62,Vector3(10.2,0.22,1.19),M.MARBLE)
	b.seal_disk(U*7.98,1.42,M.GLINT)
	b.add(g,g.gate)
	for j in 4:
		var c=M.new()
		c.jewel(Vector3.ZERO,0.39,TONES[j])
		gems.append(c.add(g,g.gate+Vector3(1.6*(j-1.5),6.35,0.66)))
		gems[j].hide()

func lookout():
	var b=M.new()
	for h in [0.0,2.5,6,10.5,11.62]:
		b.bar(U*h,Vector3(4.6,0.33,4.6),M.INK)
		b.bar(U*(h+0.22),Vector3(4.44,0.12,4.44),M.GOLD)
	for s in [-1,1]:
		for z in [-1,1]:
			b.pillar(Vector3(2*s,0,z*2),10.3,0.42,M.LIGHT)
			b.pillar(Vector3(2.39*s,12,z*2.39),1.35,0.27,M.GLINT)
		b.line(X*s*0.62+F*2.32,X*s*0.62+F*2.32+U*12.64,0.095,M.INK)
	for j in 34:
		b.line(-X*0.62+U*(0.28+j*0.36)+F*2.34,X*0.62+U*(0.28+j*0.36)+F*2.34,0.079)
	b.rosette(U*12.06,1.8,M.LIGHT)
	b.add(g,g.tower)
	for i in 4:
		var c=g.courts[i]
		var leg=g.land.stops[i]
		for j in 3:
			var p=g.land.on_ground(leg[j].lerp(leg[j+1],0.44)+c.basis.x*3)
			var post=M.new()
			post.pillar(Vector3.ZERO,1.05,0.29,TONES[i])
			post.line(Vector3.ZERO,U*3.24,0.054,M.INK)
			post.line(-X*0.13+U*3.13,X*1.05+U*3.13,0.046)
			var n=post.add(g,p)
			n.rotation.y=c.rotation.y
			flag(n,X*0.53+U*3.11,0.91,1.85,FLAGS[i])

func rod(tone,radius):
	var b=M.new()
	b.color=tone
	b.tube("glow",Vector3.ZERO,F,radius,8)
	var n=b.add(g)
	n.hide()
	return n

func connect_ends(n,a,b):
	if a.distance_to(b)<0.01:
		n.hide()
		return
	n.show()
	n.position=a
	n.basis=Basis.looking_at(b-a,X if absf(a.direction_to(b).y)>0.98 else U,true).scaled_local(Vector3(1,1,a.distance_to(b)))

func costume():
	var skeleton=g.model.find_children("*","Skeleton3D",true,false)[0]
	var b=M.new()
	b.color=M.BRASS
	b.turned("wood",Vector3.ZERO,[[0.03,0.01],[0.47,-0.04],[0.51,-0.02],[0.44,0.036],[0.18,0.152],[0.12,0.19],[0,0.195]],24,true)
	b.band(U*-0.024,0.497,0.024)
	b.band(U*0.138,0.213,0.022,M.LIGHT)
	crown=b.add(g.model)
	b=M.new()
	b.color=M.INK
	b.ball("metal",Vector3.ZERO,0.14,1.19)
	b.band(Vector3.ZERO,0.156,0.037)
	b.band(Vector3.ZERO,0.16,0.027,M.LIGHT,true)
	for i in 3:
		b.color=M.GOLD
		b.box("gold",Vector3(.025*i-.025,-.118,.044),Vector3(.036,.139,.08))
	glove=b.add(g.model)
	for i in skeleton.get_bone_count():
		var key=skeleton.get_bone_name(i).to_lower()
		if "head"==key or "head" in key and not "end" in key:
			cords.append([skeleton,i,crown,U*0.156])
		if "hand" in key and ("right" in key or key.ends_with("_r") or key.ends_with(".r")) and not "finger" in key and not "thumb" in key:
			cords.append([skeleton,i,glove,Vector3.ZERO])
			break
	crown.position=U*1.68
	glove.position=X*0.35+U*0.92
	b=M.new()
	b.color=M.FLAG
	b.turned("cloth",Vector3.ZERO,[[0.235,-0.06],[0.18,0.043],[0.18,0.12],[0.09,0.15]],16)
	b.add(g.model,U*1.395)
	flag(g.model,Vector3(-0.06,1.48,0.115),0.19,0.92,M.FLAG)
	ray=rod(M.LIGHT,0.032)
	for j in 11:
		var dot=M.new()
		dot.color=M.GLINT
		dot.ball("glow",Vector3.ZERO,0.059)
		arc.append(dot.add(g))
	var still=M.new()
	for j in 2:
		still.base=Transform3D(Basis(F,(j*2-1)*.83),Vector3.ZERO)
		still.band(Vector3.ZERO,1,0.027,M.GLINT)
	arrest=still.add(g)
	arrest.hide()
	beam=rod(Color("ffbf54"),0.052)

func step(dt):
	grazing+=dt
	if grazing>=0.049:
		nature.step(grazing)
		grazing=0
	for j in cords:
		var pos=j[0].global_transform*j[0].get_bone_global_pose(j[1])
		j[2].global_position=pos.origin+j[3]
	ray.hide()
	beam.hide()
	if g.hand.held:connect_ends(ray,glove.global_position,g.hand.held.global_position)
	if g.hand.still:connect_ends(beam,glove.global_position,g.hand.still.global_position)
	aim()
	for i in range(gusts.size()-1,-1,-1):
		var gust=gusts[i]
		gust[1]+=dt
		var f=gust[1]/0.37
		gust[0].position+=gust[0].basis.z.normalized()*dt*12
		gust[0].scale=Vector3.ONE*(0.35+f*1.5)
		gust[0].transparency=clampf(f*f,0,1)
		if f>=1:
			gust[0].queue_free()
			gusts.remove_at(i)
	for c in g.courts:
		if c.taken:gems[c.index].show()
		if c.position.distance_squared_to(g.body.position)>1600:
			if c.kind==6:c.shaft.hide()
			continue
		c.lintel.visible=not (c.solved and c.to_local(g.body.position).z< -3.2 and g.flat(c.position,g.body.position)<13)
		if c.grip and not c.solved:
			connect_ends(ray,glove.global_position,c.board.global_position)
		if not c.taken:
			c.seal.rotation.y=sin(g.clock*1.6)*0.9
			c.seal.get_child(0).position.y=1.22+sin(g.clock*3)*0.12

		if c.kind in [3,4,5,6]:
			var device=c.mover.global_position+(U*1.5 if c.kind==3 else Vector3.ZERO)
			var lens=g.cam.position
			var focus=g.body.position+U
			var between=Geometry3D.get_closest_point_to_segment(device,lens,focus)
			var near=device.distance_to(lens)
			var fade=1-smoothstep(1.25,2.65,near)
			if near<lens.distance_to(focus) and device.distance_to(between)<1.72:fade=maxf(.74,fade)
			c.mover.get_child(0).transparency=fade
		if c.kind==6:connect_ends(c.shaft,c.mover.global_position,c.to_global(c.mirror_ray))
	for j in sentries.size():
		var f=g.keep.foes[j]
		if f.hp<=0 or f.node.position.distance_squared_to(g.body.position)>2304:continue
		if f.freeze<=0:sentries[j][1].rotation.y+=dt*(9.4 if f.red else 2.2)
		sentries[j][0].position.y=1.08+sin(g.clock*2+f.phase)*0.13
		sentries[j][0].scale=Vector3.ONE*(1+maxf(0,f.flash)*1.3)
		sentries[j][1].rotation.z=0.28*sin(g.clock*12.0) if f.red else 0.0
	var k=g.keep
	if k.hp==0:
		if not dawn.visible:
			Marks.wave(g,k.mid,13.0,1.9,M.GLINT,1.2)
			Marks.burst(g,k.mid+U,"magic",3.2,M.GLINT)
		dawn.show()
		dawn.scale=Vector3.ONE*maxf(0.01,smoothstep(0,1.45,k.won))
		dawn.position.y=2.5+smoothstep(0,2.8,k.won)*2.36
		dawn.look_at(g.cam.position,U,true)
		sun.light_color=sun.light_color.lerp(Color("ffdfa4"),dt)
		sun.light_energy=lerpf(sun.light_energy,3.2,dt)
		nature.motes.hide()
	if k.awake:
		emblem.position.y=k.heart().y-k.mid.y
		emblem.visible=k.hp>0
		guard.visible=k.hp==1
		storm.visible=k.hp in [1,2] and k.freeze<=0
		storm.position=k.heart()
		storm.rotation.y=k.shield
		storm.rotation.x=0.13*sin(g.clock*3)
		var clip="hit" if k.last>1.13 else ("attack1" if k.warning else "idle")
		Lib.play(keeper,"die" if k.hp==0 else clip,0.18,0.025 if k.freeze>0 else 1.0)

func aim():
	var h=g.hand
	var obj=h.still if h.still else h.held
	var c=g.visit
	var focus
	var reach=1.0
	if h.still:focus=h.still
	elif g.keep.awake and g.keep.freeze>0:
		focus=g.keep.node
		reach=3.85
	elif c and c.frozen>0:
		focus=c.mover if c.mover else c.board
		reach=2.34
	else:
		for f in g.keep.foes:
			if f.hp>0 and f.freeze>0:
				focus=f.node
				break
	arrest.visible=focus!=null
	if focus:
		arrest.position=focus.global_position+U*(2.4 if focus==g.keep.node else (0.95 if not c and focus!=h.still else 0.0))
		arrest.rotation.y=g.clock*0.71
		arrest.scale=Vector3.ONE*reach
	var v=Vector3.ZERO
	if obj:v=h.stored.limit_length(33) if h.still else h.launch(obj,10.)
	for j in arc.size():
		var n=arc[j]
		n.visible=obj!=null and v.length()>2
		if n.visible:
			var t=(j+0.25)*0.058
			n.position=obj.global_position+v*t*(1.-0.078*t)-U*12*t*t
			if n.position.y<g.body.position.y:n.hide()

func gust():
	if Lib.dark:return
	var b=M.new()
	b.band(Vector3.ZERO,0.59,0.022,M.LIGHT,true)
	b.band(F*0.26,0.43,0.016,M.GLINT,true)
	var n=b.add(g,glove.global_position)
	var d=-g.body.basis.z
	var f=g.keep.near(6.7)
	if f:d=g.body.position.direction_to(f.node.position)
	if absf(d.y)<0.96:n.basis=Basis.looking_at(d,U,true)
	gusts.append([n,0.0])

func finish():
	nature.setup(self)
	lookout()
	costume()
	for c in g.courts:
		for piece in c.find_children("*","MeshInstance3D",true,false):
			if piece.mesh is BoxMesh and piece.mesh.size.length()<4:
				piece.visibility_range_end=54
		for n in [c.seal,c.token,c.mover]:
			if n:
				for piece in n.find_children("*","MeshInstance3D",true,false):
					piece.visibility_range_end=63
	for pair in sentries:
		for part in pair:part.visibility_range_end=54
