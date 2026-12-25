extends RefCounted

const Make=preload("res://kit/items_make.gd")
var r=RandomNumberGenerator.new()
var templates=[]
var active={}
var bell
var rings=[]
var hooks=[]
var crucible
var pour
var ingot

func make(view):
	r.seed = view.r.randi()
	for i in 3:
		var n=Make.new()
		n.color=Color("4b2d33")
		var x=r.randf_range(-.8,.8)
		for s in 4:
			n.color=Color("52323b") if s%2 else Color("85543b")
			var start=Vector3(x+.08*s,.12,-.74)
			var end=start+Vector3(.13*s-.1,r.randf_range(-.45,-.96),.02)
			n.tube("wood",start,end,.058,5,.016)
			n.tube("wood",end,end+Vector3(-.14,-.34,.035),.022,5,.006)
			for j in 3:
				var v=start.lerp(end,(.3+.26*j))
				n.color=[Color("689442"),Color("a0b745"),Color("4a8350")][j]
				n.tube("paint",v,v+Vector3(.21*(-1 if j%2 else 1),-.11,.05),.073,5,.001)
		templates.append(n.mesh())
	for level in 4:
		var n=Make.new()
		for j in 7:
			var z=.52 if j<3 else -.55
			var v=Vector3(r.randf_range(-1,1),.011,z+r.randf()*.32)
			var h=r.randf_range(.046,.18)
			n.color=[Color("8e6351"),Color("617395"),Color("715578"),Color("984a44")][level].lightened(.034*j)
			n.tube("stone",v,v+Vector3(-.021,h,.036),h*1.27,5,.035)
		for j in 4:
			var at=Vector3(.5+r.randf()*.5,0,-.7)
			n.color=Color("9697a6")
			var peak=at+Vector3(0,r.randf_range(.18,.43),0)
			n.tube("clay",at,peak,.036,5)
			n.color=[Color("ff552c"),Color("49e5d5"),Color("f57cf7"),Color("ff9334")][level]
			n.tube("glow",peak,peak+Vector3(0,.096,0),.141,7,.026)
		templates.append(n.mesh())
	for level in 4:
		var n=Make.new()
		var color=[Color("80b3ff"),Color("44dce5"),Color("c974ff"),Color("ff8c43")][level]
		for j in 8:
			var x = r.randf_range(-1,1)
			var at=Vector3(x,.13,-.88)
			var end=at+Vector3(.07,r.randf_range(-.82,-.22),.02)
			n.color=color.darkened(.55)
			n.tube("stone",at,end,.16,5,.012)
			if j%3==0:
				n.color=color
				n.tube("glow",end,end+Vector3(.013,-.09,.01),.024,5,.004)
		templates.append(n.mesh())
	surface(view)
	shaft(view)

func surface(view):
	var n=Make.new()
	for j in range(-50,50):
		if abs(j)<4 or absi(roundi(view.g.forge.position.x*2)-j)<4: continue
		var p=Vector3(j*.5,-.035,r.randf_range(-1.4,-.51))
		for x in 4:
			var stem = p+Vector3(r.randf_range(-.24,.24),r.randf_range(.19,.53),0)
			n.color=Color("82ad36").lightened(.04*x)
			n.tube("paint",p,stem,.058,4,.004)
			if x==2 and j%4==0:
				n.color=Color("ffb724")
				n.ball("paint",stem,.084,1,6)
	n.color=Color("895542")
	var side=signi(view.m.shop.x)
	for i in range(2,8):
		var x=i*1.34*side
		n.box("wood",Vector3(x,.46,-1.48),Vector3(.16,.96,.16))
	for y in [.28,.74]:
		n.box("wood",Vector3(5.95*side,y,-1.6),Vector3(7.4,.124,.137))
	n.color=Color("2d2337")
	var prev=Vector3(side*1.15,3.26,-1.28)
	var end=view.g.forge.position+Vector3(0,3.44,-2.32)
	for i in range(1,23):
		var f=i/22.
		var v=Vector3(side*1.15,3.26,-1.28).lerp(end,f)
		v.y-=sin(f*PI)*.62
		n.tube("metal",prev,v,.027,5)
		if i%2:
			n.color=Color("ffb337") if i%4==1 else Color("cd3b22")
			n.cut("cloth",prev.lerp(v,.5),PackedVector2Array([Vector2(.17,0),Vector2(-.17,0),Vector2(0,-.48)]),.035,.008)
			n.color=Color("2d2337")
		prev=v
	view.add_child(n.node())
	for j in 7:
		var puff=Make.new()
		puff.color=Color("ffdbc6")
		puff.ball("glass",Vector3.ZERO,.4,.94,7)
		var wind=view.place(view, puff.node(),view.g.forge.position+Vector3(1.64,5.31,-4.4))
		hooks.append(wind)

	var b=Make.new()
	b.color=Color("e5942d")
	b.turned("gold",Vector3.ZERO,[[0,-.89],[.6,-.89],[.6,-.78],[.48,-.72],[.36,-.27],[.26,-.11],[.08,-.04],[0,0]],12,true)
	b.color=Color("fff097")
	b.tube("paint",Vector3(0,-.72,0),Vector3(0,-.65,0),.5,12,.47)
	b.color=Color("663634")
	b.ball("metal",Vector3(0,-.97,0),.17)
	b.box("wood",Vector3(0,.04,0),Vector3(1.42,.16,.22))
	bell=view.place(view,b.node(),view.g.forge.position+Vector3(-1.1,3.46,-.64))
	b=Make.new()
	b.color=Color("6a3434")
	b.box("wood",Vector3.ZERO,Vector3(2.42,.56,.32))
	view.place(view,b.node(),view.g.forge.position+Vector3(-1.08,2.11,-.61))
	for i in 4:
		b=Make.new()
		b.color=Color("ff8a22")
		b.cut("glow",Vector3.ZERO,Make.heart(.21),.08)
		var jewel=view.place(view,b.node(),view.g.forge.position+Vector3(-1.92+.55*i,2.11,-.4))
		rings.append(jewel)

	b=Make.new()
	b.color=Color("39273f")
	b.turned("metal",Vector3.ZERO,[[.05,0],[.26,.12],[.39,.53],[.43,.57],[.42,.62],[.32,.62],[.29,.53]],10)
	b.tube("metal",Vector3(.26,.31,0),Vector3(.87,.65,0),.056)
	b.color=Color("ff9e24")
	b.tube("glow",Vector3(0,.51,0),Vector3(0,.579,0),.354,10)
	crucible=view.place(view,b.node(),view.g.forge.position+Vector3(1.34,1.79,-.12))
	b=Make.new()
	b.tube("glow",Vector3(.68,1.17,-.15),Vector3(.74,2.12,-.18),.049)
	pour=view.place(view,b.node(),view.g.forge.position)
	b=Make.new()
	b.color=Color("ff8121")
	b.box("glow",Vector3(.68,1.23,-.33),Vector3(.61,.16,.37))
	ingot=view.place(view,b.node(),view.g.forge.position)

func shaft(view):
	var n=Make.new()
	for y in range(0,view.m.top,2):
		var p=Vector3(0,-2.3*y,0)
		for x in [-1,1]:
			n.color=Color("423147")
			n.box("metal",p+Vector3(.93*x,0,-1.04),Vector3(.33,.26,.24))
			n.color=Color("ebb053")
			n.ball("gold",p+Vector3(.93*x,0,-.88),.065,1,6)
		n.color=Color("453347")
		var pos=p+Vector3(-.81,-1.94,-.71)
		n.tube("metal",pos+Vector3.UP*1.93,pos,.025,5)
		n.tube("metal",pos,pos+Vector3.UP*.18,.23,7,.079)
		n.tube("metal",pos+Vector3.DOWN*.31,pos+Vector3.DOWN*.24,.18,7)
		n.color=Color("ffb333")
		n.tube("glow",pos,pos+Vector3.DOWN*.24,.129,7)
		Make.lamp(view,pos+Vector3(0,0,.5),Color("ffb851"),2.64,1.35)
	view.add_child(n.node())
	for i in 4:
		var base=view.g.world(view.m.hearts[i])
		var a=Make.new()
		var c=[Color("ffd960"),Color("3fffe9"),Color("e681ff"),Color("ff732b")][i]
		for side in [-1,1]:
			var p=Vector3(side*2.58,0,-2)
			a.color=Color("35304b")
			a.box("stone",p+Vector3.UP*1.72,Vector3(.58,3.62,.57))
			for j in 4:
				a.color=c
				a.cut("glow",p+Vector3(0,.75+j*.63,.315),Make.circle(.12,4),.044)
			a.color=Color("99643d")
			for y in [.22,3.46]:
				a.box("gold",p+Vector3.UP*y,Vector3(.87,.38,.71))
			a.color=c
			for j in 4:
				var v=Vector3(side*(4.3+.27*j),-.1,-1.69)
				a.tube("gem",v,v+Vector3(.39*side,r.randf_range(.39,1.56),0),.24,5,.016)
		view.place(view,a.node(),base)

func dress(view,center):
	var m=view.m
	for p in active.keys():
		if absi(p.x-center.x)>5 or absi(p.y-center.y)>4 or m.tile(p)!=0:
			active[p].queue_free()
			active.erase(p)
	for x in range(center.x-5,center.x+6):
		if x==0: continue
		for y in range(maxi(1,center.y-4),center.y+5):
			var p=Vector2i(x,y)
			if m.tile(p) or p in m.water or p in m.stairs:
				continue
			var val=hash(p)&255
			var floor_type=m.tile(p+Vector2i.DOWN)
			var ceil_type=m.tile(p+Vector2i.UP)
			var zone=m.zone(y)
			var k=-1
			var offset=Vector3.ZERO
			if ceil_type!=0 and val<118:
				k=7+zone if zone>0 else val%3
				offset=Vector3.UP*2.26
			elif floor_type in [m.SOIL,m.ROCK,m.ORE,m.GEM] and val%3==0:
				k=3+zone
			if k==-1:
				if active.has(p):
					active[p].queue_free()
					active.erase(p)
				continue
			if not active.has(p):
				active[p]=view.place(view,MeshInstance3D.new(),view.g.world(p)+offset)
			active[p].mesh=templates[k]
			active[p].position=view.g.world(p)+offset

func flicker(view):
	var t=view.g.clock
	crucible.visible=view.g.mode=="smelt"
	crucible.rotation.z=.12+1.26*sin(PI*view.g.fraction()) if crucible.visible else 0.
	pour.visible=crucible.visible and view.g.fraction()>.26 and view.g.fraction()<.77
	ingot.visible=view.g.heat>0.0
	bell.rotation.z=.085*sin(t*2.) if not view.g.ending else sin(t*8.)*.64
	for j in 4:
		rings[j].visible = j<view.g.count
	for j in hooks.size():
		var f=fmod(j/7.+t*.34,1.)
		hooks[j].position=view.g.forge.position+Vector3(1.64+f*1.74,4.96+f*2.56,-4.4)
		hooks[j].scale=Vector3.ONE*minf((1.-f)*3,.55+.93*f)

