extends RefCounted
const Make = preload("res://kit/items_make.gd")
const GOLD = Color("ffb832")
const RED = Color("fc5242")
const TEAL = Color("1ba49c")
const IVORY = Color("fff1cf")
const BEAM = Color("904137")
const TWINE = Color("6a4243")
const BLUE = Color("303856")

static func dress(scene, root, a, hot, cold):
	var sid: int = a.style
	var path := Make.once("sunpath"+str(sid),func(m): tiles(m,hot,cold,sid))
	path.position = Vector3(0,0,1.12)
	root.add_child(path)
	var arc := Make.once("span"+str(sid),func(m): arch(m,hot,cold,sid))
	arc.position = Vector3(0,0,-5.75)
	root.add_child(arc)
	scene.cover.append([arc,7.0,2.35,6.6])
	for s in [-1,1]:
		var tint = cold if s==a.side else hot
		var plant := Make.once("flowerbox"+str(tint),func(m): box_garden(m,tint,sid))
		plant.position = Vector3(s*5.46,0,4.48)
		plant.rotation.y = PI/2*s
		root.add_child(plant)
		var second := plant.duplicate()
		second.position.z = -4.18
		root.add_child(second)
		if s==a.side or not a.has("second"):
			var tent := Make.once("tent"+str(tint),func(m): booth(m,tint,sid))
			tent.position = Vector3(s*5.95,0,-0.74 if s==a.side else -1.8)
			tent.rotation.y = -PI/2*s
			root.add_child(tent)
			scene.cover.append([tent,1.94,0.05,3.45])
			for j in 3:
				var id = ["medieval_hexagon/crate_long_a","medieval_hexagon/crate_long_b","medieval_hexagon/crate_long_c"][(j+a.n)%3]
				scene.model_at(root,id,tent.position+Vector3(-s*0.1,0.82,(j-1)*0.92),0.25,s*PI/2)
		if s==a.side or not a.has("spare"):
			var at := Vector3(5.91*s,0,2.41)
			var dressing = ["gift/gift_167f7a55","dungeon_remastered/crates_stacked","dungeon_remastered/barrel_large_decorated","halloween_bits/pumpkin_orange","halloween_bits/lantern_standing","holiday_bits/snowman_b","dungeon_remastered/barrel_large_decorated"][sid]
			scene.model_at(root,dressing,at,1.69 if sid==5 else (0.92 if sid in [0,3,4] else 1.22),PI/2*s)
		if sid==6:
			for j in 4:
				scene.model_at(root,"ultimatenature/lilypad",Vector3(7.95*s,-1.435-a.p.y,2.5+j*1.52),0.22,j*2.1)
		var boat = scene.model_at(root,"boat/small_boat_64629529",Vector3(9.2*s,-1.72-a.p.y,5.9),1.12,-s*1.3)
		boat.scale.z *= 0.85
		if sid in [0,3,5]:
			scene.model_at(root,"medieval_hexagon/cloud_big",Vector3(26*s,14+sid,0),7.5,0.3)
		if a.n%3==0:
			scene.model_at(root,"lighthouse/low_poly_lighthouse_c8699147",Vector3(22*s,-2.5-a.p.y,-8),17,PI/2*s)
	var walkway := Make.once("stitch"+str(sid),func(m): stitch(m,cold,hot))
	walkway.position = Vector3(a.entry.x-a.p.x,0,6.41)
	root.add_child(walkway)
	if a.n<scene.g.docks.size()-1:
		var foot := walkway.duplicate()
		foot.position = Vector3(a.exit.x-a.p.x,0,-6.41)
		root.add_child(foot)

static func stitch(m,cold,hot):
	m.color = cold
	m.box("cloth",Vector3(0,0.002,0),Vector3(3.85,0.014,2.17))
	for s in [-1,1]:
		m.color = hot
		m.box("cloth",Vector3(s*1.59,0.012,0),Vector3(0.39,0.01,2.17))
		m.color = IVORY
		m.box("paint",Vector3(s*1.30,0.011,0),Vector3(0.04,0.014,2.17))
		for z in range(-2,3):
			m.cut("paint",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3(s*1.59,0.024,z*0.41)),Make.shape("diamond",0.14),0.011,0.003)
	m.color = IVORY
	m.cut("cloth",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3(0,0.018,0)),Make.star(0.65,0.67,8),0.01,0.002)
	m.color = hot
	m.cut("cloth",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3(0,0.024,0)),Make.heart(0.29),0.01,0.002)

static func tiles(m,hot,cold,sid):
	var turn := Basis(Vector3.RIGHT,-PI/2)
	var p := Vector3.UP*0.012
	m.color = cold.lightened(0.34)
	m.ring("cloth",p,1.31,0.024,40)
	m.ring("cloth",p,1.48,0.018,40)
	m.color = IVORY
	m.ring("cloth",p,1.36,0.03,40)
	m.cut("cloth",Transform3D(turn,p),Make.star(1.24,0.49,8),0.015,0.003)
	m.color = hot
	m.cut("cloth",Transform3D(turn,p*1.8),Make.star(1.06,0.54,8),0.014,0.003)
	m.color = GOLD
	m.cut("cloth",Transform3D(turn,p*2.43),Make.circle(0.42),0.014,0.004)
	for j in 16:
		var dir := Vector3(sin(j*PI/8),0,cos(j*PI/8))
		m.color = hot if j%2 else IVORY
		m.cut("cloth",Transform3D(Basis(Vector3.UP,j*PI/8)*turn,p+dir*1.64),Make.shape("diamond",0.12),0.014,0.002)
	for j in 42:
		var x := sin(j*23.2)*4.78
		var z := sin(j*0.75)*5.2-1.1
		if x*x+z*z<4:
			continue
		m.color = [hot.lightened(0.4),GOLD,IVORY][j%3]
		m.cut("cloth",Transform3D(Basis(Vector3.UP,j*1.73)*turn,Vector3(x,0.01,z)),Make.shape("diamond" if sid in [0,3,4] else "circle",0.04+0.02*(j%3)),0.009,0.003)

static func arch(m,hot,cold,sid):
	for side in [-1,1]:
		m.color = BEAM
		m.tube("wood",Vector3(side*6.64,0,0),Vector3(side*6.64,5.55,0),0.09,8)
		m.color = GOLD
		m.ball("gold",Vector3(side*6.64,5.56,0),0.15)
	var last := Vector3(-6.64,5.38,0)
	for j in range(1,21):
		var u := j*0.05
		var p := Vector3((2*u-1)*6.64,5.38-1.61*sin(u*PI),0)
		m.color = TWINE
		m.tube("wood",last,p,0.021,5)
		m.color = [IVORY,hot,GOLD,cold][j%4]
		if j%4==2 or sid==4 and j%2==0:
			m.color = GOLD if j%4 else RED
			lantern(m,(last+p)/2)
		else:
			var zt := Transform3D(Basis(Vector3.BACK,atan2(p.y-last.y,p.x-last.x)),(last+p)/2)
			m.cut("cloth",zt,PackedVector2Array([Vector2(-0.26,0.02),Vector2(0.26,0.02),Vector2(0,-0.58)]),0.024,0.004)
		last = p

static func lantern(m,p):
	m.ball("glow",p+Vector3.DOWN*0.35,0.203,1.27,10)
	m.color = GOLD
	m.tube("glow",p+Vector3.DOWN*0.56,p+Vector3.DOWN*0.89,0.024,6,0.058)
	m.color = BLUE
	for y in [0.063,0.586]:
		m.tube("metal",p+Vector3.DOWN*y,p+Vector3.DOWN*(y+0.054),0.137,8)

static func booth(m,tint,sid):
	for x in [-1.43,1.43]:
		m.color = BEAM
		m.box("wood",Vector3(x,1.45,-0.26),Vector3(0.11,2.9,0.11))
	m.color = TWINE
	m.planks(Vector3(0,0.38,0.41),2.87,0.76,0.16,12)
	m.color = BEAM
	m.box("wood",Vector3(0,0.75,0),Vector3(3.07,0.14,1.17))
	m.box("wood",Vector3(0,2.52,0),Vector3(3.2,0.15,0.17))
	for j in range(-4,5):
		var x := 0.37*j
		m.color = tint if j%2==0 else IVORY
		m.box("cloth",Transform3D(Basis(Vector3.RIGHT,0.31),Vector3(x,2.64,0)),Vector3(0.38,0.08,2))
		m.cut("cloth",Vector3(x,2.36,0.94),PackedVector2Array([Vector2(-0.186,0.04),Vector2(0.186,0.04),Vector2(0.185,-0.24),Vector2(0,-0.34),Vector2(-0.185,-0.24)]),0.04,0.008)
	m.color = RED if sid in [1,4] else GOLD
	lantern(m,Vector3(-1.29,2.36,0.67))
	m.color = GOLD
	lantern(m,Vector3(1.29,2.36,0.67))

static func box_garden(m,tint,sid):
	m.color = tint
	m.box("wood",Vector3(0,0.22,0),Vector3(1.76,0.46,0.64))
	m.color = IVORY
	m.box("wood",Vector3(0,0.42,0),Vector3(1.86,0.1,0.7))
	m.color = TWINE
	m.box("wood",Vector3(0,0.48,0),Vector3(1.64,0.05,0.52))
	for j in 9:
		var top := Vector3(-0.74+j*0.18,0.81+sin(j*1.95)*0.18,-0.06 if j%2 else 0.12)
		m.color = Color("50933f")
		m.tube("paint",Vector3(top.x,0.43,top.z),top,0.03,5)
		m.color = Color("d2edf7" if sid==5 else "90c928")
		m.ball("paint",Vector3(top.x,0.57,top.z),0.15,0.97,5)
		m.color = [RED,IVORY,GOLD][j%3]
		m.ball("paint",top,0.13,1.3,6)


static func satchel(m):
	m.color = TWINE
	m.box("wood",Vector3.ZERO,Vector3(0.44,0.31,0.16),0.07)
	m.color = Color("e96527")
	m.box("paint",Vector3(0,0,0.027),Vector3(0.42,0.29,0.16),0.05)
	m.color = IVORY
	m.box("cloth",Vector3(0,0.064,0.098),Vector3(0.38,0.163,0.052))
	m.color = RED
	m.tube("shiny",Vector3(0,0.007,0.117),Vector3(0,0.007,0.142),0.073)
	m.color = GOLD
	m.cut("gold",Vector3(0,0.01,0.143),Make.star(0.057),0.012,0.003)

static func skirt(m,cold):
	for s in [-1,1]:
		m.color = cold
		m.box("wood",Vector3(0,-0.5,7.48*s),Vector3(14.07,0.92,0.23))
		m.color = TWINE
		for x in range(-6,7,2):
			m.tube("wood",Vector3(x,-6,s*7.28),Vector3(x,-0.19,s*7.28),0.2,8)
			m.color = GOLD
			m.tube("gold",Vector3(x,-1.16,s*7.28),Vector3(x,-1.02,s*7.28),0.23,8)
			m.color = TWINE
		for y in [-0.11,-0.87]:
			m.color = IVORY
			m.box("paint",Vector3(0,y,7.61*s),Vector3(14.08,0.1,0.15))
		m.color = GOLD
		for x in range(-6,7,2):
			m.cut("gold",Vector3(x,-0.48,7.621*s),Make.shape("diamond",0.24),0.079)

static func glove(m):
	m.color = BLUE
	m.tube("cloth",Vector3(0,-0.55,0.87),Vector3(0,0,0.045),0.153,10,0.105)
	m.color = GOLD
	m.tube("gold",Vector3(0,-0.088,0.18),Vector3(0,-0.037,0.085),0.139,12)
	m.color = IVORY
	m.ball("paint",Vector3.ZERO,0.147,0.87,12)
	for i in 4:
		var x := (i-1.5)*0.064
		m.tube("paint",Vector3(x,0.016,-0.06),Vector3(x,0.035,-0.23+abs(x)*0.45),0.042,8)
		m.ball("paint",Vector3(x,0.035,-0.23+abs(x)*0.45),0.041,0.92,8)
	m.ball("paint",Vector3(-0.124,-0.046,-0.08),0.077,0.89,10)
	m.color = RED
	m.cut("paint",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3(0,0.13,0)),Make.heart(0.061),0.02,0.004)
