extends "res://play/star_isles/islands.gd"
const Make := preload("res://kit/items_make.gd")
var moving := []
var streams := []
var elapsed := 0.0

func pool(at: Vector3,radius: float):
	isle(at-UP*4.6,radius,"sand #e2be88")
	zone("water",at-Vector3.UP*4.8,Vector3(radius*2,4.8,radius*2))
	for i in 16:
		var v := ray(i*PI/8)
		var a := at+v*(radius-0.55)
		turned(a,[[1.75,-4.6],[1.75,-0.25]],"stone wall #468690",8,true)
		if i%2==0:
			prop("crystal/blue_crystals_2a7c720e",at+v*4.9-UP*4.61,i,1.6,"none")
	if seen:
		var mat := StandardMaterial3D.new()
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.albedo_color = Color(0.06,0.72,0.93,0.49)
		mat.cull_mode = BaseMaterial3D.CULL_DISABLED
		mat.roughness = 0.28
		disc(at,radius,mat,4.55)
		rim(at+UP*0.01,radius-1.99,0.1,CREAM)

func high_place(kind: int) -> Vector3:
	var p: Vector3 = nodes[4]
	if kind==1:
		var low := p-UP*4.45
		spot("deep",low,1.55)
		return low
	var high := p+UP*5.1
	match kind:
		0:
			for j in 4:
				var rad := 5.0-j*1.29
				var y := 1.25*(j+1)
				for k in 12:
					var v := ray(k*PI/6)
					var c := p+v*rad+UP*(y-0.71)
					beam(c-v.cross(UP)*0.18,c+v.cross(UP)*0.18,0.075,0.34,CREAM)
				disc(p+UP*y,rad,"stone wall #cc8262" if j%2 else GOLD,1.26,true)
				disc(p+UP*(y+0.015),rad+0.03,turf,0.24)
				rim(p+UP*(y+0.02),rad,0.22,CREAM)
			high.y -= 0.1
		2,3:
			var ride := AnimatableBody3D.new()
			ride.sync_to_physics = false
			var c := CollisionShape3D.new()
			c.shape = CylinderShape3D.new()
			c.shape.height = 0.34
			c.shape.radius = 2.35
			c.position.y = -0.17
			ride.add_child(c)
			ride.position = p
			add_child(ride)
			moving.append([ride,p,kind])
			Yard.thing(ride,"cloud skate" if kind==3 else "lift",{"use":true,"size":Vector3(4,0.5,4)})
			if seen:
				var m := Make.new()
				m.color = Color("ce6240")
				m.turned("wood",Vector3.ZERO,[[2.0,-0.39],[2.36,-0.2],[2.36,0.0]],24)
				m.color = Color("ffdb52")
				m.ring("gold",Vector3.ZERO,2.23,0.07)
				m.ring("gold",Vector3.ZERO,1.65,0.04)
				ride.add_child(m.node())
				if kind==3:
					var whale := Lib.make("whale/whale_c6e739fc",2.3)
					whale.position.y = -2.62
					ride.add_child(whale)
					Lib.play(whale,"swim")
			if kind==2:
				beam(p+UP*6.41-Vector3.RIGHT*3.25,p+UP*6.41+Vector3.RIGHT*3.25,0.62,0.42,RED)
				for side in [-1,1]:
					pillar(p+Vector3(2.65*side,0,0),6.4,0.29,NAVY)
		4:
			disc(p+UP*0.12,1.96,RED,0.4,true)
			for i in 3:
				rim(p+UP*0.13,1.68-i*0.44,0.14,GOLD)
			tag(p+UP*1.2,"A  •  Spring",Color.GOLD,true)
			high += UP*1.5
		5:
			box(p,Vector3(3.8,5.1,3.8),"stone wall #b26b55")
			box(p+UP*4.8,Vector3(3.86,0.3,3.86),GOLD,0,"",false)
			for j in [0.0,1.6,3.15,4.85]:
				box(p+UP*j,Vector3(3.91,0.16,3.91),GOLD if j!=3.15 else NAVY,0,"",false)
			for corner in 4:
				var at := p+ray(PI/4+corner*PI/2)*2.48
				beam(at,at+UP*5.4,0.29,0.29,NAVY)
				prop("medieval_hexagon/flag_red",at+UP*5.1,corner*PI/2,1.44,"none")
			for i in 4:
				var v := ray(i*PI/2)
				ladder(p+v*1.9,5.1,v,NAVY)
	spot("top",high,2.0)
	return high

func tick(dt: float):
	elapsed += dt
	sweep()
	for deck_ in streams:
		deck_[0].position = deck_[1]+deck_[2]*sin(elapsed*1.6+deck_[3])*2.4
	for m in moving:
		var lift := clampf(0.5-0.78*cos(elapsed*1.36),0,1)
		m[0].position = m[1]+UP*lift*5.1
		if m[2]==3:
			m[0].position += Vector3.RIGHT*1.75*sin(elapsed*1.36)
			m[0].rotation.y = elapsed*0.6

func islet(p: Vector3,away: bool) -> Vector3:
	var v := escape(p)
	var pt := p+v*(23.0 if away else 19.0)+UP*1.5
	isle(pt,4.6,turf)
	spot("outcrop",pt,2.2)
	prop(TREE,pt+v*3.0,0,3.4,"trunk")
	return pt

func escape(p: Vector3) -> Vector3:
	var best := 0.0
	var heading := Vector3.ZERO
	for i in 16:
		var v := ray(TAU*i/16.0)
		var far := 100.0
		for loc in nodes:
			if loc!=p:
				far = minf(far,(p+v*21).distance_to(loc))
		if far>best:
			best = far
			heading = v
	return heading

func link(p: Vector3,pt: Vector3):
	var v := (pt-p).slide(UP).normalized()
	deck(p+v*6.7,pt-v*3.8,2.8,v.cross(UP))
	spot("jetty",p+v*7.0)
	road("hill8","jetty")
	road("jetty","outcrop")

func ferry(p: Vector3,v: Vector3) -> Vector3:
	v = escape(p)
	var pt := islet(p,true)
	for i in 2:
		var ride := AnimatableBody3D.new()
		ride.sync_to_physics = false
		var c := CollisionShape3D.new()
		c.shape = CylinderShape3D.new()
		c.shape.height = 0.48
		c.shape.radius = 1.94
		c.position.y = -0.24
		ride.add_child(c)
		var at := p+v*(10.7+5.1*i)+UP*(0.45+0.6*i)
		ride.position = at
		add_child(ride)
		streams.append([ride,at,v.cross(UP),i*PI])
		Yard.thing(ride,"moving deck",{"size":Vector3(3.9,0.5,3.9)})
		if seen:
			var m := Make.new()
			m.color = Color("45c5be")
			m.turned("wood",Vector3.ZERO,[[1.3,-0.64],[1.94,-0.34],[1.94,0.0]],24)
			m.color = Color("ffdf82")
			m.ring("gold",Vector3.ZERO,1.75,0.068)
			ride.add_child(m.node())
		spot("m"+str(i),at,1.4)
	road("hill7","m0","jump")
	road("m0","m1","jump")
	road("m1","outcrop","jump")
	return pt

func tunnel(p: Vector3):
	for i in [-1,1]:
		box(p+Vector3(i*1.65,0,0),Vector3(0.6,1.3,3.6),NAVY)
	box(p+UP*1.25,Vector3(4,0.7,3.6),RED)
	box(p-Vector3(0,0,1.6),Vector3(3.5,1.4,0.32),NAVY)
	prop("dungeon_remastered/crates_stacked",p+UP*1.95,0,1.4)

func shaft(p: Vector3):
	for i in [-1,1]:
		var foot := p+Vector3(i*1.58,0,0)
		box(foot,Vector3(0.58,7.3,4.8),NAVY)
		for j in 5:
			box(foot+UP*(0.35+j*1.5),Vector3(0.65,0.23,4.91),GOLD,0,"",false)
	spot("chimney",p+UP*6.7,1.25)
	road("hill8","chimney","jump")

var hazards := []

func climate():
	if world==3:
		for j in [1,2,3]:
			zone("ice",nodes[j]-UP*0.1,Vector3(11,0.45,11))
	if world in [9,17]:
		var gust := Vector3(0.75+1.35*Yard.hard,0,0)
		zone("wind",nodes[1]-UP*0.2,Vector3(11,7.2,17),{"push":gust})
		for side in [-1.0,1.0]:
			var p: Vector3 = nodes[1]+Vector3(-4,0,3*side)
			beam(p,p+UP*3.8,0.09,0.09,NAVY)
			flags(p+UP*3.7,p+UP*3.7+gust.normalized()*2.3)
	if world in [0,2,5,8,9,11,12,14,17] or Yard.hard>0.65:
		sweeper(5)
	if Yard.hard>0.55:
		sweeper(7)

func sweeper(i: int):
	var pivot := Node3D.new()
	add_child(pivot)
	pivot.position = nodes[i]+Vector3(-3,0,0)
	hazards.append(pivot)
	Yard.thing(pivot,"rotating red arm",{"hurts":true,"size":Vector3(7.8,1,7.8)})
	if not seen:
		return
	var m := Make.new()
	m.color = Color("102644")
	m.turned("metal",Vector3.ZERO,[[0.62,0],[0.52,0.21],[0.32,0.91],[0.18,1.09]])
	m.color = Color("ffb029")
	m.ring("gold",UP*0.86,0.39,0.095)
	m.color = Color("ed263f")
	m.tube("paint",Vector3(-3.9,0.56,0),Vector3(3.9,0.56,0),0.17)
	for j in [-1,1]:
		m.color = Color("fff7bd")
		for k in 5:
			var x: float = j*(0.61+k*0.67)
			m.tube("glow",Vector3(x,0.56,0),Vector3(x+0.23*j,0.56,0),0.18)
		m.color = Color("e53b2a")
		m.turned("paint",Vector3(3.8*j,0.26,0),[[0.08,0],[0.29,0.26],[0.26,0.51],[0.03,0.69]],6)
	pivot.add_child(m.node())
	rim(pivot.position+UP*0.055,4.07,0.07,RED)

func sweep():
	for pivot in hazards:
		var a: float = elapsed*(0.95+1.25*Yard.hard)
		pivot.rotation.y = a
		var off: Vector3 = (Yard.me.position-pivot.position).rotated(UP,-a)
		if absf(off.z)<0.44 and absf(off.x)<4.11 and off.y<0.82 and off.y> -1.0:
			Yard.me.take_hit(0.1+0.12*Yard.hard,pivot,"caught by a sweeper",3.8)

