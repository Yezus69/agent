extends "res://play/many_bodies/isles.gd"

const Marks = preload("res://kit/marks.gd")
const SIGIL := {"star":Color("ffbd29"),"moon":Color("7ce9ff"),"heart":Color("ff4463")}
var avatar: Node3D
var skin: Node3D
var shadow: Node3D
var threat: Node3D
var patch: Node3D
var cargo: Node3D
var line: Node3D
var last := ""
var status: Node3D
var items := []
var link: Node3D
var wheels := []
var next_dust := 0.0
var key: Node3D
var crest: Node3D
var arch: Node3D

func dress(g,number: int):
	scenery(g,number)
	var p = g.player
	avatar = node(p)
	avatar.visible = not g.eye
	shape(p)
	shadow = _shadow(self,clampf(p.height*.35,.39,.84),true)
	if g.task=="pins":
		for j in 3:
			var b: RigidBody3D = g.pins[j]
			if b.get_child_count()==1: skittle(b)
		arch = node(self,g.home)
		bell(arch)
	for hurdle in g.hurdles:
		var rail := Make.new()
		for s in [-1,1]:
			rail.color = INK
			rail.tube("wood",Vector3(5*s,0,0),Vector3(5*s,1.26,0),.13)
			rail.color = RED
			rail.ball("glow",Vector3(5*s,1.26,0),.21)
		rail.color = RED
		rail.box("paint",Vector3.UP*.38,Vector3(11.3,.4,.32))
		rail.color = IVORY
		for i in range(-8,9):
			rail.box("glow",Transform3D(Basis(Vector3.FORWARD,-.37),Vector3(i*.65,.38,0)),Vector3(.33,.395,.338))
		hurdle.add_child(rail.node())
	for item in g.goal:
		var n: Node3D = item.node
		var k: String = item.kind
		var m := Make.new()
		var spin := node(n)
		items.append(spin)
		match k:
			"pin","torch","ring","raft":
				m.color = GOLD if k!="ring" else MINT
				var r := 3.55 if k=="ring" else (1.65 if k=="raft" else .97)
				m.ring("glow",Vector3.UP*.044,r,.062,48)
				m.color = INK
				m.ring("paint",Vector3.UP*.036,r+.105,.051,48)
				if k=="torch":
					m.color = INK
					m.turned("metal",Vector3.ZERO,[[.49,0],[.53,.18],[.21,.45],[.11,1.17],[.48,1.51],[.48,1.68],[0,1.68]])
					m.color = GOLD
					m.ring("gold",Vector3.UP*1.64,.49,.072)
					m.ring("gold",Vector3.UP*1.2,.23,.073)
					m.color = MINT
					m.cut("glow",Vector3.UP*2.1,Make.shape("diamond",.33))
				spin.add_child(m.node())
			"sun":
				gem(spin,"sun")
				_shadow(n,.36)
			"flag":
				flag(n)
			"heart","star","moon":
				gem(spin,k)
			"heart nest","star nest":
				m.color = INK
				m.turned("paint",Vector3.ZERO,[[1,0],[.88,.35],[.97,.61],[0,.61]])
				m.color = SIGIL[k.split(" ")[0]]
				m.ring("glow",Vector3.UP*.62,.92,.075)
				m.cut("glow",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.UP*.64),Make.shape(k.split(" ")[0],.68))
				n.add_child(m.node())
			"bell":
				arch = n
				bell(n)
			"barrier":
				m.color = Color("4f3356")
				for j in range(-5,6):
					m.box("wood",Vector3(j,1.69,0),Vector3(.71,3.38,.32))
					m.color = Color("e55172") if j%2==0 else Color("944660")
				m.color = GOLD
				for h in [.32,2.91]: m.box("gold",Vector3(0,h,0),Vector3(11,.19,.48))
				m.color = IVORY
				m.cut("glow",Vector3(0,1.6,.26),Make.star(.82,0.54,4))
				spin.add_child(m.node())
			"hare":
				var hare := model(n,"rabbit/rabbit_run_7ab75a9c",Vector3.ZERO,1.46)
				Lib.play(hare,"run")
				m.color = GOLD
				m.ring("glow",Vector3.UP*1.8,.41,.055)
				n.add_child(m.node())
	if g.hunter:
		threat = model(g.hunter,"golem/golem_t_pose_55583851" if g.task=="keeper" else "cute_monsters/bat",Vector3.ZERO,3.8 if g.task=="keeper" else 1.72)
		_shadow(g.hunter,1.17 if g.task=="keeper" else 0.77)
		if g.task=="keeper":
			crest = node(g.hunter)
			var crown := Make.new()
			crown.color = GOLD
			crown.ring("gold",Vector3.UP*4.24,.77,.1)
			for i in 6:
				var a := TAU*i/6
				crown.cut("glow",Transform3D(Basis(Vector3.UP,a),Vector3(sin(a)*.76,4.37,cos(a)*.76)),Make.shape("diamond",.31))
			crest.add_child(crown.node())
	if g.rival:
		var racer := model(g.rival,"ultimate_animated_animals/deer",Vector3.ZERO,1.95)
		Lib.play(racer,"sprint",.1,1.8)
		_shadow(g.rival,.61)
	animate(g,0)

func _shadow(n: Node3D,r: float,hero := false) -> Node3D:
	var stain := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.size = Vector2.ONE*r*3.4
	stain.mesh = plane
	var effect := Shader.new()
	effect.code = """shader_type spatial;
	render_mode unshaded,depth_draw_never;
	uniform bool hero;
	void fragment(){
		float r=length(UV-.5);
		float f=(1.-smoothstep(.32,.35,r))*smoothstep(.29,.308,r);
		ALBEDO=mix(vec3(.017,.009,.036),vec3(1.,.87,.36),hero?f:0.);
		ALPHA=.52*(1.-smoothstep(.03,.44,r))+(hero?.85*f:0.);
	}"""
	stain.material_override = shade(effect,{"hero":hero})
	n.add_child(stain)
	stain.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	stain.position.y = .031
	return stain

func skittle(b: RigidBody3D):
	var m := Make.new()
	m.color = IVORY
	m.turned("shiny",Vector3.DOWN*.95,[[0,0],[.38,0],[.45,.08],[.51,.45],[.49,.7],[.28,1.21],[.24,1.36],[.29,1.54],[.28,1.73],[.19,1.86],[0,1.92]],24)
	m.color = RED
	m.turned("paint",Vector3.DOWN*.95,[[.37,1.06],[.29,1.23],[.27,1.35],[.31,1.55]],24)
	m.color = GOLD
	m.ring("gold",Vector3.UP*.34,.28,.035)
	m.ring("gold",Vector3.DOWN*.8,.49,.04)
	m.color = INK
	for j in [-1,1]:
		m.ball("paint",Vector3(.15*j,-.27,.47),.062,1.65)
	m.color = RED
	m.cut("paint",Vector3(0,-.36,-.5),Make.star(.29),.044)
	b.add_child(m.node())

func bell(n: Node3D):
	var m := Make.new()
	m.color = RED
	for s in [-1,1]:
		m.tube("wood",Vector3(s*1.74,0,0),Vector3(s*1.74,4.7,0),.18)
		m.color = INK
		m.tube("metal",Vector3(s*1.74,0,0),Vector3(s*1.74,.49,0),.23)
		m.color = RED
	m.box("wood",Vector3.UP*4.22,Vector3(4.55,.41,.45))
	m.color = GOLD
	m.box("gold",Vector3.UP*4.53,Vector3(4.83,.23,.49))
	m.ball("gold",Vector3.UP*1.24,.28)
	n.add_child(m.node())
	model(n,"bell/bell_528a4d85",Vector3.UP*1.36,2.79)

func flag(n: Node3D):
	var m := Make.new()
	m.color = INK
	m.turned("paint",Vector3.ZERO,[[.57,0],[.45,.24],[.2,.4],[.074,.48],[.074,3.72]])
	m.color = GOLD
	m.ball("gold",Vector3.UP*3.8,.18)
	m.color = RED
	m.cut("cloth",Vector3.UP*2.94,PackedVector2Array([Vector2(0,.73),Vector2(1.9,.73),Vector2(1.49,.07),Vector2(1.95,-.58),Vector2(0,-.58)]))
	m.color = IVORY
	m.cut("glow",Vector3(.72,3,0),Make.star(.49),.13)
	m.ring("glow",Vector3.UP*.04,1.25,.06)
	n.add_child(m.node())

func gem(n: Node3D,k: String):
	var m := Make.new()
	m.color = INK
	m.cut("paint",Vector3.ZERO,Make.shape(k,.85),.19)
	m.color = SIGIL.get(k,GOLD)
	m.cut("glow",Vector3.ZERO,Make.shape(k,.75),.22)
	if k=="sun":
		m.color = IVORY
		m.cut("glow",Vector3.ZERO,Make.circle(.4),.24)
		m.color = INK
		for s in [-1,1]: m.ball("paint",Vector3(.12*s,.04,.117),.051,2.)
	m.color = GOLD
	m.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.ZERO),1,.037)
	n.add_child(m.node())

func shape(p):
	var k: String = p.kind
	if k=="Roo" or k=="Mole":
		skin = critter(k=="Roo")
		avatar.add_child(skin)
	else:
		var tall: float = p.height if k!="Rider" else 1.85
		skin = model(avatar,p.data[0],Vector3.ZERO,tall)
	match k:
		"Rider":
			var rider := model(avatar,"ultimate_animated_characters/cowboy_female",Vector3(0,.65,.14),1.69)
			Lib.play(rider,"sit")
		"Axle":
			var m := Make.new()
			m.color = INK
			m.box("metal",Vector3.UP*.32,Vector3(1.2,.31,1.13))
			for x in [-.56,.56]:
				for z in [-.36,.36]:
					var axle := node(avatar,Vector3(x,.34,z))
					wheels.append(axle)
					model(axle,"wheel/wheel_456d78b1",Vector3.DOWN*.34,.68)
			skin.position.y = .35
			avatar.add_child(m.node())
		"Marble":
			skin.position.y = -p.height*.5
			avatar.position.y = p.height*.5
		"Skater":
			var m := Make.new()
			m.color = Color("c3efff")
			for s in [-1,1]: m.box("shiny",Vector3(.194*s,.079,0),Vector3(.06,.15,.64))
			skin.position.y = .13
			avatar.add_child(m.node())
		"Puppet","Spider":
			var m := Make.new()
			m.color = IVORY
			m.tube("glow",Vector3.ZERO,Vector3.UP,.022)
			line = m.node()
			add_child(line)
			var carriage := Make.new()
			carriage.color = GOLD
			carriage.box("paint",Vector3.ZERO,Vector3(.74,.49,.57))
			carriage.color = INK
			for i in [-1,1]:
				carriage.tube("metal",Vector3(.27*i,-.12,-.34),Vector3(.27*i,-.12,.34),.13)
			link = carriage.node()
			add_child(link)
		"Skiff": skin.position.y = -.29

func critter(roo: bool) -> Node3D:
	var m := Make.new()
	var coat := Color("ce6b37") if roo else Color("594567")
	var y := 1.37 if roo else .66
	m.color = coat
	m.ball("clay",Vector3(0,y*.55,0),.43,1.34 if roo else .95)
	m.ball("clay",Vector3(0,y,-.16),.39,.94)
	if roo: m.tube("clay",Vector3(0,.46,.2),Vector3(0,.16,1.15),.214,12,.029)
	m.color = IVORY
	m.ball("paint",Vector3(0,y,-.47),.19,.72)
	m.ball("paint",Vector3(0,y*.53,-.3),.26,1.23)
	m.color = INK if roo else RED
	m.ball("shiny",Vector3(0,y+.064,-.65),.1)
	for s in [-1.,1.]:
		m.color = INK
		m.ball("shiny",Vector3(s*.2,y+.121,-.47),.064,1.46)
		m.color = coat
		m.ball("clay",Vector3(s*.31,.23,0),.21,1.2)
		m.tube("clay",Vector3(s*.31,.11,.09),Vector3(s*.31,.098,-.46),.106)
		if roo:
			m.ball("clay",Transform3D(Basis(Vector3.FORWARD,s*.4),Vector3(.22*s,y+.36,-.08)),.107,2.79)
			m.color = RED
			m.ball("paint",Vector3(s*.391,.79,-.38),.195)
		else:
			m.color = Color("ee9991")
			m.ball("paint",Vector3(s*.51,.34,-.16),.18)
			for f in 3:
				m.color = IVORY
				m.tube("paint",Vector3(s*(.41+f*.105),.36,-.23),Vector3(s*(.41+f*.105),.26,-.49),.06,8,.018)
	m.color = Color("19c5bb")
	m.ring("paint",Vector3(0,y*.806,-.10),.35,.085)
	return m.node()


func animate(g,dt: float):
	var p = g.player
	var k: String = p.kind
	var t: float = g.age
	var v: float = g.flat(p.velocity)
	var move := "idle"
	if p.hurt>0: move = "hit"
	elif p.swing>p.data[13]*.4: move = "attack1"
	elif p.at_wall: move = "walk"
	elif p.ground<0: move = "jump" if p.velocity.y>0 else "fall"
	elif v>.1: move = "walk" if v<2 else "run"
	if k in ["Kite","Bee","Ghost"]: move = "fly"
	if k=="Goldfish": move = "swim"
	if k=="Skater": move = "idle"
	if k=="Axle": move = "idle" if move!="attack1" else "attack1"
	for wheel in wheels: wheel.rotate_x(-v*dt/.34)
	if k=="Marble":
		if v>.05:
			var local: Vector3 = p.basis.inverse()*Vector3(p.velocity.x,0,p.velocity.z)
			avatar.rotate(Vector3.UP.cross(local).normalized(),v*dt/.685)
	else:
		Lib.play(skin,move,.11,clampf(v/3.6,.85,1.78) if move in ["run","walk"] else 1.)
		var off := 0.0
		if k in ["Kite","Bee","Ghost","Magnet","Balloon"]: off=.41+.12*sin(t*4)
		if k=="Mole": off = -.7 if p.buried() else .06*absf(sin(17*t))
		if k=="Snowman": avatar.scale = Vector3.ONE*(1.-.58*p.melting)
		if k=="Ghost": avatar.scale = Vector3.ONE*(.71 if p.phase>0 else 1.)
		if k=="Magnet": avatar.rotation.z = sin(t*3.)*.32
		if k=="Goldfish": off = -.39+.079*sin(6*t)
		if k=="Jelly": avatar.scale.y = clampf(1.+p.velocity.y*.031,.82,1.22)
		if k=="Puppet": off = .19
		avatar.position.y = off
		avatar.rotation.x = clampf(p.velocity.y*.028,-.32,.28) - (.21 if p.strike else 0.)
		if p.at_wall: avatar.rotation.x = PI/2
		if k=="Skater" and p.ground<0: avatar.rotate_y(dt*11)
		else: avatar.rotation.y = 0.0
		if k=="Puppet": avatar.rotation.z = clampf(p.drift.x*.018,-.54,.54)
	if line:
		line.visible = p.kind=="Puppet" or (p.lift>0 and p.lift<1.0 and p.ground<0)
		line.position = p.position+Vector3.UP*(p.height*(.46 if k=="Spider" else .99))
		link.visible = line.visible
		link.position = _anchor(g,p.rope if k=="Spider" else p.position+p.drift*.03)
		var up: Vector3 = link.position-line.position
		if up.length()>.01: line.basis = Basis(Quaternion(Vector3.UP,up.normalized())).scaled_local(Vector3(1,up.length(),1))
	if p.strike:
		var colour: Color = RED if k in ["Wolf","Lynx","Mouse"] else (GOLD if k in ["Giant","Roo","Panda"] else MINT)
		Marks.wave(self,p.position,p.reach,.28,colour,.31)
		if k=="Frog":
			var m := Make.new()
			m.color = Color("ff5374")
			m.tube("paint",Vector3(0,.42,0),Vector3(0,.42,-p.reach),.083)
			m.ball("shiny",Vector3(0,.42,-p.reach),.185)
			var tongue := m.node()
			avatar.add_child(tongue)
			var tween := tongue.create_tween()
			tween.tween_property(tongue,"scale:z",.01,.19)
			tween.tween_callback(tongue.queue_free)
		if k in ["Snowman","Mole","Scoop","Marble","Skiff","Goldfish","Puffin"]:
			Marks.burst(self,p.position,"splash" if k in ["Skiff","Goldfish","Snowman"] else "dust",1.24)
		if k in ["Spider","Bee","Crab","Mouse","Lynx","Wolf","Kid","Spark","Roo","Panda","Giant"]:
			Marks.burst(self,p.position+Vector3.UP*p.height*.54+p.face*p.reach*.77,"sparks",.72,colour)
	if p.hurt>0 and not avatar.has_meta("ouch"):
		Marks.flash(avatar)
		avatar.set_meta("ouch",true)
	if p.hurt<=0 and avatar.has_meta("ouch"): avatar.remove_meta("ouch")
	var level := -40.
	for d in g.discs:
		if g.flat(p.position-d.node.position)<d.r and d.node.position.y<=p.position.y+.1:
			level=maxf(level,d.node.position.y)
	shadow.position = Vector3(p.position.x,level+.038,p.position.z)
	shadow.visible = level>-20 and not g.eye
	if v>2 and p.ground>=0 and next_dust<=t:
		next_dust = t+.16
		Marks.burst(self,p.position,"splash" if g.task=="tide" else "dust",.37)
	for j in items.size():
		var item: Dictionary = g.goal[j]
		if item.kind in ["heart nest","star nest"] and item.done and not item.node.has_meta("fitted"):
			item.node.set_meta("fitted",true)
			gem(node(item.node,Vector3.UP*1.68),item.kind.split(" ")[0])
		if item.kind in ["sun","heart","moon","star"]:
			items[j].position.y = 1.31+.19*sin(3*t+j)
			items[j].rotation.y = g.yaw+.46*sin(t*2+j)
			var shrink: float = clampf((g.cam.position.distance_to(items[j].global_position)-.42)*.335,.13,1.)
			items[j].scale = Vector3.ONE*shrink*(.7 if g.task=="deliver" and g.selected!=j else 1.)
		elif item.kind=="barrier" and item.done:
			items[j].position.y = move_toward(items[j].position.y,-3.4,dt*7)
		elif item.kind=="torch" and item.done and not item.node.has_meta("burn"):
			item.node.set_meta("burn",true)
			Marks.flame(node(item.node,Vector3.UP*1.65),1.78)
	if g.bag and not cargo:
		cargo = node(p,Vector3.UP*(p.height+1))
		gem(cargo,g.bag)
		cargo.scale *= .63
	if not g.bag and cargo:
		cargo.queue_free()
		cargo = null
	if arch: arch.visible = g.cam.position.distance_to(arch.position+Vector3.UP*2.4)>3.4
	if g.hunter: foe(g)

func foe(g):
	var s: String = g.state
	var boss: bool = g.task=="keeper"
	var clip := "idle"
	if s=="sleep": clip="sleep"
	elif s=="down": clip="die"
	elif s=="wind": clip="heavy"
	elif s in ["hunt","patrol"]: clip="run" if boss else "fly"
	elif s=="slam": clip="attack1"
	if g.flinch>0 and s!="down": clip="hit"
	if s!=last:
		if is_instance_valid(status): status.queue_free()
		status = null
		if patch:
			patch.queue_free()
			patch=null
		match s:
			"wind":
				patch = Marks.ground(self,"circle",g.lock,0,g.radius,90,RED)
				status = Marks.say(g.hunter,"!",5.0 if boss else 2.75,RED,0.)
			"slam":
				Marks.wave(self,g.lock,g.radius,.31,RED)
			"hunt":
				if last=="sleep": status = Marks.say(g.hunter,"!",2.75,RED)
			"sleep": status = Marks.say(g.hunter,"Z z",2.0,IVORY,0.)
			"stunned": status = Marks.dizzy(g.hunter,2.35,g.clock)
			"down":
				key = node(self,g.hunter.position+Vector3.UP*1.55)
				var m := Make.new()
				m.color = GOLD
				m.ring("glow",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.UP*.57),.45,.11)
				m.box("glow",Vector3.DOWN*.35,Vector3(.2,1.1,.18))
				m.box("glow",Vector3(.22,-.75,0),Vector3(.56,.22,.18))
				key.add_child(m.node())
		last = s
	if patch: patch.fill=1.-g.clock/g.warning
	if key: key.rotation.y = g.yaw+g.age*2
	if boss: crest.visible = s!="down"
	if not boss:
		var head: Vector3 = g.hunter.position+Vector3.UP*1.45
		var a: Vector3 = g.cam.position
		var b: Vector3 = g.player.position+Vector3.UP*g.player.height*.51
		var near_view := Geometry3D.get_closest_point_to_segment(head,a,b)
		threat.visible = g.eye or head.distance_to(near_view)>1.05 or head.distance_to(b)<1.4
	if not boss: threat.position.y = .08 if s in ["sleep","stunned"] else .65+.22*sin(g.age*5)
	Lib.play(threat,clip,.14,1.16)

func land(at: Vector3,v: float):
	if v< -5: Marks.burst(self,at,"dust",.69)

func reward(g):
	var p: Vector3 = g.player.position
	Marks.burst(self,p+Vector3.UP,"stars",1.48 if g.count>=g.need else 1.)
	if g.hunter and g.task=="keeper": Marks.flash(threat)
	if g.count>=g.need: Marks.wave(self,p,4.,.68,GOLD)

func rest(g,_dt: float):
	Lib.play(skin,"cheer" if g.cleared else "die")
	if g.task=="dawn" and g.cleared:
		g.goal[3].node.rotation.z = sin(g.wait*8)*.13
		if g.wait<2.1 and not key:
			key = node(self,g.home)
			gem(key,"sun")
			Marks.burst(self,g.home+Vector3.UP*4.7,"stars",2.1)
			g.song.play("bell",7,-6)
		if key:
			key.position.y = 4.7+2.25*minf(1.,(2.1-g.wait)*.75)
			key.scale = Vector3.ONE*minf(1.82,2.65-g.wait)
			key.rotation.y = g.cam.rotation.y
			if int(g.wait*60)%13==0: Marks.burst(self,key.position+Vector3.RIGHT*3.3*sin(g.wait*6),"stars",1.7)


func pull(at: Vector3,p: Node3D):
	var sun := node(self,at+Vector3.UP*1.3)
	gem(sun,"sun")
	var anim := sun.create_tween().set_parallel()
	anim.tween_property(sun,"position",p.position+Vector3.UP*.8,.19).set_trans(Tween.TRANS_QUAD).set_ease(Tween.EASE_IN)
	anim.tween_property(sun,"scale",Vector3.ONE*.14,.19)
	anim.chain().tween_callback(sun.queue_free)


func _anchor(g,at: Vector3) -> Vector3:
	var best := 1e8
	var anchor := Vector3.ZERO
	for i in g.discs.size():
		var a: Vector3 = g.discs[i].at+Vector3.UP*8.4
		var b: Vector3 = a+Vector3.FORWARD*5.
		if i<g.discs.size()-1: b = g.discs[i+1].at+Vector3.UP*8.4
		if g.discs.size()==1:
			a.z = 15.0
			b.z = -15.0
		var q := Geometry3D.get_closest_point_to_segment(at,a,b)
		if q.distance_squared_to(at)<best:
			best = q.distance_squared_to(at)
			anchor = q
	return anchor

