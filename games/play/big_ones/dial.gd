extends Node3D

const B = preload("res://play/big_ones/book.gd")
const Make = preload("res://kit/items_make.gd")
const Islands = preload("res://play/big_ones/islands.gd")
const Marks = preload("res://kit/marks.gd")
const UP = Vector3.UP
const GOLD = Color("ffbe52")
const BLUE = Color("52fbff")
const PEARL = Color("ffeab5")
const RED = Color("ff5034")

var g
var b
var h
var scene
var chimes
var hero
var foe
var mate
var images = []
var props = []
var ray
var eye
var shadow
var shade
var swoosh
var attack_time = 0.0
var falling = 0.0
var hero_cog
var wake
var wave_flash
var hit_arc
var cords
var hot = []
var in_hand
var offhand
var iris
var was_phase = 0

func rebuild(game):
	g = game
	h = g.h
	b = g.b
	for n in get_children(): n.free()
	for n in g.cam.get_children(): n.free()
	props.clear()
	images.clear()
	attack_time = 0.0
	falling = 0.0
	hot.clear()
	scene = Islands.new()
	add_child(scene)
	scene.create(g)
	chimes = preload("res://play/big_ones/chimes.gd").new()
	add_child(chimes)
	hero = person(h.body[1],h.tall)
	var token = Make.new()
	token.color = GOLD
	token.cut("gold",Vector3.ZERO,Make.gear(0.35),0.09)
	token.color = BLUE
	token.cut("glow",Vector3.BACK*0.05,Make.star(0.23,0.4,4),0.035)
	hero_cog = token.node()
	hero.add_child(hero_cog)
	hero_cog.position = Vector3(0,h.tall*0.48,0.41)
	hero_cog.hide()
	for q in g.bombs:
		var spark = Make.new()
		spark.color = Color("ff9e39")
		spark.cut("glow",Vector3.ZERO,Make.star(0.18,0.51,6),0.068)
		var flare = spark.node()
		add_child(flare)
		hot.append(flare)
	var equip = h.arm[1]
	if equip:
		hold(hero,equip,0.97*h.tall/1.7 if g.weapon==2 else 0.0,g.weapon==3)
		if g.weapon==0: hold(hero,"adventurers_2.0/shield_round",h.tall*0.5,true)
	if h.eyes: first_person()
	shadow = contact(0.58)
	swoosh = arc(BLUE,1.0)
	foe = person(b.data[1],b.tall)
	foe.visible = g.mode!="home"
	shade = contact(b.rad*1.25)
	shade.visible = foe.visible
	ray = beam(RED,0.09)
	hit_arc = arc(RED,1.0)
	wake = arc(Color("fcb65c"),1.0)
	wave_flash = arc(Color("fcb65c"),1.0)
	was_phase = 0
	if not foe.visible: return
	if b.helper:
		mate = person(b.helper,2.45 if b.kind!=B.TWINS else 3.35)
		if b.kind==B.PUPPET:
			hold(mate,"adventurers_2.0/sword_1handed",1.8)
			cords = beam(GOLD,0.025)
	for c in b.copies:
		var copy = person(b.data[1],b.tall)
		for m in copy.find_children("*","MeshInstance3D",true,false):
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		images.append(copy)
	rig()
	motion()

func person(id,tall):
	var a = scene.prop(self,id,Vector3.ZERO,tall)
	for m in a.find_children("*","MeshInstance3D",true,false):
		if preload("res://kit/hero_look.gd").TOOLS.search(m.name.to_lower()): m.hide()
	play(a,"idle")
	return a

func hold(n,id,tall=0.0,off=false):
	var sk = n.find_children("*","Skeleton3D",true,false)
	if sk.is_empty(): return
	var bones = sk[0]
	var i = -1
	for w in ["handslot","hand","fist","wrist","lowerarm"]:
		for j in bones.get_bone_count():
			var l = str(bones.get_bone_name(j)).to_lower()
			var letter = "l" if off else "r"
			if w in l and "ik" not in l and (("left" if off else "right") in l or l.ends_with("."+letter) or l.ends_with("_"+letter)):
				i=j
				break
		if i>=0: break
	if i<0: return
	var bone = BoneAttachment3D.new()
	bones.add_child(bone)
	bone.bone_idx = i
	var rest = n.global_transform.affine_inverse()*bones.global_transform*bones.get_bone_global_rest(i)
	var hand = scene.group(bone)
	hand.basis = rest.basis.inverse()*Basis(Vector3.RIGHT,-PI/2)
	if not off and ("spear" in id or "staff" in id):
		hand.rotate_object_local(Vector3.RIGHT,0.44)
	if "lowerarm" in bones.get_bone_name(i).to_lower():
		var ext = Vector3(-0.48 if off else 0.48,-0.79,-0.19)
		hand.position = rest.basis.inverse()*ext
	var tool = scene.prop(hand,id,Vector3.ZERO,tall)
	var size = Lib.size(tool)
	tool.position.y = -size.y*(0.29 if "spear" in id or "staff" in id else 0.12)
	if "shield" in id:
		hand.basis = rest.basis.inverse()*Basis.looking_at(UP,Vector3.RIGHT)
		tool.position.y = -size.y*0.5
	if "bow" in id:
		tool.rotation = Vector3(PI/2,0,0)

func play(n,clip,duration=0.0,speed=1.0):
	if n.get_meta("clip","")==clip: return
	n.set_meta("clip",clip)
	var t = Lib.play(n,clip,0.1,speed)
	if t>0 and duration>0:
		Lib.play(n,clip,0.07,speed*t/duration)

func swing(which,t):
	chimes.play("wind",0.8 if which=="heavy" else 1.5,-12)
	attack_time = t
	var clip = "heavy" if which=="heavy" else "attack"+str(h.chain+1)
	if g.weapon==3: clip="bow_shoot" if Lib.has(hero,"bow_shoot") else "shoot"
	elif g.weapon==4: clip="kick" if which=="heavy" else "punch"
	elif g.weapon==5: clip="cast"
	if which=="spark": clip="throw"
	hero.set_meta("clip","")
	play(hero,clip,t)

func rig():
	match b.kind:
		B.KNIGHT: hold(foe,"adventurers_2.0/sword_2handed_color",4.3)
		B.AXE:
			for m in foe.find_children("*","MeshInstance3D",true,false):
				if "weapon" in m.name.to_lower(): m.hide()
			for off in [false,true]: hold(foe,"adventurers_2.0/axe_1handed",2.46,off)
		B.CHIME,B.WITCH:
			hold(foe,"adventurers_2.0/staff",4.2)
		B.HUNTER: hold(foe,"adventurers_2.0/sword_1handed",1.95)
		B.TOWER:
			var tower = Make.new()
			tower.color = Color("72363b")
			tower.turned("wood",UP*3.0,[[1.55,0],[1.5,0.25],[1,0.43],[1,1.45],[1.5,1.57],[1.5,1.76],[0,1.79]],8,true)
			tower.color=GOLD
			for x in [-0.58,0.58]:
				tower.tube("gold",Vector3(x,0,-1.7),Vector3(x,4.9,-1.7),0.08)
			for j in 11:
				tower.tube("wood",Vector3(-0.63,0.32+j*0.42,-1.71),Vector3(0.63,0.32+j*0.42,-1.71),0.083)
			foe.add_child(tower.node())
			scene.prop(foe,"holiday_bits/bell",UP*4.66,1.75)
		B.GIANT:
			for side in [-1,1]:
				var knot = Make.new()
				knot.color = GOLD
				for x in [-1,1]:
					knot.ring("glow",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3(x*0.22,0,0)),0.22,0.057,14)
					knot.tube("gold",Vector3.ZERO,Vector3(x*0.28,-0.31,-0.21),0.07)
				var k = knot.node()
				foe.add_child(k)
				k.position = Vector3(side*0.91,0.57,-0.98)
				props.append(k)
		B.CRAB,B.LENS,B.STONE:
			var m = Make.new()
			var r = 0.54
			m.color = GOLD
			m.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.ZERO),r,0.098)
			m.color = BLUE
			m.ball("glow",Vector3.ZERO,r,1,12)
			eye = m.node()
			foe.add_child(eye)
			eye.position = {B.CRAB:Vector3(0,1.42,1.35),B.LENS:Vector3(0,2.71,-1.1),B.STONE:Vector3(0,2.5,-1.96)}[b.kind]
			if b.kind==B.STONE:
				var lid = Make.new()
				lid.color = Color("343147")
				lid.cut("stone",Vector3.ZERO,Make.gear(0.98,10,0.1),0.22)
				lid.color=GOLD
				lid.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.FORWARD*0.17),0.8,0.092,16)
				lid.tube("gold",Vector3(-0.56,0,-0.19),Vector3(0.56,0,-0.19),0.062)
				iris = lid.node()
				foe.add_child(iris)
				iris.position = eye.position+UP*0.14
		B.FROG:
			scene.prop(foe,"ultimaterpg/crown2",UP*3.42,0.97)

func motion():
	if not is_instance_valid(foe) or not is_instance_valid(b) or b!=g.b: return
	match b.state:
		"hunt": play(foe,"walk",0,1.26)
		"wind":
			var clip = "attack1"
			if b.attack in ["charge","rush","stomp","slam","quake","whirl","dive","leap"]:
				clip = "heavy" if Lib.has(foe,"heavy") else "attack2"
			if b.attack in ["mirror","ray","salvo","ice","hymn","mine","drain","rain","pull","roots","nova","gulp"]:
				clip = "cast" if Lib.has(foe,"cast") else ("taunt" if Lib.has(foe,"taunt") else "attack2")
			if b.kind==B.KNIGHT: clip = "heavy" if b.attack=="cleave" else "attack2"
			if b.attack=="rush" and Lib.has(foe,"eat"): clip="eat"
			play(foe,clip,b.span*(2.75 if b.kind==B.KNIGHT else 1.33))
		"live":
			chimes.play("drum",1.16 if b.move[3]>6 else 0.82,-8)
			foe.set_meta("clip","")
			play(foe,b.move[5],maxf(0.6,b.span*1.2))
		"rest": play(foe,"hit" if b.open>0 else "idle",b.span)
		"rise": play(foe,"cheer",b.span)
		"fallen": play(foe,"die",1.4)

func first_person():
	in_hand = scene.group(g.cam)
	offhand = scene.group(g.cam)
	for left in [false,true]:
		var hand = offhand if left else in_hand
		var glove = Make.new()
		glove.color=Color("3b314b")
		glove.tube("paint",Vector3(-0.11 if left else 0.11,-0.18,0.43),Vector3(0,0,0.05),0.107,9,0.08)
		glove.color=Color("a04a3b")
		glove.turned("paint",Vector3.ZERO,[[0.065,-0.1],[0.105,-0.07],[0.095,0.071],[0.067,0.092],[0,0.092]],8,true)
		glove.color=GOLD
		glove.tube("gold",Vector3(0,-0.034,0.143),Vector3(0,-0.01,0.088),0.097,10)
		glove.color=Color("db875c")
		for j in 4:
			glove.box("paint",Vector3(0.005,(j-1.5)*0.046,-0.072),Vector3(0.157,0.044,0.071),0.012)
		glove.box("paint",Vector3(0.072 if left else -0.072,0.038,-0.049),Vector3(0.074,0.108,0.079),0.022)
		hand.add_child(glove.node())
	if h.arm[1]:
		var tool = scene.prop(in_hand,h.arm[1],Vector3.ZERO,[1.1,1.85,0.93,0.0,0.0,1.46][g.weapon])
		if g.weapon==3: tool.rotation.x=PI*0.5
		else: tool.position = Vector3(0,-0.14,0)
	if g.weapon==0:
		var shield = scene.prop(offhand,"adventurers_2.0/shield_round",Vector3(0,-0.23,-0.12),0.61)
		shield.rotation.y = -0.54

func wrists():
	var swing = maxf(0,h.slash)/0.22
	var ready = 1.0 if h.attack else 0.0
	var block = 1.0 if h.guard else 0.0
	var stride = sin(g.time*13)*minf(h.velocity.length(),6)*0.003
	in_hand.position = Vector3(0.45,-0.36+stride+h.sip*0.36,-0.71)
	offhand.position = Vector3(-0.52+block*0.24,-0.49+block*0.35-stride,-0.72)
	offhand.visible = g.weapon in [0,4] or h.guard
	offhand.rotation = Vector3(-0.18,0.35,-0.37)
	if g.weapon==4:
		in_hand.position += Vector3(-0.22,0.12,-0.37)*swing+UP*block*0.26
		in_hand.rotation = Vector3(-0.12,-0.33,0.4)
	else:
		in_hand.position += Vector3(-0.17,0.22,-0.12)*swing
		in_hand.rotation = Vector3(-0.52+ready*0.37-swing*0.68,0.16,0.28+0.95*swing)
		if g.weapon in [1,2,5]:
			in_hand.position += Vector3(0.143,-0.11,0)
			in_hand.rotation.z -= 0.24
			in_hand.rotation.x -= 0.35
			if g.weapon==2: in_hand.rotation.y -= 0.23
		if g.weapon==3: in_hand.rotation = Vector3(0,0,0.34)
		if h.guard: in_hand.rotation.z = 1.08

func material(color,light=0.0):
	var m = StandardMaterial3D.new()
	m.albedo_color = color
	if light>0:
		m.emission_enabled = true
		m.emission = color
		m.emission_energy_multiplier = light
	if color.a<1.0: m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	return m

func mesh(parent,geom,mat):
	var obj = MeshInstance3D.new()
	parent.add_child(obj)
	obj.mesh = geom
	obj.material_override = mat
	obj.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	return obj

func contact(r):
	var geom = CylinderMesh.new()
	geom.height = 0.016
	geom.top_radius = r
	geom.bottom_radius = r
	return mesh(self,geom,material(Color(0.08,0.04,0.12,0.38)))

func beam(color,r):
	var geom = CylinderMesh.new()
	geom.top_radius = r
	geom.bottom_radius = r
	var n = mesh(self,geom,material(color,2.1))
	n.hide()
	return n

func link(n,a,p):
	var d = p-a
	n.visible = d.length_squared()>0.0001
	if not n.visible: return
	n.position = a+d*0.5
	n.basis = Basis(Quaternion(UP,d.normalized())).scaled_local(Vector3(1,d.length()*0.5,1))

func arc(color,r):
	var mesh = ImmediateMesh.new()
	var mat = material(Color(color,0.63),1.3)
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLE_STRIP,mat)
	for i in 29:
		var v = Vector3.FORWARD.rotated(UP,lerpf(-1.48,1.48,i/28.0))
		mesh.surface_add_vertex(v*r)
		mesh.surface_add_vertex(v*r*(1.0-sin(PI*i/28)*0.19))
	mesh.surface_end()
	var n = MeshInstance3D.new()
	n.mesh = mesh
	n.hide()
	add_child(n)
	return n

func projectile(s):
	var k = s.kind
	var n = s.node
	if k=="wave":
		var hoop = TorusMesh.new()
		hoop.inner_radius=0.94
		hoop.outer_radius=1.04
		mesh(n,hoop,material(Color("ff7032"),1.9)).position.y = 0.1
		return
	var m = Make.new()
	m.color = BLUE if s.friend else RED
	if k in ["thorn","ember","root","venom"]:
		m.color = {"ember":RED,"root":Color("ff8740"),"venom":Color("8bd745"),"thorn":Color("cb3352")}[k]
		m.ring("glow",UP*0.04,s.r,0.06)
		for i in 9:
			var v = Vector3.FORWARD.rotated(UP,i*2.45)*(i/6.8)
			m.tube("glow" if k=="ember" else "paint",v,v+UP*(0.61+0.35*sin(i))+v*0.22,0.26,5,0)
	elif k in ["ice","rock"]:
		m.color = Color("8bdcff") if k=="ice" else Color("5b3638")
		m.turned("stone",Vector3.ZERO,[[0,-0.85],[0.61,0.08],[0.39,0.66],[0,0.82]],6,true)
	else:
		var r = 0.11 if s.friend else 0.31
		m.tube("glow",Vector3.BACK*r*3,Vector3.FORWARD*r*1.7,r,8,r*0.21)
		m.color = PEARL
		m.ball("glow",Vector3.ZERO,r*0.79)
		if s.v.length()>0: n.basis=Basis.looking_at(s.v,Vector3.RIGHT if absf(s.v.normalized().y)>0.98 else UP)
	n.add_child(m.node())

func glint(n,remaining):
	if remaining>0.0:
		Marks.glow(n,Color("ffdaa4"),minf(0.36,remaining*4.0))
	elif n.get_meta("lit",false):
		Marks.glow(n,Color.WHITE,0)
	else: return
	n.set_meta("lit",remaining>0)

func update_frame(dt):
	chimes.tick(g,dt)
	attack_time -= dt
	hero.position = h.position
	hero.rotation = h.rotation
	hero.visible = not h.eyes and not (g.mode=="fight" and b.swallowed)
	shadow.position = g.flat(h.position)+UP*(g.floor_at(h.position)+0.019)
	if h.eyes: wrists()
	hero_cog.visible = g.mode in ["choose","place","work","home"]
	hero_cog.rotation.z = g.time*1.54
	for i in hot.size():
		var q = g.bombs[i]
		hot[i].visible = q.live and q.hot>0
		if hot[i].visible:
			hot[i].position = q.node.position+UP*0.62
			hot[i].rotation = Vector3(0,h.yaw,g.time*5.1)
	if g.mode=="dead": play(hero,"die",1.46)
	elif g.mode=="work": play(hero,("hammer" if Lib.has(hero,"hammer") else "attack1") if g.workshop==0 else "pick",0.86)
	elif g.mode=="travel": play(hero,"wave",0.8)
	elif g.mode=="finish": play(hero,"cheer")
	elif h.climbing: play(hero,"climb")
	elif h.stun>0: play(hero,"hit",0.38)
	elif h.roll>0: play(hero,"roll",0.46)
	elif h.sip>0: play(hero,"eat",0.65)
	elif h.guard: play(hero,"block")
	elif attack_time<=0:
		if not h.grounded: play(hero,"jump" if h.velocity.y>0 else "fall")
		elif h.velocity.length_squared()>0.65: play(hero,"run",0,1.36)
		else: play(hero,"idle")
	glint(hero,h.flashed)
	swoosh.visible = h.slash>0
	if swoosh.visible:
		swoosh.position = h.position+UP*1.03
		swoosh.rotation = Vector3(-0.12,h.rotation.y+(h.slash-0.11)*8,0.21)
		swoosh.scale = Vector3.ONE*(h.arm[2]+0.23)
	scene.update(dt)
	if g.mode in ["home","finish"] or not foe.visible: return
	foe.position = b.position
	foe.rotation = b.rotation
	foe.scale = Vector3.ONE
	shade.position = g.flat(b.position)+UP*0.017
	if b.hp<=0:
		glint(foe,b.flashed-falling)
		for c in images: c.hide()
		ray.hide()
		if b.kind==B.PUPPET: cords.hide()
		hit_arc.hide()
		wake.hide()
		wave_flash.hide()
		falling += dt
		if falling>0.46:
			foe.scale = Vector3.ONE*maxf(0.01,1-(falling-0.46)*2.05)
		if falling>0.96:
			foe.hide()
			shade.hide()
		return
	var t = clampf(b.age/b.span,0,1)
	if b.state=="wind":
		var curl = {"rush":-0.21,"quake":-0.28,"stomp":-0.25,"dive":0.39,"thrust":-0.17,"leap":-0.27,"gulp":0.31}.get(b.attack,0.16)
		foe.rotation.x = t*curl
		foe.rotation.z = t*(0.29 if b.attack in ["slash","whirl","cleave"] else 0)
		if b.attack in ["whirl","slash","pinch"]: foe.rotation.y += t*0.72
		if b.attack in ["leap","dive","stomp","quake"]: foe.scale.y = 1.0-t*0.15
		foe.position += b.forward*(-t*0.37)
	elif b.state=="live":
		foe.rotation.x = -sin(t*PI)*0.27
		if b.attack=="whirl": foe.rotation.y += t*TAU*2
	elif b.state=="rest":
		foe.rotation.x = -0.12*sin(t*PI)
		if b.open>0: foe.rotation.x = -0.34
		if b.flinch>0: foe.position -= b.forward*b.flinch*1.15
	if b.kind==B.GIANT and b.knots==0:
		foe.rotation.x = 0.92
		foe.position.y += 0.16
	if b.kind==B.TOWER: foe.rotation.x = 0
	glint(foe,b.flashed)
	attack_fx(t)
	if b.kind==B.GIANT:
		for i in 2: props[i].visible = b.knots>1-i
	if b.kind in [B.LENS,B.STONE]:
		eye.visible = b.open<=0 if b.kind==B.LENS else b.can_hit()
		if b.kind==B.STONE: iris.visible = not eye.visible
	ray.hide()
	if b.state=="live" and b.attack=="ray":
		link(ray,b.position+UP*2.51,b.ray_end)
	if b.helper:
		mate.visible = b.has_helper()
		if b.has_helper():
			mate.transform = b.mate.transform
			play(mate,"attack2" if b.other_time<0.83 else "walk")
			glint(mate,b.other_flash)
		if b.kind==B.PUPPET:
			if b.has_helper(): link(cords,b.position+UP*3.27,mate.position+UP*2.36)
			else: cords.hide()
	for i in images.size():
		images[i].visible = b.copies[i].visible
		images[i].transform = b.copies[i].transform
		play(images[i],"attack1" if b.state=="wind" else "idle")
	for s in g.shots:
		if s.kind=="wave":
			s.node.visible=s.r>0.01
			s.node.scale = Vector3(maxf(0.01,s.r),1,maxf(0.01,s.r))
		if s.kind in ["ember","root","thorn","venom"]:
			s.node.scale.y=clampf(s.age*1.53,0.03,1.0)*(0.87+0.16*sin(s.age*14))


func attack_fx(t):
	var live = b.state=="live"
	hit_arc.visible = live and b.attack in ["slash","cleave","pinch","whirl","kick"]
	if hit_arc.visible:
		hit_arc.position = b.position+UP*1.3
		hit_arc.rotation.y = foe.rotation.y+lerpf(1.5,-1.5,t)
		hit_arc.rotation.z = 0.08
		hit_arc.scale = Vector3.ONE*b.move[3]
	var pull = live and b.attack in ["drain","pull","gulp"]
	for i in 2:
		var effect = [wake,wave_flash][i]
		effect.visible = pull
		if pull:
			var u = fposmod(t*3+i*0.5,1)
			effect.position = b.position+UP*(0.3+u*1.3)
			effect.scale = Vector3.ONE*lerpf(6,1.1,u)
			effect.rotation.y = b.rotation.y
	if was_phase!=b.phase:
		was_phase = b.phase
		if was_phase>1: g.burst(b.position+UP*2.6,"stars",1.45)
	if b.attack in ["stomp","quake","slam","leap","dive"] and live and (b.left<0.018 if b.attack in ["leap","dive"] else b.age<0.012):
		Marks.wave(self,b.position,3.7,0.33)
