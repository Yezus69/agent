extends Node3D
const Birds = preload("res://play/night_porter/birds.gd")
const Make = preload("res://kit/items_make.gd")
const Hud = preload("res://play/night_porter/hud.gd")
const UP = Vector3.UP
const F = Vector3.FORWARD
const B = Vector3.BACK
const R = Vector3.RIGHT
var g
var player
var birds = []
var ui
var hostess
var light
var cart_body
var song
var pocket
var revealed = false
var actor

func setup(game):
	g = game
	if Lib.dark:
		set_process(false)
		return
	var env = Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color("322c54")
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("ffeeff")
	env.ambient_light_energy = 0.33
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.21
	env.tonemap_white = 5.5
	env.fog_enabled = true
	env.fog_light_color = Color("8d76af")
	env.fog_density = 0.0033
	env.ssao_enabled = true
	env.ssao_radius = 0.65
	env.ssao_intensity = 2.2
	env.glow_enabled = true
	env.glow_intensity = 0.43
	env.glow_bloom = 0.08
	env.glow_hdr_threshold = 1.01
	g.cam.environment = env
	light = OmniLight3D.new()
	light.light_color = Color("ffdfb1")
	light.light_energy = 2.95
	light.omni_range = 9.0
	light.shadow_enabled = true
	light.shadow_bias = 0.046
	add_child(light)
	player = cast(g.me,"Porter","Cap")
	shade(g.cart,1.92)
	cart_body = Birds.trolley()
	g.cart.add_child(cart_body)
	hostess = cast(stand(g.desk+F*1.96,PI),"Boss","Top hat",1.12)
	for v in g.suspects:
		v.bird = cast(v.node,v.scarf,v.hat,1,true)
	actor = g.suspects[g.culprit]
	var watch = Make.new()
	watch.color = Birds.G
	watch.ring("gold",Transform3D(Basis(R,PI/2),UP*0.166),0.059,0.018)
	watch.tube("gold",F*0.049,B*0.045,0.163,20)
	watch.color = Color("fff4c7")
	watch.tube("glow",F*0.059,F*0.048,0.132,20)
	watch.color = Color("241c39")
	watch.tube("paint",F*0.063,F*0.063+UP*0.1,0.012)
	watch.tube("paint",F*0.063,F*0.063+R*0.077,0.014)
	pocket = watch.node()
	actor.bird.body.add_child(pocket)
	pocket.position = F*0.452+UP*0.622
	pocket.visible = false
	for j in g.jobs:
		match j.kind:
			"Trunk":
				j.node.add_child(Lib.make("suitcase/leather_suitcase_4896263e",0.441))
				var m = Make.new()
				m.color = Color("fff2c2")
				for s in [-1,1]:
					m.box("paint",Vector3(0,0.22,s*0.343),Vector3(0.425,0.23,0.019))
					g.hotel.text3(j.node,str(j.no),Vector3(0,0.216,s*0.358),0 if s==1 else PI,0.207,Color("2b1825"))
				j.node.add_child(m.node())
				j.arrival = cast(stand(j.at+Vector3(0,0,1.28),0),["Leaf","Cream","Plum","Ivory"][g.jobs.find(j)],"Beret")
			"Shoes":
				for s in [-1,1]:
					var shoe = Lib.make("smart_shoe/great_jones_wingtip",0.155)
					j.node.add_child(shoe)
					shoe.position.x = s*0.115
			"Child": j.bird = cast(j.node,"Leaf","",0.62)
			"Sleepwalker": j.bird = cast(j.node,"Plum","",1.0)
			"Soup":
				j.node.add_child(Lib.make("soup/low_poly_vegetable_soup_d83903da",0.56))
				var m = Make.new()
				m.color = Birds.G
				m.tube("gold",UP*-0.055,UP*0.008,0.324,24)
				j.node.add_child(m.node())
	for i in g.hotel.movers:
		i.append(cast(i[1],"Cream","Beret"))
		i[1].visible = false
	ui = Hud.new()
	ui.g = g
	add_child(ui)
	plumbing()
	bell_setup()

func stand(at, yaw):
	var n = Node3D.new()
	n.position = at
	n.rotation.y = yaw
	add_child(n)
	return n

func cast(root, color, hat, size=1.0, disguise=false):
	var b = Birds.bird(root,color,hat,size,disguise)
	birds.append(b)
	shade(root,1.54*size)
	return b

func bell_setup():
	var sample = AudioStreamWAV.new()
	sample.format = AudioStreamWAV.FORMAT_16_BITS
	sample.mix_rate = 22050
	var buf = PackedByteArray()
	buf.resize(39690)
	for i in 19845:
		var t = i/22050.0
		var a = sin(TAU*880*t)+0.51*sin(TAU*1320*t)+0.27*sin(TAU*2097*t)
		buf.encode_s16(i*2,int(6300*a*exp(-6*t)*minf(1,t*300)))
	sample.data = buf
	song = AudioStreamPlayer.new()
	song.stream = sample
	add_child(song)

func bell():
	if song: song.play()

func burst(p):
	if not Lib.dark: Make.sparkle(self,p,Color("ffd643"))

func shade(node,diameter):
	var blob = MeshInstance3D.new()
	blob.mesh = PlaneMesh.new()
	blob.mesh.size = Vector2.ONE*diameter
	var shader = ShaderMaterial.new()
	shader.shader = preload("res://play/night_porter/shade.gdshader")
	blob.material_override = shader
	blob.position.y = 0.0295
	node.add_child(blob)

func _process(dt):
	if not player: return
	light.position = g.me.position+Vector3(1.7,3.65,1.8)
	var hand = g.hand
	g.hotel.dial[0].rotation.z = -PI*0.73-g.time*0.006
	g.hotel.dial[1].rotation.z = -g.time*0.10472
	var pose = ("soup" if hand.kind=="Soup" else "lead") if hand else ""
	if g.swing>0: pose = "swat"
	if g.end and Yard.ended==2: pose="wave"
	for i in g.hotel.movers:
		i[0].hinge.rotation.y = 1.51*smoothstep(0.0,0.48,minf(i[0].open,4.5-i[0].open))
		i[1].visible = i[0].open>0
	for bird in birds:
		if not bird.root.visible: continue
		var act = pose if bird==player else "wave" if bird==hostess and (not g.briefed or g.end!="") else ""
		Birds.move(bird,g.time,dt,act)
	g.me.visible = g.cam.position.distance_to(g.me.position+UP*1.15)>1.11 and (g.invincible<0 or sin(g.time*25)<0.7)
	cart_body.rotation.z = move_toward(cart_body.rotation.z,-1.42*g.tipped if g.tipped else -g.roll*0.66,dt*4.3)
	cart_body.position.y = 0.53*absf(sin(cart_body.rotation.z)) if g.tipped else 0.0
	var normal = g.cart.get_floor_normal() if g.cart.is_on_floor() and not g.phase else UP
	cart_body.rotation.x = asin(clampf(normal.dot(g.cart.basis.z),-1,1))
	for j in g.jobs:
		match j.kind:
			"Trunk":
				j.arrival.root.position.z = j.at.z+1.28+maxf(0,1.19-g.time*0.486)
				if j.state==2: j.arrival.root.visible = false
			"Child","Sleepwalker","Soup":
				j.node.visible = j.state<2
				if j.state==1 and j.kind!="Soup":
					var side = sign(g.me.basis.x.dot(j.node.position-g.me.position))
					var index = int(side>0)
					player.arms[index].rotation.z = side*(0.74 if j.kind=="Child" else 1.13)
					player.arms[index].rotation.x = 0
					j.bird.arms[1-index].rotation.z = -side*1.28
				if j.state==0 and j.kind=="Child": j.node.rotation.y = atan2(j.at.x,j.at.z-g.me.position.z)
				if j.kind=="Sleepwalker":
					if j.state==0: j.node.rotation.y = -PI/2*sign(cos(g.time*0.27))
					j.bird.body.rotation.x = 0.28
	for l in g.lifts:
		for k in 2:
			var f = 1.0
			if g.ride==l and absf(l.y-k*g.H)<0.1: f=l.gate
			l.screen[k].scale.x = maxf(f,0.01)
			l.screen[k].position.x = l.at.x+(1-f)*1.71
			l.screen[k].visible = f>0.03
	if g.hotel.frost:
		g.hotel.frost.rotation.y = PI/2+sin(g.time*3.6)*0.35 if g.high_window.state==0 else 0
	for m in g.monsters: m.animate()
	effects(dt)
	g.hotel.sky_mat.set_shader_parameter("dawn",1.0 if Yard.ended==2 else g.dawn)
	ui.hint = g.nearby() if g.slide_time<0 else {}
	ui.queue_redraw()

var spray
var warning
var jets = []
var leak_stream
var cord

func plumbing():
	var m = Make.new()
	m.color = Color("2b293c")
	m.tube("metal",UP*0.005,UP*0.027,1.64,32)
	m.color = Birds.G
	m.ring("gold",UP*0.031,1.61,0.052,32)
	for i in range(-7,8):
		var z = i*0.192
		var span = sqrt(2.34-z*z)
		m.tube("metal",Vector3(-span,0.032,z),Vector3(span,0.032,z),0.051,6)
	var grate = m.node()
	grate.position = g.steam_at
	add_child(grate)
	m = Make.new()
	m.color = Color("ff6434")
	m.ring("glow",UP*0.11,1.92,0.036,32)
	for i in 12:
		m.tube("glow",B.rotated(UP,TAU*i/12)*1.59+UP*0.09,B.rotated(UP,TAU*i/12)*1.82+UP*0.09,0.068,6)
	warning = m.node()
	warning.position = g.steam_at
	add_child(warning)
	spray = stand(g.steam_at,0)
	for i in 23:
		m = Make.new()
		m.color = Color("d4eeff")
		m.ball("glass",Vector3.ZERO,0.173+0.042*(i%3),0.87)
		var jet = m.node()
		spray.add_child(jet)
		jets.append(jet)
	m = Make.new()
	m.color = Color("399be3")
	for i in 14:
		var p = Vector3(0,1.9,-1.04)
		var v = Vector3(-2.56+sin(i)*0.41,0.53+sin(i*4)*0.44,-2.52+cos(i*2)*0.61)
		for k in 7:
			var t = (k+1)/7.0
			var goal = Vector3(v.x*t,1.9+v.y*t-(v.y+1.9)*t*t,-1.04+v.z*t)
			m.tube("glass",p,goal,0.025,5)
			p=goal
		m.ball("glass",p,0.234,0.45)
	leak_stream = m.node()
	leak_stream.position = g.wet+B*3.34+R*2.94
	add_child(leak_stream)
	m = Make.new()
	m.color = Birds.G
	m.tube("gold",Vector3.ZERO,UP,0.033)
	cord = m.node()
	add_child(cord)

func effects(dt):
	if not revealed and (g.chase>=0 or not g.stolen):
		revealed = true
		actor.bird.body.mesh = Birds.sculpt(actor.scarf,actor.hat,false)[0]
		burst(actor.node.position+UP)
		pocket.visible = true
	if pocket.get_parent()!=player.body and not g.stolen:
		pocket.reparent(player.body,false)
		pocket.position = B*0.441+UP*0.599
		pocket.rotation.y = PI
	if pocket.get_parent()==player.body:
		pocket.rotation.z = 0.12*sin(g.time*6)
		if Yard.ended==2:
			pocket.position = F*0.491+UP*0.685
			pocket.rotation.y = 0.0
			light.light_color = Color("ffb769")
	var live = not g.pipe_fixed()
	var t = g.time
	leak_stream.visible = live
	leak_stream.scale.x = 1+sin(t*3.6)*0.067
	g.pipe.water.visible = live
	warning.visible = live and (g.steam>3.1 or g.steam<0.86)
	spray.visible = live and g.steam<0.86
	if spray.visible:
		for i in jets.size():
			var y = fmod(5*t+i*0.7182,2.95)
			jets[i].position = B.rotated(UP,i*5.347)*absf(sin(i*3.18))*1.31+UP*y
			jets[i].scale = Vector3.ONE*(0.79+y*0.44)
	if not live:
		var wheel = g.valves[g.leak].get_meta("wheel")
		wheel.rotation.z = move_toward(wheel.rotation.z,PI*3.5,dt*7)
	cord.visible = g.hitched and not g.phase
	if cord.visible:
		var a = g.cart.transform*Vector3(0,0.72,-1)
		var b = g.me.transform*Vector3(0,0.634,0.23)
		if a.distance_to(b)>0.01:
			cord.transform = Transform3D(Basis(Quaternion(UP,a.direction_to(b)))*Basis.from_scale(Vector3(1,a.distance_to(b),1)),a)

