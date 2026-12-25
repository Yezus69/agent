extends Node3D

const District = preload("district.gd")
const H = preload("hardware.gd")
const Make = preload("res://kit/items_make.gd")
const Chimes = preload("chimes.gd")
var sound := Chimes.new()
const Hud = preload("hud.gd")
var g
var env := Environment.new()
var sun := DirectionalLight3D.new()
var gun: Node3D
var halo := []
var hats := {}
var lamps := []
var parcels := []
var lights := []
var balls := []
var skins := []
var rope: MeshInstance3D
var breeze: Node3D
var turret: Node3D
var monitor
var muzzle: MeshInstance3D
var blink: Material
var kit := []
var day := 0.0

func build(game,seed_: int):
	g = game
	add_child(sound)
	day = [0.12,0.42,0.82,0.0][seed_%4]
	var world := WorldEnvironment.new()
	world.environment = env
	add_child(world)
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	var sky := ShaderMaterial.new()
	sky.shader = preload("sky.gdshader")
	sky.set_shader_parameter("zenith",Color("248ed2").lerp(Color("4b488d"),day))
	sky.set_shader_parameter("haze",Color("ffeacb").lerp(Color("ffba75"),day))
	env.sky.sky_material = sky
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("c7d8ff")
	env.ambient_light_energy = 0.64
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 3.5
	env.tonemap_exposure = 1.15
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.13
	env.adjustment_contrast = 1.1
	env.fog_enabled = true
	env.fog_sky_affect = 0.08
	env.fog_light_color = Color("ffe4bf")
	env.fog_light_energy = 0.88
	env.ssao_enabled = true
	env.ssao_radius = 1.34
	env.ssao_intensity = 2.3
	env.ssao_power = 1.62
	sun.rotation_degrees = Vector3(-54+day*25,(-34 if seed_%3==1 else 47),0.0)
	sun.light_color = Color("ffefcf").lerp(Color("ffb475"),day)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 70
	sun.shadow_bias = 0.045
	sun.shadow_normal_bias = 1.18
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	add_child(sun)
	var district := District.new()
	add_child(district)
	district.build(g,seed_)
	blink = solid(Color(1.0,0.8,0.6),1.65)
	for i in 3:
		var radio: Node3D = g.masts[i].pole
		radio.add_child(H.tower())
		var light := solid(Color.WHITE,0.95)
		lights.append(light)
		for r in [g.RING,g.RING-0.28]:
			ring(g.masts[i].node,r,light,0.03,0.059 if r==g.RING else 0.015)
		for y in [1.45,5.06,6.61]:
			ring(radio,0.42,light,y,0.075)
		var sign_ := Label3D.new()
		sign_.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		sign_.text = g.RADIO[i]
		sign_.font = Lib.font("fonts/lilitaone-regular")
		sign_.font_size = 96
		sign_.outline_size = 26
		sign_.outline_modulate = H.BLUE
		sign_.pixel_size = 0.015
		radio.add_child(sign_)
		sign_.position.y = 4.35
		halo.append(sign_)
	for i in g.cases.size():
		var c: Dictionary = g.cases[i]
		c.node.add_child(Lib.make("ultimatespacekit/pickup_health",0.57) if c.kind else H.ammo())
		ring(c.node,0.57,solid(Color("79ff77") if c.kind else Color("ffc83c"),0.96),0.06,0.034)
	for b in g.props:
		b.add_child(Lib.make("resource_bits/fuel_b_barrel_dirty",0.86))
	for f in g.guards:
		f.skin = Lib.make("toonshootergamekit/character_hazmat",1.85)
		f.add_child(f.skin)
		paint(f)
		var suit := Lib.make("ultimatemodularscifi/props_crate",0.51)
		suit.position = Vector3(0,0.68,0.44)
		suit.visible = false
		f.add_child(suit)
		parcels.append(suit)
		var flash := Make.new()
		flash.color = Color("ffe577")
		flash.ball("glow",Vector3.ZERO,0.1)
		flash.cut("glow",Vector3.ZERO,Make.star(0.27,0.38),0.05)
		var bulb := flash.node()
		add_child(bulb)
		lamps.append(bulb)
		Lib.play(f.skin,"idle")
	g.drop.add_child(Lib.make("ultimatemodularscifi/props_crate",1.25))
	ring(g.drop,1.24,solid(Color("ffd846"),1.2),0.06,0.078)
	breeze = Node3D.new()
	g.drop.add_child(breeze)
	var chute := Make.new()
	chute.color = H.RED
	chute.ball("cloth",Vector3.UP*4,1.89,0.41)
	for i in 8:
		var d := Vector3.RIGHT.rotated(Vector3.UP,i*PI/4)
		chute.color = H.CREAM
		chute.tube("cloth",d*0.52+Vector3.UP,d*1.65+Vector3.UP*3.68,0.024,6)
		chute.ball("cloth",d*0.4+Vector3.UP*3.9,1.53,0.53,12)
	breeze.add_child(chute.node())
	g.car.add_child(H.van())
	turret = Lib.make("cyberpunkgamekit/turret_cannon",1.0)
	g.car.add_child(turret)
	turret.position.y = 2.11
	for i in 3:
		var piece = H.rifle(g.colors[0],i,g.weapons[i][1] in [11,14,7])
		piece.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		g.camera.add_child(piece)
		kit.append(piece)
	muzzle = lamps[0].duplicate()
	g.camera.add_child(muzzle)
	change_kit()
	rope = MeshInstance3D.new()
	rope.mesh = BoxMesh.new()
	rope.material_override = solid(g.colors[0],0.9)
	add_child(rope)
	monitor = Hud.new()
	monitor.g = g
	add_child(monitor)
	update(0)

func solid(color: Color,energy := 0.0) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = color
	m.roughness = 0.5
	if energy>0:
		m.emission_enabled = true
		m.emission = color
		m.emission_energy_multiplier = energy
	return m

func ring(parent: Node3D, radius: float, mat: Material, height: float, width: float):
	var m := MeshInstance3D.new()
	var mesh := TorusMesh.new()
	mesh.outer_radius = radius+width
	mesh.inner_radius = radius-width
	mesh.rings = 64
	mesh.ring_segments = 6
	m.mesh = mesh
	m.material_override = mat
	m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(m)
	m.position.y = height

func paint(f):
	var show := ["ShortCannon","SMG","Sniper"][f.job] as String
	var color: Color = g.colors[f.team]
	var bone: Node3D = f.skin.find_child("Head",true,false)
	if bone:
		if bone.has_node("Crest"):
			bone.get_node("Crest").free()
		var key: int = f.job+3*int(f.id%5==0)
		if not hats.has(key):
			var sample = H.helmet(f.job,f.id%5==0)
			hats[key] = sample.mesh
			sample.free()
		var hat := MeshInstance3D.new()
		hat.mesh = hats[key]
		hat.name = "Crest"
		bone.add_child(hat)
		hat.transform = Transform3D(Basis(Vector3.UP,PI).scaled(Vector3.ONE/89),Vector3.ZERO)
	var flashable := []
	for m in f.skin.find_children("*","MeshInstance3D",true,false):
		if m.name=="Crest":
			continue
		if m.get_parent().name=="Index1_R":
			m.visible = m.name==show
			if not m.visible:
				if f!=g.player or m.name not in ["ShortCannon","SMG","Sniper"]:
					m.free()
				continue
		flashable.append(m)
		for i in m.mesh.get_surface_count():
			var name_ = m.mesh.surface_get_material(i).resource_name
			match name_:
				"Hazmat_Main":
					m.set_surface_override_material(i,solid(color.darkened(0.065),0.075))
				"Black":
					m.set_surface_override_material(i,solid(Color("132135")))
				"DarkGrey":
					m.set_surface_override_material(i,solid(Color("26354b")))
				"Grey":
					m.set_surface_override_material(i,solid(H.BRASS))
	if skins.size()<=f.id:
		skins.append(flashable)
	else:
		skins[f.id] = flashable

func change_kit():
	for i in kit.size():
		kit[i].visible = false
	gun = kit[g.job]
	paint(g.player)

func nest(b, team):
	b.add_child(Lib.make("toonshootergamekit/sack_trench",1.16))
	var t := Lib.make("cyberpunkgamekit/turret_cannon",0.85)
	b.add_child(t)
	t.name = "Cannon"
	t.position.y = 1.03
	ring(b,0.38,solid(g.colors[team],0.45),1.14,0.064)

func swivel(b,dir):
	b.get_node("Cannon").global_rotation.y = g.bearing(dir)

func shot(p,_dir,f,big):
	sound.play("heavy" if big else ("soft" if f.job==2 else "shot"),p,-14 if f.job==2 else (-4 if f==g.player else -9))

func pop(p,c,big):
	if g.camera.position.distance_to(p)<38 and g.camera.position.distance_to(p)>1.15:
		Make.sparkle(self,p,c,1.25 if big else 0.53)

func trails():
	for i in maxi(balls.size(),g.balls.size()):
		if i>=balls.size():
			var piece := MeshInstance3D.new()
			piece.mesh = BoxMesh.new()
			piece.material_override = solid(Color.WHITE,1.6)
			piece.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(piece)
			balls.append(piece)
		var m = balls[i]
		m.visible = i<g.balls.size() and g.camera.position.distance_to(g.balls[i][0])>1.57
		if m.visible:
			var b: Array = g.balls[i]
			var c: Color = g.colors[g.guards[b[3]].team]
			m.position = b[0]-b[1]*0.021
			m.material_override.albedo_color = c
			m.material_override.emission = c
			m.basis = Basis.looking_at(b[1])*Basis.from_scale(Vector3(0.18,0.18,2.2) if b[5] else Vector3(0.052,0.052,1.45))

func update(_d):
	var f = g.player
	var fog: float = g.fog
	env.fog_density = lerpf(0.0054,0.073,fog)
	env.fog_light_color = Color("ffebd9").lerp(Color("adc9de"),fog)
	sun.light_energy = lerpf(1.62,0.45,fog)
	var short: bool = g.camera.position.distance_to(g.eye(f))<1.75
	for t in g.guards:
		var on: bool = (t!=f and g.camera.position.distance_to(g.eye(t))>0.92) or (t==f and not g.first and not short and not g.driving)
		parcels[t.id].visible = t.cell and on
		var lamp: Node3D = lamps[t.id]
		lamp.visible = on and g.clock-t.last_fire<0.082 and t.job!=2
		if lamp.visible:
			lamp.position = g.eye(t)+t.aim*0.95+t.basis.x*0.18
			lamp.basis = t.basis
		t.skin.visible = on
		if not on:
			continue
		var speed: float = g.flat(t.velocity).length()
		var action := "aim"
		if t.dead>0:
			action = "die"
		elif t.sliding>0:
			action = "slide"
		elif t.low:
			action = "sneak"
		elif t.last_hit>g.clock-0.14:
			action = "hit"
		elif t.reload>0:
			action = "reload"
		elif t.velocity.y>2:
			action = "jump"
		elif speed>0.5:
			action = "run_shoot" if t.last_fire>g.clock-0.25 else "run_gun"
		elif t.last_fire>g.clock-0.24:
			action = "shoot"
		Lib.play(t.skin,action,0.09,clampf(speed/3.6,0.8,1.85) if action.begins_with("run") else 1.0)
		var flash: bool = g.clock-t.last_hit<0.09
		if flash != (t.flash>0):
			t.flash = 1 if flash else 0
			for mesh in skins[t.id]:
				mesh.material_overlay = blink if flash else null
	gun.visible = (g.first or short) and f.dead<=0 and not g.driving
	if gun.visible:
		var reload: float = sin(f.reload*PI/g.reload_time)
		var stride: float = minf(1,g.flat(f.velocity).length()/6)
		gun.scale = Vector3.ONE*0.246
		gun.position = 0.246*Vector3(0.297-g.zoom*0.14+sin(g.clock*10)*stride*0.018,-0.275-reload*0.19+cos(g.clock*20)*stride*0.012,-0.60+0.079*g.recoil)
		gun.rotation = Vector3(0.058+g.recoil*0.089-0.6*reload,0.118,reload*0.98-0.07)
	muzzle.visible = gun.visible and g.clock-f.last_fire<0.078 and f.job!=2
	if muzzle.visible:
		muzzle.position = gun.transform*Vector3(0,0,-0.88)
		muzzle.scale = Vector3.ONE*0.22
	if g.driving:
		turret.global_rotation.y = g.yaw
	for i in 3:
		var m: Dictionary = g.masts[i]
		var c: Color = g.colors[m.team] if m.team>=0 else (Color("ffe455") if i==g.hot else Color.WHITE)
		if m.flags==3:
			c = g.colors[int(g.clock*5)%2]
		halo[i].modulate = c
		halo[i].visible = g.camera.position.distance_to(halo[i].global_position)>3.5
		lights[i].albedo_color = c
		lights[i].emission = c
	for item in g.cases:
		if item.node.visible:
			item.node.rotation.y = g.bearing(item.node.position-g.camera.position)
	breeze.visible = g.drop_site>=0 and g.drop.position.y>g.town.sites[g.drop_site].y+0.09
	rope.visible = g.hook>0
	if rope.visible:
		var from: Vector3 = g.eye(f)+g.camera.basis.x*0.4
		rope.position = (from+g.anchor)/2
		rope.basis = Basis.looking_at(g.anchor-from)*Basis.from_scale(Vector3(0.047,0.047,g.anchor.distance_to(from)))
	trails()
	sound.listen(g)
	monitor.queue_redraw()

