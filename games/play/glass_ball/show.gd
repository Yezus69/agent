extends Node3D

const C := preload("res://play/glass_ball/craft.gd")
const Ribbon := preload("res://play/glass_ball/ribbon.gd")
const Make := C.Make
const UP := Vector3.UP
var g
var p
var t
var root: Node3D
var road
var machines
var music
var hud
var gardens
var pilot: Dictionary
var shadow: Node3D
var env := Environment.new()
var light := DirectionalLight3D.new()
var suns := []
var halo
var pearl
var rival
var plate
var plate_ring
var rng := RandomNumberGenerator.new()

func start(game):
	g = game
	music = preload("res://play/glass_ball/chimes.gd").new()
	add_child(music)
	music.begin()
	p = g.player
	pilot = C.pilot(p)
	shadow = C.disc(self,1.08,Color(.07,.09,.2,.65))
	var world := WorldEnvironment.new()
	world.environment = env
	add_child(world)
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	env.sky.sky_material = C.material(preload("res://play/glass_ball/sky.gdshader"))
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("a3c2ff")
	env.ambient_light_energy = 0.49
	env.tonemap_mode = Environment.TONE_MAPPER_ACES
	env.tonemap_exposure = 0.94
	env.tonemap_white = 5.0
	env.fog_enabled = true
	env.fog_density = 0.006
	env.fog_sky_affect = 0
	env.fog_light_color = Color("bbdefd")
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.25
	env.adjustment_contrast = 1.12
	env.glow_enabled = true
	env.glow_intensity = .55
	env.glow_bloom = .016
	light.shadow_enabled = true
	light.directional_shadow_max_distance = 55
	light.light_energy = 1.45
	light.light_color = Color("fff2d5")
	light.shadow_opacity = .84
	light.rotation_degrees = Vector3(-48,-34,0)
	add_child(light)
	var layer := CanvasLayer.new()
	add_child(layer)
	hud = preload("res://play/glass_ball/hud.gd").new(g)
	layer.add_child(hud)

func pin(n):
	C.pin(n)

func course():
	if root: root.free()
	root = Node3D.new()
	add_child(root)
	t = g.track
	light_sky()
	rng.seed = int(t.phase*1e5)
	road = Ribbon.new()
	var colors := ["058d8e","b3314d","354fb4","04858c","9c3573","2273a4","de444b","086f7a","a42a55","ad3c54","126483"]
	road.build(root,t,Color(colors[t.id]))
	gardens = preload("res://play/glass_ball/gardens.gd").new()
	gardens.build(root,t,rng,Color(colors[t.id]))
	suns = []
	var ornament := Make.new()
	if g.level < 5:
		halo = C.place(g.gate,Make.once("dawn gate",C.arch))
		C.rosette(ornament,t.origin+UP*.04,2.08,C.JADE)
		var h = C.place(g.bar,Make.once("kiteglass bar",C.hurdle))
		h.basis = machines_frame(t.lines[18])
		for l in g.lamps:
			var star := C.place(l.node,Make.once("solar token",C.sun),UP*1.22)
			suns.append(star)
			var line: Dictionary = t.lines[l.i]
			ornament.base=Transform3D(machines_frame(line),l.node.position)
			C.rosette(ornament,UP*(.12 if line.type == "cut" else .049),.88 if line.type == "cut" else 1.05,C.RED)
			ornament.base=Transform3D.IDENTITY
		if g.plate:
			var pan := Make.new()
			pan.color = C.INK
			pan.turned("metal",Vector3.ZERO,[[1.86,0],[1.6,.25],[0,.25]],32)
			pan.color = C.GOLD
			pan.ring("gold",UP*.25,1.51,.065,32)
			pan.cut("gold",Transform3D(Basis(Vector3.RIGHT,-PI/2),UP*.264),Make.arrow(.72),.026)
			plate = C.place(g.plate,pan.node())
			plate_ring = C.hoop(plate,1.29,.097,C.RED,"glow")
			plate_ring.position.y=.265
			var on = C.hoop(plate,1.29,.097,C.JADE,"glow")
			on.name = "ready"
			on.position.y=.265
		root.add_child(ornament.node())
	if g.level == 3:
		rival = C.pilot(g.foe,false)
	if g.level >= 4:
		var m := Make.new()
		C.pearl(m,g.level==5)
		var r := 2.0 if g.level==4 else 1.10
		pearl = C.place(g.foe,m.node(),UP*r)
		pearl.scale = Vector3.ONE*r
	machines = preload("res://play/glass_ball/machines.gd").new()
	machines.build(root,g)
	tick(0)

func machines_frame(l: Dictionary) -> Basis:
	return preload("res://play/glass_ball/machines.gd").frame(l)

func turn(dir: Vector3) -> float:
	return atan2(-dir.x,-dir.z)

func tick(dt):
	hud.queue_redraw()
	music.tick(g,dt)
	if dt > 0 and p.velocity.length_squared() > .05:
		var axis := UP.cross(p.velocity as Vector3)
		if axis.length_squared() > .001:
			pilot.shell.basis = (Basis(axis.normalized(),axis.length()*dt/.73)*pilot.shell.basis).orthonormalized()
	var local: Vector3 = p.basis.inverse()*p.lean
	var glance := smoothstep(0.,.9,1.-minf(1.,p.velocity.length()*.35))
	pilot.seat.rotation = Vector3(local.z*.26,.72*glance*sin(g.clock*3.1),-local.x*.26)
	pilot.mat.set_shader_parameter("damage",1.0-Yard.health)
	pilot.mat.set_shader_parameter("flash",g.flash*2)
	pilot.mat.set_shader_parameter("tint",Color("fa6427") if p.weight==1 else (Color("84ff82") if p.weight==-1 else Color("49edff")))
	var f: Dictionary = p.floor_info
	shadow.visible = not f.is_empty()
	if shadow.visible:
		shadow.position = Vector3(p.position.x,f.y+.065,p.position.z)
		shadow.basis = Basis(Quaternion(UP,(UP-f.grad).normalized()))
	gardens.tick(g.clock,g.cam)
	machines.tick(g)
	road.mat.set_shader_parameter("tilt",t.tilt)
	for i in suns.size():
		var a: Node3D = suns[i]
		if a.is_visible_in_tree():
			a.position.y = 1.26+.14*sin(g.clock*3+i)
			a.rotation = Vector3(0,g.yaw,.25*sin(g.clock*2+i))
	if g.level==3:
		rival.shell.rotate_x(dt*7)
		g.foe.rotation.y=turn(t.sample(g.race).f)
	if g.level>=4:
		var axis: Vector3 = UP.cross(g.foe_v if g.level==5 else t.sample(g.race).f*g.race_speed*.5)
		if axis.length_squared()>.01 and g.action!="wait":
			pearl.basis = Basis(axis.normalized(),axis.length()*dt)*pearl.basis
		if g.level==4:
			var to: Vector3 = pearl.global_position-g.cam.position
			pearl.transparency = .81*(1.-smoothstep(2.9,6.,to.length()))
	if g.level < 5:
		var rel: Vector3 = g.gate.position-g.cam.position
		halo.visible = rel.length()>7 or rel.dot(-g.cam.basis.z)>4.3
		machines.door.visible = halo.visible
		machines.light.visible = g.opened and halo.visible
	if g.level<5 and g.plate:
		plate.get_node("ready").visible = g.latched
		plate_ring.visible=not g.latched
		plate.position.y = -g.power*.19

func burst(kind: String, pos: Vector3):
	music.effect(kind)
	var color := C.SUN
	if kind in ["hurt","hit"]: color = C.RED
	if kind in ["hop","splash","save","skid"]: color = Color("a5fbff")
	Make.sparkle(self,pos+UP*.53,color)

func light_sky():
	var palettes := [
		["1665b3","27aaff","ffe4c0","246fc4","a5d6ff","fff2d5","abc4ff"],
		["193daa","27b4d6","c7fff9","136eae","89ddf0","defbff","a398fc"],
		["4935a5","f37972","ffcc82","893d86","f5ada7","ffd59e","c2a0ff"],
		["290f71","7940ca","ff889b","611577","c79aff","ffacba","9ba8ff"],
		["091543","152f84","d34e95","20226e","7460ac","feab88","7d95fa"],
		["2c399a","ff9066","ffe48c","c36db1","f7c39f","ffe592","dcbdff"]
	]
	var a: Array = palettes[g.level]
	for i in 4:
		env.sky.sky_material.set_shader_parameter(["high","mid","haze","below"][i],Color(a[i]))
	env.fog_light_color = Color(a[4])
	light.light_color = Color(a[5])
	env.ambient_light_color = Color(a[6])
	light.rotation_degrees = Vector3(-48+4*g.level,-34+t.mirror*10+g.level*20,0)
	light.light_energy = [1.42,1.55,1.8,1.76,1.29,1.89][g.level]
	env.ambient_light_energy = [.5,.55,.51,.52,.36,.55][g.level]
	env.adjustment_saturation=1.21 if g.level<3 else .99
	env.fog_density=.0075
	env.sky.sky_material.set_shader_parameter("stars",1.0 if g.level in [3,4] else 0.0)
