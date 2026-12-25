extends Node3D

const Look = preload("res://kit/look.gd")
const Make = preload("res://kit/items_make.gd")
const Arm = preload("res://play/last_street/arsenal.gd")
const Set = preload("res://play/last_street/sets.gd")
const TIDE = preload("res://play/last_street/tide.gdshader")
const STYLES = ["clay", "painted", "real", "console", "lowpoly", "cel", "painted"]
const HOUR = ["candy", "sunset", "afternoon", "morning", "night", "noon", "alien"]
const WEATHER = ["clear", "leaves", "clear", "clear", "fireflies", "clear", "spores"]
var g
var dice := RandomNumberGenerator.new()
var sky
var projection: Node3D
var viewgun: Node3D
var muzzle: Node3D
var last_gun := -1
var tide: MeshInstance3D
var amber: Color
var trim := Make.new()
var surfaces := {}
var kick := 0.0
var dark := false
var gunfire: OmniLight3D
var lamps: Array[OmniLight3D] = []
var beacon: Node3D
var loot_models := []
var loot_bases := []


func setup(game, src):
	g = game
	dice.seed = src
	var k: int = g.skin
	var day: String = HOUR[k]
	var weather: String = WEATHER[k]
	dark = k == 4
	if g.maps[g.index] == 1:
		day = "polar" if dark else "winter"
		weather = "snow"
	Lib.style = ["toon", "painted", "real", "retro", "toon", "toon", "painted"][k]
	sky = Look.dress(g.round_root, dice, {"light": day, "style": STYLES[k], "weather": weather, "self": 1.5, "thick": 0.47, "sun": 1.05, "fill": 1.12, "fog": 0.72, "shafts": 0.0, "sky": "photo" if k == 2 else "drawn", "size": 52})
	sky.env.ssil_enabled = false
	if k == 3:
		sky.screen.set_shader_parameter("smear", 0.32)
		get_viewport().scaling_3d_scale = 0.75
	if k == 0:
		sky.screen.set_shader_parameter("mini", 0.28)
	if k in [1, 6]:
		sky.screen.set_shader_parameter("brush", 1.7)
	if get_viewport().msaa_3d == Viewport.MSAA_4X:
		get_viewport().msaa_3d = Viewport.MSAA_2X
	amber = Color(["ff6979", "ffbd43", "ff6f32", "ffe538", "21eeeb", "ff4f6c", "75fbc6"][k])


func box(c: Vector3, v: Vector3, mat: String, color := Color.WHITE, repeat_size := 4.0):
	var m := MeshInstance3D.new()
	m.mesh = BoxMesh.new()
	m.mesh.size = v
	var key := mat + str(color, repeat_size)
	if not surfaces.has(key):
		var s := Lib.surface(mat, dice, repeat_size).duplicate()
		s.albedo_color = color
		surfaces[key] = s
	m.material_override = surfaces[key]
	add_child(m)
	m.position = c
	return m


func prop(id: String, p: Vector3, h: float, t := 0.0) -> Node3D:
	var m := Lib.make(id, h)
	add_child(m)
	m.position = p
	m.rotation.y = t
	return m


func lamp(p: Vector3, r: float, col: Color, power: float):
	var light := OmniLight3D.new()
	add_child(light)
	light.position = p
	light.light_color = col
	light.light_energy = power
	light.omni_range = r
	light.omni_attenuation = 1.15
	lamps.append(light)
	return light


func scenery(a):
	Set.new().raise_venue(self, a)
	add_child(trim.node())
	if g.rule == 9:
		for p in a.decks + Array(a.sites):
			if dice.randf() < 0.5:
				prop(["furniture_bits/armchair", "holiday_bits/chair_large_red", "furniture_bits/armchair_pillows"][dice.randi() % 3], p + Vector3(-1.3, 0, 0), 1.27, dice.randf() * TAU)


func dress(a):
	a.puppet = Node3D.new()
	add_child(a.puppet)
	a.puppet.transform = a.transform
	a.model = Lib.make(a.suit[1], a.tall)
	a.puppet.add_child(a.model)
	for m in a.model.find_children("*", "MeshInstance3D", true, false):
		if m.name in ["Weapon_Sword", "Weapon_Sword_2", "Pistol", "Revolver", "Sniper", "Revolver_Small", "SMG", "GrenadeLauncher", "ShortCannon", "Shotgun", "Sniper_2", "RocketLauncher", "AK", "Shovel", "Knife_1", "Knife_2"]:
			m.visible = false
	a.skel = a.model.find_children("*", "Skeleton3D", true, false)[0]
	a.palm = a.skel.find_bone("Middle1.R")
	if a.palm < 0:
		a.palm = a.skel.find_bone("Middle1_R")
	if a.palm < 0:
		a.palm = a.skel.find_bone("MiddleFinger1_R")
	a.mixer = a.model.find_children("*", "AnimationPlayer", true, false)[0]
	a.mixer.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
	Lib.play(a.model, "idle")
	a.mixer.advance(0.0)
	if g.rule == 9:
		a.costume = Lib.make(["furniture_bits/armchair", "holiday_bits/chair_large_red", "furniture_bits/armchair_pillows"][a.id % 3], 1.27)
		a.puppet.add_child(a.costume)
	a.shell = Make.once("guard", func(m):
		m.color = Color("47f5ff")
		for i in 3:
			for j in 6:
				var p = Vector3(0, 0, -0.94).rotated(Vector3.UP, -1.1 + j * 0.36)
				var q = p.rotated(Vector3.UP, 0.36)
				m.tube("glow", p + Vector3.UP * (0.6 + i * 0.28), q + Vector3.UP * (0.6 + i * 0.28), 0.018)
	)
	a.puppet.add_child(a.shell)
	a.shell.hide()
	a.flare = Make.once("muzzle", func(m):
		m.color = Color("fffaa1")
		m.ball("glow", Vector3.ZERO, 0.125)
		m.color = Color("ff8726")
		for i in 7:
			var d = Vector3.RIGHT.rotated(Vector3.BACK, i * TAU / 7)
			m.tube("glow", Vector3.ZERO, d * 0.32 + Vector3.FORWARD * (0.21 + 0.09 * (i % 3)), 0.062, 5, 0.001)
	)
	a.puppet.add_child(a.flare)
	a.flare.hide()
	if g.rule == 7:
		a.circlet = Lib.make("ultimaterpg/crown2", 0.42)
		a.puppet.add_child(a.circlet)
		a.circlet.position.y = a.tall + 0.22
		a.circlet.hide()


func loot(item, k):
	item.add_child(Arm.podium(k))
	var model: Node3D
	if k < 5:
		model = Arm.gun(k)
		model.rotation.y = PI / 2
		model.rotation.z = 0.26
	else:
		model = Lib.make(["ultimaterpg/armor_golden", "restaurant_bits/food_vegetableburger", "ultimaterpg/crown2"][k - 5], 0.57 if k != 6 else 0.39)
	var spin := Node3D.new()
	item.add_child(spin)
	spin.add_child(model)
	if k < 5:
		model.position.x = 0.32
	loot_models.append(spin)
	loot_bases.append(0.81 if k < 5 else 0.4)


func ready_view():
	projection = Node3D.new()
	add_child(projection)
	muzzle = g.player.flare.duplicate()
	projection.add_child(muzzle)
	gunfire = lamp(Vector3.ZERO, 3.8, Color("ffb05c"), 0)
	tide = MeshInstance3D.new()
	var shell := CylinderMesh.new()
	shell.height = 10
	shell.radial_segments = 96
	shell.top_radius = 1.0
	shell.bottom_radius = 1.0
	shell.cap_bottom = false
	shell.cap_top = false
	tide.mesh = shell
	tide.material_override = ShaderMaterial.new()
	tide.material_override.shader = TIDE
	tide.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(tide)
	tide.position = g.zone.middle + Vector3.UP * 3.5
	beacon = Make.once("sanctuary", func(m):
		m.color = Color("47ffd0")
		for i in 3:
			m.ring("glow", Vector3.UP * (0.04 + 0.04 * i), 0.6 + i * 0.2, 0.02)
		for i in 5:
			var p = Vector3.RIGHT.rotated(Vector3.UP, i * TAU / 5) * 0.74
			m.tube("glow", p, p + Vector3.UP * 1.7, 0.022, 6, 0.001)
	)
	add_child(beacon)
	beacon.position = g.zone.middle
	beacon.visible = false


func update(dt):
	var t: float = g.elapsed
	tide.visible = g.rule == 4 or t >= 17
	tide.scale = Vector3(g.radius, 1, g.radius)
	beacon.visible = tide.visible and not Yard.feel.get("bare", false)
	var fade := clampf((t - 2) * 0.7, 0, 1)
	if g.rule == 5:
		sky.sun.light_energy = lerpf(2.35, 0.32, fade)
		sky.env.ambient_light_energy = lerpf(2.4, 0.86, fade)
	for i in loot_models.size():
		var m = loot_models[i]
		if is_instance_valid(m):
			m.position.y = loot_bases[i] + sin(i + t * 3.4) * 0.083
			m.rotation.y = t * 1.8 + i
	for a in g.roster:
		if not a.alive and t - a.death_time > 1.6:
			a.puppet.hide()
			continue
		a.puppet.visible = a.visible and (a.id == 0 or g.cam.is_position_in_frustum(a.chest()) or a.position.distance_squared_to(g.cam.position) < 16)
		if a.puppet.visible:
			a.puppet.transform = a.transform
			animate(a, dt)
	var a = g.player
	projection.visible = not a.visible and a.alive
	if projection.visible:
		if a.gun != last_gun:
			if viewgun:
				viewgun.queue_free()
			viewgun = Arm.gun(a.gun, true)
			projection.add_child(viewgun)
			last_gun = a.gun
		projection.global_transform = g.cam.global_transform
		var sway: float = g.flat(a.velocity).length() * 0.003
		var reload_t := maxf(0, sin(a.loading * 3.35)) if a.loading > 0 else 0.0
		kick = move_toward(kick, 1.0 if a.fire > 0.10 else 0.0, dt * 14)
		viewgun.position = Vector3(0.296 + sway * sin(t * 9), -0.29 + sway * cos(t * 13), -0.485 + kick * 0.095)
		viewgun.rotation = Vector3(0.112 + kick * 0.126 + reload_t * 0.67, 0.17, reload_t * 0.84)
		if g.scope:
			viewgun.position = Vector3(0.084, -0.244, -0.6 + kick * 0.07)
			viewgun.rotation.y = 0.04
		if a.tossed > 0 or a.eating > 0 or a.guard:
			viewgun.position.y -= 0.17
			viewgun.rotation.z = 0.53
		muzzle.transform = viewgun.transform.translated_local(Vector3(0, 0, -0.86))
		muzzle.visible = a.fire > 0.074
	gunfire.position = a.chest() + a.face * 0.83
	gunfire.light_energy = 1.6 if a.fire > 0.075 else 0


func animate(a, dt):
	var pose := "idle"
	var speed := 1.0
	if not a.alive:
		pose = "die"
	elif a.dash > 0:
		pose = "roll"
		speed = 2.2
	elif a.hurt > 0.09:
		pose = "hit"
	elif a.tossed > 0:
		pose = "throw"
	elif a.eating > 0:
		pose = "eat"
	elif a.climbing > 0:
		pose = "climb"
	elif a.fire > 0:
		pose = "shoot"
		speed = 1.8
	elif a.guard:
		pose = "sneak"
	elif not a.is_on_floor():
		pose = "jump" if a.velocity.y > 0 else "fall"
	elif a.loading > 0:
		pose = "reload"
	elif a.drive.length() > 0.1:
		pose = "run"
		speed = clampf(a.velocity.length() / 3.4, 0.8, 1.75)
	elif a.gun:
		pose = "aim"
	if pose != a.pose:
		a.pose = pose
		Lib.play(a.model, pose, 0.08, speed)
	a.mixer.advance(dt)
	a.model.visible = not a.disguised
	if a.costume:
		a.costume.visible = a.disguised
	if a.circlet:
		a.circlet.visible = g.crown == a.id
	a.shell.visible = a.guard and a.alive
	if a.carried != a.gun:
		if a.hand:
			a.hand.queue_free()
		if a.gun:
			a.hand = Arm.gun(a.gun)
			a.puppet.add_child(a.hand)
		a.carried = a.gun
	if a.hand:
		a.hand.visible = a.alive and not a.disguised and a.tossed <= 0
		a.hand.position = Vector3(0.33, 0.59 * a.tall, -0.29)
		if a.palm >= 0:
			a.hand.global_position = a.skel.to_global(a.skel.get_bone_global_pose(a.palm).origin) + Vector3.UP * 0.1
		a.hand.rotation.x = 0.58 if a.loading > 0 else a.fire * 0.75 if a.fire > 0 else 0.0
		a.flare.visible = a.alive and a.fire > 0.065
		a.flare.position = a.hand.position + Vector3(0, 0, -0.82)


func ping(p: Vector3, hurts: bool):
	if g.traces.size() > 14:
		g.traces.pop_front()
	g.traces.append([p, g.elapsed, hurts])


func tracer(b):
	if b.bomb:
		b.mesh = prop("toonshootergamekit/fire_grenade", b.p, 0.39, 0)
		b.mesh.add_child(Make.once("fuse", func(m):
			m.color = Color("ff6532")
			m.ring("glow", Vector3.UP * 0.17, 0.22, 0.044)
		))
	else:
		var ours: bool = b.by.side == 0
		b.mesh = Make.once("cometbolt" + str(ours), func(m):
			m.color = Color("48feff" if ours else "ff6628")
			m.tube("glow", Vector3.ZERO, Vector3.BACK * 1.7, 0.071, 6, 0.002)
			m.color = Color("fffbaf")
			m.ball("glow", Vector3.ZERO, 0.087)
		)
		add_child(b.mesh)
		b.mesh.position = b.p
		if absf(b.v.normalized().y) < 0.999:
			b.mesh.basis = Basis.looking_at(b.v)


func span(mid: Vector3):
	for sign_ in [-1, 1]:
		var p := mid + Vector3(0, 0.009, sign_*1.1)
		trim.color = Color("2a2741")
		trim.box("metal", p, Vector3(3.74, 0.17, 0.19))
		trim.color = amber
		trim.box("glow", p + Vector3.UP * 0.09, Vector3(3.68, 0.025, 0.087))
		for j in 7:
			trim.color = Color("353041")
			trim.box("metal", p + Vector3(-1.52 + 0.51 * j, -0.2, 0), Vector3(0.14, 0.37, 0.16), 0.012)


func facade(p: Vector3, size: Vector3, kind: int):
	var timber := kind in [1, 2, 5, 8, 10]
	var ancient := kind in [4, 12]
	var material := "wood" if timber else ("stone" if ancient else "paint")
	var frame := Color("804538" if timber else ("736b86" if ancient else "293454"))
	var cap := Color("ffca83" if timber else ("d5c4af" if ancient else "b1cad5"))
	for side in [0, 1]:
		var axis := Vector3.RIGHT if side else Vector3.BACK
		var across := Vector3.BACK if side else Vector3.RIGHT
		var w := size.dot(across)
		for sign_ in [-1, 1]:
			var center: Vector3 = p + axis * size.dot(axis) * 0.5 * sign_
			trim.color = cap
			trim.box(material, center - Vector3.UP * 0.07, axis * 0.24 + Vector3.UP * 0.15 + across * (w + 0.14), 0.019)
			trim.color = frame
			trim.box(material, center - Vector3.UP * 0.23, axis * 0.14 + Vector3.UP * 0.18 + across * w, 0)
			trim.box(material, center - Vector3.UP * (p.y - 0.14), axis * 0.15 + Vector3.UP * 0.26 + across * w, 0)
			var beam := center - across * (w / 2 - 0.06) - Vector3.UP * (p.y / 2 + 0.06)
			trim.box(material, beam, Vector3(0.24, p.y - 0.12, 0.24), 0.015)
			if w < 2.0:
				continue
			if ancient:
				trim.color = cap
				for y in [0.26, p.y - 0.22]:
					trim.box("stone", beam + Vector3.UP * (p.y / 2 - y), Vector3(0.4, 0.23, 0.4))
			elif timber:
				for s in [-1, 1]:
					var c: Vector3 = center + axis * 0.028 * sign_
					trim.tube("wood", c - across * (w * 0.43 * s) - Vector3.UP * 0.32, c + across * (w * 0.43 * s) - Vector3.UP * (p.y - 0.14), 0.075, 5)
			else:
				for j in 5:
					trim.color = frame
					trim.box("metal", center + across * (j - 2) * w * 0.177 - Vector3.UP * (p.y * 0.54), axis * 0.064 + across * 0.046 + Vector3.UP * (p.y - 0.55), 0)
			trim.color = amber
			for s in [-1, 1]:
				trim.box("glow", center + axis * 0.081 * sign_+across * w * 0.32 * s - Vector3.UP * 0.21, axis * 0.04 + across * w * 0.19 + Vector3.UP * 0.057, 0)
	if size.z > 1.5:
		var surface := "planks" if timber else ("paving" if ancient else "metal grate")
		box(p - Vector3.UP * 0.011, Vector3(size.x - 0.16, 0.04, size.z - 0.16), surface, cap, 2.3)
		for i in 4:
			var d := Vector3(1, 0, 1).rotated(Vector3.UP, i * PI / 2)
			var corner := p + Vector3(d.x * (size.x / 2 - 0.4), 0.024, d.z * (size.z / 2 - 0.4))
			trim.color = amber
			trim.box("paint", corner, Vector3(0.54, 0.023, 0.095), 0)


func terrace(c: Vector3, r: float, j: int):
	var m := MeshInstance3D.new()
	var hill := CylinderMesh.new()
	hill.radial_segments = 24
	hill.top_radius = r - 0.095
	hill.bottom_radius = r + 0.15
	hill.height = 1.07
	m.mesh = hill
	m.material_override = Lib.surface("rock cliff", dice, 4.5)
	add_child(m)
	m.position = c
	var top := c + Vector3.UP * 0.49
	var lip := MeshInstance3D.new()
	var turf := CylinderMesh.new()
	turf.radial_segments = 24
	turf.top_radius = r
	turf.bottom_radius = r + 0.05
	turf.height = 0.14
	lip.mesh = turf
	lip.material_override = Lib.surface("grass" if j > 0 else "dry grass", dice, 3.82)
	lip.position = top
	add_child(lip)
	for i in 6:
		var d := Vector3.FORWARD.rotated(Vector3.UP, TAU * (i + 0.5) / 6)
		prop("stylized_nature_megakit/plant_7_big", top + d * (r - 0.4), 0.18, i)


func pit(home):
	var disk := Make.once("pit", func(m):
		m.color = Color("202e51")
		m.turned("metal", Vector3.UP * 0.016, [[1.24, 0], [1.18, 0.07], [0, 0.07]], 10)
		m.color = Color("ffe94b")
		m.ring("glow", Vector3.UP * 0.097, 1.16, 0.039, 10)
		m.ring("paint", Vector3.UP * 0.097, 0.92, 0.038, 10)
		for i in 4:
			var p = Vector3.RIGHT.rotated(Vector3.UP, i * PI * 0.5) * 1.12
			m.tube("glow", p, p + Vector3.UP * 0.43, 0.05, 6)
		m.box("glow", Vector3.UP * 0.11, Vector3(1.14, 0.025, 0.27))
		m.box("glow", Vector3.UP * 0.11, Vector3(0.27, 0.025, 1.14))
	)
	home.add_child(disk)
