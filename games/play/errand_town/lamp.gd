extends Node3D
## The great lamp: wick, oil, lens, fire, and the crank that turns it, in this order.

const Look := preload("res://kit/look.gd")
var game
var stage := 0
var fill := 0.0
var pouring := false
var turns := 0
var cool := 0.0
var reach := 2.6
var lit := false
var spin := 0.0
var speed := 0.0
var seen := DisplayServer.get_name() != "headless"
var parts := {}
var beam: Node3D
var tank: MeshInstance3D
const NEED := 4


func start(at: Vector3) -> void:
	position = at
	add_to_group("use")
	Yard.thing(self, "lamp", {"use": true, "good": true, "size": Vector3(1.2, 2.0, 1.2)})
	if not seen:
		return
	var glass := StandardMaterial3D.new()
	glass.albedo_color = Color(0.7, 0.9, 1.0, 0.28)
	glass.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	glass.roughness = 0.05
	glass.metallic_specular = 0.9
	glass.cull_mode = BaseMaterial3D.CULL_DISABLED
	tank = _tube(0.4, 0.4, 0.3, 1.1, glass, false)
	var oil := StandardMaterial3D.new()
	oil.albedo_color = Color("#d89020")
	oil.roughness = 0.2
	parts.oil = _tube(0.36, 0.36, 0.28, 1.1, oil, true)
	parts.oil.visible = false
	var cloth := StandardMaterial3D.new()
	cloth.albedo_color = Color("#f6ead0")
	parts.wick = _tube(0.05, 0.05, 0.34, 1.42, cloth, true)
	parts.wick.visible = false
	var brass := StandardMaterial3D.new()
	brass.albedo_color = Color("#c89040")
	brass.metallic = 0.8
	brass.roughness = 0.35
	parts.lens = Node3D.new()
	add_child(parts.lens)
	for i in 4:
		var ring := MeshInstance3D.new()
		var g := TorusMesh.new()
		g.inner_radius = 0.5 - 0.09 * absf(i - 1.5)
		g.outer_radius = g.inner_radius + 0.07
		ring.mesh = g
		ring.material_override = glass if i % 3 else brass
		ring.position.y = 1.3 + 0.2 * i
		parts.lens.add_child(ring)
	var ball := MeshInstance3D.new()
	var s := CylinderMesh.new()
	s.top_radius = 0.42
	s.bottom_radius = 0.42
	s.height = 0.62
	ball.mesh = s
	ball.material_override = glass
	ball.position.y = 1.62
	parts.lens.add_child(ball)
	parts.lens.visible = false
	var crank := Node3D.new()
	add_child(crank)
	crank.position = Vector3(0, 0.62, 0)
	parts.crank = crank
	var arm := MeshInstance3D.new()
	var bar := BoxMesh.new()
	bar.size = Vector3(0.95, 0.06, 0.06)
	arm.mesh = bar
	arm.material_override = brass
	crank.add_child(arm)


func _tube(a: float, b: float, high: float, y: float, m: Material, on: bool) -> MeshInstance3D:
	var o := MeshInstance3D.new()
	var c := CylinderMesh.new()
	c.top_radius = a
	c.bottom_radius = b
	c.height = high
	o.mesh = c
	o.material_override = m
	o.position.y = y
	add_child(o)
	return o


func hint() -> String:
	if not game.has_parts() and stage == 0:
		return "Look at the lamp"
	return ["Set the new wick", "Stop pouring" if pouring else "Pour the oil", "Set the lens", "Light the lamp", "Turn the crank", "It shines"][stage]


func goal() -> String:
	return ["Up the lighthouse: set the wick", "Pour the oil up to the mark, not over it", "Set the lens on its ring", "Light the lamp", "Turn the crank until the light goes round: %d of %d" % [turns, NEED], ""][stage]


func want() -> Dictionary:
	var near_: bool = game.near(self, 2.3)
	var w := {"what": ["set the wick", "pour the oil", "set the lens", "light the lamp", "turn the crank", "done"][stage], "verb": ["put in", "pour", "put on", "light", "turn", "look"][stage], "at": self, "radius": 1.3, "press": "x" if near_ else ""}
	if near_:  # close, turned toward it, and what is still to do here
		if stage == 1:
			w.press = "x" if not pouring and fill < 0.7 or pouring and fill > 0.72 else ""
		var rest: float = 1.0 - fill if stage == 1 else 0.4 * (NEED - turns) if stage == 4 else 0.0
		w.far = func():
			var o: Vector3 = global_position - game.hero.global_position
			o.y = 0.0
			return maxf(0.0, o.length() - 1.3) + 0.3 * (1.0 - o.normalized().dot(game.hero.forward())) + rest
	return w


func use(_by = null) -> bool:
	if stage == 0 and not game.has_parts():
		game.hud.say("It needs a wick, oil and a lens.", "flame")
		return true
	match stage:
		0:
			_next("wick", 0.03, "the wick is in")
			Yard.did("tool on obstacle")
		1:
			pouring = not pouring
			if not pouring:
				if fill >= 0.68 and fill <= 0.94:
					game.hud.bar("fuel", -1.0)
					_next("oil", 0.04, "the oil is in")
					Yard.did("pour")
				else:
					game.hud.say("More. Up to the mark.", "jug")
		2:
			_next("lens", 0.04, "the lens is on")
		3:
			_next("fire", 0.03, "the lamp burns")
			Yard.did("light")
			_flame()
		4:
			if cool <= 0.0:
				turns += 1
				cool = 0.15
				speed = 0.12 * turns
				Yard.did("turn knob")
				if parts.has("crank"):
					parts.crank.rotation.y += 0.7
				if turns >= NEED:
					stage = 5
					Yard.gain(0.04, "the light goes round")
					game.win()
	return true


func _next(what: String, share: float, why: String) -> void:
	stage += 1
	Yard.gain(share, why)
	if what in ["wick", "oil", "lens"]:
		game.take_part(what)
	if parts.has(what):
		parts[what].visible = true
	game.hud.say(why.capitalize() if false else why[0].to_upper() + why.substr(1), {"wick": "torch", "oil": "jug", "lens": "magnifying glass", "fire": "flame"}[what])


func _flame() -> void:
	lit = true
	if not seen:
		return
	Look.lamp("fire", self, Vector3(0, 1.45, 0), {"model": false, "power": 1.6, "reach": 16.0})
	beam = Node3D.new()
	beam.position.y = 1.65
	add_child(beam)
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	m.vertex_color_use_as_albedo = true
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.albedo_color = Color("#ffe6a0")
	for side in 2:
		var s := SurfaceTool.new()
		s.begin(Mesh.PRIMITIVE_TRIANGLES)
		for i in 16:
			var a := TAU * i / 16.0
			var b := TAU * (i + 1) / 16.0
			var far := 70.0
			var p := [Vector3(sin(a) * 0.4, cos(a) * 0.4, -0.5), Vector3(sin(b) * 0.4, cos(b) * 0.4, -0.5), Vector3(sin(b) * 6.0, cos(b) * 6.0, -far), Vector3(sin(a) * 6.0, cos(a) * 6.0, -far)]
			var c := [Color(1, 1, 1, 0.2), Color(1, 1, 1, 0.2), Color(1, 1, 1, 0.0), Color(1, 1, 1, 0.0)]
			for k in [0, 1, 2, 0, 2, 3]:
				s.set_color(c[k])
				s.add_vertex(p[k])
		var o := MeshInstance3D.new()
		o.mesh = s.commit()
		o.material_override = m
		o.rotation.y = PI * side
		o.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		beam.add_child(o)
		var l := SpotLight3D.new()
		l.spot_range = 90.0
		l.spot_angle = 8.0
		l.light_energy = 14.0
		l.light_color = Color("#ffe6b0")
		l.rotation.y = PI * side
		beam.add_child(l)


func _physics_process(d: float) -> void:
	cool -= d
	if pouring:
		fill += 0.42 * d
		game.hud.bar("fuel", fill)
		if fill >= 1.0:
			pouring = false
			fill = 0.35
			game.hud.say("It runs over! Wipe it up and pour again.", "jug")
		if parts.has("oil"):
			parts.oil.visible = true
			parts.oil.scale.y = maxf(0.05, fill)
			parts.oil.position.y = 0.96 + 0.14 * fill
	spin += speed * d * 2.0
	if beam:
		beam.rotation.y = spin
