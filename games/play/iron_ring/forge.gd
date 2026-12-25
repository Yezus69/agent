extends Node3D
## The forge: the pieces of the ring go into the fire, the bellows bring them to the right glow (too cold they break, too hot they run),
## then onto the anvil and three strokes while they glow.

const Marks := preload("res://kit/marks.gd")
const Use := preload("res://play/iron_ring/use.gd")

signal forged

var g: Node3D
var p: Node3D
var w := {}
var state := "empty"  # empty heating hot carried anvil done
var heat := 0.0
var strokes := 0
var fire_use: Node3D
var bellows: Node3D
var anvil: Node3D
var lump: Node3D  # the ring in work
var _iron: StandardMaterial3D
var _bag: Node3D
var _press := 0.0
var _coal: OmniLight3D
var _puff := 0.0


func build(game: Node3D, place: Node3D, words: Dictionary, wide: float) -> void:
	g = game
	p = place
	w = words
	var was: Transform3D = p.frame
	p.frame = global_transform
	var x1 := minf(wide / 2 - 0.5, 4.2)
	p.quad("burned ground 01", Vector3(-x1, 0.014, 5.0), Vector3(x1, 0.014, 5.0), Vector3(x1, 0.014, 0.3), Vector3(-x1, 0.014, 0.3), 0.8, 0.8)
	for e in [-1.0, 1.0]:
		p.pillar(Vector3(e * (x1 - 0.2), 0, 4.8), 3.24, 0.42, w.step, 0)
	p.beam(Vector3(-x1 - 0.1, 3.37, 4.8), Vector3(x1 + 0.1, 3.37, 4.8), 0.26, 0.28, w.wood)
	var a := Vector3(-x1 - 0.4, 3.46, 5.5)
	var b := Vector3(x1 + 0.4, 3.46, 5.5)
	var c := Vector3(x1 + 0.4, 4.25, 0.2)
	var d := Vector3(-x1 - 0.4, 4.25, 0.2)
	var up := Vector3(0, 0.16, 0)
	p.quad(w.roof, a + up, b + up, c + up, d + up)
	p.quad(w.wood, b, a, d, c, 0.6, 0.6)
	p.quad(w.roof, a, b, b + up, a + up)
	for q in [[a, d], [c, b]]:
		p.quad(w.wood, q[0], q[1], q[1] + up, q[0] + up)
	for i in 5:
		var x := lerpf(-x1, x1, i / 4.0)
		p.beam(Vector3(x, 3.4, 5.3), Vector3(x, 4.16, 0.3), 0.12, 0.16, w.wood)
	var f := ConvexPolygonShape3D.new()
	f.points = PackedVector3Array([a, b, c, d, a + up, b + up, c + up, d + up])
	p.shape(f, Transform3D())
	# the furnace: a block of brick with a mouth of fire
	var h := Vector3(-1.7, 0, 0.35)
	p.box(h + Vector3(0, 0, 0.55), Vector3(2.0, 0.85, 1.2), "red brick", 0.0, "b")
	for e in [-1.0, 1.0]:
		p.box(h + Vector3(e * 0.85, 0.85, 0.5), Vector3(0.3, 0.75, 1.1), "red brick", 0.0, "b")
	p.box(h + Vector3(0, 1.6, 0.5), Vector3(2.1, 0.45, 1.25), "red brick")
	p.box(h + Vector3(0, 2.05, 0.35), Vector3(1.3, 1.0, 0.9), "red brick", 0.0, "b", false)
	p.box(h + Vector3(0, 3.0, 0.25), Vector3(0.95, 2.6, 0.65), w.wall, 0.0, "b", false)
	p.box(h + Vector3(0, 5.6, 0.25), Vector3(1.15, 0.2, 0.85), w.trim, 0.0, "", false)
	p.box(h + Vector3(0, 0.85, 0.5), Vector3(1.4, 0.06, 0.95), p.glow(Color(1.0, 0.36, 0.08), 2.4), 0.0, "b", false)
	for i in 3:
		p.flame(h + Vector3((i - 1) * 0.36, 0.86, 0.45), 0.55 + 0.15 * (i % 2))
	# the anvil on its block, a bench with tools, water
	p.turned(Vector3(0.9, 0, 2.6), [[0.36, 0.0], [0.33, 0.5]], g.world.post, 10, false)
	p.block(Vector3(0.9, 0, 2.6), Vector3(0.7, 1.0, 0.55))
	p.prop("fantasy_props_megakit/anvil", Vector3(0.9, 0.5, 2.6), 0.0, 0.0, "none")
	p.prop("fantasy_props_megakit/workbench", Vector3(2.55, 0, 0.95), PI, 0.0, "box")
	p.prop("fantasy_props_megakit/whetstone", Vector3(3.3, 0, 3.2), -PI / 2, 0.0, "box")
	for i in 4:
		p.prop(["fantasy_props_megakit/axe_bronze", "fantasy_props_megakit/pickaxe_bronze", "fantasy_props_megakit/sword_bronze", "fantasy_props_megakit/shield_wooden"][i], Vector3(1.6 + i * 0.62, 1.45, 0.45), PI, 0.0, "none")
	p.box(Vector3(2.55, 1.36, 0.4), Vector3(2.6, 0.09, 0.09), w.wood, 0.0, "", false)
	p.lamp(h + Vector3(0, 1.2, 1.6), Color(1.0, 0.52, 0.2), 3.2, 8.0)
	p.prop("fantasy_props_megakit/chain_coil", Vector3(3.3, 0, 4.2), 0.4, 0.0, "none")
	p.frame = was
	fire_use = Use.at(self, Vector3(-1.7, 0, 1.6), "Lay the pieces into the fire", _at_fire, 1.7)
	Yard.thing(fire_use, "forge fire", {"use": true, "hurts": false, "size": Vector3(1.6, 1.6, 0.6)})
	bellows = Use.at(self, Vector3(-3.1, 0, 1.75), "Press the bellows", _blow, 1.6)
	Yard.thing(bellows, "bellows", {"use": true, "size": Vector3(0.7, 0.9, 1.1)})
	anvil = Use.at(self, Vector3(0.9, 0, 2.6), "Strike", _strike, 1.75, _onto)
	Yard.thing(anvil, "anvil", {"use": true, "size": Vector3(1.1, 1.05, 0.5)})
	var solid := StaticBody3D.new()
	var cs := CollisionShape3D.new()
	cs.shape = BoxShape3D.new()
	cs.shape.size = Vector3(0.55, 0.8, 0.95)
	cs.position = Vector3(0, 0.4, -0.35)
	solid.add_child(cs)
	bellows.add_child(solid)
	if p.seen:
		_bag = Node3D.new()
		bellows.add_child(_bag)
		_bag.position = Vector3(0, 0.45, -0.35)
		var leather: Material = _own("leather brown")
		var wood: Material = _own(w.wood)
		# two boards like leaves, folds of leather between them, a pipe into the fire, a long handle
		var leaf := PrismMesh.new()
		leaf.size = Vector3(0.62, 0.95, 0.05)
		for i in 5:
			var m := MeshInstance3D.new()
			if i in [0, 4]:
				m.mesh = leaf
				m.material_override = wood
				m.transform = Transform3D(Basis(Vector3.UP, -PI / 2) * Basis(Vector3.RIGHT, -PI / 2), Vector3(0.05, 0.1 * i, 0))
			else:
				var fold := PrismMesh.new()
				fold.size = Vector3(0.56 + 0.05 * (i % 2), 0.88 + 0.05 * (i % 2), 0.085)
				m.mesh = fold
				m.material_override = leather
				m.transform = Transform3D(Basis(Vector3.UP, -PI / 2) * Basis(Vector3.RIGHT, -PI / 2), Vector3(0.05, 0.1 * i, 0))
			_bag.add_child(m)
		var grip := MeshInstance3D.new()
		grip.mesh = BoxMesh.new()
		grip.mesh.size = Vector3(0.62, 0.05, 0.07)
		grip.material_override = wood
		grip.position = Vector3(-0.62, 0.42, 0)
		_bag.add_child(grip)
		var pipe := MeshInstance3D.new()
		pipe.mesh = CylinderMesh.new()
		pipe.mesh.top_radius = 0.04
		pipe.mesh.bottom_radius = 0.07
		pipe.mesh.height = 0.5
		pipe.material_override = _own("rusty metal 02")
		pipe.transform = Transform3D(Basis(Vector3.BACK, -PI / 2), Vector3(0.62, 0.5, -0.35))
		bellows.add_child(pipe)
		for q in [[-0.28, -0.52], [-0.28, -0.18], [0.3, -0.35]]:
			var leg := MeshInstance3D.new()
			leg.mesh = BoxMesh.new()
			leg.mesh.size = Vector3(0.08, 0.46, 0.08)
			leg.material_override = wood
			leg.position = Vector3(q[0], 0.23, q[1])
			bellows.add_child(leg)
		_coal = OmniLight3D.new()
		_coal.light_color = Color(1.0, 0.45, 0.15)
		_coal.omni_range = 5.0
		_coal.light_energy = 0.0
		_coal.position = Vector3(-1.7, 1.3, 1.5)
		add_child(_coal)


func _own(words: String) -> Material:
	var m: StandardMaterial3D = Lib.surface(words, null, 1.0).duplicate()
	m.uv1_world_triplanar = false
	return m


## The ring in work: quarters lying together.
func _make_lump(n: int) -> void:
	lump = Lump.new()
	lump.forge = self
	add_child(lump)
	if p.seen:
		_iron = StandardMaterial3D.new()
		_iron.albedo_color = Color(0.23, 0.22, 0.23)
		_iron.metallic = 0.7
		_iron.roughness = 0.5
		_iron.emission_enabled = true
		_iron.emission = Color(1.0, 0.3, 0.05)
		_iron.emission_energy_multiplier = 0.0
		for k in n:
			var m := MeshInstance3D.new()
			m.mesh = arc(TAU * k / n + 0.09, TAU * (k + 1) / n - 0.09, 0.34, 0.055)
			m.material_override = _iron
			lump.add_child(m)
	lump.add_to_group("carry")
	lump.remove_from_group("carry")


## A part of a ring lying on the ground, from one angle to another.
static func arc(from: float, to: float, big: float, thick: float) -> ArrayMesh:
	return preload("res://play/iron_ring/arc.gd").arc(from, to, big, thick)


func _at_fire(by: Node3D) -> void:
	match state:
		"empty":
			if g.pieces < g.needed:
				g.hud.say("The ring could be made whole here: %d of %d." % [g.pieces, g.needed], "")
				return
			state = "heating"
			heat = 0.15
			_make_lump(g.needed)
			lump.position = Vector3(-1.7, 0.96, 0.95)
			Yard.did("put down")
			Yard.did("come back with it")
			g.hud.say("Press the bellows till the iron is yellow.", "")
			fire_use.word = "Take the iron out"
		"heating":
			if heat < 0.7:
				g.hud.say("Too cold. More air!", "")
			elif heat > 1.05:
				g.hud.say("Too hot, it would run. Wait a moment.", "")
			else:
				state = "carried"
				by.hands.take(lump)
				g.hud.say("Quick, onto the anvil!", "")
		"carried":
			pass


func _blow(_by: Node3D) -> void:
	_press = 0.3
	Marks.burst(g, to_global(Vector3(-2.2, 1.1, 1.2)), "dust", 0.5)
	if state == "heating":
		heat = minf(1.3, heat + 0.2)
		Yard.did("light")
		Marks.burst(g, to_global(Vector3(-1.7, 1.2, 1.1)), "sparks", 0.6 + heat)


func _onto(_by: Node3D, thing: Node3D) -> bool:
	if thing != lump or state != "carried":
		return false
	state = "anvil"
	strokes = 0
	lump.global_transform = global_transform * Transform3D(Basis(), Vector3(0.9, 1.1, 2.6))
	Yard.did("put down")
	return true


func _strike(by: Node3D) -> void:
	if state != "anvil":
		g.hud.say("An anvil.", "")
		return
	if heat < 0.4:
		g.hud.say("It has gone cold. Back into the fire.", "")
		state = "heating"
		lump.position = Vector3(-1.7, 0.96, 0.95)
		return
	strokes += 1
	by.look.play("chop", 0.5)
	Yard.did("craft")
	Marks.burst(g, to_global(Vector3(0.9, 1.15, 2.6)), "sparks", 1.6)
	g.cam.shake(0.12)
	if strokes >= 3:
		state = "done"
		lump.queue_free()
		lump = null
		forged.emit()


func _physics_process(d: float) -> void:
	_press = maxf(0.0, _press - d)
	if _bag:
		_bag.scale.y = 1.0 - 0.55 * sin(PI * _press / 0.3)
	if state == "heating":
		heat = maxf(0.1, heat - 0.03 * d)
	elif state in ["carried", "anvil"]:
		heat = maxf(0.0, heat - 0.022 * d)
		if state == "carried" and lump and g.hero.hands.holds != lump:  # dropped
			state = "heating"
			lump.position = Vector3(-1.7, 0.96, 0.95)
			lump.rotation = Vector3.ZERO
	if _iron:
		var k := clampf(heat, 0.0, 1.2)
		_iron.emission = Color(1.0, 0.08 + 0.62 * k * k, 0.02 + 0.2 * k * k)
		_iron.emission_energy_multiplier = 3.2 * k
	if _coal:
		_coal.light_energy = 3.0 * heat if state == "heating" else 0.0


func want(me: Node3D) -> Dictionary:
	var to: Node3D = fire_use
	var left := 0
	match state:
		"empty":
			left = 9
		"heating":
			left = 4 + ceili(maxf(0.0, 0.72 - heat) / 0.2)
			if heat < 0.72:
				to = bellows
		"carried":
			left = 4
			to = anvil
		"anvil":
			left = 3 - strokes
			to = anvil
		_:
			return {}
	var o := {"what": "the Iron Ring made whole", "verb": "forge", "at": to, "radius": 1.0, "far": func() -> float: return 7.0 * left + minf(6.5, Vector2(to.global_position.x - me.global_position.x, to.global_position.z - me.global_position.z).length())}
	var gap := to.global_position - me.global_position
	gap.y = 0.0
	if gap.length() < 1.45 and (gap.length() < 0.5 or gap.normalized().dot(me.forward()) > 0.2) and not (state == "heating" and heat > 1.05):
		o.press = "x"
	return o


class Lump extends Node3D:
	var forge: Node3D

	func hint() -> String:
		return "The ring"
