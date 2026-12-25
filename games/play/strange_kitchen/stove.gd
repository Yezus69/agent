extends Node3D
## The stove: four gas burners with knobs that click from off to low, medium and high, grates, an oven with a flap.
## A burner warms the pan that stands on it; what happens in the pan is told in things.gd.

const J := preload("res://play/strange_kitchen/joinery.gd")
const Cup := preload("res://play/strange_kitchen/cup.gd")
const Place := preload("res://play/strange_kitchen/place.gd")
const FLAME := preload("res://play/strange_kitchen/flame.gdshader")
const UP := Vector3.UP
const NAMES := ["off", "low", "medium", "high"]

var wide := 0.62
var burners := []  # {place, power, knob, flame, label, turn}
var oven: Node3D
var room := "kitchen"


func setup(w: float, look: Dictionary, r: RandomNumberGenerator) -> void:
	wide = w
	name = "Stove"
	var b := J.new()
	var steel: Material = J.paint(look.enamel, 0.3) if look.enamel != Color("b9bcc0") else J.stuff("home/steel-brushed", 0.7, Color(0.92, 0.94, 0.97))
	var iron := J.paint(Color("17181a"), 0.62, 0.3)
	var chrome := J.paint(Color("c9ccd0"), 0.2, 0.95)
	var dark := J.paint(Color("101215"), 0.12)
	b.box(steel, Vector3(0.5 * w, 0.46, 0.27), Vector3(w - 0.006, 0.78, 0.54), 0.004)
	b.box(J.paint(Color("222222"), 0.7), Vector3(0.5 * w, 0.05, 0.27), Vector3(w - 0.04, 0.1, 0.5), 0.0)
	b.box(steel, Vector3(0.5 * w, 0.892, 0.31), Vector3(w - 0.004, 0.024, 0.62), 0.007)  # the top
	b.box(dark, Vector3(0.5 * w, 0.9055, 0.3), Vector3(w - 0.05, 0.004, 0.53), 0.002)
	b.box(steel, Vector3(0.5 * w, 0.828, 0.575), Vector3(w - 0.004, 0.105, 0.07), 0.01)  # the strip with the knobs
	b.box(steel, Vector3(0.5 * w, 0.145, 0.57), Vector3(w - 0.006, 0.09, 0.05), 0.006)
	b.box(steel, Vector3(0.5 * w, 0.955, 0.012), Vector3(w - 0.004, 0.11, 0.02), 0.006)
	var dx := 0.145 if w < 0.7 else 0.19 if w < 0.85 else 0.235
	for i in 4:
		var x := 0.5 * w + (dx if i % 2 else -dx)
		var z := 0.45 if i < 2 else 0.185
		var big := 0.05 if i in [0, 3] else 0.04
		b.turned(chrome, Vector3(x, 0.907, z), [[big + 0.016, 0.0], [big + 0.014, 0.006], [big, 0.008], [big, 0.016], [big - 0.008, 0.016]], 24)
		b.turned(iron, Vector3(x, 0.92, z), [[big - 0.004, 0.0], [big - 0.004, 0.006], [big - 0.012, 0.01], [0.0, 0.011]], 24)
		for k in 4:  # the grate
			var a := TAU * k / 4.0 + PI / 4.0
			var way := Vector3(cos(a), 0, sin(a))
			b.box(iron, Transform3D(Basis(UP, -a), Vector3(x, 0.933, z) + way * 0.082), Vector3(0.105, 0.012, 0.011), 0.003)
			b.box(iron, Vector3(x, 0.921, z) + way * 0.128, Vector3(0.012, 0.028, 0.012), 0.002)
		var frame := 0.125
		for s: float in [-1.0, 1.0]:
			b.box(iron, Vector3(x + s * frame, 0.932, z), Vector3(0.01, 0.011, 2.0 * frame), 0.002)
			b.box(iron, Vector3(x, 0.932, z + s * frame), Vector3(2.0 * frame, 0.011, 0.01), 0.002)
		var p := Place.new()
		p.label = ["front left burner", "front right burner", "back left burner", "back right burner"][i]
		p.takes = ["pan", "pot"]
		p.position = Vector3(x, 0.939, z)
		p.room = room
		p.wide = 0.13
		add_child(p)
		var ring := MeshInstance3D.new()
		if J.seen:
			var c := CylinderMesh.new()
			c.top_radius = big + 0.004
			c.bottom_radius = big + 0.004
			c.height = 0.022
			c.radial_segments = 48
			c.rings = 3
			c.cap_top = false
			c.cap_bottom = false
			ring.mesh = c
			var m := ShaderMaterial.new()
			m.shader = FLAME
			ring.material_override = m
		ring.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		ring.position = Vector3(x, 0.922, z)
		ring.visible = false
		add_child(ring)
		var knob := Node3D.new()
		knob.position = Vector3(0.5 * w + (i - 1.5) * minf(0.125, (w - 0.14) / 4.0), 0.828, 0.611)
		add_child(knob)
		var q := J.new()
		q.turned(chrome if look.enamel != Color("b9bcc0") else iron, Transform3D(Basis(Vector3.RIGHT, PI / 2), Vector3.ZERO), [[0.024, 0.0], [0.024, 0.004], [0.019, 0.006], [0.018, 0.024], [0.015, 0.027], [0.0, 0.027]], 20)
		q.box(J.paint(Color("e8462c"), 0.4), Vector3(0, 0.011, 0.0275), Vector3(0.004, 0.014, 0.003), 0.001)
		knob.add_child(q.node())
		var l := OmniLight3D.new()
		l.light_color = Color(0.35, 0.55, 1.0)
		l.light_energy = 0.0
		l.omni_range = 0.6
		l.light_specular = 0.25
		l.position = Vector3(x, 0.945, z)  # under the pan: it lights the hob and the wall, not the eggs
		l.visible = false
		add_child(l)
		burners.append({"place": p, "power": 0, "knob": knob, "flame": ring, "label": p.label, "turn": 0.0, "lamp": l, "idle": 0.0})
	add_child(b.node())
	# the oven
	oven = Cup.new()
	oven.label = "oven"
	oven.kind = "oven"
	oven.wide = w
	oven.high = 0.56
	oven.front = Vector3(0.5 * w, 0.48, 0.62)
	add_child(oven)
	var leaf := Node3D.new()
	leaf.position = Vector3(0.5 * w, 0.2, 0.575)
	oven.add_child(leaf)
	var o := J.new()
	o.box(steel, Vector3(0, 0.285, 0.02), Vector3(w - 0.01, 0.565, 0.045), 0.01)
	o.box(dark, Vector3(0, 0.26, 0.0435), Vector3(w - 0.17, 0.3, 0.004), 0.002)
	o.tube(chrome, [Vector3(-0.5 * w + 0.07, 0.5, 0.04), Vector3(-0.5 * w + 0.07, 0.5, 0.085), Vector3(0.5 * w - 0.07, 0.5, 0.085), Vector3(0.5 * w - 0.07, 0.5, 0.04)], 0.011, 10)
	leaf.add_child(o.node())
	oven.leaves.append({"node": leaf, "way": 1.0, "most": 1.45, "flap": true, "grip": Vector3(0, 0.5, 0.08)})


func turn(i: int) -> int:
	var u: Dictionary = burners[i]
	u.power = (u.power + 1) % 4
	_show(u)
	return u.power


func off(i: int) -> void:
	burners[i].power = 0
	_show(burners[i])


func _show(u: Dictionary) -> void:
	u.flame.visible = u.power > 0
	u.lamp.visible = u.power > 0
	u.lamp.light_energy = 0.1 * u.power
	if J.seen:
		u.flame.set_instance_shader_parameter("power", [0.0, 0.45, 0.9, 1.6][u.power])


func step(d: float) -> void:
	for u in burners:
		var to: float = -u.power * 1.35
		if absf(u.turn - to) > 0.001:
			u.turn = move_toward(u.turn, to, 9.0 * d)
			u.knob.rotation.z = u.turn


func burner_of(t: Node3D) -> int:
	for i in 4:
		if burners[i].place.holds == t:
			return i
	return -1
