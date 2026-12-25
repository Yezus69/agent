extends Node3D

const M := preload("res://kit/items_make.gd")
const L := preload("res://play/find_it/lines.gd")
const GOLD := Color("ffc654")
const INK := Color("1c293e")
const CREAM := Color("ffefbf")
const RED := Color("ad213d")
const UP := Vector3.UP
var stamp := 0
var kind := ""
var content: Node3D
var lid: Node3D
var shutter: Node3D
var base := 0.0
var swing := 0.0
var unlocked := false
var emptied := false
var disk: Node3D
var actor: Node3D
var start := Vector3.ZERO
var signal_light: OmniLight3D
var tangent := Vector3.ZERO


func make(sort: String, p: Vector3, angle: float, item: Array, seal: int):
	kind = sort
	stamp = seal
	position = p
	start = p
	rotation.y = angle
	tangent = Vector3.RIGHT.rotated(UP, angle)
	match kind:
		"chest", "lock": base = 0.42
		"shelf": base = 2.1
		"runner": base = 0.83
		"step": base = 0.12
		"drawer": base = 0.89
		"hand": base = 1.0
		_: base = 0.85
	if Lib.dark: return
	var m := M.new()
	var paint := Color(L.PAINT[stamp])
	match kind:
		"door":
			make_gate(m)
		"clerk", "hand":
			actor = Lib.make(L.U+("worker_female" if kind == "clerk" else "doctor_male_old"), 1.72)
			add_child(actor)
			Lib.play(actor, "wave")
			if kind == "clerk":
				m.color = INK
				m.tube("paint", Vector3(0.71, 0, 0), Vector3(0.71, 2.13, 0), 0.045)
				m.tube("gold", Vector3(0.71, 0, 0), Vector3(0.71, 0.17, 0), 0.29)
				m.color = GOLD
				m.cut("glow", Vector3(0.71, 2.01, 0), M.circle(0.36))
				m.color = INK
				m.box("paint", Vector3(0.71, 2.07, -0.06), Vector3(0.1, 0.3, 0.03))
				m.ball("paint", Vector3(0.71, 1.84, -0.06), 0.06)
			else:
				m.color = GOLD
				m.tube("gold", Vector3(0, 0.9, -0.54), Vector3(0, 1, -0.54), 0.5)
				Lib.play(actor, "carry")
		"chest", "lock", "drawer":
			make_box(m, paint)
		"runner":
			actor = Lib.make("ultimate_monsters/dog", 0.86)
			add_child(actor)
			Lib.play(actor, "run", 0.0, 0.85)
			m.color = paint
			m.tube("paint", UP*0.75, UP*base, 0.4)
		"step":
			m.color = INK
			m.tube("metal", Vector3.ZERO, UP*base, 1.04, 12)
			m.color = paint
			m.ring("glow", UP*base, 0.91, 0.055)
			m.ring("paint", UP*base, 0.79, 0.055)
		_:
			if kind == "shelf":
				m.color = Color("854733")
				for x in [-0.63, 0.63]:
					m.box("wood", Vector3(x, 1.04, 0), Vector3(0.11, 2.08, 0.78))
				for h in [0.08, 0.68, 1.28, 2.04]:
					m.box("wood", UP*h, Vector3(1.45, 0.12, 0.89))
				for n in 3:
					var books := Lib.make("fantasy_props_megakit/bookgroup_medium_1", 0.33)
					books.position = UP*(n*0.6+0.14)
					add_child(books)
			else:
				m.color = INK
				m.turned("paint", Vector3.ZERO, [[0, 0], [0.56, 0], [0.56, 0.11], [0.45, 0.16], [0.4, 0.68], [0.59, 0.76], [0.59, 0.84], [0, 0.84]], 12)
				m.color = GOLD
				m.ring("gold", UP*0.16, 0.455, 0.032)
				m.ring("gold", UP*0.75, 0.584, 0.024)
			m.color = paint
			m.tube("paint", UP*(base-0.035), UP*base, 0.53)
	if item:
		content = Lib.make(item[2], item[3])
		content.position = UP*base
		if kind == "hand": content.position.z = -0.54
		if kind in ["chest", "lock", "drawer"]: content.visible = false
		add_child(content)
		var center := Vector3(0, base-0.24, -0.49)
		match kind:
			"chest", "lock": center = Vector3(0, 0.53, -0.59)
			"drawer": center = Vector3(0, 0.5, -0.59)
			"step": center = Vector3(0, 0.124, 0.58)
			"runner": center = Vector3(0, 1.0, 0.49)
			"hand": center = Vector3(0, 0.88, -1.01)
		disk = badge(stamp)
		disk.position = center
		if kind == "step": disk.rotation.x = -PI/2
		elif kind == "runner": disk.rotation.y = PI
		add_child(disk)
		signal_light = OmniLight3D.new()
		signal_light.light_color = CREAM
		signal_light.light_energy = 1.95
		signal_light.omni_range = 3.3
		signal_light.position = Vector3(0, base+1.1, -0.94)
		add_child(signal_light)
	add_child(m.node())


static func badge(tag: int) -> Node3D:
	var m := M.new()
	m.color = GOLD
	m.cut("gold", Vector3.ZERO, M.circle(0.328), 0.105)
	m.color = INK
	m.cut("paint", Vector3(0, 0, -0.054), M.circle(0.301), 0.05)
	m.color = Color(L.PAINT[tag])
	m.cut("glow", Vector3(0, 0, -0.085), M.shape(L.BADGES[tag], 0.236), 0.042)
	return m.node()


func make_box(m, paint):
	m.color = Color("733527")
	m.box("wood", UP*0.39, Vector3(1.53, 0.78, 1.07), 0.07)
	m.color = INK
	m.box("paint", UP*0.785, Vector3(1.38, 0.03, 0.97))
	m.color = paint
	for h in [0.11, 0.72]:
		m.box("paint", UP*h, Vector3(1.59, 0.084, 1.13))
	m.color = GOLD
	for s in [-1, 1]:
		m.box("gold", Vector3(s*0.56, 0.43, 0), Vector3(0.095, 0.78, 1.13))
	lid = Node3D.new()
	add_child(lid)
	var top := M.new()
	top.color = Color("aa5334")
	if kind == "drawer":
		m.color = INK
		m.box("wood", Vector3(0, 1.18, 0.48), Vector3(1.55, 0.82, 0.13))
		for x in [-0.735, 0.735]:
			m.box("wood", Vector3(x, 1.18, 0.2), Vector3(0.11, 0.82, 0.68))
		m.color = GOLD
		m.box("gold", Vector3(0, 1.58, 0.2), Vector3(1.64, 0.13, 0.77))
		var slats := M.new()
		slats.color = Color("b15230")
		for n in 5:
			slats.box("wood", Vector3(0, 1.12+n*0.09, -0.131), Vector3(1.37, 0.09, 0.08))
		shutter = slats.node()
		add_child(shutter)
		top.box("wood", Vector3(0, 0.94, -0.115), Vector3(1.38, 0.27, 0.085))
		top.box("wood", Vector3(0, 0.835, 0.145), Vector3(1.36, 0.1, 0.51))
	else:
		lid.position = Vector3(0, 0.79, 0.52)
		top.box("wood", Vector3(0, 0.14, -0.52), Vector3(1.6, 0.28, 1.13), 0.11)
		top.color = GOLD
		for s in [-1, 1]:
			top.box("gold", Vector3(s*0.56, 0.15, -0.52), Vector3(0.12, 0.33, 1.17))
	lid.add_child(top.node())


func make_gate(m):
	m.color = INK
	for s in [-1, 1]:
		m.box("paint", Vector3(s*1.13, 1.52, 0), Vector3(0.29, 3.02, 0.58))
		m.color = GOLD
		for y in [0.19, 2.75]:
			m.box("gold", Vector3(s*1.13, y, 0), Vector3(0.41, 0.32, 0.71))
		m.color = INK
	m.box("paint", UP*2.96, Vector3(2.92, 0.31, 0.79))
	m.box("paint", UP*0.06, Vector3(2.76, 0.12, 1.17))
	m.color = GOLD
	m.box("gold", UP*3.14, Vector3(3.02, 0.086, 0.88))
	m.color = CREAM
	m.box("glow", Vector3(0, 1.51, 0.22), Vector3(2.1, 2.86, 0.05))
	var panel := M.new()
	panel.color = RED
	panel.planks(UP*1.48, 2.04, 2.72, 0.22, 8)
	panel.color = GOLD
	for h in [0.33, 2.59]:
		panel.box("gold", UP*h, Vector3(2.03, 0.086, 0.3))
	panel.color = INK
	panel.box("paint", Vector3(0, 1.24, -0.14), Vector3(1.3, 0.22, 0.12))
	panel.color = GOLD
	panel.box("gold", Vector3(0, 1.348, -0.2), Vector3(1.4, 0.065, 0.1))
	panel.color = CREAM
	panel.box("paint", Vector3(0, 1.98, -0.19), Vector3(0.98, 0.61, 0.14))
	panel.color = RED
	for s in [-1, 1]:
		panel.tube("paint", Vector3(s*0.46, 2.23, -0.27), Vector3(0, 1.9, -0.27), 0.036)
	lid = panel.node()
	add_child(lid)
	var light := OmniLight3D.new()
	light.position = Vector3(0, 2, -1.44)
	light.light_energy = 3.5
	light.omni_range = 4.9
	light.light_color = Color("ffcc89")
	add_child(light)


func operate(dt: float):
	if not unlocked or swing >= 1.0: return
	swing = minf(1.0, swing+dt*2.15)
	if Lib.dark: return
	var f := smoothstep(0, 1, swing)
	match kind:
		"door": lid.position.y = f*2.5
		"drawer":
			var pull := smoothstep(0.16, 0.92, f)
			shutter.scale.y = maxf(0.01, 1.0-f*2.4)
			shutter.position.y = 1.54*(1.0-shutter.scale.y)
			lid.position.z = -pull*0.48
			content.position.z = 0.15+lid.position.z
			content.visible = not emptied and f > 0.32
			content.scale = Vector3.ONE*lerpf(0.51, 0.78, pull)
		"chest", "lock":
			lid.rotation.x = f*1.94
			content.visible = not emptied and f > 0.46
			content.position.y = lerpf(0.63, 0.81, f)


static func satchel(tag: int) -> Node3D:
	var m := M.new()
	m.color = Color("784528")
	m.box("wood", Vector3.ZERO, Vector3(0.67, 0.58, 0.35), 0.1)
	m.color = Color("c4864b")
	m.box("paint", Vector3(0, 0.14, -0.08), Vector3(0.71, 0.33, 0.29), 0.07)
	m.color = GOLD
	for x in [-0.24, 0.24]:
		m.box("gold", Vector3(x, -0.035, -0.2), Vector3(0.08, 0.14, 0.09))
	var n := m.node()
	var button := badge(tag)
	button.position.z = -0.22
	button.scale = Vector3.ONE*0.6
	n.add_child(button)
	return n


func point(to: Vector3):
	var m := M.new()
	var p := Vector3(0.71, 1.37, 0)
	m.color = GOLD
	var n := Node3D.new()
	add_child(n)
	n.position = p
	n.look_at(Vector3(to.x, global_position.y+p.y, to.z))
	m.box("paint", Vector3.FORWARD*0.6, Vector3(0.24, 0.11, 1.21))
	m.tube("glow", Vector3.FORWARD*1.01, Vector3.FORWARD*1.62, 0.33, 6, 0.02)
	n.add_child(m.node())
