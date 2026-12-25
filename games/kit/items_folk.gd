extends RefCounted
## Signs, people to talk to, shops, checkpoints, camp fires, torches, goals. Made through items.gd, where every setting is explained.
## Text goes to the screen of kit/hud.gd (it joins the group "hud"); without one it floats above the thing.

const Base := preload("res://kit/items_base.gd")
const Make := preload("res://kit/items_make.gd")
const Carry := preload("res://kit/items_carry.gd")
const Here := preload("res://kit/items_folk.gd")


## Pages of text, to be read one after another. then: called when the last one is closed.
static func talk(who: Base, name_: String, pages, then := Callable()) -> void:
	var list: Array = pages if pages is Array else [str(pages)]
	var h := who.hud()
	if h:
		h.talk(name_, list, then)
		return
	if not Make.blind:
		var old := who.get_node_or_null("words")
		if old:
			old.free()
		var l := Base.label(who, "\n".join(list), Vector3(0, 2.3, 0), 0.22, Color.WHITE, true)
		if l:
			l.name = "words"
			l.width = 900
			l.autowrap_mode = TextServer.AUTOWRAP_WORD
			var t := who.create_tween()
			t.tween_interval(4.0)
			t.tween_callback(l.queue_free)
	if then.is_valid():
		then.call()


class Sign extends Base:
	func make() -> void:
		verb = "read"
		reach = 1.8
		side = Vector3(0, 0, -0.6)
		if how.has("model"):
			add_child(model(how.model, how.get("tall", 1.3)))
		else:
			var m := Make.new()
			var c := Make.tint(how.get("color"), Color("a9743f"))
			m.color = c.darkened(0.3)
			m.box("wood", Vector3(0, 0.6, 0.03), Vector3(0.11, 1.2, 0.1), 0.02)
			if how.has("points"):  # a sign that points somewhere: "left" "right" or an angle
				m.color = c
				var s := -1.0 if how.points is String and how.points == "right" else 1.0
				var o := PackedVector2Array([Vector2(0.5, 0.17), Vector2(-0.3, 0.17), Vector2(-0.55, 0), Vector2(-0.3, -0.17), Vector2(0.5, -0.17)])
				if s < 0:
					for i in o.size():
						o[i].x *= -1
				m.cut("wood", Vector3(0, 0.98, -0.05), o, 0.07, 0.015)
			else:
				for i in 3:
					m.color = c.lightened(0.06 * (i % 2))
					m.box("wood", Transform3D(Basis(Vector3.BACK, 0.015 * (i - 1)), Vector3(0.012 * (i - 1), 0.72 + 0.18 * i, -0.05)), Vector3(0.96, 0.17, 0.06), 0.02)
				m.color = Color("4d525c")
				for x in [-0.4, 0.4]:
					for y in [0.72, 1.08]:
						m.ball("metal", Vector3(x, y, -0.085), 0.02, 1.0, 6)
			add_child(m.node())
			var short: String = how.get("short", "...")
			var l := label(self, short, Vector3(0, 0.92 if not how.has("points") else 0.98, -0.1), 0.2, Color("fff4d8"))
			if l:
				l.width = 280
				l.outline_modulate = Color("3a2413")
		solid(self, [[Vector3(0, 0.55, 0), 0.12, 1.1]])
		usable()

	func hint() -> String:
		return "Read"

	func use(by: Node = null) -> bool:
		Here.talk(self, how.get("title", ""), how.get("text", "..."), func(): happen(by))
		return true


class Person extends Base:
	var fig: Node3D
	var mark: Node3D
	var turn_ := 0.0
	var at_ := 0
	var stage := 0  # 0 not met, 1 has asked, 2 has got what it wanted
	var tall := 1.7
	var talking := false

	func make() -> void:
		verb = "talk to"
		reach = 2.1
		tall = how.get("tall", 1.7)
		fig = looks(["villager", "person", "farmer", "wizard"], tall)
		turn_ = 0.0
		solid(self, [[Vector3(0, tall / 2, 0), 0.32, tall]])
		usable()
		add_to_group("mild")
		if how.has("asks"):
			add_to_group("takes_things")
		if not Make.blind:
			mark = Make.once("speech%s" % how.has("asks"), func(m):
				m.color = Make.COLORS.gold
				if how.has("asks"):
					m.box("glow", Vector3(0, 0.25, 0), Vector3(0.09, 0.26, 0.09), 0.03)
					m.ball("glow", Vector3(0, 0.05, 0), 0.055, 1.0, 10)
				else:
					m.color = Color.WHITE
					m.cut("paint", Vector3(0, 0.2, 0), PackedVector2Array([Vector2(0.24, 0.15), Vector2(-0.24, 0.15), Vector2(-0.24, -0.09), Vector2(-0.02, -0.09), Vector2(0.09, -0.22), Vector2(0.1, -0.09), Vector2(0.24, -0.09)]), 0.06, 0.02)
					m.color = Color("30343c")
					for x in [-0.11, 0.0, 0.11]:
						m.ball("paint", Vector3(x, 0.23, -0.03), 0.027, 1.0, 8))
			mark.position.y = tall + 0.25
			add_child(mark)
		play("idle")

	func play(a: String) -> void:
		if not Make.blind and Lib.has_method("play"):
			Lib.play(fig, a)

	func _process(d: float) -> void:
		if mark:
			mark.rotation.y += d * 1.5
			mark.position.y = tall + 0.25 + 0.05 * sin(keeper.t * 3.0)
			mark.visible = not talking and (stage < 2 if how.has("asks") else not done or how.get("mark", true))
		if is_instance_valid(Yard.me):  # looks at who comes near
			var p := to_local(Yard.me.global_position)
			var to := atan2(-p.x, -p.z) if Vector2(p.x, p.z).length() < 5.0 else 0.0
			turn_ = lerp_angle(turn_, to, minf(1.0, 5.0 * d))
			fig.rotation.y = turn_

	func hint() -> String:
		return "Talk"

	## What it wants: {"for": "apple", "n": 1, "before": [pages], "after": [pages], "gives": "red key", "take": func(): bool}
	func has_it(by) -> bool:
		var a: Dictionary = how.asks
		if a.has("when"):
			return a.when.call()
		var t := Carry.held(by)
		return t and "kind" in t and (t.what == a["for"] or t.kind == a["for"]) or keeper.bag.get(a["for"], 0) >= a.get("n", 1)

	func use(by: Node = null) -> bool:
		if talking:
			return false
		talking = true
		play("wave" if at_ == 0 else "idle")
		var name_: String = how.get("title", what.capitalize())
		if how.has("asks") and stage < 2:
			var a: Dictionary = how.asks
			if has_it(by):
				var t := Carry.held(by)
				if t and "kind" in t and (t.what == a["for"] or t.kind == a["for"]):
					if "hands" in by and by.hands and by.hands.get("holds") == t:
						by.hands.holds = null
					if "holds" in by:
						by.holds = null
					Yard.forget(t)
					t.queue_free()
				elif not a.has("when") and keeper.bag.get(a["for"], 0) >= a.get("n", 1):
					keeper.give(a["for"], -a.get("n", 1))
				stage = 2
				Here.talk(self, name_, a.get("after", ["Thank you!"]), func(): _paid(by))
			else:
				stage = 1
				Here.talk(self, name_, a.get("before", ["Bring me %s." % a["for"]]), func(): _end(by))
			return true
		var s = how.get("says", ["Hello!"])
		if s is Callable:
			s = s.call()
		if s is Array and s.size() > 0 and s[0] is Array:  # something new each time, the last one again and again
			s = s[mini(at_, s.size() - 1)]
		at_ += 1
		Here.talk(self, name_, s, func(): _end(by))
		return true

	func _end(by: Node) -> void:
		talking = false
		play("idle")
		if not how.has("asks"):
			happen(by)

	func _paid(by: Node) -> void:
		talking = false
		play("cheer")
		var g = how.asks.get("gives", "")
		if g is String and g:
			keeper.give(g, 1)
			say("You got the " + g, g)
			Make.sparkle(self, Vector3(0, tall * 0.7, -0.5), Color(1, 0.9, 0.4), 1.5)
		happen(by)

	func take(by: Node, t: Node) -> bool:  # hero.gd offers what it holds
		if by == null or not how.has("asks") or stage == 2 or t == null or not "kind" in t:
			return false
		if t.what == how.asks["for"] or t.kind == how.asks["for"]:
			return use(by)
		return false

	func my_want() -> Dictionary:
		if how.has("asks") and stage < 2 and (stage == 1 or how.get("known", false)) and not has_it(Yard.me) and not how.asks.has("when"):
			var got := Carry.find(self, how.asks["for"])
			if got:
				return got
		var w := super()
		if stage == 1:
			w.what = what + " again"
		return w


class Shop extends Person:  # goods: [[name, price], [name, price, func(): ...], ...] paid in "coin" or how.money
	func use(by: Node = null) -> bool:
		if talking:
			return false
		var h := hud()
		if h == null:
			return false
		talking = true
		play("wave")
		var money: String = how.get("money", "coin")
		var names := []
		for g in how.get("goods", []):
			names.append([g[0].capitalize(), str(g[1]), g[0]])
		names.append([how.get("bye", "Nothing, thank you"), "", ""])
		h.choose(how.get("says", "What would you like?"), names, func(i): _buy(i, by), money)
		return true

	func _buy(i: int, by: Node) -> void:
		talking = false
		var goods: Array = how.get("goods", [])
		if i < 0 or i >= goods.size():
			return
		var g: Array = goods[i]
		var money: String = how.get("money", "coin")
		if keeper.bag.get(money, 0) < g[1]:
			say("Not enough %ss" % money, money)
			return
		keeper.give(money, -g[1])
		if g.size() > 2 and g[2] is Callable:
			g[2].call()
		else:
			keeper.give(g[0], 1)
		say("You bought the " + g[0], g[0])
		play("cheer")
		Make.sparkle(self, Vector3(0, 1.2, -0.5))
		happen(by)


class Flag extends Base:  # a checkpoint: touched once, one comes back here
	var cloth: Node3D
	var up := 0.0

	func make() -> void:
		verb = "reach"
		reach = how.get("reach", 1.4)
		var m := Make.new()
		m.color = Color("77716a")
		m.turned("stone", Vector3.ZERO, [[0, 0], [0.4, 0], [0.4, 0.1], [0.28, 0.2], [0, 0.2]], 8, true)
		m.color = Color("d9dee5")
		m.tube("metal", Vector3(0, 0.1, 0), Vector3(0, 2.6, 0), 0.045, 10)
		m.color = Make.COLORS.gold
		m.ball("gold", Vector3(0, 2.66, 0), 0.1, 1.0, 12)
		add_child(m.node())
		cloth = Node3D.new()
		cloth.position.y = 0.45
		add_child(cloth)
		if not Make.blind:
			_cloth(Color("9aa0aa"))

	func _cloth(c: Color) -> void:
		for n in cloth.get_children():
			n.queue_free()
		var q := MeshInstance3D.new()
		q.mesh = PlaneMesh.new()
		q.mesh.size = Vector2(1.0, 0.62)
		q.mesh.orientation = PlaneMesh.FACE_Z
		q.mesh.subdivide_width = 10
		q.position = Vector3(0.52, 0.31, 0)
		var s := ShaderMaterial.new()
		s.shader = Shader.new()
		s.shader.code = "shader_type spatial; render_mode cull_disabled; uniform vec3 tint : source_color;
void vertex() { float k = UV.x; VERTEX.z += sin(TIME * 6.0 - k * 5.0) * 0.09 * k; VERTEX.y -= 0.05 * k * k; }
void fragment() { float d = length((UV - vec2(0.42, 0.5)) * vec2(1.6, 1.0)); vec3 c = mix(vec3(1.0, 0.97, 0.88), tint, step(0.2, d)); ALBEDO = c; ROUGHNESS = 1.0; BACKLIGHT = tint * 0.3; }"
		s.set_shader_parameter("tint", c)
		q.material_override = s
		cloth.add_child(q)

	func _physics_process(d: float) -> void:
		if not done:
			if near(Yard.me, reach):
				keeper.last = self
				keeper.home = global_position + global_basis * Vector3(0, 0.1, -0.9)
				keeper.home_yaw = global_rotation.y
				if "checkpoint" in Yard.me:
					Yard.me.checkpoint = keeper.home
					if "checkpoint_face" in Yard.me:
						Yard.me.checkpoint_face = keeper.home_yaw
				busy = true
				if not Make.blind:
					_cloth(Make.tint(how.get("color"), Make.COLORS.red))
				Make.sparkle(self, Vector3(0, 1.6, 0), Color(1, 0.9, 0.5), 1.6)
				say(how.get("says", "Checkpoint"), "flag")
				happen(Yard.me)
		elif up < 1.0:
			up = minf(1.0, up + d * 1.6)
			cloth.position.y = 0.45 + 1.5 * (1.0 - (1.0 - up) * (1.0 - up))
			busy = up < 1.0


class Fire extends Base:  # a camp fire (rest: health back, checkpoint) or a torch, burning or to be lit
	var flame: Node3D
	var lit := true
	var kind := "camp fire"

	func make() -> void:
		kind = how.get("kind", kind)
		lit = how.get("lit", true)
		verb = "rest at" if kind == "camp fire" else "light"
		reach = 2.0 if kind == "camp fire" else 1.6
		var m := Make.new()
		if kind == "camp fire":
			for i in 9:
				var a := TAU * i / 9
				m.color = Color("827b70").lightened(0.06 * (i % 3))
				m.ball("stone", Transform3D(Basis(Vector3.UP, a), Vector3(cos(a) * 0.52, 0.08, sin(a) * 0.52)), 0.16, 0.75, 8)
			for i in 5:
				var a := TAU * i / 5
				m.color = Color("5d3d22").lightened(0.05 * (i % 2))
				m.tube("wood", Vector3(cos(a) * 0.42, 0.06, sin(a) * 0.42), Vector3(-cos(a) * 0.08, 0.4, -sin(a) * 0.08), 0.055, 8)
			solid(self, [[Vector3(0, 0.15, 0), 0.55, 0.3]])
		elif kind == "brazier":
			m.color = Color("3f434d")
			for i in 3:
				var a := TAU * i / 3
				m.tube("metal", Vector3(cos(a) * 0.36, 0, sin(a) * 0.36), Vector3(cos(a) * 0.2, 0.85, sin(a) * 0.2), 0.035, 8)
			m.turned("metal", Vector3(0, 0.72, 0), [[0, 0], [0.16, 0], [0.36, 0.26], [0.38, 0.3], [0.32, 0.28], [0, 0.12]], 16)
			m.color = Color("231c18")
			for i in 5:
				m.ball("stone", Vector3(0.14 * cos(i * 1.3), 0.93, 0.14 * sin(i * 1.3)), 0.1, 0.8, 8)
			solid(self, [[Vector3(0, 0.5, 0), 0.34, 1.0]])
		else:  # on a wall, a bracket toward -z
			m.color = Color("3f434d")
			m.box("metal", Vector3(0, 1.6, -0.03), Vector3(0.14, 0.3, 0.06), 0.02)
			m.tube("metal", Vector3(0, 1.55, -0.05), Vector3(0, 1.62, -0.24), 0.025, 8)
			m.color = Color("7a4d2a")
			m.tube("wood", Vector3(0, 1.45, -0.2), Vector3(0, 1.95, -0.3), 0.035, 8, 0.055)
			m.color = Color("2a211c")
			m.tube("cloth", Vector3(0, 1.88, -0.285), Vector3(0, 2.02, -0.31), 0.07, 10)
		add_child(m.node())
		if lit:
			_burn()
		if kind == "camp fire" or not lit:
			usable()
		if kind != "camp fire" and lit:
			done = true

	func _burn() -> void:
		var at := Vector3(0, 0.2, 0) if kind == "camp fire" else Vector3(0, 0.98, 0) if kind == "brazier" else Vector3(0, 2.0, -0.31)
		flame = Make.fire(self, at, 1.15 if kind != "torch" else 0.6, Make.tint(how.get("color"), Color(1, 0.5, 0.12)))

	func hint() -> String:
		return "Rest" if kind == "camp fire" and lit else "Light it" if how.get("free", true) or _flame(Yard.me) else "Needs a flame"

	func _flame(by) -> bool:
		var t := Carry.held(by)
		return t and "state" in t and t.state == "lit"

	func take(by: Node, t: Node) -> bool:  # hero.gd offers what it holds; it keeps it
		if not lit and "state" in t and t.state == "lit":
			use(by)
		return false

	func use(by: Node = null) -> bool:
		if not lit:
			if not how.get("free", true) and not _flame(by):
				say(how.get("says", "It needs a flame"), "fire")
				return false
			lit = true
			_burn()
			if kind != "camp fire":
				not_usable()
			happen(by)
			changed.emit(true)
			for x in how.get("opens", []) if how.get("opens", []) is Array else [how.opens]:
				x.switch(true, by)
			return true
		if kind == "camp fire":
			if by and by.has_method("heal"):
				by.heal(1.0, "rested")
			else:
				Yard.heal(1.0, "rested")
			keeper.last = self
			keeper.home = global_position + global_basis * Vector3(0, 0.1, -1.3)
			keeper.home_yaw = global_rotation.y
			if by and "checkpoint" in by:
				by.checkpoint = keeper.home
			say("You feel rested", "heart")
			Make.sparkle(self, Vector3(0, 0.9, 0), Color(1, 0.7, 0.3), 1.4)
			happen(by)
			return true
		return false

	func _physics_process(_d: float) -> void:  # lights what is held into it
		if lit and Engine.get_physics_frames() % 6 == 0:
			var t := Carry.held(Yard.me)
			if t and "state" in t and t.how.get("burns", false) and t.state != "lit" and near(Yard.me, reach):
				t.become("lit")
				say("The %s burns" % t.kind, "fire")

	func want(deep := 0) -> Dictionary:
		if not lit and not how.get("free", true) and not _flame(Yard.me):
			var t := Carry.held(Yard.me)
			if t and "state" in t and t.how.get("burns", false):  # to the nearest fire with it
				for f in keeper.lists:
					if is_instance_valid(f[0]) and f[0] is Fire and f[0].lit:
						return {"what": f[0].what + " to light the " + t.kind, "verb": "light at", "at": f[0], "radius": 1.2}
			for l in keeper.lists:
				if is_instance_valid(l[0]) and l[0] is Carry.Thing and l[0].how.get("burns", false):
					return l[0].want(deep + 1)
		return super(deep)


class Goal extends Base:  # the end of a level: a flag pole, a finish arch, a star on a stand, a helicopter pad ...
	func make() -> void:
		verb = "reach"
		reach = how.get("reach", 1.5)
		var c := Make.tint(how.get("color"), Make.COLORS.yellow)
		if how.has("model"):
			add_child(model(how.model, how.get("tall", 0.0)))
		else:
			var w: float = how.get("wide", 3.4)
			var m := Make.new()
			for x in [-1, 1]:
				m.color = c
				m.tube("shiny", Vector3(x * w / 2, 0, 0), Vector3(x * w / 2, 3.0, 0), 0.13, 14)
				m.color = Color("f4f1e8")
				for i in 5:
					m.ring("shiny", Vector3(x * w / 2, 0.3 + 0.6 * i, 0), 0.13, 0.03, 16)
				m.color = Color("77716a")
				m.turned("stone", Vector3(x * w / 2, 0, 0), [[0, 0], [0.36, 0], [0.36, 0.14], [0.2, 0.2], [0, 0.2]], 12)
			var n := 10
			for y in 2:
				for i in n:
					m.color = Color("20232b") if (i + y) % 2 else Color("f4f1e8")
					m.box("paint", Vector3(-w / 2 + (i + 0.5) * w / n, 2.72 + 0.32 * y, 0), Vector3(w / n - 0.004, 0.316, 0.12), 0.006)
			m.color = c
			m.box("shiny", Vector3(0, 3.24, 0), Vector3(w + 0.4, 0.13, 0.22), 0.04)
			m.cut("gold", Vector3(0, 3.62, 0), Make.star(0.42), 0.18, 0.07)
			add_child(m.node())
			for x in [-1, 1]:
				solid(self, [[Vector3(x * w / 2, 1.5, 0), 0.16, 3.0]])

	func _physics_process(_d: float) -> void:
		if not done and how.get("open", true) and near(Yard.me, reach):
			Make.sparkle(self, Vector3(0, 1.6, 0), Color(1, 0.9, 0.5), 2.4)
			happen(Yard.me)

	func switch(on: bool, _by: Node = null) -> void:
		how.open = on
