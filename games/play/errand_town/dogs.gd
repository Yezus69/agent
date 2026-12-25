extends RefCounted
## The dog that ran away, and the one nobody wants to meet.

const Walker := preload("res://play/errand_town/walker.gd")


class Lost extends Walker:
	var game
	var job
	var called := "Biscuit"
	var mine := false
	var fear := 0.0  # seconds it still runs
	var breath := 1.0
	var reach := 1.8
	var _tick := 0
	var _ground := 0.0

	func start(spot: String) -> void:
		called = town.one(["Biscuit", "Pepper", "Barnacle", "Mops", "Captain"])
		body(["ultimate_animated_animals/shibainu", "ultimate_animated_animals/husky"][town.r.randi() % 2], 0.75, 0.25)
		at(town.p.spots[spot].at, town.r.randf() * TAU)
		solid.disabled = true
		add_to_group("use")
		Yard.thing(self, "lost dog", {"good": true, "use": true, "size": Vector3(0.5, 0.8, 0.9)})

	func hint() -> String:
		return "Stroke " + called

	func use(_by = null) -> bool:
		if not job.who.asked:
			game.hud.say("A dog without its master.", "sitting dog")
			return true
		if not mine:
			mine = true
			way = []
			remove_from_group("use")
			game.hud.say("%s comes with you!" % called, "sitting dog")
			Yard.gain(job.share * 0.6, "found the dog")
			Yard.did("guide")
			Yard.did("lure")
		return true

	func _flee(h: Node3D) -> void:
		var here: String = town.near(global_position)
		var best := ""
		var most := -1e9
		for n in ["s"]:
			for i in town.streets.size():
				for k in town.streets[i].spots:
					var at_: Vector3 = town.p.spots[k].at
					var f: float = town.field(k).get(here, ["", 99.0])[1]
					if f < 6.0 or f > 22.0:
						continue
					var c := at_.distance_to(h.global_position) - 0.4 * f
					if c > most:
						most = c
						best = k
		if best:
			way = town.route(global_position, best)

	func _physics_process(d: float) -> void:
		var h: Node3D = game.hero
		_tick += 1
		var far := gap(h)
		if mine:
			if job.done:
				walk(d)
				clip = "idle" if way.is_empty() else "walk"
			else:
				if gap(job.who) < 6.0 and not job.who.inside or job.who.inside and gap(job.who.home) < 6.0:
					job.done = true
					way = [job.who.where().global_position + Vector3(0.9, 0, 0).rotated(Vector3.UP, game.hero.face)]
					way[0].y = town.p.spots[town.near(way[0])].at.y
					pace = 3.0
					Yard.gain(job.share * 0.4, "the dog is home")
					Yard.did("helped")
				elif far > 1.9 and h.mode != "swim":
					if way.is_empty() or _tick % 12 == 0:
						way = [h.global_position] if absf(h.global_position.y - global_position.y) < 0.4 and far < 9.0 else town.route(global_position, town.near(h.global_position))
						if h.global_position.y > town.p.spots[town.near(h.global_position)].at.y + 1.0:
							way = way.slice(0, -1)
					pace = clampf(far * 1.6, 2.0, 7.0)
				else:
					way = []
				walk(d)
				clip = "run" if not way.is_empty() and pace > 3.0 else "walk" if not way.is_empty() else "idle"
		else:
			var quick: float = Vector2(h.velocity.x, h.velocity.z).length()
			if fear <= 0.0 and breath > 0.5 and (far < 6.0 and quick > 3.6 or far < 1.2 and quick > 2.0) and way.is_empty():
				fear = 2.2
				pace = 6.6
				_flee(h)
				game.hud.say("Slowly! He is afraid of you.", "sitting dog")
			fear -= d
			if not way.is_empty():
				breath = maxf(0.0, breath - d * 0.42)
				if breath <= 0.0:
					way = way.slice(0, 1)
					pace = 2.5
			else:
				breath = minf(1.0, breath + d * 0.075)
				if far < 6.0:
					look_to(h.global_position)
			walk(d)
			clip = "run" if not way.is_empty() and pace > 3.0 else "walk" if not way.is_empty() else "idle"
		clip_speed = 1.2 if clip == "run" else 1.0
		show_clip()


class Grumpy extends Walker:
	var game
	var state := "sleep"
	var t := 0.0
	var long := 5.0
	var chain := 4.6
	var kennel := Vector3.ZERO
	var sign_: Label3D

	func start(g: Dictionary) -> void:
		kennel = Vector3(lerpf(g.c.x, g.far.x, 0.45), g.y, g.c.z - 1.9)
		body("zombieapocalypsekit/german_shepard", 0.95, 0.3)
		at(kennel + Vector3(0, 0, 0.9), 0.0)
		long = town.r.randf_range(4.0, 7.0)
		Yard.thing(self, "grumpy dog", {"hurts": true, "size": Vector3(0.6, 1.0, 1.1)})
		if seen:
			sign_ = Label3D.new()
			sign_.billboard = BaseMaterial3D.BILLBOARD_ENABLED
			sign_.font_size = 72
			sign_.pixel_size = 0.006
			sign_.outline_size = 20
			sign_.position.y = 1.5
			add_child(sign_)

	func _in(p: Vector3) -> bool:
		var g: Dictionary = town.garden
		return p.x > g.x0 + 0.2 and p.x < g.x1 - 0.2 and p.z < g.z0 - 0.3 and p.z > g.z1 and absf(p.y - g.y) < 2.0

	func _physics_process(d: float) -> void:
		t += d
		var h: Node3D = game.hero
		var p := h.global_position
		if state in ["sleep", "up"] and absf(p.x - kennel.x) > 14.0:
			if t > long:
				_go("up" if state == "sleep" else "sleep")
			show_clip()
			return
		var quick: float = Vector2(h.velocity.x, h.velocity.z).length()
		var there: bool = _in(p) and h.mode != "dead"
		var near_: bool = there and p.distance_to(kennel) < chain + 0.6
		match state:
			"sleep":
				clip = "sleep" if fig and Lib.has(fig, "sleep") else "idle"
				if there and gap(h) < 6.0 and quick > 3.2:
					_go("bark")
				elif t > long:
					_go("up")
			"up":
				clip = "idle"
				look_to(p)
				if near_:
					_go("bark")
				elif t > 3.0 + 2.0 * Yard.hard:
					_go("sleep")
			"bark":
				clip = "idle"
				look_to(p)
				if t > 0.75 - 0.25 * Yard.hard:
					_go("rush" if near_ else "up")
			"rush":
				clip = "run"
				var to := p
				if (to - kennel).length() > chain:
					to = kennel + (to - kennel).normalized() * chain
				to.y = kennel.y
				way = [to]
				pace = 6.2 + 1.2 * Yard.hard
				if gap(h) < 1.15:
					clip = "attack1"
					h.take_hit(0.15, self, "bitten by the grumpy dog", 6.0)
					_go("home")
				elif t > 1.6 or not near_ and t > 0.6:
					_go("home")
			"home":
				clip = "walk"
				way = [kennel + Vector3(0, 0, 0.9)]
				pace = 2.2
				if t > 2.4:
					_go("up")
		walk(d)
		show_clip()
		if sign_:
			sign_.text = {"sleep": "Z z z", "bark": "WOOF!", "rush": "GRRR!"}.get(state, "")
			sign_.modulate = Color("#cfe4ff") if state == "sleep" else Color("#ff6a4a")

	func _go(to: String) -> void:
		state = to
		t = 0.0
		way = []
	