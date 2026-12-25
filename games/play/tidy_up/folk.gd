extends RefCounted
## Whoever else lives here: people who walk about and want to pass, the dog who loves toys, and Gulper, the old vacuum cleaner.
## Everybody follows the map of free floor, on both storeys, also when nobody looks.

const Build := preload("res://play/tidy_up/build.gd")
const Look := preload("res://kit/look.gd")
const UP := Vector3.UP


class Walker extends AnimatableBody3D:
	var game
	var route := PackedVector3Array()
	var leg := 0
	var turn := 0.0
	var pace := 0.0
	var wide := 0.25
	var shape: Node3D
	var move := ""
	var clock := 0.0
	var way := Vector3.ZERO

	func _init(g, radius: float, tall: float) -> void:
		game = g
		wide = radius
		sync_to_physics = false
		collision_layer = 4
		collision_mask = 0
		var c := CollisionShape3D.new()
		var y := CylinderShape3D.new()
		y.radius = radius
		y.height = tall
		c.shape = y
		c.position.y = tall / 2
		add_child(c)

	func wear(id: String, tall: float) -> void:
		shape = Build.model(id, tall)
		add_child(shape)

	func play(name_: String, speed := 1.0) -> void:
		if move == name_ or not Build.seen or shape == null:
			return
		move = name_
		Lib.play(shape, name_, 0.2, speed)

	func go(to: Vector3) -> bool:
		route = game.route(global_position, to)
		leg = 0
		return route.size() > 0

	## One step along the route. True when it is done.
	func along(d: float, fast: float) -> bool:
		if leg >= route.size():
			pace = 0.0
			return true
		var p := global_position
		var to := route[leg] - p
		var flat := Vector3(to.x, 0, to.z)
		var long := flat.length()
		if long < 0.12 or (long < 0.3 and leg < route.size() - 1):
			leg += 1
			return leg >= route.size()
		way = flat / long
		pace = move_toward(pace, fast, 5.0 * d)
		face(way, d, 9.0)
		var s := minf(pace * d, long)
		p += way * s
		p.y = game.ground(p)
		global_position = p
		return false

	func face(dir: Vector3, d: float, quick := 6.0) -> void:
		if dir.length_squared() > 0.0001:
			turn = lerp_angle(turn, atan2(-dir.x, -dir.z), minf(1.0, quick * d))
			rotation.y = turn


# ---- people -------------------------------------------------------------------------------------------------------------
class Person extends Walker:
	var label := "Somebody"
	var wait := 0.0
	var patience := 0.0
	var rude := 0.0  # until one can be angry again
	var pushing := 0.0
	var fast := 1.15
	var stays := false  # the owner at the door
	var kind := "person"
	var hinting := false
	var calm := false

	func _init(g, id: String, tall: float, name_: String) -> void:
		super(g, 0.24 if tall > 1.3 else 0.2, tall)
		label = name_
		wear(id, tall)
		collision_layer = 4

	func _physics_process(d: float) -> void:
		clock += d
		rude = maxf(0.0, rude - d)
		pushing = maxf(0.0, pushing - d)
		var me: Vector3 = game.robot.global_position
		var to := me - global_position
		var near := Vector2(to.x, to.z).length() if absf(to.y) < 1.0 else 9.0
		if stays:
			if near < 4.0:
				face(to, d, 3.0)
			play("talk" if near < 2.0 else "idle")
			return
		if wait > 0.0:
			wait -= d
			play("idle")
			if near < 1.4:
				face(to, d, 3.0)
			if wait <= 0.0 and not go(game.somewhere()):
				wait = 2.0
			return
		# somebody stands in the way
		if near < wide + 0.62 and pushing <= 0.0 and leg < route.size():
			var ahead := route[leg] - global_position
			ahead.y = 0.0
			if ahead.normalized().dot(Vector3(to.x, 0, to.z).normalized()) > 0.45:
				play("idle")
				face(to, d, 5.0)
				if patience == 0.0 and rude <= 0.0:
					game.speak(label, "Excuse me, may I pass?", 1.8)
				patience += d
				if patience > lerpf(3.2, 2.0, Yard.hard):
					patience = 0.0
					if rude > 0.0:
						wait = 1.0
						return
					rude = 6.0
					pushing = 2.5
					game.trust(-lerpf(0.1, 0.13, Yard.hard), "stood in the way of somebody")
					game.speak(label, "You are in the way!", 1.8)
				return
		if patience > 0.0:
			patience = maxf(0.0, patience - 2.0 * d)
			if patience == 0.0:
				Yard.did("helped")
				game.speak(label, "Thank you!", 1.2)
		collision_layer = 0 if pushing > 0.0 else 4
		play("run" if fast > 2.0 else "walk", 1.0)
		if along(d, fast):
			wait = Yard.r.randf_range(5.0, 13.0)

	func run_into(robot, hard_: float) -> void:
		if hard_ > 1.3 and rude <= 0.0:
			rude = 2.0
			robot.shake = 0.6
			game.trust(-lerpf(0.1, 0.13, Yard.hard), "ran into somebody")
			game.speak(label, "Ouch! Watch where you go!", 1.8)
			play("hit")
			wait = maxf(wait, 0.8)

	# as something one can use
	func point() -> Vector3:
		return global_position + UP * (1.25 if label != "Child" else 0.85)

	func hint(_robot) -> String:
		return game.talk_hint(self)

	func use(robot) -> void:
		face(robot.global_position - global_position, 1.0, 50.0)
		game.talk(self)

	func takes(item) -> bool:
		return game.wants_from_hand(self, item)

	func put(item, robot) -> bool:
		return game.hand_over(self, item, robot)


# ---- the dog ----------------------------------------------------------------------------------------------------------------
class Dog extends Walker:
	var mood := "idle"  # idle roam steal crouch leap flee fetch chew
	var left := 3.0
	var bored := 8.0  # until it leaps again
	var loot: Node3D  # what it has in its mouth
	var hunt: Node3D
	var from := Vector3.ZERO
	var to := Vector3.ZERO
	var close := false
	var naughty := 20.0

	func _init(g, id: String) -> void:
		super(g, 0.2, 0.55)
		wear(id, 0.58)
		bored = lerpf(40.0, 10.0, Yard.hard)
		naughty = lerpf(75.0, 16.0, Yard.hard)

	func _physics_process(d: float) -> void:
		clock += d
		left -= d
		bored -= d
		naughty -= d
		var r = game.robot
		var off: Vector3 = r.global_position - global_position
		var near := Vector2(off.x, off.z).length() if absf(off.y) < 0.8 else 99.0
		if loot:
			loot.global_transform = Transform3D(Basis(UP, turn), global_position + Basis(UP, turn) * Vector3(0, 0.36, -0.42 - loot.size.z * 0.3))
		match mood:
			"idle":
				play("eat" if int(clock / 3.0) % 3 == 1 else "idle")
				if near < 2.5:
					face(off, d, 2.0)
				if left <= 0.0:
					_next(near)
			"roam":
				play("walk")
				if along(d, 1.3):
					_rest(2.5)
				elif near < 2.3 and bored <= 0.0 and _tempting(r):
					_crouch(off)
			"steal":
				play("run", 1.2)
				if along(d, 2.4) or global_position.distance_to(game.toybox.global_position) < 0.8:
					var t = game.toybox.give_back() if game.toybox.open else null
					if t:
						game.stolen(t)
						_take(t)
					else:
						_rest(2.0)
			"fetch":
				play("run", 1.3)
				if not is_instance_valid(hunt) or not hunt.free_to_take():
					_rest(1.0)
				elif global_position.distance_to(hunt.global_position) < 0.55 or along(d, 3.0):
					if global_position.distance_to(hunt.global_position) < 0.9:
						_take(hunt)
					else:
						_rest(1.0)
			"flee":
				play("run", 1.4)
				if along(d, 3.2):
					_drop()
					_rest(4.0)
			"chew":
				play("eat")
				if left <= 0.0:
					_drop()
					_rest(2.0)
			"crouch":  # one sees it coming: it ducks, wags and barks
				face(off, d, 6.0)
				play("idle", 2.0)
				if shape:
					shape.position.y = -0.06 + 0.02 * sin(clock * 40.0)
				if left <= 0.0:
					if shape:
						shape.position.y = 0.0
					if near > 3.2 or not _tempting(r):
						_rest(1.0)
						return
					mood = "leap"
					left = 0.42
					close = false
					from = global_position
					var reach := minf(near + 0.7, 2.7)
					to = from + Vector3(off.x, 0, off.z).normalized() * reach
					to = game.furn_free(from, to)
					play("sprint", 1.5)
			"leap":
				var k := 1.0 - clampf(left / 0.42, 0.0, 1.0)
				var p := from.lerp(to, k)
				p.y = game.ground(p) + 0.75 * sin(PI * k)
				global_position = p
				if near < 1.2:
					close = true
				if near < 0.52:
					var got = null
					for side in ["right", "left"]:
						var t = r.get(side)
						if t and not t.heavy:
							r.let_go(side, Vector3(off.x, 0, off.z).normalized() * 1.0 + UP * 1.5)
							got = t
							break
					r.shake = 0.8
					r.velocity += Vector3(off.x, 0, off.z).normalized() * 2.0
					Yard.did("knocked back")
					game.speak("", "The dog jumped at your hands!", 1.6)
					bored = lerpf(60.0, 14.0, Yard.hard)
					global_position.y = game.ground(global_position)
					if got and got.kind in ["toy", "bone", "ball"]:
						_take(got)
					else:
						_rest(1.2)
				elif left <= 0.0:
					global_position.y = game.ground(global_position)
					if close:
						Yard.did("dodge a strike")
					bored = lerpf(55.0, 12.0, Yard.hard)
					_rest(1.5)

	func _tempting(r) -> bool:
		return r.stun <= 0.0 and r.mode != "off" and (r.left != null and not r.left.heavy and r.left.kind != "broom" or r.right != null and not r.right.heavy and r.right.kind != "broom")

	func _crouch(off: Vector3) -> void:
		mood = "crouch"
		left = lerpf(1.2, 0.75, Yard.hard)
		turn = atan2(-off.x, -off.z)
		game.speak("Dog", "Woof! Woof!", 1.0)
		game.noise(global_position, 0.25, "the dog barks")

	func _rest(secs: float) -> void:
		mood = "idle"
		left = secs * Yard.r.randf_range(0.7, 1.4)
		route = PackedVector3Array()

	func _next(near: float) -> void:
		var b = game.toybox
		if naughty <= 0.0 and b and b.open and b.inside.size() and game.robot.global_position.distance_to(b.global_position) > 3.5:
			naughty = lerpf(110.0, 26.0, Yard.hard)
			if go(game.before(b)):
				mood = "steal"
				return
		var at: Vector3 = game.somewhere(true)
		if near < 7.0 and Yard.r.randf() < 0.45 and game.robot.global_position.y < 0.5 + global_position.y:
			at = game.robot.global_position
		if go(at):
			mood = "roam"
		else:
			left = 1.0

	func _take(t) -> void:
		loot = t
		t.by_dog = true
		t.rest(true)
		t.visible = true
		mood = "flee"
		if t.kind == "bone":
			mood = "chew"
			left = 25.0
		elif not go(game.somewhere(true)):
			mood = "chew"
			left = 1.0

	func _drop() -> void:
		if loot and is_instance_valid(loot):
			loot.by_dog = false
			loot.rest(false)
			loot.global_position = global_position + Basis(UP, turn) * Vector3(0, 0.1, -0.5)
			loot.linear_velocity = Vector3.ZERO
			game.let_down(loot)
		loot = null

	func see_thrown(t) -> void:  # something flies: after it!
		if mood in ["idle", "roam", "crouch"] and t.kind in ["toy", "ball", "bone"] and global_position.distance_to(t.global_position) < 8.0:
			hunt = t
			if go(t.global_position + t.linear_velocity * 0.6):
				mood = "fetch"
				Yard.did("lure")

	func run_into(_robot, _hard: float) -> void:
		if mood in ["idle", "roam"]:
			left = minf(left, 0.3)

	func point() -> Vector3:
		return global_position + UP * 0.45

	func hint(_robot) -> String:
		return ""

	func takes(item) -> bool:
		return item.kind == "bone" and loot == null

	func put(item, _robot) -> bool:
		_take(item)
		Yard.did("lure")
		game.speak("Dog", "Wuff!", 1.0)
		return true


# ---- Gulper ---------------------------------------------------------------------------------------------------------------------
class Gulper extends Walker:
	var mood := "roam"  # roam wait hunt wind charge dizzy suck off
	var left := 2.0
	var hp := 2
	var most := 2
	var aim := Vector3.FORWARD
	var again := 0
	var angry := false
	var gone := 0.0
	var close := false
	var ask := 0.0
	var eyes: Array[MeshInstance3D] = []
	var red: MeshInstance3D
	var green: MeshInstance3D
	var bag: Node3D
	var stars: Node3D
	var shake_ := 0.0
	var spun := 0.0

	func _init(g) -> void:
		super(g, 0.33, 0.62)
		most = 2 if Yard.hard < 0.4 else 3 if Yard.hard < 0.8 else 4
		hp = most

	func dress(tone: Color) -> void:
		shape = Node3D.new()
		add_child(shape)
		if not Build.seen:
			return
		var b := Build.new()
		var m := Build.mat("#" + tone.to_html(false), 1.0, Color.WHITE, 0.3)
		var dark := Build.mat("#24262b", 1.0, Color.WHITE, 0.55)
		var steel := Build.metal(Color("#c4c9ce"), 0.3)
		b.turned(Vector3(0, 0.07, 0), [[0.0, 0.0], [0.3, 0.0], [0.335, 0.04], [0.335, 0.1], [0.3, 0.13]], dark, 26)
		b.turned(Vector3(0, 0.2, 0), [[0.3, 0.0], [0.31, 0.03], [0.3, 0.16], [0.24, 0.26], [0.13, 0.31], [0.0, 0.32]], m, 26)
		b.turned(Vector3(0, 0.2, 0), [[0.312, 0.02], [0.32, 0.03], [0.32, 0.05], [0.31, 0.06]], steel, 26)
		for e in [Vector3(-0.24, 0.075, 0.16), Vector3(0.24, 0.075, 0.16)]:
			b.turned(e + Vector3(0.04, 0, 0), [[0.0, 0.0], [0.075, 0.0], [0.075, 0.08], [0.0, 0.08]], dark, 16, Basis(Vector3.BACK, PI / 2))
		# the mouth: a wide nozzle in front, with teeth of bristle
		b.box(Vector3(0, 0.03, -0.42), Vector3(0.56, 0.1, 0.2), dark)
		b.box(Vector3(0, 0.12, -0.42), Vector3(0.5, 0.03, 0.15), m)
		for i in 11:
			b.box(Vector3(-0.25 + 0.05 * i, 0.0, -0.515), Vector3(0.02, 0.05, 0.02), Build.mat("#e9e2cf", 1.0, Color.WHITE, 0.8))
		# the hose over its back
		var last := Vector3(0, 0.12, -0.36)
		for i in range(1, 15):
			var t := i / 14.0
			var p := Vector3(0.0 + 0.16 * sin(t * PI), 0.12 + 0.62 * sin(t * PI * 0.92), -0.36 + 0.42 * t)
			b.tube(last, p, 0.034 if i % 2 else 0.04, dark if i % 2 else steel, 10)
			last = p
		b.pour(shape)
		# the bag swells
		bag = Node3D.new()
		bag.position = Vector3(0, 0.44, 0.13)
		shape.add_child(bag)
		b.ball(Vector3.ZERO, 0.19, Build.mat("fabric/cotton_jersey_diff", 0.3, tone.darkened(0.35)), 0.95, 18)
		b.turned(Vector3(0, 0.165, 0), [[0.06, 0.0], [0.06, 0.025], [0.0, 0.025]], steel, 16)
		b.pour(bag)
		b.turned(Vector3(0, 0.19, 0), [[0.045, 0.0], [0.045, 0.03], [0.035, 0.04], [0.0, 0.04]], Build.glow(Color("#ff3b30"), 1.6), 16)
		b.pour(bag)
		for pair in [["green", Color("#7dffb0")], ["red", Color("#ff3820")]]:
			for x in [-0.12, 0.12]:
				b.ball(Vector3(x, 0.4, -0.245), 0.052, Build.mat("#fbfbf5", 1.0, Color.WHITE, 0.3), 1.0, 14)
				b.ball(Vector3(x, 0.4, -0.272), 0.036, Build.glow(pair[1], 2.6), 1.0, 12)
			var n := b.pour(shape)
			n.visible = pair[0] == "green"
			if pair[0] == "green":
				green = n
			else:
				red = n
		for x in [-0.12, 0.12]:  # brows that make it look cross
			b.box(Vector3(x, 0.455, -0.262), Vector3(0.12, 0.022, 0.03), dark, "", 0.0)
		b.pour(red)

	func wake() -> void:
		if mood in ["roam", "wait"]:
			angry = true
			mood = "hunt"
			left = 1.2
			_eyes(true)

	func _eyes(on: bool) -> void:
		if red:
			red.visible = on
			green.visible = not on

	func _physics_process(d: float) -> void:
		clock += d
		if mood == "off":
			return
		left -= d
		ask -= d
		var r = game.robot
		var off: Vector3 = r.global_position - global_position
		var near := Vector2(off.x, off.z).length() if absf(off.y) < 1.0 else 99.0
		if bag:
			bag.scale = Vector3.ONE * (1.0 + 0.04 * sin(clock * (4.0 if not angry else 11.0)))
			shape.position = Vector3(sin(clock * 71.0), 0, sin(clock * 57.0)) * 0.012 * shake_
		shake_ = maxf(0.0, shake_ - 3.0 * d)
		match mood:
			"roam":
				if along(d, 0.55):
					mood = "wait"
					left = Yard.r.randf_range(1.0, 3.0)
			"wait":
				if left <= 0.0:
					mood = "roam"
					go(game.somewhere(true, 0))
			"beaten":
				if int(clock * 60.0) % 12 == 0:
					Look.burst("smoke", global_position + UP * 0.5, {"size": 0.4})
				if along(d, 1.6) or left <= 0.0:
					mood = "off"
					if green:
						green.visible = false
					if shape:
						shape.rotation = Vector3(0.0, 0.0, 0.16)
			"hunt":
				_eyes(true)
				if r.global_position.y > 1.6:  # it cannot climb stairs: it waits below
					if game.house.stair and ask <= 0.0:
						ask = 2.0
						go(game.stair_foot(1.4))
					along(d, 1.3)
					return
				if ask <= 0.0:
					ask = 0.5
					go(r.global_position)
				var fast := lerpf(1.3, 2.0, Yard.hard)
				if near < lerpf(3.2, 4.4, Yard.hard) and left <= 0.0 and _room_aside(r.global_position, off) and game.sight(global_position, r.global_position):
					_wind()
				elif near > 0.8:
					along(d, fast)
			"wind":  # rolls back, shakes, glows: now one has to get out of its line
				shake_ = 1.0
				face(off, d, 7.0 if left > lerpf(0.4, 0.18, Yard.hard) else 0.0)
				var p := global_position + Basis(UP, turn) * Vector3(0, 0, (1.5 if near < 2.4 else 0.3) * d)  # takes a run-up
				if game.free_floor(p):
					global_position = p
				if left <= 0.0:
					mood = "charge"
					left = 1.7
					close = false
					aim = Basis(UP, turn) * Vector3(0, 0, -1)
					pace = 2.0
					Look.burst("dust", global_position, {"size": 0.8})
			"charge":
				pace = move_toward(pace, lerpf(4.0, 6.4, Yard.hard), 13.0 * d)
				var p := global_position + aim * pace * d
				if near < 0.95:
					close = true
				if near < 0.6 and r.safe <= 0.0:
					_bite(r, off)
					return
				if not game.free_floor(p + aim * 0.12):
					_crash()
				elif left <= 0.0:
					if close:
						Yard.did("dodge a strike")
					_calm(1.0)
				else:
					global_position = p
			"dizzy":
				spun += d
				if shape:
					shape.rotation.z = 0.12 * sin(spun * 5.0)
					shape.rotation.y = 0.35 * sin(spun * 3.0)
				if left <= 0.0:
					_calm(0.7)
			"suck":  # draws everything toward its mouth, hold against it
				shake_ = 0.6
				face(off, d, 2.5)
				if near < 5.0 and game.sight(global_position, r.global_position):
					var pull := lerpf(1.6, 2.6, Yard.hard) * (1.0 - near / 6.0)
					r.velocity -= Vector3(off.x, 0, off.z).normalized() * pull * 9.0 * d
					if int(clock * 60.0) % 10 == 0:
						Look.burst("dust", r.global_position.lerp(global_position, 0.4) + UP * 0.2, {"size": 0.5})
				game.suck(self, d)
				if near < 0.62:
					_bite(r, off)
				elif left <= 0.0:
					_wind()

	## It only charges where one can step aside. In a narrow hall it just rolls after one.
	func _room_aside(p: Vector3, off: Vector3) -> bool:
		var a := Vector3(-off.z, 0, off.x).normalized() * 0.85
		return game.free_floor(p + a) or game.free_floor(p - a)

	func _wind() -> void:
		mood = "wind"
		left = lerpf(1.25, 0.7, Yard.hard)
		game.noise(global_position, 0.3, "Gulper roars")
		Yard.did("chased")

	func _calm(secs: float) -> void:
		if shape:
			shape.rotation = Vector3.ZERO
		if again > 0:
			again -= 1
			mood = "wind"
			left = lerpf(0.8, 0.45, Yard.hard)
			return
		mood = "hunt"
		left = secs
		ask = 0.0
		if hp * 2 <= most and Yard.r.randf() < 0.6:
			mood = "suck"
			left = 1.6

	func _bite(r, off: Vector3) -> void:
		var had = r.knock(global_position - aim * 0.3, 5.0, 0.55)
		r.safe = 1.6
		Yard.did("knocked back")
		game.trust(-lerpf(0.15, 0.32, Yard.hard), "Gulper rammed you")
		game.bitten(self)
		mood = "hunt"
		again = 0
		left = lerpf(3.4, 1.6, Yard.hard)  # it chews on that for a moment
		ask = 0.0
		face(off, 1.0)

	func _crash() -> void:
		if close:
			Yard.did("dodge a strike")
		mood = "dizzy"
		left = lerpf(4.2, 2.6, Yard.hard)
		spun = 0.0
		shake_ = 1.0
		again = 0
		Yard.did("stun")
		Look.burst("sparks", global_position + UP * 0.35 + aim * 0.4)
		Look.burst("smoke", global_position + UP * 0.4, {"size": 0.45})
		game.noise(global_position, 0.5, "Gulper crashed into the wall")
		game.speak("", "Gulper is dizzy: press its red button!", 2.0)

	func struck(why: String) -> void:  # its button was pressed, or somebody landed on it
		if mood != "dizzy":
			return
		hp -= 1
		Yard.did("weak spot")
		Yard.did("hit")
		if why == "stomp":
			Yard.did("stomp")
		Look.burst("hit", global_position + UP * 0.6, {"size": 0.7})
		Look.burst("poof", global_position + UP * 0.35, {"size": 0.35})
		if shape:
			Look.blink(shape)
			shape.rotation = Vector3.ZERO
		shake_ = 1.0
		game.gulper_hit(self)
		if hp <= 0:  # it gives up and rolls out of the way
			mood = "beaten"
			left = 14.0
			_eyes(false)
			go(game.corner_near(global_position))
			Yard.did("down a foe")
			return
		if hp * 2 <= most:
			Yard.did("boss phase")
			again = 1
		mood = "hunt"
		left = 1.4
		ask = 0.0
		var r = game.robot
		var off: Vector3 = r.global_position - global_position
		r.velocity += Vector3(off.x, 0, off.z).normalized() * 2.5

	func hurt_by(t) -> void:  # a thing thrown at it while it winds up makes it dizzy too
		if mood in ["wind", "hunt", "suck"] and t.fast > 3.0:
			Yard.did("throw at")
			if mood in ["wind", "suck"]:
				mood = "dizzy"
				left = lerpf(3.2, 2.0, Yard.hard)
				spun = 0.0
				Yard.did("stun")
				game.speak("", "Right on the nose! Now its red button!", 2.0)

	func run_into(_robot, _hard: float) -> void:
		pass

	func point() -> Vector3:
		return global_position + UP * 0.62

	func hint(_robot) -> String:
		return "Press the red button" if mood == "dizzy" else ""

	func use(_robot) -> void:
		struck("button")

	func takes(_item) -> bool:
		return false

	func put(_item, _robot) -> bool:
		return false
