extends "res://play/errand_town/walker.gd"
## The thief: stands about in the square, snatches the best thing from the bag, runs over the roofs, waits to jeer, and can be caught.

var game
var state := "lurk"
var loot := ""
var legs := []  # still to run: [point, kind]
var from := Vector3.ZERO
var t := 0.0
var long := 1.0
var rest := 0.0
var post := Vector3.ZERO
var free := 0.0  # seconds since the grab
var jeers := 0
var kicked := []


func start() -> void:
	body(["people/ranger_man_2", "people/ranger_man_3", "people/ranger_woman_3"][town.r.randi() % 3], 1.72, 0.3, {"MI_Ranger": Color("#6a5a7a")})
	var s: Dictionary = town.square
	post = Vector3(lerpf(s.x0, s.x1, 0.5) + town.r.randf_range(-1, 1) * 3.0, s.y, s.z1 + 1.3)
	at(post, PI)
	solid.disabled = true
	Yard.thing(self, "thief", {"hurts": true, "size": Vector3(0.6, 1.7, 0.6)})


func has_loot() -> bool:
	return loot != ""


func _physics_process(d: float) -> void:
	var h: Node3D = game.hero
	var far := gap(h)
	match state:
		"lurk":
			clip = "idle"
			if far < 9.0:
				look_to(h.global_position)
			walk(d)
			if game.can_steal() and far < 26.0 and absf(h.global_position.y - global_position.y) < 0.8 and h.mode == "ground" and h.hands.holds == null:
				state = "stalk"
				t = 0.0
		"stalk":
			t += d
			clip = "sneak" if far > 8.0 else "run"
			pace = 2.6 if far > 8.0 else 7.4
			if far > 34.0 or absf(h.global_position.y - global_position.y) > 1.2 or t > 14.0:
				state = "back"
				way = town.route(global_position, town.near(post)) + [post]
			else:
				var p: Vector3 = h.global_position + Vector3(h.velocity.x, 0, h.velocity.z) * clampf(far / 9.0, 0.0, 0.7)
				p.y = global_position.y
				way = [p]
				walk(d)
				if far < 1.15 and game.can_steal() and h.mode in ["ground", "air"]:
					_grab(h)
		"back":
			clip = "walk"
			pace = 2.2
			if not walk(d):
				state = "lurk"
		"flee":
			free += d
			rest -= d
			if far < 1.35 and free > 1.4 and absf(h.global_position.y - global_position.y) < 1.4:
				_caught()
			elif legs.is_empty():
				clip = "sit" if fig and Lib.has(fig, "sit") else "idle"
			elif rest > 0.0:
				clip = "cheer"
				look_to(h.global_position)
				rotation.y = lerp_angle(rotation.y, face, 0.2)
			elif far > 13.0 and t <= 0.0 and legs[0][1] != "climb":
				rest = 0.8
				jeers += 1
				if jeers == 1:
					game.hud.say("Catch me if you can!", "ninja head")
			else:
				_run(d)
		"beaten":
			t += d
			clip = "no" if t < 1.6 else "run"
			if t > 1.6:
				if way.is_empty():
					way = town.route(global_position, "alley 0 0") if false else town.route(global_position, town.streets[-1].spots[0])
				pace = 5.0
				if not walk(d) or t > 9.0:
					visible = false
					state = "gone"
					Yard.forget(self)
	clip_speed = 1.4 if clip == "run" else 1.0
	show_clip()


func _grab(h: Node3D) -> void:
	loot = game.steal()
	state = "flee"
	free = 0.0
	h.take_hit(0.05, self, "robbed by the thief", 7.0)
	Yard.did("steal")
	game.hud.say("Stop, thief! He has %s!" % game.Story.ITEMS[loot].name, game.Story.ITEMS[loot].icon)
	legs = []
	for p in town.route(global_position, "square ladder"):
		legs.append([p, "run"])
	var l: Dictionary = town.ladders[0]
	legs.append([l.foot + l.out * 0.75, "run"])
	legs.append([l.head, "climb"])
	for q in town.roofs:
		legs.append([town.p.spots[q.near].at, "jump"])
		legs.append([town.p.spots[q.far].at, "roof"])
	if town.ladders.size() > 1:
		l = town.ladders[1]
		legs.append([l.head, "roof"])
		legs.append([l.foot + l.out * 0.75, "climb"])
		var end: String = town.one(town.streets[mini(town.square.street + 1, town.streets.size() - 1)].spots)
		for p in town.route(town.p.spots["back ladder"].at, end):
			legs.append([p, "run"])
	from = global_position
	t = 0.0


func _run(d: float) -> void:
	var to: Vector3 = legs[0][0]
	var kind: String = legs[0][1]
	if t <= 0.0:
		from = global_position
		var pace_: float = {"run": 6.7, "roof": 4.7, "jump": 5.2, "climb": 3.6}[kind] * (0.95 + 0.12 * Yard.hard) * (1.3 if free < 1.5 else 1.0)
		long = maxf(0.05, from.distance_to(to) / pace_)
	t += d
	var k := minf(1.0, t / long)
	var p := from.lerp(to, k)
	if kind == "jump" and long > 0.3:
		p.y += 4.0 * 0.7 * k * (1.0 - k)
	if kind == "climb":  # up along the wall, then over the edge
		var up := to.y > from.y
		var kk := minf(1.0, k * 1.25)
		p = Vector3(from.x, lerpf(from.y, to.y, kk), from.z) if up else Vector3(lerpf(from.x, to.x, minf(1, k * 5)), lerpf(from.y, to.y, k), lerpf(from.z, to.z, minf(1, k * 5)))
		if up and kk >= 1.0:
			p = Vector3(from.x, to.y, from.z).lerp(to, (k - 0.8) * 5.0)
	global_position = p
	if kind != "climb" and int(free * 60.0) % 5 == 0:
		for b in game.loose:  # he kicks over what stands beside his way
			if is_instance_valid(b) and not b.freeze and b not in kicked and b.global_position.distance_to(p) < 1.7:
				kicked.append(b)
				b.sleeping = false
				b.apply_impulse(((p - b.global_position).normalized() * 1.8 + Vector3.UP * 2.2) * b.mass, Vector3(0, 0.7, 0))
				if kicked.size() == 1:
					Yard.did("topple")
	clip = "climb" if kind == "climb" else "jump" if kind == "jump" and long > 0.3 else "run"
	if Vector2(to.x - from.x, to.z - from.z).length() > 0.1:
		face = atan2(from.x - to.x, from.z - to.z)
	rotation.y = lerp_angle(rotation.y, face, 0.25)
	if k >= 1.0:
		legs.pop_front()
		t = 0.0


func _caught() -> void:
	state = "beaten"
	t = 0.0
	way = []
	if global_position.y > game.hero.global_position.y + 0.3 or absf(global_position.y - town.p.spots[town.near(global_position)].at.y) > 0.4:
		global_position.y = town.p.spots[town.near(global_position)].at.y
	var got := loot
	loot = ""
	game.back_from_thief(got)
