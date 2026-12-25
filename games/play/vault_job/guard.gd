extends AnimatableBody3D
## Whoever keeps the house at night: guards on their rounds, the captain with the key card, a dog in the garden.
## They see in a cone (light, distance and crouching count), hear steps, coins and falling vases, talk when they meet, go and look, call each other,
## find sleeping friends and wake them, switch lights on again, chase, search, and calm down.

const Marks := preload("res://kit/marks.gd")
const PEOPLE := {
	"guard": [["ultimatemodularcharacters/swat", 1.82], ["ultimatemodularwomen/soldier", 1.74], ["ultimatemodularcharacters/swat", 1.76]],
	"captain": [["ultimatemodularcharacters/business_man", 1.84], ["ultimatemodularwomen/suit", 1.76]],
	"dog": [["ultimate_animated_animals/husky", 0.78], ["ultimate_animated_animals/shibainu", 0.66]],
}
const CHAT := [["Quiet night.", "Too quiet."], ["Did you hear that?", "Only the wind."], ["Cold coffee again.", "Ask the captain."], ["My feet hurt.", "Two more hours."]]

var g: Node3D
var role := "guard"
var rounds: Array = []  # names of spots
var at_round := 0
var state := "round"  # round look go search chase talk fix drink asleep
var clock := 0.0
var way: Array = []
var face := 0.0
var sees := 0.0
var last := Vector3.ZERO
var unseen := 9.0
var stop_for := 0.0
var chat_rest := 6.0
var mate: Node3D
var hint_of := ""
var far := 9.0
var half := 0.66
var pace := 1.3
var run := 4.4
var model: Node3D
var clip := ""
var torch: SpotLight3D
var fan: MeshInstance3D
var fan_mesh := ImmediateMesh.new()
var card: Node3D
var has_card := false
var drowsy := 0.0  # the drops work: seconds until he falls asleep where he is
var sleep_for := 0.0
var tick := 0
var tall := 1.8
var leash := Rect2()  # a dog stays in the garden
var bit := 0.0
var reach := 1.35
var what := "guard"
var lamp_to_fix = null
var home := Vector3.ZERO
var stuck := 0.0
var solid := CollisionShape3D.new()
var tries := 0
var grip := 0.0  # seconds he has had hold of the thief
var vain := 0.0  # seconds he has run after the thief without coming nearer
var blind := 0.0  # he has just given up: for so long he does not look


func set_up(game: Node3D, role_: String, at: Vector3, rounds_: Array, luck: int) -> Node3D:
	g = game
	role = role_
	what = {"guard": "guard", "captain": "captain", "dog": "guard dog"}[role]
	rounds = rounds_
	position = at
	home = at
	sync_to_physics = false
	collision_layer = 4
	collision_mask = 0
	var h: float = Yard.hard
	far = lerpf(7.5, 11.0, h) if role != "dog" else 6.0
	half = lerpf(0.55, 0.75, h) if role != "dog" else 1.0
	pace = lerpf(1.15, 1.5, h) if role != "dog" else 1.5
	run = lerpf(3.9, 5.1, h) if role != "dog" else lerpf(4.6, 5.9, h)
	var p: Array = PEOPLE[role][luck % PEOPLE[role].size()]
	tall = p[1]
	solid.shape = CapsuleShape3D.new()
	solid.shape.radius = 0.3 if role != "dog" else 0.26
	solid.shape.height = tall if role != "dog" else 0.7
	solid.position.y = solid.shape.height / 2
	add_child(solid)
	if g.seen:
		_dress(p)
	g.add_child(self)
	Yard.thing(self, what, {"hurts": true, "use": role == "captain", "size": Vector3(0.6, tall, 0.6)})
	tick = luck * 2
	return self


func _dress(p: Array) -> void:
	model = Lib.make(p[0], p[1])
	add_child(model)
	if role != "dog":
		torch = SpotLight3D.new()
		torch.position = Vector3(0.22, 1.25, -0.25)
		torch.rotation.x = -0.12
		torch.light_color = Color(1.0, 0.93, 0.78)
		torch.light_energy = 3.2
		torch.spot_range = far + 1.5
		torch.spot_angle = 24.0
		torch.spot_attenuation = 0.9
		torch.shadow_enabled = true
		torch.distance_fade_enabled = true
		torch.distance_fade_begin = 28.0
		torch.distance_fade_length = 6.0
		add_child(torch)
		var t := MeshInstance3D.new()
		t.mesh = CylinderMesh.new()
		t.mesh.top_radius = 0.035
		t.mesh.bottom_radius = 0.025
		t.mesh.height = 0.2
		t.rotation.x = -PI / 2
		t.position = torch.position + Vector3(0, 0, 0.08)
		t.material_override = g.house.Lamp._brass()
		add_child(t)
	fan = MeshInstance3D.new()
	fan.mesh = fan_mesh
	fan.top_level = true
	fan.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.vertex_color_use_as_albedo = true
	m.cull_mode = BaseMaterial3D.CULL_DISABLED
	m.render_priority = 2
	fan.material_override = m
	add_child(fan)


func give_card() -> void:
	has_card = true
	if g.seen:
		card = MeshInstance3D.new()
		card.mesh = BoxMesh.new()
		card.mesh.size = Vector3(0.09, 0.13, 0.02)
		card.position = Vector3(-0.17, 1.0, 0.2)
		card.material_override = g.house.Lamp._glow(Color(0.25, 1.0, 0.5), 2.6)
		add_child(card)


# ---- asked by others -------------------------------------------------------------------------------------------------------
func eye() -> Vector3:
	return global_position + Vector3(0, 1.6 if role != "dog" else 0.5, 0)


func gaze() -> Vector3:
	return Vector3(-sin(face), 0, -cos(face))


func awake() -> bool:
	return state != "asleep"


func calm() -> bool:
	return state in ["round", "talk", "fix", "drink"]


func stand() -> Vector3:
	return global_position


func hint() -> String:
	return "Take the key card"


## Only the captain is of group "use": his card can be taken when he sleeps, or from behind.
func use(_by) -> void:
	if not has_card:
		return
	has_card = false
	if card:
		card.queue_free()
		card = null
	offer()
	g.got_card(self)


## The card can be taken from him while he sleeps, by somebody in the same room.
func offer() -> void:
	var on: bool = has_card and state == "asleep" and g.here == g.house.room_of(global_position)
	if on == is_in_group("use"):
		return
	for k in ["use", "usable"]:
		if on:
			add_to_group(k)
		else:
			remove_from_group(k)


func hear(at: Vector3, why: String) -> void:
	if state in ["asleep", "chase"]:
		return
	if role == "dog" and not _garden(at):
		return
	last = at
	if state != "go":
		_sign("?", Color(1.0, 0.85, 0.2))
		if g.voice_rest <= 0.0:
			g.voice_rest = 3.0
			_say(["What was that?", "Who is there?", "Hm?"][tick % 3])
	_to("go")
	_go_to(at)


## The dog guards the garden, it does not come into the house.
func _garden(at: Vector3) -> bool:
	return leash.has_point(Vector2(at.x, at.z)) and g.house.room_of(at) < 0 and absf(at.y - global_position.y) < 1.6


## The whistle of another one.
func called(at: Vector3) -> void:
	if state in ["asleep", "chase"]:
		return
	last = at
	_to("go")
	_go_to(at)
	tries = 2


func put_to_sleep(secs: float) -> void:
	sees = 0.0
	sleep_for = secs
	hint_of = ""
	_to("asleep")
	way = []
	solid.disabled = true
	if torch:
		torch.visible = false
	Marks.dizzy(self, 0.7, 4.0)
	offer()


func wake() -> void:
	if state != "asleep":
		return
	solid.disabled = false
	if torch:
		torch.visible = true
	_say("What... Thief!")
	last = global_position
	_to("search")
	offer()
	tries = 3


func calm_down() -> void:
	if state == "asleep":
		return
	sees = 0.0
	unseen = 9.0
	_to("round")
	way = []


# ---- moving -----------------------------------------------------------------------------------------------------------------
func _to(s: String) -> void:
	state = s
	clock = 0.0


func _go_to(at: Vector3) -> void:
	way = g.path(global_position, at)
	stuck = 0.0


## -> true when there
func _walk(v: float, d: float) -> bool:
	if way.is_empty():
		return true
	var to: Vector3 = way[0] - global_position
	var flat := Vector2(to.x, to.z).length()
	if flat < 0.12:
		global_position.y = way[0].y
		way.pop_front()
		return way.is_empty()
	var turn := wrapf(atan2(-to.x, -to.z) - face, -PI, PI)
	face += clampf(turn, -d * 5.0, d * 5.0)
	v *= clampf(1.25 - absf(turn), 0.15, 1.0)
	var k := minf(1.0, v * d / flat)
	var next := global_position + Vector3(to.x * k, to.y * k, to.z * k)
	# not through the thief, not through each other
	for b in g.walkers():
		if b == g.hero and g.hidden:
			continue
		if b != self and b.global_position.distance_to(next) < 0.62 and b.global_position.distance_to(global_position) > b.global_position.distance_to(next) and (not "state" in b or b.state != "asleep"):
			stuck += d
			if stuck < 1.2 or b == g.hero:
				_clip("idle")
				return false
	global_position = next
	_clip("walk" if v < 2.2 else "run", v)
	if tick % 6 == 0:
		for l in g.doors:
			var q: Vector3 = l.middle - global_position
			if absf(q.y) < 1.0 and Vector2(q.x, q.z).length() < 1.35 and q.dot(gaze()) > -0.2:
				l.ask(global_position)
	return false


func _face(at: Vector3, d: float, fast := 4.0) -> void:
	var to := at - global_position
	if Vector2(to.x, to.z).length() > 0.1:
		face += clampf(wrapf(atan2(-to.x, -to.z) - face, -PI, PI), -d * fast, d * fast)


func _clip(name_: String, v := 0.0) -> void:
	if model == null:
		return
	var s := 1.0
	if name_ == "walk":
		s = v / 1.35
	elif name_ == "run":
		s = v / 4.2
	if clip != name_:
		clip = name_
		Lib.play(model, name_, 0.2, s)


func _sign(t: String, c: Color) -> void:
	g.sign_over(self, t, c, tall + 0.3)


func _say(t: String) -> void:
	g.say_over(self, t, tall + 0.3)


# ---- living -----------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	tick += 1
	clock += d
	chat_rest -= d
	bit -= d
	unseen += d
	if drowsy > 0.0 and state != "asleep":
		drowsy -= d
		if drowsy <= 0.0:
			drowsy = 0.0
			put_to_sleep(9999.0)
			g.captain_sleeps(self)
	if state == "asleep":
		sleep_for -= d
		_clip("sleep")
		if model:
			_lie()
		if sleep_for <= 0.0:
			wake()
		return
	if model and model.rotation.x != 0.0:
		model.rotation = Vector3.ZERO
		model.position = Vector3.ZERO
	if tick % 6 == 0:
		_look(6.0 * d)
	call("_look_" if state == "look" else "_" + state, d)
	rotation.y = face
	if fan and tick % 6 == 1:
		_draw_fan()


func _lie() -> void:
	if not model.has_meta("sleeps"):
		model.set_meta("sleeps", true)
	model.rotation.x = lerpf(model.rotation.x, -PI / 2, 0.12)
	model.position = Vector3(0, 0.16, 0.8 * -model.rotation.x / (PI / 2))
	if fan:
		fan_mesh.clear_surfaces()


func _look(d: float) -> void:
	if blind > 0.0:
		blind -= d
		return
	var v: float = g.watched_by(eye(), gaze(), far, half, false, self)
	if role == "dog" and v <= 0.0 and not g.hidden:
		var q: Vector3 = g.hero.global_position - global_position
		var smell: float = lerpf(2.6, 4.2, Yard.hard) * (0.45 if g.hero.low else 1.0)
		if q.length() < smell and _garden(g.hero.global_position):
			v = 0.7
	if v > 0.0:
		if sees < 0.4:
			last = g.hero.global_position
		sees = minf(1.0, sees + v * g.quick * d * (1.6 if state in ["search", "go", "look"] or g.alarm else 1.0))
		last = g.hero.global_position
		unseen = 0.0
		if role == "dog" and not _garden(last):
			sees = 0.0  # he barks at the window, that is all
		if sees >= 1.0 and state != "chase":
			_sign("!", Color(1.0, 0.2, 0.15))
			_say("Bark! Bark!" if role == "dog" else ["Stop!", "Thief!", "There!"][tick % 3])
			_to("chase")
			g.spotted(self)
		elif sees > 0.4 and calm():
			_sign("?", Color(1.0, 0.85, 0.2))
			_to("look")
	else:
		sees = maxf(0.0, sees - d * (0.05 if state == "chase" else 0.16 if state in ["search", "go", "look"] else 0.34))
	if calm() and tick % 12 == 0:
		_notice()


## Sleeping friends, dark rooms, friends to talk to.
func _notice() -> void:
	for o in g.guards:
		if o == self or role == "dog" or o.role == "dog":
			continue
		var q: Vector3 = o.global_position - global_position
		if absf(q.y) > 1.5:
			continue
		var long := q.length()
		if o.state == "asleep" and o.sleep_for < 900.0 and long < far * 0.8 and (long < 2.0 or q.normalized().dot(gaze()) > cos(half)) and g.clear_line(eye(), o.global_position + Vector3(0, 0.3, 0), self):
			mate = o
			last = o.global_position
			_say("Wake up! Somebody is here!")
			_to("go")
			_go_to(last)
			return
		if long < 2.4 and state == "round" and o.state == "round" and chat_rest < 0.0 and o.chat_rest < 0.0 and g.clear_line(eye(), o.eye(), self):
			mate = o
			o.mate = self
			for x in [self, o]:
				x.chat_rest = 40.0
				x._to("talk")
				x.way = []
			var pair: Array = CHAT[(tick / 6) % CHAT.size()]
			var tip: Array = g.gossip()
			if tip:
				pair = tip
			_say(pair[0])
			o.hint_of = pair[1]
			return
	if state == "round" and role != "dog":
		var m = g.room_at(global_position)
		if m and m.get("touched", false) and not m.lit and m.has("switches") and m.switches:
			lamp_to_fix = m
			_say("Who switched the light off?")
			_to("fix")
			_go_to(m.switches[0].stand())


func _round(d: float) -> void:
	if role == "captain" and g.cup and g.cup.full:
		_say("Ah. Fresh coffee.")
		_to("drink")
		_go_to(g.cup.stand())
		return
	if stop_for > 0.0:
		stop_for -= d
		_clip("idle")
		face += sin(clock * 1.3) * 0.7 * d
		return
	if way.is_empty():
		if rounds.is_empty():
			_clip("idle")
			return
		at_round = (at_round + 1) % rounds.size()
		_go_to(g.spot_of(rounds[at_round]))
	if _walk(pace * (1.3 if g.alarm else 1.0), d):
		clock = 0.0
		stop_for = 1.2 + fmod(at_round * 1.7, 2.2)
		if g.alarm:
			stop_for *= 0.5


func _talk(d: float) -> void:
	_clip("talk" if (int(clock / 2.4) % 2 == 0) == (hint_of == "") else "idle")
	if mate:
		_face(mate.global_position, d)
	if clock > 2.4 and hint_of:
		_say(hint_of)
		hint_of = ""
		g.overheard(self)
	if clock > 6.0 or mate and mate.state != "talk":
		hint_of = ""
		_to("round")


func _look_(d: float) -> void:
	_clip("idle")
	_face(last, d)
	if clock > lerpf(1.5, 0.8, Yard.hard):
		if sees > 0.3:
			_to("go")
			_go_to(last)
		else:
			_to("round")
			way = []


func _go(d: float) -> void:
	if _walk(lerpf(1.7, 2.4, Yard.hard), d) or clock > 14.0:
		if mate and mate.state == "asleep" and mate.global_position.distance_to(global_position) < 2.0:
			mate.wake()
			g.body_found(self)
		mate = null
		_to("search")


func _search(d: float) -> void:
	if way:
		_walk(1.7, d)
		return
	_clip("idle")
	face += sin(clock * 1.6 + tick * 0.0) * 1.5 * d
	if clock > 3.2:
		if tries > 0 and not (role == "captain" and g.cup and g.cup.full):  # he smells coffee
			tries -= 1
			clock = 0.0
			_go_to(g.somewhere_near(last, tick))
		else:
			if unseen < 60.0:
				_say("Must have been the wind.")
			sees = 0.0
			_to("round")
			way = []


func _chase(d: float) -> void:
	var q: Vector3 = g.hero.global_position
	if g.hidden and unseen > 0.4:
		q = last
	elif unseen < 1.2:
		last = q
	if role == "dog" and not _garden(q):
		sees = 0.0
		_to("search")
		tries = 0
		way = []
		return
	if tick % 12 == 0 or way.is_empty():
		_go_to(last)
		if way.is_empty() or Vector2(way[-1].x - last.x, way[-1].z - last.z).length() > 1.0:  # the marked ways end before him
			var r := _round_about(last)
			if r:
				way = r
	var near: float = Vector2(q.x - global_position.x, q.z - global_position.z).length()
	var lost_him: bool = g.hidden and not g.seen_hiding and unseen > 0.4  # he hides, and nobody saw where
	if not lost_him and near < (1.05 if role == "dog" else 0.95) and absf(q.y - global_position.y) < 1.2 and g.catchable():
		_face(q, d, 9.0)
		if role == "dog":
			if bit <= 0.0:
				bit = 1.6
				_clip("attack")
				g.bitten(self)
			return
		grip += d
		_clip("attack")
		if grip > lerpf(0.55, 0.3, Yard.hard):  # one can still tear oneself loose
			grip = 0.0
			g.caught(self)
		return
	grip = maxf(0.0, grip - d)
	var was := global_position
	var there := _walk(run * (0.55 if bit > 0.8 else 1.0), d)
	vain = vain + d if global_position.distance_to(was) < 0.2 * d else maxf(0.0, vain - 2.0 * d)
	if vain > 4.0:  # he cannot get at him: he lets go for a moment, and does not stare for the rest of the night
		vain = 0.0
		blind = 4.0
		sees = 0.0
		way = []
		tries = 1
		_say("Grrr..." if role == "dog" else "I will get you yet!")
		_to("round" if role == "dog" else "search")
		g.lost_sight(self)
		return
	if unseen > 2.0 and (there or unseen > 7.0):
		_to("search")
		tries = 2 if Yard.hard < 0.5 else 3
		g.lost_sight(self)


## Straight over the open floor, or round a bush or a table: over one point from which both ends lie in the open.
func _round_about(b: Vector3) -> Array:
	var a := global_position
	var to := Vector3(b.x - a.x, 0, b.z - a.z)
	if absf(b.y - a.y) > 0.6 or to.length() > 9.0 or to.length() < 0.3:
		return []
	var up := Vector3(0, 0.45, 0)
	b.y = a.y
	if g.clear_line(a + up, b + up, self, 1):
		return [b]
	var side := Vector3(-to.z, 0, to.x).normalized()
	var best := []
	var least := 1e9
	for s in [-1.0, 1.0]:
		for wide in [1.3, 2.0, 3.0]:
			for on in [0.0, 0.5, 1.0]:
				var p: Vector3 = a + to * on + side * s * wide
				var long: float = a.distance_to(p) + p.distance_to(b)
				if long < least and (role != "dog" or _garden(p)) and g.clear_line(a + up, p + up, self, 1) and g.clear_line(p + up, b + up, self, 1):
					least = long
					best = [p, b]
	return best


func _fix(d: float) -> void:
	if _walk(pace, d):
		if lamp_to_fix and not lamp_to_fix.lit:
			lamp_to_fix.switches[0].use(self)
			lamp_to_fix.touched = false
		lamp_to_fix = null
		_to("round")


func _drink(d: float) -> void:
	if not g.cup.full:
		_to("round")
		return
	if way:
		clock = 0.0
		_walk(2.3, d)
		return
	_face(g.cup.global_position, d)
	_clip("pick")
	if clock > 2.6:
		g.cup.full = false
		if g.cup.drink:
			g.cup.drink.visible = false
		_say("So... tired...")
		drowsy = 4.5
		_to("round")


# ---- what one sees of its eyes ---------------------------------------------------------------------------------------------------
func _draw_fan() -> void:
	fan_mesh.clear_surfaces()
	if not awake():
		return
	var cam := get_viewport().get_camera_3d()
	if cam == null or cam.global_position.distance_to(global_position) > 26.0:
		return
	var c := Color(1.0, 0.92, 0.45, 0.24)
	if sees > 0.0:
		c = c.lerp(Color(1.0, 0.45, 0.05, 0.38), minf(1.0, sees * 1.6))
	if state == "chase":
		c = Color(1.0, 0.08, 0.05, 0.42)
	var o := global_position + Vector3(0, 0.05, 0)
	fan.global_transform = Transform3D()
	var long: float = far * lerpf(0.45, 1.0, 0.7) * (1.15 if g.alarm else 1.0)
	var tips := []
	var n := 16
	for i in n + 1:
		var a := face + half * (2.0 * i / n - 1.0)
		var to := Vector3(-sin(a), 0, -cos(a)) * long
		tips.append(g.free_far(o + Vector3(0, 0.55, 0), to))
	fan_mesh.surface_begin(Mesh.PRIMITIVE_TRIANGLES)
	for i in n:
		fan_mesh.surface_set_color(c)
		fan_mesh.surface_add_vertex(o)
		for k in [i + 1, i]:
			fan_mesh.surface_set_color(Color(c.r, c.g, c.b, c.a * lerpf(0.9, 0.15, minf(1.0, tips[k].length() / long))))
			fan_mesh.surface_add_vertex(o + tips[k])
	fan_mesh.surface_end()
