extends "res://yard/game.gd"
## QUIET HOUR. One night, one house (another one every time), one jewel. In unseen, plan, key card, two halves of a code, beams, vault, out again.
## house.gd builds the place, gear.gd the things in it, guard.gd who keeps it, panel.gd what the thief knows.

const House := preload("res://play/vault_job/house.gd")
const Gear := preload("res://play/vault_job/gear.gd")
const Guard := preload("res://play/vault_job/guard.gd")
const Panel_ := preload("res://play/vault_job/panel.gd")
const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Hud := preload("res://kit/hud.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")

const BODY := {"tall": 1.7, "sneak": 1.6, "walk": 3.0, "run": 6.0, "jump": 1.25, "ledge": true, "roll": 3.0, "sprint": 7.4, "stamina": 6.0, "climb": 2.8, "crouch": true, "slide": 6.0,
	"fall_safe": 5.2, "hard": 4.7, "carry": "front", "throw": 0.0, "push": 70.0, "weapon": "", "lives": 1, "mercy": 0.5}
const PAY := {"in": 0.08, "plan": 0.10, "drops": 0.05, "asleep": 0.10, "card": 0.10, "a": 0.10, "b": 0.10, "beams": 0.08, "code": 0.04, "vault": 0.06, "jewel": 0.10, "out": 0.09}
const WHY := {"in": "inside the house", "plan": "found the house plan", "drops": "found the sleeping drops", "asleep": "the captain sleeps", "card": "has the key card", "a": "first half of the code", "b": "second half of the code",
	"beams": "the laser beams are cut", "code": "the code is right", "vault": "the vault is open", "jewel": "has the jewel", "out": "out through the gate"}
const TITLES := {"gallery": ["The %s Gallery", ["Corvane", "Ostrel", "Mirelle", "Hallowen", "Tarsk"]], "bank": ["%s & Sons, Bankers", ["Pell", "Garrick", "Ambrose", "Wickham", "Dorrance"]], "villa": ["Villa %s", ["Serrano", "Kestrel", "Amaranth", "Belcourt", "Lindqvist"]]}
const JEWELS := ["the Sleeping Star", "the Widow's Eye", "the Drowned Moon", "the Ember of Issa", "the Tenth Tear", "the Quiet Sun"]

var seen := DisplayServer.get_name() != "headless"
var house
var hero
var cam
var hud
var panel
var luck: RandomNumberGenerator

var got := {}
var has_card := false
var has_drops := false
var halves := {"a": "", "b": ""}
var known := {"a": false, "b": false}
var codes := []
var coins := 4
var dust := 1
var alarm := false
var police := 0.0
var dawn := 600.0  # seconds until the sun rises and the night is over
var night := 600.0
var title := ""
var jewel_name := ""

# things
var board
var gate
var sink
var stove
var cupboards := []
var cup
var pot
var pot_home := Vector3.ZERO
var pot_lost := 0.0
var stores := {}
var keeper := {}  # where the halves really are
var tip := {}  # a store somebody was heard to talk about
var screens
var hides := []
var fuse
var beams := []
var vault
var jewel
var switches := []
var eyes := []
var loot := []
var grilles := []
var doors := []
var guards := []
var captain
var vases := []
var roads := AStar3D.new()

# the thief
var hidden := false
var hiding
var hide_for := 0.0
var seen_hiding := false
var last_hide
var past := []  # hiding places one has been to, the last one first
var light_ := 0.3
var safe := 0.0
var catches := 0
var danger := 0.0
var since_step := 0.0
var held := {}
var lean := 0.0
var entered
var over_ := 0
var after := 0.0
var beat := 0
var voice_rest := 0.0
var cams_on := true
var quick := 1.0
var patience := 14.0
var refuge
var way_in
var chased := false


func about() -> Dictionary:
	return {"title": "Quiet Hour",
		"manual": "You are a thief in the night. Somewhere in this house lies a jewel in a vault. Get in unseen, find the house plan in the hall, get the key card from the captain (a sleepy captain does not miss it: coffee and drops), find the two halves of the code in the two offices, cut the laser beams at the fuse box, open the vault (after the right code its time lock runs a quarter of a minute: stay out of sight, then turn the wheel three times), take the jewel, and leave through the garden gate before the police come. Guards see in the cones before them, better in the light, worse when you crouch. They hear running steps; carpets swallow them. Hide in wardrobes, lockers and bushes. Being caught hurts and brings you back to your last hiding place; the third time the night is over.",
		"buttons": {"a": "jump, climb up", "b": "sleeping dust: from close by, unseen", "x": "use, open, take, hide", "y": "throw a coin to lure them", "zl": "hold to crouch: quiet and small", "r": "hold to sprint, tap to roll", "l": "hold to lean out round a corner"},
		"steer": "camera", "skills": [1, 2, 3, 4, 5, 6, 8, 9, 10], "minutes": 11}


func build(r: RandomNumberGenerator) -> void:
	luck = r
	quick = lerpf(0.32, 1.6, Yard.hard)
	patience = lerpf(30.0, 12.0, Yard.hard)
	night = lerpf(660.0, 540.0, Yard.hard)
	dawn = night
	dust = 2 if Yard.hard < 0.4 else 1
	halves = {"a": "%02d" % r.randi_range(10, 99), "b": "%02d" % r.randi_range(10, 99)}
	if halves.a == halves.b:
		halves.b = "%02d" % (10 + (int(halves.b) + 7) % 90)
	house = House.new(self, r)
	house.lay_out()
	house.raise()
	house.deck()
	house.furnish()
	var t: Array = TITLES[house.kind]
	title = t[0] % t[1][r.randi() % t[1].size()]
	jewel_name = JEWELS[r.randi() % JEWELS.size()]
	Look.dress(self, r, {"where": "outdoors", "light": ["night"], "weather": ["clear"], "style": "real", "fill": 2.0})
	_dim()
	house.p.done()
	_codes(r)
	_body(r)
	_roads()
	_people(r)
	hud = Hud.new("modern", {"hints": seen, "accent": Color("ffc94a"), "pause": false, "at": {"goal": "tl"}})
	add_child(hud)
	panel = Panel_.new()
	panel.g = self
	add_child(panel)
	pot_home = pot.global_position
	# the hands measure a thing with its drawn meshes: without pictures the pot would be thinner and stand elsewhere when put down
	hero.hands._sizes[pot.get_instance_id()] = AABB(Vector3(-0.18, 0, -0.12), Vector3(0.36, 0.33, 0.24))
	way_in = _best_way_in()
	_goal()


## The kit's night is made for the open air. Indoors the dark needs a soft blue floor of light, or one sees nothing at all.
func _dim() -> void:
	for n in find_children("*", "WorldEnvironment", true, false):
		var e: Environment = n.environment
		e.ambient_light_color = Color(0.55, 0.62, 0.86)
		e.ambient_light_sky_contribution = 0.25
		e.ambient_light_energy = 1.0


func _codes(r: RandomNumberGenerator) -> void:
	var right: String = halves.a + halves.b
	codes = [right, halves.b + halves.a, halves.a + "%02d" % (10 + (int(halves.b) + r.randi_range(5, 60)) % 90), "%02d" % (10 + (int(halves.a) + r.randi_range(5, 60)) % 90) + halves.b]
	for i in range(3, 0, -1):
		var k := r.randi() % (i + 1)
		var x = codes[i]
		codes[i] = codes[k]
		codes[k] = x


func _body(_r: RandomNumberGenerator) -> void:
	var s := BODY.duplicate()
	s.model = "ultimatemodularcharacters/hoodie_character"
	s.buttons = {"strike": "", "throw": "", "lock": ""}
	hero = Thief.new("", s)
	var o: Vector3 = house.gate.out
	var at: Vector3 = Yard.spots["gate"].pos
	hero.position = at + Vector3(0, 0.1, 0)
	hero.rotation.y = atan2(o.x, o.z)
	add_child(hero)
	hero.checkpoint = hero.position
	if seen:  # a little moonlight goes with the thief, or one loses him in the dark
		var l := OmniLight3D.new()
		l.light_color = Color(0.62, 0.72, 1.0)
		l.light_energy = 0.55
		l.light_specular = 0.0
		l.omni_range = 5.5
		l.omni_attenuation = 0.7
		l.position = Vector3(0, 2.0, 0.5)
		hero.add_child(l)
	cam = NearCam.new(hero, {"distance": 4.2, "height": 0.3, "fov": 68.0, "tilt": -0.16, "lowest": -0.72, "highest": 0.5})
	add_child(cam)
	if seen and hero.look.model:
		for n in hero.look.model.find_children("*", "MeshInstance3D", true, false):
			for i in n.mesh.get_surface_count():
				var m = n.get_active_material(i)
				if m is BaseMaterial3D:
					var k: BaseMaterial3D = m.duplicate()
					if m.albedo_texture == null and not "skin" in m.resource_name.to_lower() and not "eye" in m.resource_name.to_lower():
						k.albedo_color = Color.from_hsv(0.62, 0.35, 0.08 + 0.22 * k.albedo_color.v)
					k.distance_fade_mode = BaseMaterial3D.DISTANCE_FADE_PIXEL_DITHER  # see NearCam
					k.distance_fade_min_distance = 0.25
					k.distance_fade_max_distance = 0.95
					n.set_surface_override_material(i, k)


## The kit's body feels for a ledge from above and never asks whether a ceiling lies in between: from a table beside a wall it
## pulled itself up through the floor of the next storey, or out onto the roof. Nobody climbs here where his own head does not fit.
class Thief extends "res://kit/hero.gd":
	func _find_ledge(f: Vector3, lowest := 0.3, highest := 1.22, deep := 0.24) -> Dictionary:
		var l := super(f, lowest, highest, deep)
		if l and _ray(global_position + UP * 0.5 * s.tall, global_position + UP * maxf(0.55 * s.tall, l.high + 0.25)):
			return {}
		return l


## The kit's camera makes every layer of a body half clear when it is very near, and through the hair one sees the bare skull.
## Here what is too near dissolves pixel by pixel instead (the materials do it, in _body).
class NearCam extends "res://kit/cam.gd":
	func _fade(k: float, body: Node3D) -> void:
		if body != null and body.look != null:
			body.look.hidden = k <= 0.02


# ---- who is at home ------------------------------------------------------------------------------------------------------------
func _roads() -> void:
	var ids := {}
	for k in Yard.spots:
		if k.begins_with("ladder") or k in ["van", "street"] or ": " in k and not k.ends_with("table") or k == "gate reader":
			continue
		ids[k] = ids.size()
		roads.add_point(ids[k], Yard.spots[k].pos)
	var shut := {}
	for w in house.ways_in:
		if w.kind in ["crawl", "balcony"]:
			shut[w.outside] = true
	for k in ids:
		for e in Yard.spots[k].roads:
			if ids.has(e.to) and e.how in ["walk", "door"] and not (e.how == "door" and (shut.has(k) or shut.has(e.to))):
				roads.connect_points(ids[k], ids[e.to])


func path(a: Vector3, b: Vector3) -> Array:
	var i := _node(a)
	var k := _node(b)
	var out := Array(roads.get_point_path(i, k))
	if out.is_empty():
		return []
	if out.size() > 1 and absf(out[1].y - a.y) < 0.4 and absf(out[0].y - out[1].y) < 0.4 and clear_line(a + Vector3(0, 0.6, 0), out[1] + Vector3(0, 0.6, 0), null, 1):
		out.pop_front()
	var end: Vector3 = out[-1]
	if absf(end.y - b.y) < 0.6 and Vector2(end.x - b.x, end.z - b.z).length() > 0.3 and clear_line(end + Vector3(0, 0.6, 0), b + Vector3(0, 0.6, 0), null, 1):
		out.append(b + (end - b).normalized() * 0.45 if end.distance_to(b) > 1.0 else b)
		out[-1].y = end.y
	return out


func _node(p: Vector3) -> int:
	var best := 0
	var far := 1e9
	for i in roads.get_point_ids():
		var q := roads.get_point_position(i) - p
		var c := Vector2(q.x, q.z).length() + 6.0 * absf(q.y)
		if c < far:
			far = c
			best = i
	return best


func somewhere_near(at: Vector3, salt: int) -> Vector3:
	var some := []
	for i in roads.get_point_ids():
		var q := roads.get_point_position(i)
		if absf(q.y - at.y) < 1.0 and q.distance_to(at) < 9.0 and q.distance_to(at) > 1.5:
			some.append(q)
	return some[(salt / 7) % some.size()] if some else at


func _people(r: RandomNumberGenerator) -> void:
	var plan = house.plan
	var h: float = Yard.hard
	var rooms_on := func(f: int) -> Array:
		var a: Array = plan.rooms.filter(func(m): return m.floor == f and m.use not in ["stairs", "vault", "laser"])
		for i in range(a.size() - 1, 0, -1):
			var k := r.randi() % (i + 1)
			var x = a[i]
			a[i] = a[k]
			a[k] = x
		return a
	var home: Dictionary = house.named.guard
	var kitchen: Dictionary = house.named.kitchen
	var walk := [home.name, cup.get_meta("spot"), kitchen.name]
	for m in rooms_on.call(kitchen.floor).slice(0, 2):
		walk.append(m.name)
	captain = Guard.new().set_up(self, "captain", spot_of(home.name), walk, r.randi() % 2)
	captain.give_card()
	guards.append(captain)
	var many := 1 + int(h > 0.35) + int(h > 0.85)
	var floors := [house.ground, house.ground + 1, house.ground, 0 if house.ground else 1]
	for i in many:
		var f: int = floors[i]
		var some: Array = rooms_on.call(f)
		var rooms := []
		for m in some:
			if rooms.size() < 4 and (m.use in ["corridor", "hall"] or rooms.filter(func(x): return x.use not in ["corridor", "hall"]).size() < 2) and not (f == house.ground and m.id == way_room()):
				rooms.append(m)
		if rooms.is_empty():
			rooms = some.slice(0, 2)
		var at: Dictionary = rooms[-1]
		guards.append(Guard.new().set_up(self, "guard", spot_of(at.name), rooms.map(func(m): return m.name), i))
	if h > 0.6 or h > 0.25 and r.randf() < 0.35:
		var ring: Array = house.ring
		var far: String = ring.reduce(func(x, y): return x if Yard.spots[x].pos.distance_to(hero.position) > Yard.spots[y].pos.distance_to(hero.position) else y)
		var k := ring.find(far)
		var some := []
		for i in 5:
			some.append(ring[(k + i) % ring.size()])
		var dog = Guard.new()
		dog.leash = house.lot.grow(-0.5)
		dog.set_up(self, "dog", Yard.spots[far].pos, some, r.randi() % 2)
		guards.append(dog)


func spot_of(name_: String) -> Vector3:
	return Yard.spots[house.real(name_)].pos


func way_room() -> int:
	for w in house.ways_in:
		if w.kind == "crawl":
			return w.room.id
	return -1


func walkers() -> Array:
	return guards + [hero]


func loose(at: Vector3, kind: String) -> void:
	var b := Gear.Loose.new()
	b.kind = kind
	var yaw := luck.randf() * TAU
	match kind:
		"chair": b.set_up(self, at, yaw, "ultimatefurniture/officechair", 1.02, 9.0, 0.25)
		"stool": b.set_up(self, at, yaw, "furniture/painted_wooden_chair_01", 0.95, 5.0, 0.35)
		"crate": b.set_up(self, at, yaw, "fantasy_props_megakit/crate_wooden", luck.randf_range(0.5, 0.75), 18.0, 0.5)
		"carton": b.set_up(self, at, yaw, "containers_storage/cardboard_box_01", luck.randf_range(0.3, 0.4), 1.2, 0.35)
		"ball": b.set_up(self, at, yaw, "ball/soccer_ball_d654768b", 0.24, 0.45, 0.5)
		"bin": b.set_up(self, at, yaw, "containers_storage/metal_trash_can", 0.72, 7.0, 0.4)
		"vase":
			b.set_up(self, at, yaw, ["decor_art/antique_ceramic_vase_01", "decor_art/ceramic_vase_01", "vase/large_vase_7370199a"][luck.randi() % 3], luck.randf_range(0.42, 0.55), 2.5, 0.6)
			vases.append(b)


# ---- what happens ----------------------------------------------------------------------------------------------------------------
func reach(k: String) -> void:
	if got.has(k):
		return
	got[k] = true
	Yard.gain(PAY[k], WHY[k])
	_goal()


func tell(text: String, icon := "") -> void:
	if hud:
		hud.say(text, icon)


func say_over(who: Node3D, text: String, up: float) -> void:
	if seen and who.global_position.distance_to(hero.global_position) < 24.0:
		panel.speak(who, text, up)


func sign_over(who: Node3D, t: String, c: Color, up: float) -> void:
	if seen:
		panel.signs.append([who, t, c, up, 0.0])


func beep(at: Vector3, good: bool) -> void:
	if seen:
		Marks.wave(self, at, 1.2, 0.4, Color(0.3, 1, 0.4) if good else Color(1, 0.2, 0.2), 0.1)
	if not good:
		noise(at, 4.0, "a beep")


## Something is heard, up to `far` metres on; walls halve it.
func noise(at: Vector3, far: float, why: String) -> void:
	far *= lerpf(0.65, 1.1, Yard.hard)
	if panel and far > 1.5:
		panel.heard(at, far)
	for x in guards:
		if x.state in ["asleep", "chase"]:
			continue
		var q: Vector3 = x.global_position - at
		var c := Vector2(q.x, q.z).length() + 2.5 * maxf(0.0, absf(q.y) - 1.0)
		if c < far and (c < far * 0.55 or clear_line(at + Vector3(0, 1.0, 0), x.eye(), x, 1)):
			if why == "a coin" and x.calm():
				Yard.did("lure")
			x.hear(at, why)


func clear_line(a: Vector3, b: Vector3, _who = null, mask := 9) -> bool:
	var q := PhysicsRayQueryParameters3D.create(a, b, mask)
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


## For the cones on the floor: how far one sees that way.
func free_far(o: Vector3, to: Vector3) -> Vector3:
	var hit := get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(o, o + to, 9))
	return to if hit.is_empty() else hit.position - o


## How well the thief is seen by an eye, 0 to 1.
func watched_by(eye: Vector3, dir: Vector3, far: float, half: float, high: bool, _who) -> float:
	if over_ or safe > 0.0 or hidden or hero.mode == "dead":
		return 0.0
	var q: Vector3 = hero.global_position + Vector3(0, 0.55 if hero.low or hero.mode == "roll" else 1.2, 0)
	var to := q - eye
	var d := to.length()
	var long := far * lerpf(0.42, 1.0, light_) * (0.72 if hero.low else 1.0) * (1.12 if alarm else 1.0)
	if d > long:
		return 0.0
	var off := absf(wrapf(atan2(to.x, to.z) - atan2(dir.x, dir.z), -PI, PI))
	if off > half and not (d < 1.25 and not high):
		return 0.0
	if not clear_line(eye, q):
		return 0.0
	return clampf(1.2 - d / long, 0.2, 1.0)


func room_at(at: Vector3):
	var i: int = house.room_of(at)
	return house.plan.rooms[i] if i >= 0 else null


func light(room: Dictionary, on: bool) -> void:
	room.lit = on
	for l in room.get("lamps", []):
		if l.kind != "desk":
			l.on = on
	for s in room.get("switches", []):
		s.show_it()


func catchable() -> bool:
	return over_ == 0 and safe <= 0.0 and hero.mode != "dead" and (not hidden or seen_hiding)


func spotted(who) -> void:
	if not chased:
		chased = true
		Yard.did("chased")
		tell("Seen! Run, and hide where nobody looks.", "")
	noise_call(who.global_position, 20.0, who)
	refuge = null


func noise_call(at: Vector3, far: float, who) -> void:
	for x in guards:
		if x != who and x.role != "dog" and x.awake() and x.global_position.distance_to(at) < far * lerpf(0.5, 1.2, Yard.hard):
			x.called(hero.global_position)


func lost_sight(_who) -> void:
	if chased and not guards.any(func(x): return x.state == "chase"):
		chased = false
		refuge = null
		Yard.did("shake off")
		tell("They have lost you.", "")


func body_found(_who) -> void:
	tell("They have found the sleeper!", "")
	noise_call(_who.global_position, 25.0, _who)


func bitten(_dog) -> void:
	if hidden:  # it saw where one crept in
		_come_out(true)
		tell("The dog has found you!", "")
	hero.take_hit(0.10, _dog, "bitten by the dog", 4.0)


func caught(_who) -> void:
	catches += 1
	safe = 4.0
	chased = false
	refuge = null
	if hidden:
		_come_out(true)
	if hero.hands.holds:
		hero.hands.jolt(99.0)
		pot.freeze = false
	if catches >= 3:
		over_ = 1
		Yard.hurt(0.34, "caught by a guard")
		hero.die("caught for the third time")
		panel.black("The night is over.")
		return
	Yard.hurt(0.33, "caught by a guard")
	hero.hurt.emit(0.33, "caught by a guard")
	panel.black("Caught!  %s" % ("One more time and the night is over." if catches == 2 else "They threw you out of sight. Try again."))
	for x in guards:
		x.calm_down()
	var to = null  # the last hiding place that nobody stands before
	for h in past:
		if guards.all(func(x): return not x.awake() or x.global_position.distance_to(h.stand()) > 7.0):
			to = h
			break
	if to:
		hero.put(to.stand() + Vector3(0, 0.05, 0), to.rotation.y)
	else:
		hero.put(Yard.spots["gate"].pos + Vector3(0, 0.1, 0), 0.0)
	cam.snap()


func camera_saw(e) -> void:
	beep(e.global_position, false)
	tell("A camera has seen you!", "")
	Yard.hurt(0.03, "seen by a camera")
	noise_call(hero.global_position, 30.0, null)


func touched_beam(b) -> void:
	hero.take_hit(0.12, b, "burnt by a laser beam", 3.0)
	tell("The beams! The siren will bring them.", "")
	noise(b.global_position, 26.0, "the siren")


func captain_sleeps(_who) -> void:
	reach("asleep")
	tell("The captain sleeps. Now the key card.", "key")


func got_card(_who) -> void:
	has_card = true
	Yard.did("steal")
	for k in ["drops", "asleep"]:
		reach(k)
	reach("card")
	tell("The key card! It opens the front door and the garden gate.", "key")
	for w in house.ways_in:
		if w.kind == "front":
			house.p.unlock(w.key)


func got_plan() -> void:
	Yard.did("map")
	reach("plan")
	tell("The house plan. Now you know where to look.", "")


## What a drawer held.
func found(what: String, at: Vector3, who) -> void:
	match what:
		"code a", "code b":
			var k := what.right(1)
			known[k] = true
			Yard.did("find hidden")
			reach(k)
			tell("Half of the code:  %s" % (halves.a + " _ _" if k == "a" else "_ _ " + halves.b), "")
			panel.flash_code()
		"drops":
			has_drops = true
			Yard.did("find hidden")
			reach("drops")
			tell("Sleeping drops. In a coffee, say.", "")
		"coins":
			coins += 3
			Yard.treat("three coins")
			tell("Three coins to throw.", "coin")
		"dust":
			dust += 1
			Yard.treat("sleeping dust")
			tell("A bag of sleeping dust.", "")
		"aid":
			hero.heal(0.33, "first aid")
			Yard.treat("first aid")
			tell("Better.", "heart")
		"loot":
			Yard.did("steal")
			Yard.treat("pocketed a valuable thing")
			tell("Into the bag.", "")
		_:
			if who == null or not who.has_method("left") or who.left() == 0:
				tell("Nothing here.", "")
	if seen and what:
		Marks.burst(self, at + Vector3(0, 0.2, 0), "stars", 0.8)


func cook(what: String) -> void:
	match what:
		"water":
			tell("Water in the pot. Now onto the stove.", "")
		"spiked":
			tell("Drops in. Now into the captain's cup.", "")
		"served":
			Yard.did("prepare")
			tell("Served. Hide, and let him find it.", "")
			captain.chat_rest = 30.0
			if captain.state in ["round", "talk"]:
				captain._to("round")
				captain.stop_for = 0.0
	_goal()


func overheard(who) -> void:
	if hidden or danger < 0.4:
		if who.global_position.distance_to(hero.global_position) < 12.0:
			for k in ["a", "b"]:
				if not known[k] and tip.has("next") and tip.next == k:
					tip[k] = keeper["code " + k]
					tip.erase("next")
					Yard.did("guide")
					tell("Heard! It lies in the %s." % keeper["code " + k].what, "")
					return


## What two guards talk about: now and then something worth hearing.
func gossip() -> Array:
	for k in ["a", "b"]:
		if not known[k] and not tip.has(k):
			tip.next = k
			return ["Where is the code now?", "In the %s, %s." % [keeper["code " + k].what, _where("office " + k)]]
	return []


func _where(room: String) -> String:
	var f: int = house.named[room].floor - house.ground
	return ["downstairs", "ground floor", "upstairs"][f + 1]


func cut_beams(_who) -> void:
	for b in beams:
		b.off()
	reach("beams")
	tell("The beams are off.", "")


func try_code(v) -> void:
	if not (known.a and known.b):
		tell("It wants four numbers:  %s %s" % [halves.a if known.a else "_ _", halves.b if known.b else "_ _"], "")
		beep(v.global_position + Vector3(0, 1.3, 0), false)
		return
	hud.choose("The code of the vault", codes.duplicate(), func(i):
		if i < 0:
			return
		if codes[i] == halves.a + halves.b:
			reach("beams")
			reach("code")
			v.right()
			Yard.did("code")
			beep(v.global_position + Vector3(0, 1.3, 0), true)
			tell("Right. The time lock needs a moment: keep out of sight.", "")
		else:
			beep(v.global_position + Vector3(0, 1.3, 0), false)
			noise(v.global_position, 16.0, "a wrong code")
			tell("Wrong! That was loud.", ""))


func vault_open(_v) -> void:
	Yard.did("open")
	reach("beams")
	reach("vault")
	jewel.usable()
	noise(vault.global_position, 6.0, "the vault door")


func got_jewel(j) -> void:
	for k in ["plan"]:
		reach(k)
	reach("jewel")
	alarm = true
	police = lerpf(260.0, 150.0, Yard.hard)
	tell("%s! And the alarm..." % (jewel_name.left(1).to_upper() + jewel_name.substr(1)), "gem")
	if seen:
		Marks.burst(self, j.global_position + Vector3(0, 1.3, 0), "stars", 1.6, j.tone)
		Look.shake(0.2, 0.4)
	# the way one came in is shut, the front door gives way to the card
	if entered:
		var l: Dictionary = entered.link
		var o := Vector3(entered.out.x, 0, entered.out.y)
		if entered.kind != "front":
			Gear.Shutter.new().set_up(self, l, o)
			house.p.locks[entered.key] = true
	for w in house.ways_in:
		if w.kind == "front":
			house.p.unlock(w.key)
	for m in house.plan.rooms:
		if m.use in ["corridor", "hall"] and m.has("lamps"):
			light(m, true)
	# new rounds
	var ends := [house.named.hall.name]
	for m in house.plan.rooms:
		if m.use == "corridor":
			ends.append(m.name)
	var i := 0
	for x in guards:
		if x.role == "guard" and x.awake():
			x.rounds = [ends[i % ends.size()], ends[(i + 1) % ends.size()], ends[(i + 2) % ends.size()]]
			x.at_round = 0
			if x.state != "chase":
				x.calm_down()
			i += 1
	_goal()


func coin_rang(at: Vector3) -> void:
	noise(at, 11.0, "a coin")


# ---- hiding ------------------------------------------------------------------------------------------------------------------------
func hide_in(h) -> void:
	if hidden or hero.mode != "ground" or hero.hands.holds:
		return
	seen_hiding = guards.any(func(x): return x.state == "chase" and x.unseen < 0.3 and x.global_position.distance_to(hero.global_position) < lerpf(2.5, 9.0, Yard.hard))
	hidden = true
	hud.s.hints = false  # from in there one reaches nothing
	hiding = h
	hide_for = 0.0
	hero.put(h.stand() + Vector3(0, 0.02, 0), h.rotation.y)
	hero.stop(true)
	hero.collision_layer = 0
	if hero.look.model:
		hero.look.model.visible = false
	if h.eyes:
		h.eyes.visible = true
	Yard.did("hide")
	_mark(h)
	if seen:
		Marks.burst(self, h.stand() + Vector3(0, 0.8, 0), "leaves" if h.kind == "bush" else "dust", 0.7)


func _mark(h) -> void:
	if last_hide != h:
		last_hide = h
		past.erase(h)
		past.push_front(h)
		hero.checkpoint = h.stand() + Vector3(0, 0.05, 0)
		Yard.did("checkpoint")


func _come_out(quiet := false) -> void:
	hidden = false
	hud.s.hints = seen
	seen_hiding = false
	hero.collision_layer = 2
	if hero.look.model:
		hero.look.model.visible = true
	if hiding and hiding.eyes:
		hiding.eyes.visible = false
	hero.stop(false)
	if hiding and not quiet:
		hero.put(hiding.stand() + Vector3(0, 0.03, 0), hiding.rotation.y)
	hiding = null


# ---- each step ------------------------------------------------------------------------------------------------------------------------
func _pressed(k: String) -> bool:
	var now := Input.is_action_pressed(k)
	var was: bool = held.get(k, true)
	held[k] = now
	return now and not was


func _physics_process(d: float) -> void:
	if hero == null:
		return
	beat += 1
	if hero.ground_normal.y < 0.2:  # now and then the kit's body finds no slope under its feet on a stair, and divides by it
		hero.ground_normal = Vector3.UP
	voice_rest -= d
	safe -= d
	var b := _pressed("b")
	var y := _pressed("y")
	var x := _pressed("x")
	if over_:
		after += d
		if over_ == 2 and after > 2.0:
			Yard.over(true, "got away with " + jewel_name)
		return
	if hidden:
		hide_for += d
		if x and hide_for > 0.35:
			_come_out()
	else:
		if b and hero.mode in ["ground", "air"] and hero.hands.holds == null:
			_blow_dust()
		if y and coins > 0 and hero.mode in ["ground", "air"] and hero.hands.holds == null:
			_throw_coin()
		_steps(d)
	_lean(d)
	if beat % 6 == 0:
		_feel(6.0 * d)
	dawn -= d
	if dawn <= 0.0 and over_ == 0:
		over_ = 1
		panel.black("The sun rises. Too late.")
		hero.die("the night is over")
		return
	if alarm:
		police -= d
		if police <= 0.0:
			over_ = 1
			panel.black("The police are here.")
			hero.die("the police came")
	if got.has("jewel") and gate.done and hero.global_position.distance_to(Yard.spots["van"].pos) < 2.2:
		over_ = 2
		reach("out")
		Yard.did("in time")
		hero.stop(true)
		panel.black("%s is yours." % (jewel_name.left(1).to_upper() + jewel_name.substr(1)))


var shaded := []
var shade_in := 0.0


## The three lamps nearest to the thief cast shadows. Only looks.
func _shadows(d: float) -> void:
	shade_in -= d
	if shade_in > 0.0:
		return
	shade_in = 0.25
	var c: Vector3 = cam.global_position.lerp(hero.global_position, 0.6)
	var some: Array = house.lamps.filter(func(l): return l.spot and l.on and absf(l.global_position.y - c.y - 2.0) < 5.5)
	some.sort_custom(func(a, b): return a.global_position.distance_squared_to(c) < b.global_position.distance_squared_to(c))
	some = some.slice(0, 3)
	for l in shaded:
		if l not in some:
			l.spot.shadow_enabled = false
	for l in some:
		l.spot.shadow_enabled = true
	shaded = some


## Red light goes round in the passages when the alarm is on. Only looks.
func _process(d: float) -> void:
	if not seen or house == null or hero == null:
		return
	_shadows(d)
	if not alarm:
		return
	var t := beat / 60.0
	for l in house.lamps:
		if l.on and l.spot and l.room >= 0 and house.plan.rooms[l.room].use in ["corridor", "hall", "laser", "vault"]:
			var k := 0.5 + 0.5 * sin(t * 5.0 + l.position.x * 0.4 + l.position.z * 0.4)
			l.spot.light_color = Color(1.0, 0.10, 0.06).lerp(l.color, 0.15)
			l.spot.light_energy = 2.0 + 9.0 * k
			l.round_.light_color = Color(1.0, 0.10, 0.06)


func _steps(d: float) -> void:
	var v := Vector2(hero.velocity.x, hero.velocity.z).length()
	if hero.mode != "ground" or v < 0.6:
		return
	since_step += d * v
	if since_step < 1.35:
		return
	since_step = 0.0
	var on: String = house.floor_at(hero.global_position)
	var far := 0.0
	if hero.low or v < 1.9:
		far = 1.6 if on == "gravel" else 0.0
	elif v < 3.4:
		far = {"floor": 2.6, "carpet": 0.0, "gravel": 4.0, "grass": 1.0}[on]
	else:
		far = {"floor": 7.0, "carpet": 2.4, "gravel": 8.0, "grass": 3.0}[on] * (1.25 if hero.sprinting else 1.0)
	if far > 0.0:
		noise(hero.global_position, far, "steps")


func _feel(d: float) -> void:
	light_ = lerpf(light_, house.bright(hero.global_position), 0.5)
	var now: int = house.room_of(hero.global_position)
	if now != here:
		here = now
		for x in offers:
			x.offer()
		pot.offer()
	captain.offer()
	danger = 0.0
	for x in guards:
		if x.awake():
			danger = maxf(danger, x.sees if x.state != "chase" else 1.0)
			if x.state in ["go", "search", "look"] and absf(x.global_position.y - hero.global_position.y) < 2.0:
				danger = maxf(danger, 0.35 * clampf(1.3 - x.global_position.distance_to(hero.global_position) / 14.0, 0.0, 1.0))
	for e in eyes:
		danger = maxf(danger, e.alert * 0.8)
	threat = 0.0
	if not hidden:
		for x in guards:
			var q: Vector3 = hero.global_position - x.global_position
			var l := q.length()
			if l < 10.0 and absf(q.y) < 2.0 and x.awake():
				var v: float = (1.0 - l / 10.0) * (0.25 + 0.75 * maxf(0.0, q.normalized().dot(x.gaze())))
				if v > threat and clear_line(x.eye(), hero.chest()):
					threat = v
	if not got.has("in") and here >= 0:
		var best := 1e9
		for w in house.ways_in:
			var c: float = w.link.at.distance_to(hero.global_position)
			if c < best:
				best = c
				entered = w
		reach("in")
		Yard.did("choose the way")
	if not hidden and danger < 0.35 and hero.mode == "ground":
		for h in hides:
			if h != last_hide and h.stand().distance_to(hero.global_position) < 1.7:
				_mark(h)
				break
	for v in vases:
		if is_instance_valid(v) and not v.fell and v.global_basis.y.y < 0.6:
			v.fell = true
			if not guards.any(func(x): return x.global_position.distance_to(v.global_position) < 1.6):  # they know their own noise
				noise(v.global_position, 9.0, "a vase")
			if seen:
				Marks.burst(self, v.global_position, "dust", 0.7)
	if pot and hero.hands.holds != pot and pot.at_ == null and pot.global_position.distance_to(pot_home) > 9.0:
		pot_lost += d
		if pot_lost > 6.0 or pot.global_position.y < -20.0:
			pot_lost = 0.0
			pot.state = "empty"
			pot.global_transform = Transform3D(Basis(), pot_home)
			_goal()
	else:
		pot_lost = 0.0


func _blow_dust() -> void:
	if dust <= 0:
		tell("No sleeping dust left.", "")
		return
	for x in guards:
		var q: Vector3 = x.global_position - hero.global_position
		if x.awake() and x.role == "captain" and q.length() < 1.75 and x.state != "chase":
			tell("The captain only sneezes. He needs something stronger.", "")
			x.sees = maxf(x.sees, 0.5)
			dust -= 1
			return
		if x.awake() and x.role != "captain" and q.length() < 1.75 and x.sees < 0.95 and x.state != "chase" and (q.normalized().dot(hero.forward()) > 0.2 or q.length() < 0.9):
			dust -= 1
			x.put_to_sleep(lerpf(150.0, 60.0, Yard.hard))
			Yard.did("backstab" if x.role != "dog" else "stun")
			Yard.did("down a foe")
			hero.look.play("throw", 0.5)
			if seen:
				Marks.burst(self, x.eye(), "magic", 1.2, Color(0.7, 0.6, 1.0))
			tell("Sleep well.", "")
			return


func _throw_coin() -> void:
	coins -= 1
	var f: Vector3 = -cam.global_basis.z
	f = (Vector3(f.x, 0, f.z).normalized() + Vector3(0, 0.45, 0)).normalized()
	add_child(Gear.Coin.new(self, hero.chest() + f * 0.5, f * 9.5))
	hero.look.play("throw", 0.4)
	Yard.did("throw")


func _lean(d: float) -> void:
	var to := 0.0
	if Input.is_action_pressed("l") and not hidden and hero.mode == "ground":
		var s := Input.get_axis("left", "right")
		to = -1.0 if s < -0.3 else 1.0
		if absf(lean) > 0.05 and s == 0.0:
			to = signf(lean)
	lean = move_toward(lean, to, 5.0 * d)
	cam.s.side = lean * 1.15
	if hero.look.model:
		hero.look.model.rotation.z = -0.25 * lean


# ---- what a thief who knows would do now ----------------------------------------------------------------------------------------------------
func _best_way_in():
	var best = null
	var least := 1e9
	for w in house.ways_in:
		if w.kind == "front" or w.kind == "service" and house.p.locks.get(w.key, false):
			continue
		var at: Vector3 = Yard.spots[w.get("foot", w.outside)].pos
		var c: float = Vector2(at.x - hero.global_position.x, at.z - hero.global_position.z).length() + (7.0 if w.kind == "balcony" else 4.0 if w.kind == "crawl" else 0.0)
		if c < least:
			least = c
			best = w
	return best


func _goal() -> void:
	if hud == null:
		return
	var t := ""
	match _step():
		"in": t = "Get into the house: a balcony, a loose grille, a side door"
		"plan": t = "Find the house plan in the hall"
		"card": t = _coffee_goal()
		"a": t = "Search office A%s for half of the code" % _floor_of("office a")
		"b": t = "Search office B%s for half of the code" % _floor_of("office b")
		"beams": t = "Cut the laser beams at the fuse box%s" % _floor_of("fuse")
		"vault": t = "Open the vault  %s%s" % [halves.a, halves.b] if not vault.known else "The time lock runs. Keep out of sight" if vault.lock > 0.0 else "Turn the wheel of the vault"
		"jewel": t = "Take " + jewel_name
		"out": t = "Get out to the garden gate" if not gate.done else "To the van!"
	hud.goal(t)
	var at = null
	if got.has("plan") or not got.has("in"):
		match _step():
			"beams": at = fuse
			"vault": at = vault
			"jewel": at = jewel
			"out": at = gate if not gate.done else Yard.spots["van"].pos
	hud.mark(at, "")


## Without a map on the screen the house plan is what one remembers of it.
func _floor_of(use: String) -> String:
	if not Yard.feel.get("bare", false) or not got.has("plan"):
		return ""
	return [" in the cellar", " on the ground floor", " upstairs"][clampi(house.named[use].floor - house.ground + 1, 0, 2)]


func _coffee_goal() -> String:
	if captain.state == "asleep":
		return "Take the key card from the captain"
	if cup.full or captain.drowsy > 0.0:
		return "Hide until the captain sleeps"
	match pot.state:
		"empty": return "The captain has the key card. Coffee! Fill the pot with water"
		"water": return "Put the pot on the stove" + ("" if has_drops else ", find the sleeping drops")
		"coffee": return "Drops into the coffee" if has_drops else "Find the sleeping drops in the kitchen"
		"spiked": return "Pour it into the captain's cup"
	return ""


func _step() -> String:
	if not got.has("in"):
		return "in"
	if not got.has("plan"):
		return "plan"
	if not has_card:
		return "card"
	if not known.a or not known.b:
		if known.a:
			return "b"
		if known.b:
			return "a"
		if first_office == "":
			var c := {}
			for k in ["a", "b"]:
				var m: Dictionary = house.named["office " + k]
				c[k] = hero.global_position.distance_to(m.hub) + 3.0 * absf(hero.global_position.y - m.hub.y)
			first_office = "a" if c.a <= c.b else "b"
		return first_office
	if not got.has("beams"):
		return "beams"
	if not got.has("vault"):
		return "vault"
	if not got.has("jewel"):
		return "jewel"
	return "out"


var first_office := ""
var here := -1  # the room the thief is in
var threat := 0.0  # 0 to 1: how much one stands in the way of eyes that have not noticed anything yet
var offers: Array = []  # things that can be used from inside their own room


func _far(at: Vector3, more := 0.0) -> Callable:
	return func(): return hero.global_position.distance_to(at) + more + 30.0 * danger + lerpf(4.0, 18.0, Yard.hard) * threat


func _go(n, verb: String, more := 0.0, hide_it := false, name_ := "") -> Dictionary:
	var w: Dictionary = n.want(verb, hide_it) if n.has_method("want") else {"what": n.what, "verb": verb, "at": n, "radius": 1.0}
	if not n.has_method("want"):
		var q: Vector3 = n.global_position - hero.global_position
		if Vector2(q.x, q.z).length() < n.reach - 0.2 and absf(q.y) < 1.2 and house.room_of(n.global_position) == here:
			w.press = "x"
	if name_:
		w.what = name_
	w.far = _far(n.global_position, more)
	return w


func wants() -> Array:
	if hero == null or over_:
		return []
	if hud.waiting():
		return [hud.want(maxi(0, codes.find(halves.a + halves.b)))]
	if hidden:
		var near := guards.any(_would_see_me)
		var known_: bool = seen_hiding and guards.any(func(x): return x.state == "chase")  # they saw where: no good place any more
		if not known_ and (near and hide_for < 40.0 or _waiting_for_captain() and hide_for < 90.0):
			return [{"what": "hiding place", "verb": "wait", "at": hiding}]
		var w: Dictionary = _step_want()
		w.press = "x"
		return [w]
	if guards.any(func(x): return x.state == "chase") or danger > 0.75 and not alarm:
		if hero.hands.holds == null:
			if refuge == null or refuge.global_position.distance_to(hero.global_position) > 30.0:
				refuge = _refuge()
			if refuge:
				return [_go(refuge, "hide", 5.0, false, "hiding place")]
	return [_step_want()]


## Not a good moment to come out: he is close, or he looks at this very place.
func _would_see_me(x) -> bool:
	if not x.awake() or absf(x.global_position.y - hero.global_position.y) > 1.5:
		return false
	var c: Vector3 = hiding.stand() + Vector3(0, 1.0, 0)
	var l: float = x.global_position.distance_to(c)
	if x.state == "chase" or l < (3.0 if x.calm() else 6.0):
		return true
	return l < 11.0 and (c - x.eye()).normalized().dot(x.gaze()) > (0.2 if x.calm() else -0.4) and clear_line(x.eye(), c)


func _waiting_for_captain() -> bool:
	return not has_card and (cup.full or captain.drowsy > 0.0) and captain.awake()


func _refuge():
	var best = null
	var least := 1e9
	for h in hides:
		var q: Vector3 = h.stand() - hero.global_position
		var c := Vector2(q.x, q.z).length() + 5.0 * absf(q.y)
		if h.get_meta("room", -1) == house.named.guard.id:  # his own room: he comes back all the time
			c += 9.0
		for x in guards:
			if x.awake():
				c += 9.0 / maxf(1.0, x.global_position.distance_to(h.stand()))
				var to: Vector3 = x.global_position - hero.global_position
				if to.length() < 9.0 and to.normalized().dot(q.normalized()) > 0.5:
					c += 6.0
		if c < least:
			least = c
			best = h
	return best


func _step_want() -> Dictionary:
	match _step():
		"in":
			if way_in.kind == "crawl" and not way_in.grille.done:
				var w := {"what": "loose grille", "verb": "pull off", "at": way_in.grille, "far": _far(way_in.grille.place, 6.0)}
				var q: Vector3 = way_in.grille.place - hero.global_position
				if Vector2(q.x, q.z).length() < 1.0:
					w.press = "x"
				return w
			var o := Vector3(way_in.out.x, 0, way_in.out.y)
			var at: Vector3 = way_in.link.at - o * 1.0
			return {"what": "way in", "verb": "get in", "at": at, "radius": 0.2, "far": _far(at)}
		"plan":
			return _go(board, "read", 0.0)
		"card":
			return _card_want()
		"a", "b":
			var k := _step()
			var list: Array = stores["code " + k].filter(func(s): return not s.done)
			if tip.has(k) and not tip[k].done:
				list = [tip[k]]
			if list.is_empty():
				return {}
			var n = list.reduce(func(x, y): return x if x.global_position.distance_to(hero.global_position) <= y.global_position.distance_to(hero.global_position) else y)
			var more := 12.0 * (list.size() - 1)
			for s in list:
				more += 2.0 * (s.left() if s.has_method("left") else 1)
			return _go(n, "search", more, false, "office " + k)
		"beams":
			return _go(fuse, "switch off")
		"vault":
			return _go(vault, "open" if not vault.known else "wait for" if vault.lock > 0.0 else "turn", 3.0 * (3 - vault.turns) + (48.0 if not vault.known else 3.0 * vault.lock))
		"jewel":
			return _go(jewel, "take")
	if not gate.done:
		return _go(gate, "open", 9.0)
	var at: Vector3 = Yard.spots["van"].pos
	return {"what": "van", "verb": "reach", "at": at, "radius": 1.0, "far": _far(at)}


func _card_want() -> Dictionary:
	var it := "sleeping coffee"
	if captain.state == "asleep":
		return _go(captain, "take the card")
	if cup.full or captain.drowsy > 0.0:
		var h = refuge if refuge else _refuge()
		refuge = h
		return _go(h, "hide", 4.0, false, "hiding place")
	# what is still to be done, in metres: every step done must bring it down
	var has: bool = hero.hands.holds == pot
	var way := func(a: Node3D, b: Node3D) -> float: return Vector2(a.global_position.x - b.global_position.x, a.global_position.z - b.global_position.z).length()
	var served: float = way.call(stove, cup) + 4.0
	match pot.state:
		"empty":
			var then: float = way.call(sink, stove) + served + 16.0
			return _go(sink, "fill", then, false, it) if has else _go(pot, "take", way.call(pot, sink) + then + 3.0, false, it)
		"water":
			if has:
				return _go(stove, "put on", served + 11.0, false, it)
			if pot.at_ == stove:
				if not has_drops:
					return _search_kitchen()
				return _go(stove, "wait for", served + 3.5 + 0.7 * maxf(0.0, stove.NEEDS - stove.heat), false, it)
			return _go(pot, "take", way.call(pot, stove) + served + 14.0, false, it)
		"coffee":
			if not has_drops:
				return _search_kitchen()
			return _go(stove, "put the drops in", served + 3.0, false, it)
		"spiked":
			return _go(cup, "pour", 4.0, false, it) if has else _go(pot, "take", way.call(pot, cup) + 7.0, false, it)
	return {}


func _search_kitchen() -> Dictionary:
	var list: Array = cupboards.filter(func(s): return not s.done)
	if list.is_empty():
		return _go(stove, "wait")
	var n = list.reduce(func(x, y): return x if x.global_position.distance_to(hero.global_position) <= y.global_position.distance_to(hero.global_position) else y)
	var more := 8.0 * (list.size() - 1)
	for s in list:
		more += 2.0 * s.left()
	return _go(n, "search", more, false, "sleeping drops")
