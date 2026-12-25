extends "res://yard/game.gd"
## AFTER THE PARTY. You are the house robot, two hands and a battery, on the morning after a children's birthday in a home you have never seen.
## Do what is on the list, find the lost keys, get past Gulper, the old vacuum cleaner, and bring the keys to the owner at the front door.

const House := preload("res://play/tidy_up/house.gd")
const Furnish := preload("res://play/tidy_up/furnish.gd")
const Rooms := preload("res://play/tidy_up/rooms.gd")
const Style := preload("res://play/tidy_up/style.gd")
const Things := preload("res://play/tidy_up/things.gd")
const Goods := preload("res://play/tidy_up/goods.gd")
const Folk := preload("res://play/tidy_up/folk.gd")
const Robot := preload("res://play/tidy_up/robot.gd")
const Door := preload("res://play/tidy_up/door.gd")
const Hud := preload("res://play/tidy_up/hud.gd")
const Plan := preload("res://play/tidy_up/plan.gd")
const Build := preload("res://play/tidy_up/build.gd")
const Look := preload("res://kit/look.gd")
const UP := Vector3.UP

const NOTE := {"dishes": "Dishwasher", "toys": "Toys in the box", "rubbish": "Sort the rubbish", "washing": "Hang up washing", "books": "Books by colour", "bed": "Make the bed", "sweep": "Sweep confetti"}
const SHARE := {"list": 0.55, "talk": 0.05, "keys": 0.08, "gulper": 0.2, "home": 0.12}
const ROOM := {"hall": "hall", "landing": "upstairs hall", "living": "living room", "kitchen": "kitchen", "utility": "laundry room", "kid": "child's room", "bedroom": "bedroom", "nursery": "baby's room", "office": "study", "dining": "dining room", "bath": "bathroom"}

var house: House
var furn: Furnish
var plan: Plan
var robot: Robot
var hud: Hud
var uses := []  # everything x and the hands can work with
var fixtures := []
var items := []
var doors := []
var lamps := []
var closets := []
var bins := {}
var dishwasher
var toybox
var washer
var line
var shelf
var bed
var cot
var dock
var dock_dir := Vector2.DOWN
var dog
var gulper
var people := []
var owner_
var child
var basket
var messes := []
var puddles := []
var boxes := []  # presents and balloons
var keys
var broom

var chores := {}  # name -> {"all": how many steps, "done": steps, "ready": bool}
var garments := 3
var book_gaps := [0, 0, 0, 0, 0]
var need_shelf := ""
var stage := "list"  # list owner search gulper home end
var chances := 3
var lasts := 200.0
var hint := []  # rooms where the keys may be
var key_closet
var broom_closet
var lamp_power := 1.0
var lamp_color := Color("#ffdcae")
var on_stairs := 0
var places := []
var words := ""
var speaker := ""
var words_left := 0.0
var banner := ""
var banner2 := ""
var banner_left := 0.0
var clock := 0.0
var _once := {}
var _tick := 0
var _swaying := []
var _baby_pay := 0.0


func about() -> Dictionary:
	return {
		"title": "After the Party",
		"manual": "You are the new house robot, the morning after a party in an unknown home. Do everything on the list: dishes into the dishwasher, then start it; toys into their box, then shut the lid, or the dog takes them out; rubbish by kind (blue: paper, yellow: bottles and cans, green: food); books into the row of their colour; wet washing onto the line in the garden; pillows and blanket back on the bed; confetti swept with the broom from some cupboard. Then ask the owner at the front door about the lost keys, search the cupboards, bring them. Gulper, the old vacuum cleaner, wants them too: step aside when it charges, and while it is dizzy press its red button. "
			+ "Your two hands take what you look at, put it where it belongs or set it down. Heavy things need both. Charge on the plate before your battery is empty. Trust shrinks when you break dishes, use the wrong bin, get in people's way, wake the baby or get rammed; every finished line wins some back. Without trust or battery you wake at the charger, three times at most.",
		"buttons": {"a": "hop", "b": "hold and let go: throw; with the broom: sweep", "x": "open, shut, start, talk, rock the cot", "zl": "left hand: take, put, set down", "zr": "right hand: take, put, set down"},
		"steer": "camera",
		"skills": [1, 2, 4, 5, 6, 7, 8, 9, 10],
		"minutes": 9,
	}


# ---- a new home ----------------------------------------------------------------------------------------------------------------
func build(r: RandomNumberGenerator) -> void:
	var hard: float = Yard.hard
	var two := r.randf() < (0.45 if hard < 0.45 else 0.8)
	var baby := r.randf() < 0.35 + 0.5 * hard
	var n := clampi(roundi(lerpf(2.6, 5.6, hard)), 3, 6) if two else 6
	var names := ["dishes", "toys", "rubbish", "washing", "books", "bed", "sweep"]
	var chosen := []
	while chosen.size() < n:
		var c: String = names[r.randi() % names.size()]
		if c not in chosen and (chosen.size() > 0 or c in ["dishes", "toys", "rubbish"]):
			chosen.append(c)
	for c in names:
		if c in chosen:
			chores[c] = {"all": 0, "done": 0, "ready": false}
	var many := 3 + roundi(hard * 1.6)
	garments = clampi(2 + roundi(hard * 2.4), 2, 4)
	lasts = lerpf(210.0, 115.0, hard)
	if chores.has("books"):
		for i in many:
			book_gaps[r.randi() % 5] += 1
	house = House.new(self, r)
	house.look = Style.home(r)
	house.plan(two, baby)
	var rooms_for_shelf := house.rooms.filter(func(m): return m.use in ["living", "office", "dining", "landing", "bedroom"])
	need_shelf = rooms_for_shelf[r.randi() % rooms_for_shelf.size()].use
	var light := _light(r)
	house.raise()
	furn = Furnish.new(house)
	furn.map_all()
	var rooms := Rooms.new(self)
	rooms.all()
	if chores.has("bed") and bed == null or chores.has("washing") and washer == null or chores.has("books") and shelf == null or chores.has("toys") and toybox == null:
		for c in [["bed", bed], ["washing", washer], ["books", shelf], ["toys", toybox]]:
			if chores.has(c[0]) and c[1] == null:
				chores.erase(c[0])
	_doors(r)
	robot = Robot.new(self)
	robot.position = Vector3(dock.stand.x, 0.0, dock.stand.y)
	robot.view = Furnish.yaw_of(dock_dir)
	add_child(robot)
	_places()
	_goods(r, many)
	_party(r)
	_folk(r, baby)
	Look.dress(self, r, light)
	hud = Hud.new(self)
	add_child(hud)
	Yard.me = robot
	Yard.tall = 1.5
	plan = Plan.new(self)
	plan.spots()
	add_child(Plan.Late.new(plan))
	_say_banner("AFTER THE PARTY", "Tidy up, find the lost keys, bring them to the owner", 5.0)


func _light(r: RandomNumberGenerator) -> Dictionary:
	var k := r.randf()
	if k < 0.62:
		lamp_power = 0.5
		lamp_color = Color("#ffe6c4")
		return {"where": "room", "light": "daylight", "style": ["real", "painted", "real", "clay", "cel"][r.randi() % 5]}
	lamp_power = 1.25
	lamp_color = Color("#ffcb8e")
	return {"where": "room", "light": "evening", "style": ["real", "painted", "real"][r.randi() % 3]}


func _doors(r: RandomNumberGenerator) -> void:
	var paint: Material = Build.mat("#" + (Color("#f1ede2") if r.randf() < 0.6 else Color("#a87a50")).to_html(false), 1.0, Color.WHITE, 0.4)
	var wood: Material = house.look.wood if r.randf() < 0.4 else paint
	var knob := Build.metal(Color("#c9a25a") if r.randf() < 0.5 else Color("#b9c0c6"), 0.25)
	for d in house.doors:
		if not d.leaf:
			continue
		var out: bool = d.b < 0
		var open := 0.0
		var k := r.randf()
		if not out:
			open = (1.75 if k < 0.45 else 0.35 if k < 0.6 else 0.0) * (1.0 if r.randf() < 0.5 else -1.0)
		var n := Door.new(self, d, d.floor * House.HIGH, r.randf() < 0.5, open, house.look.wood if out else wood, knob)
		add_child(n)
		d.node = n
		if d == house.front:
			n.collision_layer = 1 | 16
		else:
			doors.append(n)
		Yard.thing(n, "door", {"use": true, "size": Vector3(0.8, 2.0, 0.1)})


func _places() -> void:  # where creatures like to go
	for m in house.rooms:
		var q: Rect2 = m.box
		var got := 0
		for i in 14:
			var p := Vector2(q.position.x + q.size.x * fmod(0.37 + i * 0.618, 1.0), q.position.y + q.size.y * fmod(0.21 + i * 0.7549, 1.0))
			if furn.is_free(m.floor, p) and got < 3 and not furn.walk(m.floor, p, Vector2(robot.position.x, robot.position.z) if m.floor == 0 else Vector2(house.stair.head.x, house.stair.head.z) + house.stair.up * 0.4).is_empty():
				places.append({"at": Vector3(p.x, m.floor * House.HIGH, p.y), "room": m.id, "floor": m.floor})
				got += 1


func somewhere(_low := false, floor_ := -1) -> Vector3:
	var some := places if floor_ < 0 else places.filter(func(p): return p.floor == floor_)
	return some[Yard.r.randi() % some.size()].at


# ---- the loose things -----------------------------------------------------------------------------------------------------------
func _drop_in(t: RigidBody3D, at: Vector3, yaw: float) -> void:
	t.position = at
	t.rotation.y = yaw
	add_child(t)
	t.sleeping = true


func _item(t: Things.Item, chore: String, at: Vector3, yaw: float) -> Things.Item:
	t.chore = chore
	_drop_in(t, at, yaw)
	items.append(t)
	if chore and chores.has(chore):
		chores[chore].all += 1
	Yard.thing(t, t.label, {"good": true, "use": true, "size": t.size})
	t.set_meta("entry", Yard.things[-1])
	return t


## A free place on the floor of one of these rooms, or on a table there: {"at", "stand"}
func _spot_for(r: RandomNumberGenerator, uses_: Array, high: float, taken: Array) -> Dictionary:
	var rooms: Array = house.rooms.filter(func(m): return uses_.is_empty() or m.use in uses_)
	if rooms.is_empty():
		rooms = house.rooms
	for tries in 60:
		var m: Dictionary = rooms[r.randi() % rooms.size()]
		if r.randf() < high:
			var tops: Array = furn.tops.filter(func(t): return t.room == m.id and t.used.size() < 4)
			if tops.is_empty():
				continue
			var t: Dictionary = tops[r.randi() % tops.size()]
			var p := Vector2(r.randf_range(-1, 1) * maxf(0.0, t.half.x - 0.16), -maxf(0.0, t.half.y - 0.17) * r.randf_range(0.4, 1.0))
			if t.used.any(func(o): return o.distance_to(p) < 0.28):
				continue
			var at: Vector3 = t.at + Basis(UP, t.yaw) * Vector3(p.x, 0.004, p.y)
			var stand: Vector2 = furn.near(m.floor, t.stand, 0.8)
			if stand == Vector2.INF or stand.distance_to(Vector2(at.x, at.z)) > 1.15 or not _reach(m, stand):
				continue
			t.used.append(p)
			return {"at": at, "stand": stand, "room": m.id}
		var q: Rect2 = m.box.grow(-0.45)
		var p := q.position + Vector2(r.randf() * q.size.x, r.randf() * q.size.y)
		if not furn.is_free(m.floor, p) or not _reach(m, p):
			continue
		if m.doors.any(func(d): return d.at.distance_to(p) < 0.95) or dock.stand.distance_to(p) < 1.3 and m.floor == 0 or taken.any(func(o): return o.distance_to(Vector3(p.x, m.floor * House.HIGH, p.y)) < 0.8):
			continue
		if m.use in ["hall", "landing"] and tries < 30 and r.randf() < 0.6:
			continue
		var at := Vector3(p.x, m.floor * House.HIGH + 0.016, p.y)
		taken.append(at)
		return {"at": at, "stand": p, "room": m.id}
	return {}


func _reach(m: Dictionary, p: Vector2) -> bool:
	return m.doors.is_empty() or not furn.walk(m.floor, p, furn.door_in(m, m.doors[0])).is_empty()


func _goods(r: RandomNumberGenerator, many: int) -> void:
	var taken := []
	var put := func(t: Things.Item, chore: String, uses_: Array, high: float) -> bool:
		var s := _spot_for(r, uses_, high, taken)
		if s.is_empty():
			s = _spot_for(r, [], 0.3, taken)
		if s.is_empty():
			return false
		_item(t, chore, s.at, r.randf() * TAU)
		t.set_meta("stand", s.stand)
		return true
	if chores.has("dishes"):
		var i0 := r.randi() % 3
		for i in many:
			put.call(Goods.dish(self, r, i0 + i), "dishes", ["living", "dining", "office", "bedroom", "kitchen", "nursery"], 0.85)
		chores.dishes.all += 1
	if chores.has("toys"):
		for id in Style.some(Style.TOYS, many, r):
			var t := Goods.model(self, "toy", Style.TOY_NAMES.get(id, id.get_file().replace("_", " ")), id, 0.27, 0.4)
			put.call(t, "toys", ["living", "hall", "bedroom", "landing", "dining", "office", "kitchen", "bath"], 0.12)
		chores.toys.all += 1
	if chores.has("rubbish"):
		var i0 := r.randi() % 3
		for i in many + 1:
			put.call(Goods.rubbish(self, r, i0 + i), "rubbish", ["living", "dining", "hall", "kid", "office", "bedroom", "landing"], 0.35)
	if chores.has("books"):
		for k in 5:
			for i in book_gaps[k]:
				put.call(Goods.book(self, r, k), "books", ["kid", "living", "bedroom", "hall", "office", "nursery", "landing"], 0.3)
	if chores.has("bed"):
		for i in bed.need:
			put.call(Goods.pillow(self, r), "bed", ["living", "hall", "landing", "kid"], 0.0)
		chores.bed.all += 2
	if chores.has("washing"):
		var m: Dictionary = house.rooms[washer.room]
		basket = Goods.basket(self, house.look.cloth)
		basket.chore = "washing"
		var side: Vector2 = Vector2(-washer.stand.y, washer.stand.x).normalized()
		var at: Vector2 = Vector2.INF
		for k in 40:
			var p: Vector2 = washer.stand + Vector2(r.randf_range(-1.1, 1.1), r.randf_range(-1.1, 1.1))
			if furn.is_free(m.floor, p) and p.distance_to(washer.stand) > 0.55 and m.box.grow(-0.4).has_point(p) and m.doors.all(func(d): return d.at.distance_to(p) > 0.8):
				at = p
				break
		if at == Vector2.INF:
			at = washer.stand
		basket.set_meta("stand", at)
		_drop_in(basket, Vector3(at.x, m.floor * House.HIGH + 0.01, at.y), r.randf() * TAU)
		items.append(basket)
		Yard.thing(basket, "washing basket", {"good": true, "use": true, "size": basket.size})
		washer.left = lerpf(15.0, 70.0, Yard.hard) * r.randf_range(0.6, 1.2)
		for i in garments:
			var t := Goods.garment(self, r, i, house.look.cloth[i % 3])
			t.chore = "washing"
			_drop_in(t, basket.position + UP * 0.1, 0.0)
			t.rest(true)
			t.visible = false
			items.append(t)
			chores.washing.all += 1
		chores.washing.all += 1
	# closed cupboards: broom, keys, bits and pieces
	var tall: Array = closets.filter(func(c): return c.size.y > 1.5)
	if chores.has("sweep"):
		if tall.is_empty() or closets.size() < 2:
			chores.erase("sweep")
		else:
			broom_closet = tall[r.randi() % tall.size()]
			broom_closet.holds = "broom"
			broom = Goods.broom(self, r)
			broom.chore = "sweep"
			_drop_in(broom, broom_closet.position + broom_closet.basis * Vector3(0.24, 0.09, -0.06), broom_closet.rotation.y)
			broom.rest(true)
			broom.visible = false
			items.append(broom)
			chores.sweep.all += 1
			var tones := [Color("#ff5a5a"), Color("#ffd24a"), Color("#4ac0ff"), Color("#6ee07a"), Color("#ff8ad0"), Color("#ffffff")]
			for i in 1 + roundi(Yard.hard * 2.0):
				var s := _spot_for(r, ["living", "dining", "kitchen", "hall", "kid"], 0.0, taken)
				if s.is_empty():
					break
				var n := Things.Mess.new()
				n.game = self
				n.build(0.55, tones, r.randi())
				n.position = s.at - UP * 0.016
				n.room = s.room
				n.stand = s.stand
				add_child(n)
				messes.append(n)
				chores.sweep.all += 1
				Yard.thing(n, "confetti", {"use": true, "size": Vector3(1.0, 0.1, 1.0)})
				n.set_meta("entry", Yard.things[-1])
	var rest: Array = closets.filter(func(c): return c != broom_closet and _reach(house.rooms[c.room], c.stand))
	if rest.is_empty():
		rest = closets
	key_closet = rest[r.randi() % rest.size()]
	keys = Goods.keys(self)
	_drop_in(keys, key_closet.position + UP * 0.3, 0.0)
	keys.rest(true)
	keys.visible = false
	items.append(keys)
	hint = [house.rooms[key_closet.room].use]
	if Yard.hard > 0.35:
		var other: Array = closets.filter(func(c): return house.rooms[c.room].use not in hint)
		if other:
			hint.append(house.rooms[other[r.randi() % other.size()].room].use)
			if r.randf() < 0.5:
				hint.reverse()


func _party(r: RandomNumberGenerator) -> void:
	var taken := items.map(func(t): return t.position)
	var clear := func(s: Dictionary) -> bool:  # not in front of something one has to use
		var p := Vector2(s.at.x, s.at.z)
		return house.rooms[s.room].get("keep", []).all(func(q): return not q.grow(0.25).has_point(p)) and house.rooms[s.room].doors.all(func(d): return d.at.distance_to(p) > 1.25)
	for i in 3 + r.randi() % 3:
		var s := _spot_for(r, ["living", "kid", "dining", "hall"], 0.0, taken)
		if s and clear.call(s):
			var b := Goods.balloon(self, r)
			_drop_in(b, s.at + UP * 0.25, r.randf() * TAU)
			boxes.append(b)
	for i in 2 + r.randi() % 3:
		var s := _spot_for(r, ["living", "kid", "bedroom", "dining", "office"], 0.0, taken)
		if s and clear.call(s):
			var b := Goods.present(r, house.look)
			_drop_in(b, s.at, r.randf() * TAU)
			boxes.append(b)
			if r.randf() < 0.4:
				var top := Goods.present(r, house.look)
				_drop_in(top, s.at + UP * (b.get_meta("size").y + 0.004), b.rotation.y + r.randf_range(-0.4, 0.4))
				boxes.append(top)
	# a ball and a bone: good for keeping the dog busy
	var s := _spot_for(r, ["living", "hall", "kitchen"], 0.0, taken)
	if s:
		_item(Goods.model(self, "bone", "dog bone", "halloween_bits/bone_a", 0.24, 0.3), "", s.at, r.randf() * TAU)
	# spilt juice
	for i in roundi(lerpf(0.6, 3.2, Yard.hard)):
		s = _spot_for(r, ["living", "kitchen", "hall", "dining", "bath"], 0.0, taken)
		if s:
			puddles.append([s.at, r.randf_range(0.38, 0.55)])
			_puddle(s.at, puddles[-1][1], [Color("#e0762a"), Color("#c23a4a"), Color("#7fae3a")][r.randi() % 3], r)


func _puddle(at: Vector3, wide: float, c: Color, r: RandomNumberGenerator) -> void:
	var a0 := r.randf() * TAU
	if not Build.seen:
		return
	var m := StandardMaterial3D.new()
	m.albedo_color = Color(c, 0.72)
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.roughness = 0.04
	m.metallic_specular = 0.9
	m.vertex_color_use_as_albedo = false
	var b := Build.new()
	var mid := at - UP * 0.01
	var last := Vector3.ZERO
	for i in 29:
		var a := i * TAU / 28.0
		var far := wide * (0.82 + 0.13 * sin(a * 3.0 + a0) + 0.09 * sin(a * 5.0 - a0 * 2.0))
		var p := mid + Vector3(cos(a), 0, sin(a)) * far
		if i:
			b.quad(m, mid, mid, p, last)
			b.quad(m, mid, p, last, mid)
		last = p
	var n := b.pour(self)
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func wet_at(p: Vector3) -> bool:
	for q in puddles:
		if absf(q[0].x - p.x) < q[1] and absf(q[0].z - p.z) < q[1] and absf(q[0].y - p.y) < 0.5:
			return true
	return false


func _folk(r: RandomNumberGenerator, _baby: bool) -> void:
	var fd: Vector2 = house.front.dir  # the owner waits near the front door, where nobody has to squeeze past
	var at: Vector2 = house.front.at - fd * 0.7
	var hall: Dictionary = house.rooms[0]
	var some := []
	for y in int(hall.box.size.y / 0.2):
		for x in int(hall.box.size.x / 0.2):
			var p: Vector2 = hall.box.position + Vector2(x + 0.5, y + 0.5) * 0.2
			if not furn.is_free(0, p):
				continue
			var w := p.distance_to(at) + r.randf() * 0.2
			for d in hall.doors:
				w += 6.0 * maxf(0.0, (1.2 if d != house.front else 0.75) - furn.door_in(hall, d).distance_to(p))
			w += 6.0 * maxf(0.0, 1.1 - dock.stand.distance_to(p))
			for t in items:  # nobody stands on a thing that is looked for
				if t.position.y < 1.0:
					w += 40.0 * maxf(0.0, 0.62 - Vector2(t.position.x, t.position.z).distance_to(p))
			if house.stair:
				w += 6.0 * maxf(0.0, 1.2 - Vector2(house.stair.foot.x, house.stair.foot.z).distance_to(p))
			some.append([w, p])
	some.sort_custom(func(a, b): return a[0] < b[0])
	var best: Vector2 = some[0][1] if some else at
	for e in some.slice(0, 60):
		furn._fill(0, Rect2(e[1] - Vector2(0.42, 0.42), Vector2(0.84, 0.84)), true)
		var fine := furn.open_ways(hall)
		furn._redo(hall)
		if fine:
			best = e[1]
			break
	owner_ = Folk.Person.new(self, Style.pick(Style.OWNERS, r), 1.75, "Owner")
	owner_.stays = true
	_folk_in(owner_, Vector3(best.x, 0, best.y), "owner")
	owner_.turn = Furnish.yaw_of(-fd)
	owner_.rotation.y = owner_.turn
	furn._fill(0, Rect2(best - Vector2(0.42, 0.42), Vector2(0.84, 0.84)), true)
	child = Folk.Person.new(self, "child/boy_jogging_a12db611", 1.18, "Child")
	child.fast = lerpf(1.3, 1.9, Yard.hard)
	_folk_in(child, somewhere_from(r), "child")
	for i in (0 if Yard.hard < 0.25 else 1 if Yard.hard < 0.7 else 2):
		var p := Folk.Person.new(self, Style.FOLK[(r.randi() % 2) * 2 + i], 1.68, ["Aunt", "Uncle", "Aunt", "Uncle"][i])
		_folk_in(p, somewhere_from(r), "guest")
	for p in people:
		p.wait = r.randf_range(1.0, 7.0)
	dog = Folk.Dog.new(self, Style.pick(Style.DOGS, r))
	_folk_in(dog, somewhere_from(r), "dog", true)
	gulper = Folk.Gulper.new(self)
	gulper.dress([Color("#3f8f6a"), Color("#a8483c"), Color("#4a5fa8"), Color("#c98a2e")][r.randi() % 4])
	var far := places.filter(func(p): return p.floor == 0 and p.at.distance_to(robot.position) > 2.5)
	_folk_in(gulper, (far if far else places)[r.randi() % (far if far else places).size()].at, "Gulper", true)


func somewhere_from(r: RandomNumberGenerator) -> Vector3:
	for i in 20:
		var p: Vector3 = places[r.randi() % places.size()].at
		if p.distance_to(robot.position) > 2.0 and people.all(func(o): return o.position.distance_to(p) > 1.0):
			return p
	return places[0].at


func _folk_in(n: Node3D, at: Vector3, kind: String, beast := false) -> void:
	n.position = at
	add_child(n)
	uses.append(n)
	if not beast:
		people.append(n)
	Yard.thing(n, kind, {"hurts": kind == "Gulper", "use": true, "size": Vector3(0.5, 0.6, 0.8) if beast else Vector3(0.5, 1.7, 0.5)})


# ---- what goes on ---------------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	clock += d
	_tick += 1
	words_left -= d
	if words_left <= 0.0:
		words = ""
	banner_left -= d
	if stage == "end":  # a last look at the happy owner
		var way: Vector3 = owner_.global_position - robot.global_position
		robot.view = lerp_angle(robot.view, atan2(-way.x, -way.z), 1.0 - exp(-4.0 * d))
		robot.tilt = lerpf(robot.tilt, 0.02, 1.0 - exp(-4.0 * d))
		return
	# doors give way to whoever walks
	var p := robot.global_position
	for n in doors:
		var o: Vector3 = n.hinge - p
		if absf(o.x) < 1.3 and absf(o.z) < 1.3:
			n.meet(p, 0.27, d, true)
		if _tick % 3 == n.get_index() % 3:
			for w in people:
				o = n.hinge - w.global_position
				if absf(o.x) < 1.2 and absf(o.z) < 1.2:
					n.meet(w.global_position, 0.26, 3.0 * d)
			for w in [dog, gulper]:
				o = n.hinge - w.global_position
				if absf(o.x) < 1.2 and absf(o.z) < 1.2:
					n.meet(w.global_position, 0.24, 3.0 * d)
		n.step(d)
	for n in fixtures:
		if n.moving or n == dishwasher or n == washer or n == cot:
			n.step(d)
	robot.loading = absf(p.y) < 0.4 and Vector2(p.x - dock.stand.x, p.z - dock.stand.y).length() < 0.42
	if _tick % 10 == 0:
		_every_so_often()
	if cot:
		_baby(d)
	for t in items:  # thrown and fallen things
		if t.fast > 0.0:
			_flying(t, d)
	Yard.spots["me"].pos = robot.global_position - Vector3(0, 0.6, 0)


func _every_so_often() -> void:
	if robot.loading and robot.battery < 0.3:
		_once["was low"] = 1e9
	if robot.battery > 0.95 and _once.has("was low"):
		_once.erase("was low")
		Yard.did("in time")
	if robot.battery < 0.25 and not _once.has("low said") and not robot.loading:
		_once["low said"] = clock + 25.0
		speak("Battery", "Battery low! Back to the charging station!", 2.5)
	if _once.get("low said", 1e9) < clock:
		_once.erase("low said")
	_basket_there()
	if stage == "list" and chores.values().all(func(c): return c.ready):
		stage = "owner"
		plan.stale = true
		speak("Owner", "Well done! Come to the front door, please. I need your help!", 5.0)
		_say_banner("The list is done!", "Go to the owner at the front door", 3.0)
	if house.stair:  # what falls on the stairs tumbles down
		for t in items + boxes:
			if not t.freeze and t.global_position.y > 0.1 and t.global_position.y < House.HIGH - 0.1 and t.linear_velocity.length() < 0.25 and house.stair.rect.grow(0.05).has_point(Vector2(t.global_position.x, t.global_position.z)):
				t.sleeping = false
				t.linear_velocity = -house.stair.way * 1.3 + UP * 1.4
	if _tick % 60 == 0:
		_roll_out()
		plan.follow()
	if dog and dog.global_position.y < -5.0:
		dog.global_position = places[0].at


func _basket_there() -> void:
	if basket and basket.held == "" and not _once.has("basket out") and basket.global_position.distance_to(line.global_position) < 2.8 and _load() > 0:
		_once["basket out"] = 1e9
		step_done("washing", "carried the wet washing into the garden")


## What was kicked or carried under a sofa or behind a cupboard rolls out again, so that nothing is lost for good.
func _roll_out() -> void:
	for t in items:
		if t.held != "" or t.home or t.by_dog or t.freeze or not t.visible or t.linear_velocity.length() > 0.3 or t.global_position.y - ground(t.global_position) > 0.4:
			continue
		var p := Vector2(t.global_position.x, t.global_position.z)
		var fl := storey(t.global_position)
		var at := furn.near(fl, p, 1.8, house.room_at(t.global_position))
		if at == Vector2.INF:
			at = furn.near(fl, p, 2.5)
		if at == Vector2.INF:
			continue
		var way := at - p
		var eye := Vector3(at.x, fl * House.HIGH + 1.35, at.y)
		var q := PhysicsRayQueryParameters3D.create(eye, t.middle(), 128)
		if way.length() < 0.8 and get_world_3d().direct_space_state.intersect_ray(q).is_empty():
			t.lost = 0
			continue
		t.lost += 1
		t.sleeping = false
		if t.lost > 3:
			t.global_position = Vector3(at.x, fl * House.HIGH + 0.25, at.y)
			t.linear_velocity = Vector3.ZERO
			t.lost = 0
		else:
			way = way.normalized() * (1.2 + 0.8 * t.lost)
			t.linear_velocity = Vector3(way.x, 1.5, way.y)
			t.angular_velocity = Vector3(way.y, 0, -way.x) * 3.0


## A thing that was thrown, dropped or knocked away: it breaks when it hits hard.
func _flying(t: Things.Item, d: float) -> void:
	var v := t.linear_velocity.length()
	t.clock += d
	if t.freeze:
		t.fast = 0.0
		return
	if v < t.fast * 0.62 and t.fast > 2.6 and t.clock > 0.06:
		noise(t.global_position, 0.18 if not t.fragile else 0.45, "something fell")
		if t.fragile and t.fast > 3.4:
			_break(t)
			return
	t.fast = maxf(v, 0.0) if t.clock < 3.0 else 0.0
	if v > 2.5 and gulper.mood in ["wind", "hunt", "suck"] and t.global_position.distance_to(gulper.global_position + UP * 0.3) < 0.55:
		gulper.hurt_by(t)
		t.linear_velocity *= -0.4
	if t.clock > 0.5 and v < 0.15:
		t.fast = 0.0


func _break(t: Things.Item) -> void:
	t.fast = 0.0
	t.fragile = false
	t.kind = "scrap"
	t.label = "broken " + t.label
	t.size = Vector3(0.24, 0.05, 0.24)
	Goods.shards(t)
	Look.burst("chips", t.global_position + UP * 0.05)
	Yard.did("break")
	speak("Owner", "Oh no, my good dishes! Put the pieces into the green bin.", 2.5)
	trust(-lerpf(0.14, 0.26, Yard.hard), "broke a dish")
	plan.stale = true


func _baby(d: float) -> void:
	if cot.awake:
		_baby_pay -= d
		if _baby_pay <= 0.0:
			_baby_pay = 5.0
			trust(-lerpf(0.05, 0.075, Yard.hard), "the baby is crying")
	else:
		cot.sleep = minf(1.0, cot.sleep + 0.03 * d)


func noise(at: Vector3, loud: float, _why: String) -> void:
	if cot == null or cot.awake or stage == "end":
		return
	if stage == "gulper":
		loud *= 0.35  # the fight is loud enough without the baby
	var o: Vector3 = cot.global_position - at
	var far := Vector3(o.x, 2.2 * o.y, o.z).length()
	cot.sleep -= loud * lerpf(0.35, 0.8, Yard.hard) * clampf(1.15 - far / 10.0, 0.0, 1.0)
	if cot.sleep <= 0.0:
		cot.sleep = 0.0
		cot.awake = true
		cot.rocks = 0
		_baby_pay = 4.0
		speak("Baby", "Waaah! Waaaah!", 2.5)
		plan.stale = true


func rocked(c) -> void:
	noise(c.global_position, 0.0, "")
	if c.awake and c.rocks >= 3:
		c.awake = false
		c.sleep = 1.0
		speak("Baby", "Zzz ...", 1.5)
		Yard.did("helped")
		Yard.treat("the baby sleeps again")
		plan.stale = true
	elif not c.awake:
		c.sleep = minf(1.0, c.sleep + 0.3)


func trust(by: float, why: String) -> void:
	if stage == "end" or by >= 0.0:
		return
	Look.edge()
	if robot.mode == "off":
		return
	Yard.hurt(-by, why)
	if Yard.health <= 0.001:
		lose(0.0, why)


func lose(_share: float, why: String) -> void:
	if stage == "end":
		return
	Yard.died(why)
	chances -= 1
	for side in ["left", "right"]:
		robot.let_go(side, Vector3.ZERO)
	Look.flash(Color("#101820"), 0.9, 0.7)
	if chances <= 0:
		stage = "end"
		robot.mode = "off"
		_say_banner("SENT BACK TO THE SHOP", why, 9.0)
		Yard.over(false, why)
		return
	robot.global_position = Vector3(dock.stand.x, 0.02, dock.stand.y)
	robot.velocity = Vector3.ZERO
	robot.view = Furnish.yaw_of(dock_dir)
	robot.battery = 1.0
	robot.stun = 0.0
	robot.safe = 2.5
	Yard.did("checkpoint")
	if gulper.angry and gulper.hp > 0:
		gulper.mood = "hunt"
		gulper.left = 3.0
		var far := places.filter(func(p): return p.floor == 0 and p.at.distance_to(robot.global_position) > 4.0)
		if far:
			gulper.global_position = far[Yard.r.randi() % far.size()].at
	_say_banner("Back at the charger", "%s. %d %s left" % [why.capitalize() if why.length() < 26 else "Trust is gone", chances, "chance" if chances == 1 else "chances"], 3.5)
	plan.stale = true


# ---- what the hands and x do --------------------------------------------------------------------------------------------------
func once(what: String) -> void:
	if _once.get(what, -1.0) < clock:
		_once[what] = clock + 1.0
		Yard.did(what)


func left(chore: String) -> int:  # "dish": how many dishes are not in their place yet
	var c: String = {"dish": "dishes"}.get(chore, chore)
	var n := 0
	for t in items:
		if t.chore == c and not t.home:
			n += 1
	return n


func _load() -> int:
	var n := 0
	for t in items:
		if t.kind == "garment" and t.held == "" and not t.home and not t.visible:
			n += 1
	return n


func loose_near(p: Vector3, far := 1.2) -> Array:
	return items.filter(func(t): return t.held == "" and absf(t.global_position.x - p.x) < far and absf(t.global_position.z - p.z) < far and absf(t.global_position.y - p.y) < 2.0 and t.free_to_take())


func instead(t: Things.Item) -> Things.Item:  # out of the basket at the line comes one wet thing
	if t.kind == "basket" and _once.has("basket out") and _load() > 0:
		for i in items:
			if i.kind == "garment" and i.held == "" and not i.home and not i.visible:
				i.visible = true
				if _load() == 0 and Build.seen:
					t.look.get_node("Load").visible = false
				return i
	return t


func washing_out(w) -> void:
	_once["washing in basket"] = 1e9
	if Build.seen:
		basket.look.get_node("Load").visible = true
	basket.mass = 6.0
	Yard.did("wash")
	speak("", "The wet washing is in the basket. Carry it with both hands to the line in the garden!", 3.5)
	Look.burst("splash", w.point(), {"size": 0.5})
	plan.stale = true


func taken(t: Things.Item) -> void:
	Yard.did("take")
	plan.stale = true
	if t.kind == "keys" and stage == "search":
		found_keys()
	if t.kind == "broom" and not t.paid:
		t.paid = true
		step_done("sweep", "found the broom")


func put_in(t: Things.Item, place: Node3D) -> void:
	Yard.did("carry")
	plan.stale = true
	if not t.home:
		return
	Yard.forget(t)
	Look.burst("shine", place.point(), {"size": 0.6})
	noise(place.global_position, 0.06, "")
	if t.kind in ["book", "paper", "bottle", "scrap", "toy"]:
		Yard.did("sort")
	if not t.paid:
		t.paid = true
		step_done(t.chore, "%s: %s" % [place.label, t.label])


func let_down(t: Things.Item) -> void:
	if t.kind == "basket":
		_basket_there()
	once("put down")
	plan.stale = true


func fell(t: Things.Item) -> void:
	t.fast = 0.5
	t.clock = 0.0
	plan.stale = true


func thrown(t: Things.Item) -> void:
	once("throw")
	t.fast = 7.0
	t.clock = 0.0
	plan.stale = true
	if dog:
		dog.see_thrown(t)


func kicked(t: Things.Item, v: float) -> void:
	if t.fragile and v > 2.0:
		t.fast = v * 1.4
		t.clock = 0.0


func stolen(t: Things.Item) -> void:
	t.home = false
	t.at_home = null
	speak("", "The dog took a toy out of the box! Shut the lid.", 2.5)
	Yard.thing(t, t.label, {"good": true, "use": true, "size": t.size})
	plan.stale = true


func nest(t: Node3D, to: Node3D, at: Transform3D) -> void:
	t.reparent(to, false)
	t.transform = at


func wrong_bin(t: Things.Item, b) -> void:
	var out: Vector2 = b.stand
	t.rest(false)
	t.global_position = b.global_position + UP * 0.6 + (Vector3(out.x, 0, out.y) - Vector3(b.global_position.x, 0, b.global_position.z)) * 0.5
	t.linear_velocity = UP * 1.5
	speak("Owner", "Not there! Blue is for paper, yellow for bottles, green for food.", 3.0)
	trust(-lerpf(0.08, 0.16, Yard.hard), "wrong bin")
	plan.stale = true


func searched(c) -> void:
	noise(c.global_position, 0.1, "a cupboard")
	if c.holds == "broom" and not broom.visible:
		broom.visible = true
		broom.rest(false)
		broom.freeze = true
		Yard.thing(broom, "broom", {"good": true, "use": true, "size": broom.size})
		Yard.did("find hidden")
		speak("", "A broom!", 1.5)
	if c == key_closet and stage == "search":
		_show_keys()
	elif stage == "search":
		speak("", ["No keys here.", "Nothing but socks.", "Empty.", "Not here."][Yard.r.randi() % 4], 1.4)
	plan.stale = true


func _show_keys() -> void:
	keys.visible = true
	keys.rest(false)
	var out: Vector3 = key_closet.basis * Vector3(0.1, 0, -0.62)
	keys.global_position = key_closet.global_position + out + UP * 0.5
	keys.linear_velocity = key_closet.basis * Vector3(0, 0.5, -0.4)
	keys.sleeping = false
	Yard.thing(keys, "keys", {"good": true, "use": true, "size": Vector3(0.2, 0.1, 0.2)})
	Yard.did("find hidden")
	Look.burst("magic", keys.global_position)
	speak("", "The keys! Take them.", 2.0)


func happened(what: String, f) -> void:
	plan.stale = true
	match what:
		"open", "close":
			once("open")
			noise(f.global_position, 0.08, "")
			if what == "close" and f == toybox and chores.has("toys") and not chores.toys.ready and left("toys") == 0:
				step_done("toys", "shut the toy box")
		"open drawer":
			once("open drawer")
		"start dishwasher":
			Yard.did("wash")
			once("turn knob")
			step_done("dishes", "started the dishwasher")
		"blanket":
			Yard.did("fold")
			step_done("bed", "pulled the blanket straight")
		"washing done":
			speak("", "Beep! The washing machine is done.", 2.5)


func stroke(r) -> void:  # one swing of the broom
	var tip: Vector3 = r.global_position + r.forward() * 0.75
	noise(tip, 0.05, "")
	for m in messes:
		if m.left > 0 and Vector2(m.global_position.x - tip.x, m.global_position.z - tip.z).length() < 0.85 and absf(m.global_position.y - r.global_position.y) < 0.6:
			m.swept(r.forward())
			Yard.did("sweep")
			if not _once.has("came back"):
				_once["came back"] = 1e9
				Yard.did("come back with it")
			if m.left <= 0:
				step_done("sweep", "swept up the confetti")
				plan.stale = true
			return
	for b in boxes:
		if is_instance_valid(b) and b.global_position.distance_to(tip) < 0.8:
			b.sleeping = false
			b.apply_central_impulse((r.forward() + UP * 0.3) * b.mass * 3.0)
	if gulper.mood in ["hunt", "wind", "suck"] and gulper.global_position.distance_to(tip) < 0.8:
		Yard.did("hit")
		gulper.shake_ = 1.0


func suck(who, d: float) -> void:
	for t in items:
		if t.free_to_take() and not t.freeze:
			var o: Vector3 = who.global_position - t.global_position
			if o.length() < 3.5 and absf(o.y) < 0.6:
				t.sleeping = false
				t.apply_central_force(o.normalized() * t.mass * 9.0)
	for b in boxes:
		if is_instance_valid(b):
			var o: Vector3 = who.global_position - b.global_position
			if o.length() < 3.5 and absf(o.y) < 0.9:
				b.sleeping = false
				b.apply_central_force(o.normalized() * b.mass * 7.0)


# ---- the way to the end --------------------------------------------------------------------------------------------------------
func step_done(chore: String, why: String) -> void:
	if not chores.has(chore):
		return
	var c: Dictionary = chores[chore]
	if c.ready:
		return
	if c.done == 0:
		Yard.did("choose the way")
	c.done += 1
	Yard.gain(SHARE.list / chores.size() / c.all, why)
	if c.done >= c.all:
		c.ready = true
		var more: float = minf(1.0 - Yard.health, lerpf(0.3, 0.2, Yard.hard))  # a finished line wins trust back
		if more > 0.01:
			Yard.heal(more, "the owner trusts you more")
		_say_banner(NOTE[chore] + ": done!", "The owner trusts you more" if more > 0.01 else "", 2.0)
		if robot and Build.seen:
			Look.burst("confetti", robot.eye() + robot.forward() * 1.6, {"size": 0.7})
	plan.stale = true


func talk_hint(p) -> String:
	if p == owner_:
		return "Talk to the owner" if stage in ["owner", "list", "search"] else "Give the keys" if stage == "home" and _has("keys") else ""
	return "Talk" if stage == "search" and p == child else ""


func _has(kind: String) -> bool:
	return robot.left != null and robot.left.kind == kind or robot.right != null and robot.right.kind == kind


func talk(p) -> void:
	var where: String = " or the ".join(hint.map(func(u): return ROOM[u]))
	if p == owner_:
		match stage:
			"owner":
				stage = "search"
				Yard.did("talk")
				Yard.gain(SHARE.talk, "the owner asks for the lost keys")
				speak("Owner", "I must go, but my keys are gone! Look in cupboards and drawers. Maybe the %s?" % where, 6.0)
				plan.stale = true
				if key_closet.open:
					key_closet.turn_to(false)
				for c in closets:
					c.searched = false
			"list":
				speak("Owner", "First everything on the list, please!", 2.0)
			"search":
				speak("Owner", "The keys? Try the %s." % where, 3.0)
			"home":
				for side in ["left", "right"]:
					var t = robot.get(side)
					if t and t.kind == "keys":
						robot._empty(t)
						hand_over(p, t, robot)
						return
	elif p == child:
		Yard.did("talk")
		speak("Child", "I hid them in the %s! Hihi!" % ROOM[house.rooms[key_closet.room].use], 4.0)
		hint = [house.rooms[key_closet.room].use]
		plan.stale = true


func wants_from_hand(p, t) -> bool:
	return p == owner_ and t.kind == "keys" and stage in ["home", "gulper"]


func hand_over(p, t, _robot) -> bool:
	if stage == "gulper":
		speak("Owner", "Aah! Stop that mad vacuum cleaner first!", 2.5)
		robot.say("Gulper first!")
		return false
	if stage != "home":
		return false
	t.home = true
	nest(t, p, Transform3D(Basis(), Vector3(0.28, 0.9, -0.3)))
	Yard.did("come back with it")
	Yard.did("serve")
	Yard.gain(SHARE.home, "brought the keys to the owner")
	stage = "end"
	robot.mode = "off"
	p.play("cheer")
	speak("Owner", "My keys! You are the best robot in the world!", 9.0)
	_say_banner("ALL TIDY!", "The owner is happy", 9.0)
	Look.burst("confetti", p.global_position + UP * 1.6)
	Yard.over(true, "the keys are back")
	return true


func found_keys() -> void:
	stage = "gulper"
	Yard.gain(SHARE.keys, "found the lost keys")
	gulper.wake()
	speak("", "GULPER wakes up: it wants the shiny keys! Step aside when it charges.", 4.5)
	_say_banner("GULPER!", "Make it crash into a wall, then press its red button", 3.5)
	Look.shake(0.3)
	plan.stale = true


func bitten(g) -> void:  # it swallows the keys when it can
	plan.stale = true
	if keys.free_to_take() and keys.global_position.distance_to(g.global_position) < 2.5:
		keys.rest(true)
		keys.visible = false
		keys.held = "gulper"
		speak("", "Gulper has swallowed the keys!", 2.5)


func gulper_hit(g) -> void:
	Yard.gain(SHARE.gulper / g.most, "hit Gulper's red button")
	noise(g.global_position, 0.3, "")
	plan.stale = true
	if g.hp > 0:
		speak("", "Good! %d more." % g.hp, 1.5)
		return
	stage = "home"
	if keys.held == "gulper":
		keys.held = ""
		keys.visible = true
		keys.rest(false)
		keys.global_position = g.global_position + UP * 0.75
		keys.linear_velocity = g.aim * -1.2 + UP * 2.5
		keys.sleeping = false
		Look.burst("magic", keys.global_position)
	_say_banner("Gulper is switched off!", "Bring the keys to the owner at the front door", 4.0)


# ---- words -------------------------------------------------------------------------------------------------------------------------
func speak(who: String, what: String, secs: float) -> void:
	speaker = who
	words = what
	words_left = secs


func _say_banner(a: String, b: String, secs: float) -> void:
	banner = a
	banner2 = b
	banner_left = secs


func note_title() -> String:
	return "TO DO" if stage == "list" else "THE KEYS"


func note() -> Array:
	var out := []
	if stage == "list":
		for k in chores:
			var c: Dictionary = chores[k]
			out.append([NOTE[k], 2 if c.ready else 0, "" if c.ready else "%d/%d" % [c.done, c.all]])
		out.append(["Find the lost keys", 0, ""])
		return out
	out.append(["The list", 2, ""])
	out.append(["Ask the owner", 0 if stage == "owner" else 2, ""])
	out.append(["Find the lost keys", 0 if stage in ["owner", "search"] else 2, ""])
	if stage in ["gulper", "home", "end"]:
		out.append(["Switch Gulper off", 0 if stage == "gulper" else 2, ""])
	out.append(["Keys to the owner", 2 if stage == "end" else 0, ""])
	return out


func goal_text() -> String:
	if robot.battery < 0.25 and not robot.loading:
		return "Battery low: charging station!"
	if robot.loading and robot.battery < 0.98:
		return "Charging ..."
	if cot and cot.awake:
		return "The baby cries: rock the cot!"
	match stage:
		"list":
			for side in ["right", "left"]:
				var t = robot.get(side)
				if t:
					match t.kind:
						"dish": return "Dirty dishes: into the dishwasher"
						"toy": return "Toys: into the toy box"
						"paper": return "Paper: into the blue bin"
						"bottle": return "Bottles and cans: yellow bin"
						"scrap": return "Food and pieces: green bin"
						"book": return "Books: shelf, row of their colour"
						"pillow": return "Pillow: back on the bed"
						"garment": return "Wet washing: onto the line"
						"basket": return "Basket: to the line in the garden" if _once.has("washing in basket") else "The basket belongs to the washing"
						"broom": return "Broom: sweep up the confetti"
			return "Do everything on the list"
		"owner":
			return "Talk to the owner at the front door"
		"search":
			return "Keys: look in the " + " or the ".join(hint.map(func(u): return ROOM[u]))
		"gulper":
			return "Now! Press the red button!" if gulper.mood == "dizzy" else "Let Gulper crash into a wall"
		"home":
			return "Bring the keys to the owner at the front door"
	return ""


func hand_text(side: String) -> String:
	var t = robot.get(side)
	if t == null:
		if robot.grab:
			return ("Both hands: " if robot.grab.heavy and not _once.has("basket out") else "Take ") + robot.grab.label
		return ""
	if robot.place and robot.place.takes(t):
		return "%s: into %s" % [t.label.capitalize(), robot.place.label] if robot.place.kind != "person" else "Give " + t.label
	return t.label.capitalize() + (": set down" if robot.down_at != Vector3.INF else "")


func strike_text() -> String:
	for side in ["right", "left"]:
		var t = robot.get(side)
		if t:
			return "Sweep" if t.kind == "broom" else "hold: throw" if robot.pull <= 0.0 else "let go!"
	return ""


func puff(at: Vector3, size: float, wet := false) -> void:
	Look.burst("splash" if wet else "dust", at + UP * 0.05, {"size": size * 0.6})


# ---- the ways ----------------------------------------------------------------------------------------------------------------------
func storey(p: Vector3) -> int:
	if house.floors < 2:
		return 0
	if p.y > House.HIGH * 0.5 and house.stair.rect.grow(0.3).has_point(Vector2(p.x, p.z)):  # on the stairs: beyond the middle
		return 1
	return 1 if p.y > House.HIGH - 0.35 else 0  # a washing line or a high shelf is not upstairs


func ground(p: Vector3) -> float:
	if house.stair and p.y > -0.5 and house.stair.rect.has_point(Vector2(p.x, p.z)):
		var k: float = (p - house.stair.foot).dot(house.stair.way) / house.stair.long
		return clampf(k, 0.0, 1.0) * House.HIGH
	return storey(p) * House.HIGH


func free_floor(p: Vector3) -> bool:
	return furn.is_free(storey(p), Vector2(p.x, p.z))


func furn_free(a: Vector3, b: Vector3) -> Vector3:
	var last := a
	for i in range(1, 11):
		var p := a.lerp(b, i / 10.0)
		if not free_floor(p):
			break
		last = p
	return last


func sight(a: Vector3, b: Vector3) -> bool:
	var q := PhysicsRayQueryParameters3D.create(a + UP * 0.35, b + UP * 0.35, 1)
	return get_world_3d().direct_space_state.intersect_ray(q).is_empty()


func before(f) -> Vector3:
	return Vector3(f.stand.x, f.global_position.y, f.stand.y)


func corner_near(p: Vector3) -> Vector3:  # a free place nearby where it is in nobody's way
	var best := p
	var most := -1e9
	for e in places:
		if e.floor != storey(p):
			continue
		var at := Vector2(e.at.x, e.at.z)
		var door := 1.3
		for d in house.rooms[e.room].doors:
			door = minf(door, d.at.distance_to(at))
		if house.stair:
			for q: Vector3 in [house.stair.foot, house.stair.head]:
				door = minf(door, Vector2(q.x, q.z).distance_to(at))
		for f in uses:
			if "stand" in f and f.room == e.room:
				door = minf(door, 0.5 + 0.6 * f.stand.distance_to(at))
		var w: float = 6.0 * door - 0.5 * e.at.distance_to(p) + 1.5 * minf(1.5, owner_.global_position.distance_to(e.at))
		if house.rooms[e.room].use in ["hall", "landing"]:
			w -= 3.0
		if w > most:
			most = w
			best = e.at
	return best


func stair_foot(off: float) -> Vector3:
	return house.stair.foot - house.stair.way * off


## The way from a to b, also over the stairs. Empty if there is none.
func route(a: Vector3, b: Vector3) -> PackedVector3Array:
	var out := PackedVector3Array()
	var fa := storey(a)
	var fb := storey(b)
	var p := Vector2(a.x, a.z)
	if house.stair:
		var s: Dictionary = house.stair
		var foot: Vector3 = s.foot - s.way * 0.32
		var head: Vector3 = s.head + s.way * 0.32
		var on: bool = s.rect.has_point(p) and a.y > 0.1 and a.y < House.HIGH - 0.1
		if on:
			var e := foot if fb == 0 else head
			out.append(e)
			p = Vector2(e.x, e.z)
		elif fa != fb:
			var e := foot if fa == 0 else head
			if not _walk(fa, p, Vector2(e.x, e.z), out):
				return PackedVector3Array()
			var o := head if fa == 0 else foot
			out.append(s.foot + s.way * 0.05 if fa == 0 else s.head - s.way * 0.05)
			out.append(o)
			p = Vector2(o.x, o.z)
	if not _walk(fb, p, Vector2(b.x, b.z), out):
		return PackedVector3Array()
	return out


func _walk(f: int, a: Vector2, b: Vector2, out: PackedVector3Array) -> bool:
	var w := furn.walk(f, a, b)
	if w.is_empty():
		return false
	var y := f * House.HIGH
	var i := 0
	while i < w.size() - 1:  # as straight as it goes
		var j := mini(w.size() - 1, i + 12)
		while j > i + 1 and not furn.straight(f, w[i], w[j]):
			j -= maxi(1, (j - i) / 3)
		i = maxi(j, i + 1)
		out.append(Vector3(w[i].x, y, w[i].y))
	if w.size() == 1:
		out.append(Vector3(w[0].x, y, w[0].y))
	return true


func long(a: Vector3, b: Vector3) -> float:
	var w := route(a, b)
	if w.is_empty():
		return a.distance_to(b) * 1.5
	var s := 0.0
	var p := a
	for q in w:
		s += Vector2(Vector2(q.x - p.x, q.z - p.z).length(), 1.5 * (q.y - p.y)).length()
		p = q
	return s


func wants() -> Array:
	return plan.wants()
