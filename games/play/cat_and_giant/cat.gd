extends CharacterBody3D
## The cat. Sleeps in her basket, hears, looks, stalks, strikes, leaps, loses interest, eats what smells good, hates water.
## Everything she does is announced: a pose and a red place on the ground, long enough to step aside.

const Marks := preload("res://kit/marks.gd")
const K := 1.55  # her size

var game: Node3D
var house: RefCounted
var hero: CharacterBody3D
var look: Node3D  # only when somebody looks
var mode := "sleep"  # sleep wake look roam hunt swipe crouch leap land watch search eat wet home come
var time := 0.0
var yaw := 0.0
var pace := 0.0  # how fast she goes now
var heard := 0.0  # noise that has reached her, 1 wakes her
var home := Vector3.ZERO
var home_yaw := 0.0
var goal := Vector3.ZERO
var aim := Vector3.ZERO  # where the paw or the leap goes
var from := Vector3.ZERO
var lost := 0.0  # seconds since she saw you
var last_seen := Vector3.ZERO
var bored := 0.0
var nibble: Node3D
var sign_: Node3D
var stops := []
var final := 0  # 0: not yet, 1..3 which of the three tricks
var chases := 0
var rest := 0.0  # seconds until she may strike again
var hits := 0
var nap := 0.0  # seconds she still sleeps when nobody wakes her
var hungry := false  # then she first looks where you are
var itch := 0.0
var _after := Vector3.INF  # what she goes to, how near she has come to it, and for how long she has not come any nearer
var _best := 0.0
var _vain := 0.0
var hop := false
var high := 4.2  # how high she jumps
var back_to := ""
var hop_time := 0.0
var _mark := Vector3.ZERO
var _still := 0.0
var _way := Vector3.ZERO
var _tick := 0
var _q := PhysicsRayQueryParameters3D.new()
var _seen := false


func _init(game_: Node3D) -> void:
	game = game_
	house = game.house
	collision_layer = 4
	collision_mask = 0
	for b in [[Vector3(0, 3.0, -0.2), Vector3(1.9, 2.9, 6.4)], [Vector3(0, 4.6, -3.4), Vector3(1.6, 2.0, 2.0)]]:
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = b[1] * K
		c.position = b[0] * K
		add_child(c)


func _ready() -> void:
	hero = game.hero
	position = home + Vector3.UP * 0.5
	yaw = home_yaw
	rotation.y = yaw
	nap = 245.0 - 130.0 * Yard.hard + 20.0 * Yard.r.randf()
	if DisplayServer.get_name() != "headless":
		look = load("res://play/cat_and_giant/cat_look.gd").new()
		look.cat = self
		add_child(look)


func go(to: String) -> void:
	mode = to
	time = 0.0
	_way = Vector3.ZERO
	if sign_ and is_instance_valid(sign_):
		sign_.queue_free()
		sign_ = null


func awake() -> bool:
	return mode not in ["sleep", "wake", "eat", "wet", "home"]


func hunting() -> bool:
	return mode in ["hunt", "swipe", "crouch", "leap", "land"] or mode == "look" and heard > 0.5


func facing() -> Vector3:
	return Vector3(-sin(yaw), 0, -cos(yaw))


func eyes() -> Vector3:
	return global_position + facing() * 3.6 * K + Vector3.UP * (4.7 if mode != "crouch" else 2.6) * K


func hear(at: Vector3, loud: float) -> void:
	var far := maxf(Vector2(at.x - global_position.x, at.z - global_position.z).length(), 2.5)
	if loud < far:
		return
	var k := loud / far - 1.0
	if mode == "sleep":
		heard += minf(k * (0.10 + 0.16 * Yard.hard), 0.30)
	elif mode in ["look", "roam", "search", "home"]:
		heard += 0.4 * k
		if heard > 0.6:
			last_seen = at
			if mode in ["roam", "home"]:
				goal = at
				go("search")


func sees() -> bool:
	if hero.mode == "dead" or game.hidden_now or hero.mode == "off":
		return false
	var e := eyes()
	var p: Vector3 = hero.chest()
	var to := p - e
	var far := to.length()
	if far > 46.0:
		return false
	var flat := Vector3(to.x, 0, to.z)
	var angle := facing().angle_to(flat)
	if angle > (1.25 if mode in ["hunt", "land", "swipe", "crouch"] else 1.05) and far > 6.5:
		return false
	if hero.low and far > 20.0:
		return false
	_q.from = e
	_q.to = p
	_q.collision_mask = 1
	return get_world_3d().direct_space_state.intersect_ray(_q).is_empty()


## Smells a crumb: goes and eats it, unless she is in the middle of a leap or too far away.
func smell(crumb: Node3D) -> void:
	var far := crumb.global_position.distance_to(global_position)
	if mode in ["leap", "crouch", "swipe", "wet", "come"] or crumb.global_position.y > 4.0 or far > (38.0 if mode != "sleep" else 12.0) or is_instance_valid(nibble):
		return
	if mode in ["hunt", "land"] and far > 26.0:
		return
	if mode in ["hunt", "land", "search"]:
		Yard.did("shake off")
	Yard.did("lure")
	nibble = crumb
	goal = crumb.global_position
	go("eat")


func strike(power: float) -> bool:  # the needle pricks her paw
	if mode in ["land", "swipe", "watch"] and game.final_ == 0:
		Yard.did("weak spot")
		Marks.say(self, "MIAOW!", 9.0)
		bored = 99.0
		_scared(hero.global_position, 2.6)
		return power > 0.0
	return false


func take_hit(share: float, _from = null, _why := "", _push := 0.0) -> bool:
	return strike(share)


func _scared(of: Vector3, seconds: float, reach := 55.0) -> void:
	var best := home
	var most := -1.0
	for k in house.nets:
		if house.nets[k].cat.is_empty():
			continue
		var p: Vector3 = house.nets[k].pos
		var far := p.distance_to(of) - 0.4 * p.distance_to(global_position)
		if far > most and p.distance_to(global_position) < reach:
			most = far
			best = p
	goal = best
	rest = seconds
	go("wet")


func soak() -> void:
	Marks.say(self, "FFFSSS!", 9.0, Color(0.6, 0.9, 1.0))
	if look:
		look.wet = 1.0
	_scared(global_position, 2.4 - 0.9 * Yard.hard, 28.0)


func _physics_process(d: float) -> void:
	_tick += 1
	time += d
	rest -= d
	var p: Vector3 = hero.global_position
	var to := Vector3(p.x - global_position.x, 0, p.z - global_position.z)
	var far := to.length()
	if _tick % 4 == 0:
		if hero.loud > 0.0:
			hear(p, hero.loud)
		_seen = mode not in ["sleep", "wake", "eat", "wet"] and (sees() or final > 0 and not game.in_den and hero.mode != "dead" and far < 34.0)
	heard = maxf(0.0, heard - (0.035 if mode == "sleep" else 0.15) * d)
	if _seen:
		lost = 0.0
		last_seen = p
	else:
		lost += d
	var speed := 0.0
	match mode:
		"sleep":
			position = position.lerp(home + Vector3.UP * 0.5, 1.0 - exp(-4.0 * d))
			yaw = rotate_toward(yaw, home_yaw, 2.0 * d)
			nap -= d
			if heard >= 1.0:
				go("wake")
				game.cat_wakes("The cat has heard you!")
			elif nap <= 0.0 and game.final_ == 0:
				hungry = true
				go("wake")
				game.cat_wakes("The cat has slept enough. She is hungry!")
		"wake":
			if time > 1.7:
				position.y = 0.0
				go("look")
				heard = 0.3
				if final > 0:
					go("come")
		"look":  # sits up and looks about
			position.y = move_toward(position.y, 0.0, 2.0 * d)
			yaw += sin(time * 1.6) * 1.15 * d + (0.0 if time < 0.8 else 0.0)
			if _seen and time > 0.5:
				_notice()
			elif time > 4.6:
				_stroll()
		"roam":
			speed = 3.4
			if _reach(goal, speed, d, 3.0):
				if stops.is_empty():
					go("home")
				else:
					goal = stops.pop_front()
			if _seen:
				_notice()
		"search":
			speed = 0.72 * _fast()
			if _reach(last_seen, speed, d, 4.0) or time > 9.0:
				go("look")
				time = 1.6
				bored += 2.0
			if _seen and time > 0.3:
				_notice()
		"hunt":
			_hunt(d, far, to, p)
		"swipe":
			var wind := 0.62 - 0.2 * Yard.hard
			if sign_:
				sign_.fill = time / wind
			yaw = rotate_toward(yaw, atan2(-to.x, -to.z), (1.6 if time < 0.6 * wind else 0.0) * d)
			if time >= wind and time - d < wind:
				var off := facing().angle_to(to)
				game.noise(global_position, 0.0)
				if far < 5.0 * K and off < 0.62 and p.y < 5.0:
					if hero.take_hit(0.18 + 0.10 * Yard.hard, self, "clawed by the cat", 9.0):
						hits += 1
				Marks.burst(game, global_position + facing() * 3.4 * K + Vector3.UP * 0.3, "dust", 1.4)
			if time > wind + 0.75:
				rest = 0.8 - 0.4 * Yard.hard
				go("hunt")
		"crouch":
			_crouch(d, to, p)
		"leap":
			var long := 0.56 if high < 5.0 else 0.72
			var k := clampf(time / long, 0.0, 1.0)
			var was := global_position
			position = from.lerp(aim, k) + Vector3.UP * high * 4.0 * k * (1.0 - k)
			pace = Vector2(position.x - was.x, position.z - was.z).length() / d
			if k >= 1.0:
				high = 4.2
			if k >= 1.0 and hop:
				hop = false
				pace = 0.0
				Marks.burst(game, global_position, "dust", 1.5)
				go(back_to)
				time = hop_time
			elif k >= 1.0:
				_landed(p)
		"land":
			if time > (1.35 - 0.35 * Yard.hard):
				go("hunt")
		"watch":  # you are up there, she is down here
			yaw = rotate_toward(yaw, atan2(-to.x, -to.z), 3.0 * d)
			bored += d
			if p.y - global_position.y < 6.5 and _seen:
				go("hunt")
			elif time > 7.0 - 1.0 * Yard.hard or lost > 4.0:
				_stroll()
		"eat":
			if not is_instance_valid(nibble):
				nibble = null
				go("look" if final == 0 else "come")
			else:
				speed = 0.8 * _fast()
				if _reach(nibble.global_position, speed, d, 4.4):
					if lost > 0.0 and time < 90.0:
						time = 100.0
				if time > 103.5:
					game.eaten(nibble)
					nibble = null
					bored += 3.0
					go("look" if final == 0 else "come")
		"wet":
			speed = 11.5
			if _reach(goal, speed, d, 3.5):
				rest -= d
				if rest < 0.0:
					bored = 0.0
					if final > 0:
						go("come")
					elif Yard.r.randf() < 0.4:
						go("look")
					else:
						go("home")
			elif time > 6.0:  # wherever that is, she has had enough of being wet
				bored = 0.0
				go("come" if final > 0 else "look")
		"home":
			speed = 3.2
			if _reach(home, speed, d, 2.4) or time > 45.0:
				heard = 0.0
				nap = 120.0 - 50.0 * Yard.hard
				bored = 0.0
				go("sleep")
			if _seen and time > 4.0:
				_notice()
		"come":  # to the water, for the last three tricks
			speed = 0.85 * _fast()
			_reach(p, speed, d, 7.0)
			if _seen and far < 24.0 or far < 9.0:
				_notice()
	if speed == 0.0 and mode not in ["leap", "hunt"]:
		pace = move_toward(pace, 0.0, 30.0 * d)
	position.x = position.x if is_finite(position.x) else home.x
	rotation.y = yaw


func _fast() -> float:
	return 8.0 + 2.4 * Yard.hard + 0.5 * maxi(0, final - 1)


func _notice() -> void:
	Marks.say(self, "!", 9.5, Color(1.0, 0.35, 0.15))
	if mode != "come" or chases == 0:
		game.cat_sees()
	chases += 1
	bored = 0.0 if final > 0 else bored
	Yard.did("chased")
	rest = 0.5
	go("hunt")


func _stroll() -> void:
	heard = 0.0
	if final > 0:
		go("come")
		return
	if bored > 8.0 or stops.is_empty() and Yard.r.randf() < 0.45:
		go("home")
		return
	if stops.is_empty():
		var some: Array = house.nets.keys().filter(func(k): return not house.nets[k].cat.is_empty())
		for i in 2:
			stops.append(house.nets[some[Yard.r.randi() % some.size()]].pos)
		if hungry:
			hungry = false
			stops.push_front(house.nets[house.near_net(hero.global_position)].pos)
	goal = stops.pop_front()
	go("roam")


func _hunt(d: float, far: float, to: Vector3, p: Vector3) -> void:
	var up := p.y - global_position.y
	bored += d * (0.25 if final > 0 else 1.0 if _seen else 2.0)
	if lost > (2.4 if final == 0 else 9.0):
		if game.hidden_now or final == 0:
			Yard.did("shake off")
		go("search" if not game.hidden_now else "look")
		return
	if bored > 26.0 + 12.0 * Yard.hard and final == 0:
		game.hud.say("The cat has lost interest.")
		Yard.did("shake off")
		bored = 20.0
		_stroll()
		return
	if up > 6.6:
		_reach(p, 0.7 * _fast(), d, 8.0)
		if far < 13.0:
			go("watch")
		return
	var off := facing().angle_to(to) if far > 0.1 else 0.0
	var water: bool = final > 0 and up < 3.0 and game.by_water(p)  # whoever stands beside a full vessel she always pounces upon, however near she is
	if _seen and rest <= 0.0 and far < (4.3 if final == 0 else 2.9) * K and off < 0.7 and not water:
		go("swipe")
		pace = 0.0
		sign_ = Marks.ground(game, "cone", global_position, yaw, 5.0 * K, 72.0)
		return
	itch = itch + d if _seen and rest <= 0.0 and far < 13.0 and up < 3.0 else 0.0  # so near, and something is in between: over it!
	if _seen and rest <= 0.0 and far < 12.5 and off < (1.0 if water else 0.45) and up < 3.0 and (water or itch > (1.3 if final == 0 else 0.7) or far > 5.2 * K and house.free_way(global_position, Vector3(p.x, 0, p.z), 1.5, 1.6, 5.0)):
		itch = 0.0
		go("crouch")
		aim = Vector3(p.x, 0, p.z)
		sign_ = Marks.ground(game, "circle", aim + Vector3.UP * 0.05, 0.0, 2.7)
		return
	if _seen and far < 8.0:  # so close: she turns to you
		yaw = rotate_toward(yaw, atan2(-to.x, -to.z), 2.4 * d)
	var goal_ := p if lost < 1.0 else last_seen
	_reach(goal_, _fast() if far > 9.0 or not _seen else 0.8 * _fast(), d, 4.2 if _seen else 2.5)


func _crouch(d: float, to: Vector3, p: Vector3) -> void:
	var wind := 1.0 - 0.32 * Yard.hard - 0.05 * final
	pace = 0.0
	if time < 0.68 * wind:
		var ahead := Vector3(p.x, 0, p.z) + Vector3(hero.velocity.x, 0, hero.velocity.z) * (0.18 + 0.2 * Yard.hard)
		var way := ahead - Vector3(global_position.x, 0, global_position.z)
		if way.length() > 14.0:
			way = way.normalized() * 14.0
		aim = Vector3(global_position.x, 0, global_position.z) + way
		yaw = rotate_toward(yaw, atan2(-to.x, -to.z), 3.5 * d)
	if sign_:
		sign_.global_position = aim + Vector3.UP * (0.05 + game.flood_now)
		sign_.fill = time / wind
	if time >= wind:
		var back := (aim - global_position)
		back.y = 0.0
		from = Vector3(global_position.x, 0, global_position.z)
		aim -= back.normalized() * 1.6 * K  # her paws come down on the mark, not her middle
		go("leap")


func _landed(p: Vector3) -> void:
	position = aim
	pace = 0.0
	var paws := aim + facing() * 1.6 * K
	Marks.wave(game, paws + Vector3.UP * (0.1 + game.flood_now), 5.0, 0.5, Color(0.9, 0.85, 0.75), 0.5)
	Marks.burst(game, paws, "dust", 2.0)
	game.shake(paws, 0.5)
	if Vector2(p.x - paws.x, p.z - paws.z).length() < 2.9 and p.y < 3.5:
		if hero.take_hit(0.28 + 0.14 * Yard.hard, paws, "caught by the cat", 10.0):
			hits += 1
	elif Vector2(p.x - paws.x, p.z - paws.z).length() < 6.0:
		Yard.did("dodge a strike")
	rest = 0.5
	go("land")
	game.cat_lands(paws)


## Goes toward p round the furniture; true when she is there.
func _reach(p: Vector3, speed: float, d: float, near: float) -> bool:
	var to := Vector3(p.x - global_position.x, 0, p.z - global_position.z)
	position.y = move_toward(position.y, 0.0, 3.0 * d)
	if to.length() < near:
		pace = move_toward(pace, 0.0, 26.0 * d)
		return true
	if mode in ["hunt", "come", "search", "eat", "wet"]:  # held up or going round in circles: a cat jumps over what stands in her way
		if global_position.distance_to(_mark) > 4.0:
			_mark = global_position
			_still = 0.0
		_still += d
		if p.distance_to(_after) > 3.0 or to.length() < _best - 1.5 or house.room_at(p) != house.room_at(global_position):
			_after = p
			_best = to.length()
			_vain = 0.0
		_vain += d
		if _tick % 16 == 1 and mode != "wet" and to.length() > near + 2.5 and _way.distance_to(Vector3(p.x, 0, p.z)) < 0.1 and absf(wrapf(atan2(-to.x, -to.z) - yaw, -PI, PI)) < 0.7:
			var here := Vector3(global_position.x, 0, global_position.z)
			if not house.free_way(here, here + to.normalized() * minf(3.5, to.length() - near), 1.3, 0.9, 5.0):
				_vain = 9.0  # no way round it, and it is right before her
		if (_still > 1.5 or _vain > 3.0) and to.length() > near + 2.5:
			_still = 0.0
			_vain = 0.0
			hop = true
			back_to = mode
			from = Vector3(global_position.x, 0, global_position.z)
			aim = house.cat_landing(from, Vector3(p.x, 0, p.z), near)
			high = 4.2
			for y: float in [2.6, 6.0, 9.0]:  # as high as it takes to clear what is in between
				if house.free_way(from, aim, 1.0, y, y + 3.0):
					break
				high += 3.4
			yaw = atan2(from.x - aim.x, from.z - aim.z)
			var since := time
			go("leap")
			hop_time = since
			return false
	if _way == Vector3.ZERO or _tick % 16 == 0:
		_way = house.cat_way(Vector3(global_position.x, 0, global_position.z), Vector3(p.x, 0, p.z)) if mode != "home" or to.length() > 11.0 else p
	var w := Vector3(_way.x - global_position.x, 0, _way.z - global_position.z)
	if w.length() < 1.6:
		_way = house.cat_way(Vector3(global_position.x, 0, global_position.z), Vector3(p.x, 0, p.z))
		w = Vector3(_way.x - global_position.x, 0, _way.z - global_position.z)
	if w.length() < 0.05:
		return false
	var off := wrapf(atan2(-w.x, -w.z) - yaw, -PI, PI)
	yaw += clampf(off, -4.0 * d, 4.0 * d)
	var want := speed * clampf(1.25 - absf(off) * 0.9, 0.12, 1.0)
	pace = move_toward(pace, want, 16.0 * d)
	var step := facing() * pace * d
	if absf(off) > 0.6:
		step = step.lerp(w.normalized() * pace * d, 0.5)
	position += step
	return false
