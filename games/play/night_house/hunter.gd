extends CharacterBody3D
## THE WARDEN: an empty hood that walks its rounds with a lantern. It knows the house as a net of places, hears, sees, goes to look, hunts, loses the track,
## searches rooms and hiding places and learns which kind of them is used. A strike has a wind-up; light in its face lames it.

const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const Plan := preload("plan.gd")
const TALL := 1.95

var game
var net := AStar3D.new()
var names := []  # id -> name of the spot
var number := {}  # the other way round
var state := "rounds"
var alert := 0.0  # 0 knows nothing .. 1 has you
var way := PackedVector3Array()
var ids := PackedInt64Array()
var at := 0
var goal := Vector3.ZERO
var wait := 0.0  # seconds still standing
var since := 0.0  # seconds in this state
var seen_at := Vector3.ZERO
var seen_ago := 99.0
var sees := false
var yaw := 0.0
var look_yaw := 0.0
var rest := 0.0  # after a strike
var wind := 0.0  # of the strike
var hit_done := false
var to_check := []  # hiding places it will look into
var habit := {}  # kind of hiding place -> how often it found or lost you there
var rage := false
var struck := 0
var at_door = null
var at_door_t := 0.0
var barred := false  # something heavy stands behind it
var stuck := 0.0
var was := Vector3.ZERO
var clock := 0.0
var asleep := 12.0  # seconds until its first round
var steps := 0.0
var direct := false
var doubt := 0
var lamp_now := Color(1.0, 0.62, 0.25)

var look: Node3D
var light: OmniLight3D
var lantern: Node3D
var eyes: Node3D
var playing := ""


func _init(g) -> void:
	game = g
	name = "Warden"
	collision_layer = 4
	collision_mask = 1
	var c := CollisionShape3D.new()
	var s := CapsuleShape3D.new()
	s.radius = 0.3
	s.height = TALL
	c.shape = s
	c.position.y = TALL / 2
	add_child(c)
	floor_max_angle = deg_to_rad(55)
	floor_snap_length = 0.5


func _ready() -> void:
	was = global_position
	if Heap.blind:
		return
	look = Mats.tame(Lib.make("modular_character_outfits_fantasy/male_ranger", 2.0))
	add_child(look)
	for n in look.find_children("*", "MeshInstance3D", true, false):
		for i in n.mesh.get_surface_count():
			var m: Material = n.get_active_material(i)
			if m is BaseMaterial3D:
				var d: BaseMaterial3D = m.duplicate()
				d.albedo_color = Color(0.16, 0.14, 0.15)
				d.roughness = 0.95
				d.metallic = 0.0
				n.set_surface_override_material(i, d)
	var sk: Skeleton3D = look.find_children("*", "Skeleton3D", true, false)[0]
	eyes = Node3D.new()
	var b := sk.find_bone("Head")
	if b < 0:
		b = sk.find_bone("head")
	var hold := BoneAttachment3D.new()
	sk.add_child(hold)
	if b >= 0:
		hold.bone_idx = b
	hold.add_child(eyes)
	var h := Heap.new()
	for s in [-1.0, 1.0]:
		h.ball("glow", Vector3(s * 0.033, 0, 0), 0.0105, Color(1.0, 0.78, 0.4), 8)
	eyes.add_child(h.node(Mats.of))
	lantern = Node3D.new()
	add_child(lantern)
	var l := Mats.tame(Lib.make("lighting/lantern_01"))
	var bb: AABB = Lib._box(l)
	var k := 0.34 / bb.size.y
	l.scale = Vector3.ONE * k
	l.position = -Vector3(bb.get_center().x, bb.end.y, bb.get_center().z) * k
	lantern.add_child(l)
	light = OmniLight3D.new()
	light.omni_range = 8.5
	light.light_energy = 2.4
	light.light_color = Color(1.0, 0.62, 0.25)
	light.shadow_enabled = true
	light.shadow_bias = 0.05
	light.omni_attenuation = 1.1
	light.light_volumetric_fog_energy = 1.6
	light.position = Vector3(0, -0.2, 0)
	lantern.add_child(light)


## The same places and ways the teacher knows, without ladders and secret doors.
func learn() -> void:
	var n := {}
	for k in Yard.spots:
		n[k] = names.size()
		number[k] = names.size()
		net.add_point(names.size(), Yard.spots[k].pos)
		names.append(k)
	for k in Yard.spots:
		for e in Yard.spots[k].roads:
			if e.how in ["walk", "door"]:
				net.connect_points(n[k], n[e.to], true)


func put(p: Vector3) -> void:
	global_position = p
	was = p
	velocity = Vector3.ZERO
	way = PackedVector3Array()


func _nearest(p: Vector3) -> int:
	return number[game.anchor(p)]


func go(p: Vector3) -> void:
	goal = p
	direct = false
	var a := _nearest(global_position)
	var b := _nearest(p)
	ids = net.get_id_path(a, b)
	way = net.get_point_path(a, b)
	at = 0
	if way.size() > 1:  # do not walk back to where one already is past
		var d := Geometry3D.get_closest_point_to_segment(global_position, way[0], way[1])
		if d.distance_to(global_position) < 0.7:
			at = 1
	if way.is_empty():  # no way there: stay
		way.append(global_position)
	elif way[-1].distance_to(p) > 0.4:
		way.append(p)


func far_way(p: Vector3) -> float:
	var q := net.get_point_path(_nearest(global_position), _nearest(p))
	var l := 0.0
	for i in q.size() - 1:
		l += q[i].distance_to(q[i + 1])
	return l


func to(s: String) -> void:
	if s != state:
		since = 0.0
	state = s


# ---- senses ---------------------------------------------------------------------------------------------------------------
## A sound: far is how far it carries over a free floor.
func hear(p: Vector3, far: float, _why: String) -> void:
	if state in ["stun", "strike"] or asleep > 0.0:
		return
	var d := p - global_position
	var gap := Vector2(d.x, d.z).length() + absf(d.y) * 1.6
	var here: Dictionary = game.plan.room_at(global_position)
	var there: Dictionary = game.plan.room_at(p)
	if here and there and here.id != there.id and absf(d.y) < 1.5:
		gap *= 1.15
	if gap > far * (0.75 + 0.4 * Yard.hard):
		return
	if state == "chase":
		if not sees:
			seen_at = p
			go(p)
		return
	alert = minf(0.95, alert + 0.3)
	to_check = []
	to("see")
	wait = 0.25
	var err := clampf(gap * 0.08, 0.0, 1.0)
	go(p + Vector3(Yard.r.randf_range(-err, err), 0, Yard.r.randf_range(-err, err)))
	game.caption("it has heard that", global_position)


func _watch(dt: float) -> void:
	var me = game.me
	var eye := global_position + Vector3(0, 1.72, 0)
	var p: Vector3 = me.eye()
	var d := p - eye
	var far := d.length()
	sees = false
	if me.hidden and not me.hidden.get("known", false) or me.down > 0.0 or me.frozen:
		alert = maxf(0.0, alert - 0.2 * dt * 6.0) if state != "chase" else alert
		return
	var most := 3.6 if me.low else 6.5
	most = maxf(most, lerpf(4.0, 13.0, me.lit))
	if me.torch:
		most = maxf(most, 13.0)
	most *= 0.8 + 0.35 * Yard.hard
	if state == "chase":
		most = maxf(most, 11.0)
	if far < most:
		var f := Vector3(-sin(look_yaw), 0, -cos(look_yaw))
		var flat := Vector3(d.x, 0, d.z).normalized()
		var open := f.dot(flat)
		if open > (0.5 if state != "chase" else 0.0) or far < 1.3:
			var q := PhysicsRayQueryParameters3D.create(eye, p, 1 | 32)
			sees = get_world_3d().direct_space_state.intersect_ray(q).is_empty()
			if not sees and not me.low:
				q.to = me.chest()
				sees = get_world_3d().direct_space_state.intersect_ray(q).is_empty()
	if sees:
		alert = minf(1.0, alert + 6.0 * dt * (0.5 + 0.7 * Yard.hard + 2.4 * (1.0 - far / most)))
		seen_at = me.global_position
		seen_ago = 0.0
		if alert >= 1.0 and state in ["rounds", "see", "search", "away"]:
			to("chase")
			game.found()
	elif state != "chase":
		alert = maxf(0.0, alert - 0.16 * dt * 6.0)


# ---- each step ------------------------------------------------------------------------------------------------------------
func _physics_process(dt: float) -> void:
	clock += dt
	if Yard.ended:
		return
	if asleep > 0.0:
		asleep -= dt
		_drawn(dt)
		return
	since += dt
	seen_ago += dt
	rest = maxf(0.0, rest - dt)
	if game._count % 6 == 0 and state not in ["stun", "strike"]:
		_watch(dt)
	var pace := 0.0
	match state:
		"rounds", "away":
			pace = 1.45 + 0.6 * Yard.hard + (0.3 if rage else 0.0) + (0.9 if state == "away" else 0.0)
			if wait > 0.0:
				wait -= dt
				pace = 0.0
				look_yaw = yaw + 0.95 * sin(clock * 1.4)
			elif way.is_empty() or at >= way.size():
				_next_round()
		"see":
			pace = 2.2 + 0.9 * Yard.hard
			if wait > 0.0:
				wait -= dt
				pace = 0.0
				look_yaw = yaw + 1.0 * sin(clock * 1.7)
				if wait <= 0.0 and at >= way.size():
					_search(global_position)
			elif at >= way.size():
				wait = 2.0
		"search":
			pace = 1.9 + 0.7 * Yard.hard
			if wait > 0.0:
				wait -= dt
				pace = 0.0
				look_yaw = yaw + 1.1 * sin(clock * 1.6)
			elif at >= way.size():
				_look_into()
		"chase":
			pace = _chase(dt)
		"strike":
			pace = _strike(dt)
		"stun":
			if since > game.stun_time():
				to("search")
				_search(seen_at)
	if at_door != null:
		pace = _door(dt)
	_walk(dt, pace)
	_drawn(dt)


func _next_round() -> void:
	to("rounds")
	alert = minf(alert, 0.4)
	var all: Array = game.round_places
	var me_at: Vector3 = game.me.global_position
	var best := Vector3.ZERO
	var worth := -1e9
	for i in 5:  # it is drawn a little to where somebody lives, the more the harder
		var p: Vector3 = all[Yard.r.randi() % all.size()]
		var d := p.distance_to(global_position)
		if d < 3.0:
			continue
		var v := Yard.r.randf() * 10.0 - 0.25 * d - p.distance_to(me_at) * (0.1 + 0.5 * Yard.hard + (0.25 if rage else 0.0))
		if v > worth:
			worth = v
			best = p
	wait = Yard.r.randf_range(1.2, 2.6)
	go(best if worth > -1e8 else all[0])


func _search(p: Vector3) -> void:
	to("search")
	to_check = []
	for h in game.hidings:
		var d: float = (h.at as Vector3).distance_to(p)
		if d < 7.5 and absf(h.at.y - p.y) < 1.5:
			var k: float = 0.2 + 0.35 * Yard.hard + 0.22 * habit.get(h.kind, 0)
			if game.me.hidden.get("thing") == h and game.me.breath_held:
				k *= 0.35
			if Yard.r.randf() < k:
				to_check.append(h)
	for m in game.round_places:
		if (m as Vector3).distance_to(p) < 7.0 and absf(m.y - p.y) < 1.5 and to_check.size() < 3 and Yard.r.randf() < 0.5:
			to_check.append({"at": m, "front": m, "kind": ""})
	way = PackedVector3Array()
	at = 0
	wait = 0.6


func _look_into() -> void:
	if to_check.is_empty():
		alert = minf(alert, 0.3)
		game.lost_track()
		_next_round()
		return
	var h: Dictionary = to_check[0]
	if Vector2(h.front.x - global_position.x, h.front.z - global_position.z).length() < 0.9:
		to_check.pop_front()
		wait = 1.6
		yaw = atan2(global_position.x - h.at.x, global_position.z - h.at.z) if h.kind else yaw
		if h.kind and game.me.hidden.get("thing") == h:
			habit[h.kind] = habit.get(h.kind, 0) + 1
			game.pulled_out(h)
		elif h.kind:
			game.caption("it looks into the " + h.kind, global_position)
	else:
		go(h.front)


func _chase(_dt: float) -> float:
	var me = game.me
	var d: Vector3 = me.global_position - global_position
	var far := Vector2(d.x, d.z).length()
	var pace: float = 2.7 + 2.0 * Yard.hard + (0.3 if rage else 0.0)
	if me.hidden and me.hidden.get("known", false):
		var h: Dictionary = me.hidden.thing
		if Vector2(h.front.x - global_position.x, h.front.z - global_position.z).length() < 0.9 and absf(d.y) < 1.5:
			habit[h.kind] = habit.get(h.kind, 0) + 1
			game.pulled_out(h)
			return 0.0
		if at >= way.size() or direct or since < 0.1 or game._count % 30 == 0:
			go(h.front)
		return pace
	if sees and absf(d.y) < 0.7 and far < 7.0:
		direct = true
		goal = me.global_position
		look_yaw = atan2(-d.x, -d.z)
		if far < 1.5 and rest <= 0.0:
			to("strike")
			wind = 0.0
			hit_done = false
			velocity = Vector3.ZERO
			game.caption("it raises its arm", global_position)
			return 0.0
		if stuck > 0.5:
			direct = false
			go(me.global_position)
			stuck = 0.0
	elif seen_ago < 1.2 or sees:
		if direct or since < 0.1 or game._count % 30 == 0:
			go(me.global_position if not me.hidden else seen_at)
	elif at >= way.size():
		if seen_ago > 1.5:
			habit_lost()
			_search(global_position)
		else:
			go(seen_at)
	if seen_ago > 9.0:
		habit_lost()
		_search(global_position)
	if rest > 0.0:
		pace *= 0.35
	return pace


func habit_lost() -> void:
	game.shaken_off()


func _strike(dt: float) -> float:
	wind += dt
	var long := lerpf(0.85, 0.55, Yard.hard)
	var me = game.me
	var d: Vector3 = me.global_position - global_position
	if wind < long * 0.7:
		yaw = lerp_angle(yaw, atan2(-d.x, -d.z), 1.0 - exp(-7.0 * dt))
	look_yaw = yaw
	if wind >= long and not hit_done:
		hit_done = true
		var f := Vector3(-sin(yaw), 0, -cos(yaw))
		var far := Vector2(d.x, d.z).length()
		if far < 1.75 and absf(d.y) < 1.2 and f.dot(Vector3(d.x, 0, d.z).normalized()) > 0.3 and me.hidden.is_empty():
			if me.struck(lerpf(0.24, 0.42, Yard.hard), global_position, "the Warden's blow", 6.5):
				struck += 1
		elif far < 3.2:
			Yard.did("dodge a strike")
			game.caption("it misses", global_position)
	if wind > long + 0.55:
		rest = lerpf(2.4, 1.1, Yard.hard)
		to("chase")
		seen_ago = 0.0
	return 1.6 if wind > long * 0.75 and wind < long + 0.1 else 0.0


## Light in its face.
func dazzle() -> void:
	to("stun")
	alert = 0.6
	velocity = Vector3.ZERO
	at_door = null
	seen_at = game.me.global_position


## It has him, or lets him go: far away for a while.
func leave() -> void:
	alert = 0.0
	sees = false
	seen_ago = 99.0
	to_check = []
	at_door = null
	var best := global_position
	var far := 0.0
	for p in game.round_places:
		var d: float = (p as Vector3).distance_to(game.me.global_position)
		if d > far:
			far = d
			best = p
	put(best)
	to("rounds")
	wait = 6.0
	yaw = Yard.r.randf() * TAU


# ---- walking ----------------------------------------------------------------------------------------------------------------
func _walk(dt: float, pace: float) -> void:
	var v := Vector3.ZERO
	if pace > 0.0:
		var p := goal if direct else (way[at] if at < way.size() else global_position)
		var d := p - global_position
		var flat := Vector3(d.x, 0, d.z)
		if not direct and flat.length() < 0.28 and absf(d.y) < 1.0:
			at += 1
		elif flat.length() > 0.05:
			v = flat.normalized() * pace
			var turn := atan2(-flat.x, -flat.z)
			yaw = lerp_angle(yaw, turn, 1.0 - exp(-6.0 * dt))
			if state != "chase" and state != "strike":
				look_yaw = yaw + 0.5 * sin(clock * 0.9)
		if not direct:
			_doors_ahead()
	var gap: Vector3 = game.me.global_position - global_position
	if absf(gap.y) < 1.2 and game.me.hidden.is_empty():  # it does not walk into you
		gap.y = 0.0
		var close := gap.length()
		if close > 0.02 and close < 0.9:
			gap /= close
			v -= gap * maxf(0.0, v.dot(gap))
			if close < 0.62:
				v -= gap * 1.2
	var h := Vector3(velocity.x, 0, velocity.z).move_toward(v, 9.0 * dt)
	if h == Vector3.ZERO and is_on_floor():
		velocity = Vector3.ZERO
		if game._count % 10 != 0:
			return
	velocity = Vector3(h.x, velocity.y - 24.0 * dt if not is_on_floor() else -1.0, h.z)
	move_and_slide()
	game.Me.settle(self)
	var made := global_position.distance_to(was)
	was = global_position
	steps += made
	if pace > 0.5 and at_door == null and made < pace * dt * 0.25:
		stuck += dt
		if stuck > 1.4 and not direct:  # something in the way: past it
			stuck = 0.0
			if at < way.size():
				global_position = global_position.move_toward(way[at], 0.35)
				if global_position.distance_to(way[at]) < 0.5:
					at += 1
	else:
		stuck = maxf(0.0, stuck - 2.0 * dt)


## Is there a closed door between here and the next place?
func _doors_ahead() -> void:
	if at >= way.size():
		return
	for door in game.doors:
		if door.is_open() or absf(door.global_position.y - global_position.y) > 1.0:
			continue
		var m: Vector3 = door.middle()
		var d := Vector2(m.x - global_position.x, m.z - global_position.z)
		if d.length() > 1.05:
			continue
		var ahead := way[at] - global_position
		if at + 1 < way.size() and Vector2(ahead.x, ahead.z).length() < 1.0:
			ahead = way[at + 1] - global_position
		var side_now: float = door.side(global_position)
		var side_then: float = door.side(global_position + Vector3(ahead.x, 0, ahead.z).normalized() * 2.4)
		if side_now != side_then:
			at_door = door
			at_door_t = 0.0
			return


func _door(dt: float) -> float:
	at_door_t += dt
	var door = at_door
	if door.locked and state != "chase":
		door.d.lock_was = door.d.lock  # it has keys of its own: through, and locked again behind it
		_through(door)
		return 0.0
	if at_door_t < dt * 1.5:
		barred = game.barred(door, global_position)
	if door.bolted or door.locked or barred:
		if fmod(at_door_t, 1.3) < dt:
			door.shake = 0.3
			door.set_physics_process(true)
			game.caption("it beats against the door", door.middle())
			game.shake_near(door.middle(), 0.25)
		door.force += dt
		if door.force > lerpf(7.0, 3.5, Yard.hard):
			if door.locked:
				_through(door)
			else:
				door.burst(global_position)
			barred = false
			at_door = null
		elif state != "chase" and at_door_t > 3.0:
			at_door = null
			_search(global_position)
		return 0.0
	if at_door_t > 0.45:
		door.open(global_position, 5.5 if state == "chase" else 2.8, true)
		if at_door_t > 0.8:
			at_door = null
	return 0.0


func _through(door) -> void:
	var n: Vector3 = door.global_basis.z * -door.side(global_position)
	var m: Vector3 = door.middle()
	global_position = Vector3(m.x, global_position.y, m.z) + Vector3(n.x, 0, n.z).normalized() * 0.55
	was = global_position
	at_door = null


# ---- looks only ---------------------------------------------------------------------------------------------------------------
func _drawn(dt: float) -> void:
	if Heap.blind:
		return
	look.rotation.y = yaw
	var v := Vector2(velocity.x, velocity.z).length()
	var move := "idle"
	var speed := 1.0
	if state == "strike":
		move = "attack1"
	elif state == "stun":
		move = "hit" if since < 0.7 else "sneak"
	elif v > 2.5:
		move = "run"
		speed = clampf(v / 3.8, 0.6, 1.2)
	elif v > 0.2:
		move = "walk"
		speed = clampf(v / 1.35, 0.7, 1.5)
	if move != playing:
		playing = move
		Lib.play(look, move, 0.25, speed)
	var hot := state in ["chase", "strike"]
	lamp_now = lamp_now.lerp(Color(1.0, 0.16, 0.07) if hot else Color(1.0, 0.62, 0.25), 1.0 - exp(-4.0 * dt))
	light.light_color = lamp_now
	light.light_energy = (2.4 + 0.25 * sin(clock * 11.0) + 0.2 * sin(clock * 17.3)) * (0.35 if state == "stun" else 1.0) * (1.25 if hot else 1.0)
	lantern.position = Vector3(-0.42, 0.98, -0.2).rotated(Vector3.UP, yaw)
	lantern.rotation = Vector3(0.12 * sin(steps * 4.0), yaw, 0.1 * cos(steps * 4.0))
	visible = true
	var near: bool = absf(global_position.y - game.eye_at.y) < 5.0 and global_position.distance_to(game.eye_at) < 26.0
	light.visible = near
	look.visible = near
