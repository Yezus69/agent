extends CharacterBody3D
## THE VISITOR, seen out of his own eyes: weight in the legs, breath that runs out, a torch in the right hand, a camera or whatever he carries in the left.
## How far the stick is pushed is how loud he walks. Everything that decides happens in _physics_process.

const Heap := preload("heap.gd")
const Mats := preload("mats.gd")
const TALL := 1.72
const LOW := 0.95
const WIDE := 0.27
const CREEP := 0.95
const WALK := 1.9
const BRISK := 3.05
const RUN := 4.9

var game
var tall := TALL
var yaw := 0.0
var tilt := 0.0
var low := false
var running := false
var wind := 1.0  # breath for running, and for holding it
var tired := false
var torch := true
var safe := 0.0  # seconds in which nothing hurts
var held := {}  # what the left hand carries: {"kind", "node"}
var hidden := {}  # the hiding place one sits in: {"thing", "kind", ...}
var breath_held := false
var down := 0.0  # seconds still lying on the floor
var climbing := false
var stepped := 0.0
var stride := 0.0
var eye_high := 0.92 * TALL
var lit := 0.0  # how well one is seen, 0 dark to 1 bright
var stuck := 0.0  # a foot in something: seconds
var frozen := false  # the game holds him (rides, scenes)
var skid := 0.0

var cam := Camera3D.new()
var beam: SpotLight3D
var halo: OmniLight3D
var bulb: OmniLight3D
var hands: Node3D
var torch_look: Node3D
var left: Node3D
var _solid := CollisionShape3D.new()
var _shape := CylinderShape3D.new()
var _bob := 0.0
var _roll := 0.0
var _dip := 0.0
var _kick := Vector3.ZERO
var _sway := Vector2.ZERO
var _shake := 0.0
var _clock := 0.0
var _raise := 0.0  # the camera is lifted to flash
var _toss := 0.0
var _peak := 0.0
var _air := 0.0
var _glare := 1.0
var _going := 1.0


func _init(g) -> void:
	game = g
	name = "Me"
	collision_layer = 2
	collision_mask = 1 | 4 | 8 | 32
	_shape.radius = WIDE
	_shape.height = TALL
	_solid.shape = _shape
	_solid.position.y = TALL / 2
	add_child(_solid)
	floor_max_angle = deg_to_rad(52)
	floor_snap_length = 0.4
	floor_constant_speed = true
	process_physics_priority = -1


func _ready() -> void:
	cam.fov = 74.0
	cam.near = 0.05
	cam.far = 90.0
	add_child(cam)
	cam.top_level = true
	cam.current = true
	_peak = global_position.y
	if Heap.blind:
		return
	beam = SpotLight3D.new()
	beam.light_color = Color(1.0, 0.93, 0.78)
	beam.light_energy = 12.0
	beam.spot_range = 17.0
	beam.spot_angle = 33.0
	beam.spot_attenuation = 1.0
	beam.spot_angle_attenuation = 0.9
	beam.shadow_enabled = true
	beam.shadow_bias = 0.03
	beam.shadow_normal_bias = 1.0
	beam.light_volumetric_fog_energy = 0.9
	beam.light_projector = _glass()
	cam.add_child(beam)
	beam.position = Vector3(0.2, -0.17, -0.12)
	beam.rotation = Vector3(deg_to_rad(-1.0), deg_to_rad(1.5), 0)
	halo = OmniLight3D.new()  # what the beam throws back
	halo.light_color = Color(1.0, 0.9, 0.74)
	halo.light_energy = 0.32
	halo.omni_range = 5.0
	halo.light_specular = 0.0
	halo.light_volumetric_fog_energy = 0.0
	cam.add_child(halo)
	bulb = OmniLight3D.new()
	bulb.light_color = Color(0.92, 0.96, 1.0)
	bulb.omni_range = 16.0
	bulb.light_energy = 0.0
	bulb.shadow_enabled = true
	bulb.visible = false
	cam.add_child(bulb)
	bulb.position = Vector3(-0.1, 0.05, -0.25)
	hands = Node3D.new()
	cam.add_child(hands)
	torch_look = _hand(1.0)
	hands.add_child(torch_look)
	var t := _torch_model()
	torch_look.add_child(t)
	left = _hand(-1.0)
	hands.add_child(left)
	left.set_meta("cam", _camera_model())
	left.add_child(left.get_meta("cam"))
	var b := _bottle_model()
	b.visible = false
	left.add_child(b)
	left.set_meta("bottle", b)
	for n in hands.find_children("*", "GeometryInstance3D", true, false):
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.layers = 2  # the beam does not burn the hand that holds it
	beam.light_cull_mask = 0xFFFFD
	halo.light_cull_mask = 0xFFFFD
	var own := OmniLight3D.new()
	own.light_cull_mask = 2
	own.light_color = Color(0.85, 0.86, 1.0)
	own.light_energy = 0.55
	own.omni_range = 1.6
	own.light_volumetric_fog_energy = 0.0
	own.position = Vector3(0.05, 0.4, -0.2)
	hands.add_child(own)


## A round spot with rings, as thrown by an old reflector.
func _glass() -> Texture2D:
	var im := Image.create(128, 128, false, Image.FORMAT_RGB8)
	for y in 128:
		for x in 128:
			var d := Vector2(x - 63.5, y - 63.5).length() / 63.5
			var v := 0.62 * smoothstep(1.0, 0.72, d) + 0.38 * smoothstep(0.55, 0.0, d) + 0.05 * sin(d * 34.0) * smoothstep(1.0, 0.5, d)
			v *= smoothstep(1.0, 0.9, d)
			im.set_pixel(x, y, Color(v, v, v))
	return ImageTexture.create_from_image(im)


func _hand(side: float) -> Node3D:
	var n := Node3D.new()
	var h := Heap.new()
	var skin := Color(0.62, 0.46, 0.37)
	var sleeve := Color(0.2, 0.2, 0.23)
	# forearm from below into the picture, cuff, palm, four fingers round the handle, thumb
	h.turned("cloth_l", Vector3(side * 0.07, -0.13, 0.3), [[0.0, 0.0], [0.062, 0.0], [0.055, 0.12], [0.047, 0.24], [0.05, 0.27], [0.0, 0.275]], 12, sleeve, Vector3(-side * 0.07, 0.11, -0.3))
	h.turned("paint", Vector3(side * 0.012, -0.035, 0.05), [[0.0, 0.0], [0.03, 0.0], [0.036, 0.03], [0.04, 0.07], [0.03, 0.1], [0.0, 0.11]], 10, skin, Vector3(-side * 0.1, 0.12, -0.4))
	for i in 4:
		var z := -0.012 - 0.021 * i
		for k in 4:
			var a := lerpf(-0.6, 3.3, k / 4.0)
			var b := lerpf(-0.6, 3.3, (k + 1) / 4.0)
			var rr := 0.031
			h.rod("paint", Vector3(side * cos(a) * rr, sin(a) * rr - 0.002, z), Vector3(side * cos(b) * rr, sin(b) * rr - 0.002, z), 0.0098 - 0.0006 * i, skin * (0.95 + 0.05 * (k % 2)), 7)
			h.ball("paint", Vector3(side * cos(b) * rr, sin(b) * rr - 0.002, z), 0.0104 - 0.0006 * i, skin, 7)
	h.rod("paint", Vector3(side * 0.01, 0.02, 0.03), Vector3(-side * 0.012, 0.036, -0.02), 0.012, skin, 7)
	h.ball("paint", Vector3(-side * 0.012, 0.036, -0.02), 0.0125, skin, 7)
	n.add_child(h.node(Mats.of))
	return n


func _torch_model() -> Node3D:
	var h := Heap.new()
	h.turned("steel", Vector3(0, 0, 0.1), [[0.0, 0.0], [0.021, 0.0], [0.023, 0.01], [0.022, 0.16], [0.024, 0.17], [0.036, 0.2], [0.038, 0.24], [0.035, 0.245], [0.031, 0.235]], 16, Color(0.32, 0.33, 0.36), Vector3.FORWARD)
	for i in 5:
		h.turned("black", Vector3(0, 0, 0.075 - i * 0.022), [[0.0238, 0.0], [0.0238, 0.009]], 14, Color(0.5, 0.5, 0.5), Vector3.FORWARD)
	h.turned("glow", Vector3(0, 0, -0.132), [[0.031, 0.0], [0.0, 0.004]], 16, Color(1.0, 0.94, 0.8), Vector3.FORWARD)
	return h.node(Mats.of)


func _camera_model() -> Node3D:
	var n := Node3D.new()
	var c := Mats.tame(Lib.make("electronics_appliances/camera_01"))
	c.rotation = Vector3(0.0, 0.0, 0)
	c.position = Vector3(0.015, -0.01, -0.05)
	n.add_child(c)
	return n


func _bottle_model() -> Node3D:
	return bottle_look()


static func bottle_look() -> Node3D:
	var h := Heap.new()
	h.turned("bottle", Vector3(0, -0.12, 0), [[0.0, 0.0], [0.036, 0.0], [0.038, 0.01], [0.038, 0.15], [0.034, 0.175], [0.015, 0.21], [0.0135, 0.265], [0.016, 0.268], [0.016, 0.28], [0.0, 0.28]], 14, Color.WHITE)
	h.turned("linen_l", Vector3(0, -0.12, 0), [[0.0385, 0.045], [0.0385, 0.115]], 14, Color(0.8, 0.74, 0.6))
	return h.node(func(k): return _green() if k == "bottle" else Mats.of(k))


static func _green() -> Material:
	if not Mats.held.has("bottle"):
		var s := Mats.plain()
		s.albedo_color = Color(0.07, 0.22, 0.1)
		s.roughness = 0.08
		s.metallic_specular = 0.9
		Mats.held["bottle"] = s
	return Mats.held["bottle"]


# ---- what others ask ----------------------------------------------------------------------------------------------------
func eye() -> Vector3:
	return cam.global_position


func chest() -> Vector3:
	return global_position + Vector3(0, 0.6 * eye_high, 0)


func look_way() -> Vector3:
	return Vector3(-sin(yaw) * cos(tilt), sin(tilt), -cos(yaw) * cos(tilt))


func forward() -> Vector3:
	return Vector3(-sin(yaw), 0, -cos(yaw))


func put(at: Vector3, way: float) -> void:
	global_position = at
	yaw = way
	tilt = 0.0
	velocity = Vector3.ZERO
	_peak = at.y
	climbing = false
	_view(0.0)


func shake(k: float) -> void:
	_shake = maxf(_shake, k)


## A blow: push is a speed.
func struck(share: float, from: Vector3, why: String, push: float) -> bool:
	if safe > 0.0 or down > 0.0 or Yard.ended:
		return false
	safe = 1.3
	var away := global_position - from
	away = Vector3(away.x, 0, away.z).normalized()
	velocity = away * push + Vector3.UP * 1.5
	_kick = Vector3(0.35, 0, 0.35 * signf(away.dot(forward().cross(Vector3.UP)) + 0.01))
	shake(0.6)
	Yard.hurt(share, why)
	if push > 2.0:
		Yard.did("knocked back")
	if Yard.health <= 0.001:
		game.caught(why)
	return true


# ---- each step -------------------------------------------------------------------------------------------------------------
func _physics_process(dt: float) -> void:
	_clock += dt
	safe = maxf(0.0, safe - dt)
	skid = maxf(0.0, skid - dt)
	_look(dt)
	if down > 0.0:
		down -= dt
		velocity = velocity.move_toward(Vector3(0, velocity.y, 0), 9.0 * dt)
		velocity.y -= 20.0 * dt
		move_and_slide()
		_view(dt)
		return
	if frozen:
		_view(dt)
		return
	if hidden:
		_hiding(dt)
		_view(dt)
		return
	_buttons(dt)
	if climbing:
		_climb(dt)
	else:
		_move(dt)
	_view(dt)


func _look(dt: float) -> void:
	var l := Input.get_vector("look_left", "look_right", "look_up", "look_down")
	if l.length() > 0.05:
		var fine := l * lerpf(0.4, 1.0, l.length())
		yaw = wrapf(yaw - fine.x * 2.9 * dt, -PI, PI)
		tilt = clampf(tilt - fine.y * 2.1 * dt, -1.25, 1.2)
		_sway = _sway.lerp(Vector2(-l.x, l.y) * 0.05, 1.0 - exp(-7.0 * dt))
	else:
		_sway = _sway.lerp(Vector2.ZERO, 1.0 - exp(-7.0 * dt))


func _buttons(dt: float) -> void:
	if Input.is_action_just_pressed("x"):
		game.use()
	if Input.is_action_just_pressed("b"):
		torch = not torch
		if not torch:
			game.told["dark"] = true
	if Input.is_action_just_pressed("zr"):
		game.flash()
	if Input.is_action_just_pressed("y"):
		game.throw_bottle()
	if Input.is_action_just_pressed("l"):
		game.bolt()
	var want := Input.is_action_pressed("zl")
	if want and not low:
		low = true
		_shape.height = LOW
		_solid.position.y = LOW / 2
	elif low and not want and not test_move(global_transform, Vector3.UP * (TALL - LOW + 0.02)):
		low = false
		_shape.height = TALL
		_solid.position.y = TALL / 2
	breath_held = false
	wind = minf(1.0, wind + (0.0 if running else dt / 7.0))
	if wind <= 0.0:
		tired = true
	elif wind > 0.3:
		tired = false


func _move(dt: float) -> void:
	var p := Input.get_vector("left", "right", "forward", "back")
	var k := minf(p.length(), 1.0)
	var to := Vector3.ZERO
	running = false
	if k > 0.05:
		var pace := CREEP * k / 0.35 if k < 0.35 else lerpf(CREEP, WALK, (k - 0.35) / 0.35) if k < 0.7 else lerpf(WALK, BRISK, (k - 0.7) / 0.3)
		running = Input.is_action_pressed("r") and k > 0.6 and not low and not tired and is_on_floor() and not held.get("heavy", false)
		if running:
			pace = RUN
			wind = maxf(0.0, wind - dt / 5.5)
		if low:
			pace = minf(pace, 1.6)
		if held.get("heavy", false):
			pace = minf(pace, 2.9)
		if stuck > 0.0:
			pace = 0.0
		to = Vector3(p.x, 0, p.y).normalized().rotated(Vector3.UP, yaw) * pace
	stuck = maxf(0.0, stuck - dt)
	var flat := Vector3(velocity.x, 0, velocity.z)
	var fast := flat.length()
	if is_on_floor():
		var gain := 13.0 if to != Vector3.ZERO else 10.0
		if fast > 4.0 and to.dot(flat) < -0.3 * fast * to.length():  # turning round at full speed: the soles slide
			gain = 8.5
			if skid <= 0.0:
				Yard.did("skid")
				game.noise(global_position, 6.0, "sliding soles", self)
			skid = 0.4
		flat = flat.move_toward(to, gain * dt)
	else:
		flat = flat.move_toward(to, 3.0 * dt)
	velocity = Vector3(flat.x, velocity.y - 24.0 * dt if not is_on_floor() else -0.5, flat.z)
	if game.over_ladder(global_position) and (not is_on_floor() or k > 0.3 and to.z < -0.35 * to.length() and global_position.z < game.shaft.z + 0.2):
		climbing = true
		_going = -1.0 if tilt < -0.75 else 1.0
		Yard.did("ladder")
		return
	var was := velocity
	var y := global_position.y
	if is_on_wall() and is_on_floor():
		_over_edge(dt)
	move_and_slide()
	settle(self)
	for i in get_slide_collision_count():
		var c := get_slide_collision(i)
		var b := c.get_collider()
		if b is RigidBody3D and not b.freeze:
			var way := -c.get_normal()
			way.y = 0
			var into := was.dot(way)
			if into > 0.15 and way.length() > 0.3:
				var share := clampf(16.0 / b.mass, 0.12, 0.85)
				b.sleeping = false
				var v: Vector3 = b.linear_velocity
				var add := way.normalized() * maxf(0.0, into * share - v.dot(way.normalized()))
				b.apply_impulse(add * b.mass, c.get_position() - b.global_position)
				if b.mass > 20.0 and into > 0.5:
					game.pushing(b, dt)
				elif into > 2.4 and b.get_meta("knock", 0.0) < _clock:
					b.set_meta("knock", _clock + 1.0)
					game.noise(b.global_position, 5.0, "something knocked over", self)
		elif b != null and b.has_method("pushed") and "latched" in b:
			b.pushed(c.get_position(), was)
	if is_on_floor():
		if _air > 0.25:
			var deep := _peak - global_position.y
			_dip = clampf(deep * 0.12, 0.05, 0.35)
			if deep > 1.2:
				Yard.did("hard landing")
				game.noise(global_position, 9.0, "a fall", self)
			if deep > 4.6:
				struck((deep - 4.0) * 0.12, global_position + forward(), "fell too deep", 0.0)
		_air = 0.0
		_peak = global_position.y
	else:
		_air += dt
		_peak = maxf(_peak, y)
	_steps(dt)


## Low edges - a sill, the floor of the lift, a plank - are stepped over, as feet do.
func _over_edge(dt: float) -> void:
	var go := Vector3(velocity.x, 0, velocity.z) * dt
	if go.length() < 0.003:
		return
	go = go.normalized() * maxf(go.length(), 0.06)
	var hit := KinematicCollision3D.new()
	if not test_move(global_transform, go, hit) or hit.get_normal().y > 0.7 or hit.get_collider() is RigidBody3D:
		return
	var up := Vector3(0, 0.24, 0)
	if test_move(global_transform, up) or test_move(global_transform.translated(up), go):
		return
	if test_move(global_transform.translated(up + go), -up * 1.05, hit) and hit.get_normal().y > 0.7:
		var rise := up.y + hit.get_travel().y
		if rise > 0.002 and rise < 0.23:
			global_position.y += rise + 0.004


func _steps(dt: float) -> void:
	var v := Vector2(velocity.x, velocity.z).length() if is_on_floor() else 0.0
	stride += v * dt
	_bob = lerpf(_bob, clampf(v / BRISK, 0.0, 1.4), 1.0 - exp(-8.0 * dt))
	if stride - stepped > (0.76 if v < 4.1 else 1.1):
		stepped = stride
		var far := 0.0
		if low:
			Yard.did("sneak")
		elif v > 4.1:
			far = 11.0
		elif v > 2.6:
			far = 4.6
		elif v > 1.2:
			far = 2.2
		if game.on_creak(global_position):
			if low or v < 1.1:
				far = maxf(far, 1.5)
			else:
				far = maxf(far, 8.5)
				game.creaked(global_position)
		if far > 0.0:
			game.noise(global_position, far, "steps", self)


## On the ladder of the hidden shaft: toward the wall climbs, away from it steps off where there is a floor.
func _climb(dt: float) -> void:
	var p := Input.get_vector("left", "right", "forward", "back")
	var into := -Vector3(p.x, 0, p.y).rotated(Vector3.UP, yaw).z
	var s: Dictionary = game.shaft
	global_position.x = move_toward(global_position.x, s.x, 2.0 * dt)
	global_position.z = move_toward(global_position.z, s.z, 2.0 * dt)
	velocity = Vector3.ZERO
	var v := 0.0
	if into > 0.3:  # where one looked when taking hold of it says up or down; at an end it turns round
		if global_position.y >= s.floors[-1] - 0.02:
			_going = -1.0
		elif global_position.y <= s.floors[0] + 0.02:
			_going = 1.0
		v = 2.4 if _going > 0.0 else -3.0
	elif into < -0.3:
		var best: float = s.floors[0]
		for y in s.floors:
			if absf(global_position.y - y) < absf(global_position.y - best):
				best = y
		if absf(global_position.y - best) < 0.5:
			global_position = Vector3(s.x, best + 0.02, s.off)
			_peak = best
			climbing = false
			return
		v = 2.2 * _going  # on the way he was going, to the next floor
	if v != 0.0:
		_going = signf(v)
	var y_was := global_position.y
	global_position.y = clampf(global_position.y + v * dt, s.floors[0], s.floors[-1] + 0.05)
	if into < -0.3 and global_position.y == y_was:
		_going = -_going
	stride += absf(v) * dt
	_bob = 0.4 * absf(v)
	_peak = global_position.y
	if v < 0.0 and global_position.y <= s.floors[0] + 0.01:
		climbing = false


func _hiding(dt: float) -> void:
	running = false
	breath_held = Input.is_action_pressed("zl") and not tired
	if breath_held:
		wind = maxf(0.0, wind - dt / 7.0)
		if wind <= 0.0:
			tired = true
			game.noise(global_position, 3.5, "a gasp", self)
	else:
		wind = minf(1.0, wind + dt / 6.0)
		if wind > 0.3:
			tired = false
	if Input.is_action_just_pressed("zr"):
		game.flash()
	if Input.is_action_just_pressed("x"):
		game.leave_hiding()
	if Input.is_action_just_pressed("b"):
		torch = not torch


func _view(dt: float) -> void:
	var high := 0.92 * (LOW if low else TALL)
	if down > 0.0:
		high = 0.3
	eye_high = lerpf(eye_high, high, 1.0 - exp(-9.0 * dt)) if dt > 0.0 else high
	_dip = lerpf(_dip, 0.0, 1.0 - exp(-7.0 * dt))
	_kick = _kick.lerp(Vector3.ZERO, 1.0 - exp(-5.0 * dt))
	_shake = maxf(0.0, _shake - 1.5 * dt)
	var beat := stride * TAU / 1.5
	var bob := _bob * (0.028 if not running else 0.045)
	var breathe := 0.006 * sin(_clock * (1.6 + 3.0 * (1.0 - wind)))
	var at := global_position + Vector3(0, eye_high - _dip + bob * sin(2.0 * beat) + breathe, 0)
	var turn := Basis.from_euler(Vector3(tilt + _kick.x + 0.25 * _shake * _shake * sin(_clock * 61.0), yaw + 0.2 * _shake * _shake * sin(_clock * 47.0), _kick.z - 0.5 * bob * sin(beat) + (0.9 if down > 0.0 else 0.0)))
	if hidden:
		var k: float = hidden.get("in", 1.0)
		hidden["in"] = minf(1.0, k + dt * 2.4)
		var s := smoothstep(0.0, 1.0, k)
		at = (hidden.from as Vector3).lerp(hidden.eye + Vector3(0, breathe, 0), s)
		var off := clampf(wrapf(yaw - hidden.yaw, -PI, PI), -hidden.most, hidden.most)
		yaw = wrapf(hidden.yaw + off, -PI, PI)
		tilt = clampf(tilt, -0.35, 0.45)
		turn = Basis.from_euler(Vector3(tilt, yaw, 0))
	at += turn.x * bob * 0.6 * sin(beat)
	cam.global_transform = Transform3D(turn, at)
	if Heap.blind:
		return
	_seen(dt, beat)


## Only looks: hands, torch, flash.
func _seen(dt: float, beat: float) -> void:
	var near: float = game.fear()
	var on = torch and down <= 0.0 and not (hidden and hidden.kind == "wardrobe" and near > 0.4)
	var flick := 1.0
	if near > 0.35:  # the torch fails when it comes near
		flick = 1.0 - clampf((near - 0.35) * 1.4, 0.0, 0.85) * float(sin(_clock * 31.0) + sin(_clock * 17.3) > 0.55)
	beam.visible = on
	# the eye gets used to what is close: a wall before one's nose does not burn white
	var ray := PhysicsRayQueryParameters3D.create(cam.global_position, cam.global_position - cam.global_basis.z * 4.0 - cam.global_basis.y * 0.6, 1 | 8 | 32)
	var hit := get_world_3d().direct_space_state.intersect_ray(ray)
	var gap: float = 4.0 if hit.is_empty() else cam.global_position.distance_to(hit.position)
	_glare = lerpf(_glare, clampf(gap / 2.8, 0.34, 1.0), 1.0 - exp(-6.0 * dt))
	beam.light_energy = 12.0 * flick * _glare
	halo.light_energy = (0.95 if on else 0.3) * flick
	var hide_hands := not hidden.is_empty() or down > 0.0 or frozen
	hands.visible = not hide_hands
	_raise = maxf(0.0, _raise - dt * 2.2)
	_toss = maxf(0.0, _toss - dt * 2.6)
	var sway := Vector3(_sway.x, _sway.y, 0)
	var run_down := 0.05 if running else 0.0
	torch_look.transform = Transform3D(Basis.from_euler(Vector3(0.06 + _sway.y * 1.5, 0.1 + _sway.x * 2.0, 0.05)), Vector3(0.23, -0.2 - run_down, -0.4) + sway + Vector3(0.012 * _bob * sin(beat + 0.5), 0.012 * _bob * absf(sin(beat)), 0))
	var lift := smoothstep(0.0, 1.0, _raise)
	left.transform = Transform3D(Basis.from_euler(Vector3(-0.05 + _sway.y * 1.5, -0.22 * (1.0 - lift) + _sway.x * 2.0 + 0.15, -0.06)), Vector3(-0.24 + 0.14 * lift, -0.235 - run_down + 0.13 * lift + 0.2 * _toss, -0.4 - 0.25 * _toss) + sway + Vector3(-0.012 * _bob * sin(beat), 0.012 * _bob * absf(cos(beat)), 0))
	bulb.light_energy = maxf(0.0, bulb.light_energy - dt * 95.0)
	bulb.visible = bulb.light_energy > 0.01


func lift_camera() -> void:
	_raise = 1.0
	if bulb:
		bulb.light_energy = 14.0
		bulb.visible = true


func toss() -> void:
	_toss = 1.0


## What the left hand shows: the camera, a bottle, or something carried.
func hold(kind: String, node: Node3D = null, heavy := false) -> void:
	if held.has("node") and is_instance_valid(held.get("node")) and held.node is Node3D and held.get("look"):
		held.look.queue_free()
	held = {"kind": kind, "heavy": heavy} if kind else {}
	if kind and node:
		held.node = node
	if Heap.blind:
		return
	left.get_meta("cam").visible = kind == ""
	left.get_meta("bottle").visible = false


func carry_look(look: Node3D, at: Vector3, turn := Vector3.ZERO) -> void:
	if Heap.blind or look == null:
		return
	left.add_child(look)
	look.position = at
	look.rotation = turn
	held.look = look


## The last digits of a push between two bodies differ from run to run. Rounded off, two runs of the same game stay the same.
static func settle(b: CharacterBody3D) -> void:
	var p := b.global_position
	b.global_position = Vector3(snappedf(p.x, 0.0005), snappedf(p.y, 0.0001), snappedf(p.z, 0.0005))
	b.velocity = b.velocity.snapped(Vector3.ONE * 0.001)
