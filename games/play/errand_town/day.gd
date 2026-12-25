extends Node3D
## From noon to midnight: sun, sky, fog, lamps and windows by the hour. Looks only.

const Look := preload("res://kit/look.gd")
const HOURS := [[12.0, "noon"], [15.0, "afternoon"], [17.6, "afternoon"], [19.0, "sunset"], [20.2, "dusk"], [21.4, "night"], [24.0, "night"]]
var game
var town
var turn := 0.0
var pool := []
var spots := []
var globes := []
var glass: StandardMaterial3D
var globe: StandardMaterial3D
var _t := 0.0
var _was := -1.0


func start(turn_: float) -> void:
	turn = turn_
	if DisplayServer.get_name() == "headless":
		set_process(false)
		return
	for i in 9:
		var l := OmniLight3D.new()
		l.omni_range = 10.0
		l.omni_attenuation = 1.1
		l.light_color = Color("#ffc27a")
		l.light_energy = 0.0
		l.light_specular = 0.3
		add_child(l)
		pool.append(l)


func _mix(a: Dictionary, b: Dictionary, k: float) -> Dictionary:
	var o := {}
	o.sky = range(3).map(func(i): return Color(a.sky[i]).lerp(Color(b.sky[i]), k))
	o.sun = [lerpf(a.sun[0], b.sun[0], k), Color(a.sun[1]).lerp(Color(b.sun[1]), k), lerpf(a.sun[2], b.sun[2], k)]
	o.clouds = [0, Color(a.clouds[1]).lerp(Color(b.clouds[1]), k), Color(a.clouds[2]).lerp(Color(b.clouds[2]), k)]
	o.fog = [Color(a.fog[0]).lerp(Color(b.fog[0]), k), lerpf(a.fog[1], b.fog[1], k)]
	for n in ["fill", "self", "stars", "moon"]:
		o[n] = lerpf(a.get(n, 0.0), b.get(n, 0.0), k)
	return o


func _process(d: float) -> void:
	_t -= d
	if _t > 0.0 and absf(game.hour - _was) < 0.05:
		return
	_t = 0.25
	_was = game.hour
	var h: float = game.hour
	var i := 0
	while i < HOURS.size() - 2 and h > HOURS[i + 1][0]:
		i += 1
	var k := clampf((h - HOURS[i][0]) / (HOURS[i + 1][0] - HOURS[i][0]), 0.0, 1.0)
	var m := _mix(Look.OUTDOORS[HOURS[i][1]], Look.OUTDOORS[HOURS[i + 1][1]], k)
	var here = Look.here
	if here == null or here.env == null:
		return
	# the sun goes down between noon and eight, then the moon stands opposite
	var night := smoothstep(20.3, 21.2, h)
	var way := turn + (h - 15.0) * 0.16 + (PI * 0.8 if h > 20.4 else 0.0)
	var high: float = deg_to_rad(m.sun[0])
	var low := Vector3(sin(way), 0, cos(way))
	var up := maxf(high, deg_to_rad(17.0))
	here.sun.basis = Basis.looking_at(-(low * cos(up) + Vector3.UP * sin(up)))
	here.sun.light_color = m.sun[1]
	here.sun_power = 1.2 * m.sun[2] * (1.0 - 0.9 * clampf(1.0 - absf(h - 20.4) / 0.35, 0.0, 1.0))
	here.sun_power *= 1.0 + 0.7 * night
	here.sun.light_energy = here.sun_power
	if here.fill:
		here.fill.light_energy = 0.9 * m.self
		here.fill.light_color = Color("#a8bce8")
	var dark := smoothstep(18.6, 20.6, h)
	here.env.ambient_light_sky_contribution = lerpf(1.0, 0.3, dark)
	here.env.ambient_light_color = Color("#9db0e8")
	here.env.ambient_light_energy = lerpf(1.15 * m.fill, 0.95, dark)
	here.env.fog_light_color = m.fog[0]
	here.env.fog_density = 0.8 / m.fog[1]
	var s: ShaderMaterial = here.sky
	s.set_shader_parameter("top", m.sky[0])
	s.set_shader_parameter("side", m.sky[1])
	s.set_shader_parameter("ground", m.sky[2])
	s.set_shader_parameter("sun_way", (low * cos(high) + Vector3.UP * sin(high)).normalized())
	s.set_shader_parameter("sun_color", m.sun[1])
	s.set_shader_parameter("cloud_lit", m.clouds[1])
	s.set_shader_parameter("cloud_dark", m.clouds[2])
	s.set_shader_parameter("stars", m.stars)
	s.set_shader_parameter("moon", 1.0 if h > 20.4 else 0.0)
	s.set_shader_parameter("sun_size", 0.055 if h > 20.4 else 0.032)
	var lamps := smoothstep(18.3, 19.2, h)
	if glass:
		glass.emission_energy_multiplier = 1.5 * lamps
	if globe:
		globe.emission_energy_multiplier = 2.6 * lamps
	var eye: Vector3 = game.hero.global_position
	var some := spots.duplicate()
	some.sort_custom(func(a, b): return a.distance_squared_to(eye) < b.distance_squared_to(eye))
	for j in pool.size():
		pool[j].visible = j < some.size() and lamps > 0.01
		if j < some.size():
			pool[j].global_position = some[j]
			pool[j].light_energy = 2.6 * lamps * smoothstep(38.0, 26.0, some[j].distance_to(eye))
