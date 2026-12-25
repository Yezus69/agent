extends Node
## DAY, NIGHT AND STORM. The clock decides (who hunts, who freezes, what the rain drowns); the colours only follow it.

const Look := preload("res://kit/look.gd")
const LONG := 360.0  # seconds from one morning to the next: about three minutes of day, three of night
const HOURS := [[0.0, "dawn"], [0.05, "morning"], [0.17, "noon"], [0.33, "afternoon"], [0.44, "sunset"], [0.5, "dusk"], [0.57, "night"], [0.92, "night"], [0.98, "dawn"], [1.0, "dawn"]]

var g: Node3D
var hour := 0.06  # share of a whole day
var day := 1
var storm := 0.0  # 0 none, 1 in the middle of it
var storm_at := 150.0  # seconds of play until it comes
var storm_long := 40.0
var age := 0.0
var wind := Vector3.ZERO
var warned := false
var bolt := 5.0  # seconds to the next lightning
var hasten := 1.0  # sleeping makes time run

var _rain: MeshInstance3D
var _rain_paint: ShaderMaterial
var _tables := {}
var _way := 0.0
var _dark_in := 0.0  # the eye is in the cave
var _was := -1.0


func _init(game: Node3D, r: RandomNumberGenerator) -> void:
	g = game
	hour = r.randf_range(0.02, 0.09)
	storm_at = r.randf_range(95.0, 230.0)
	storm_long = lerpf(28.0, 55.0, Yard.hard)
	_way = r.randf() * TAU
	wind = Vector3(sin(_way), 0, cos(_way))


func night() -> bool:
	return hour > 0.52 and hour < 0.965


func dusk() -> bool:
	return hour > 0.45 and hour <= 0.52


func raining() -> bool:
	return storm > 0.35


## In the middle of a storm no fire can be lit, on hard islands.
func too_wet() -> bool:
	return storm > 0.9 and Yard.hard > 0.6


func rain_left() -> float:
	return maxf(0.0, storm_at + storm_long + 9.0 - age)


## Seconds until this hour comes.
func until(h: float) -> float:
	return fposmod(h - hour, 1.0) * LONG


func _physics_process(d: float) -> void:
	d *= hasten
	age += d
	var before := hour
	hour += d / LONG
	if hour >= 1.0:
		hour -= 1.0
		day += 1
		g.screen.say("Day %d" % day, "sun")
	if before <= 0.45 and hour > 0.45:
		g.screen.say("The sun goes down. Make a fire, wolves fear it!", "moon")
	if before <= 0.52 and hour > 0.52:
		Yard.did("night falls")
		g.howl()
	var t := age - storm_at
	storm = clampf(t / 9.0, 0.0, 1.0) * clampf((storm_long + 9.0 - t) / 9.0, 0.0, 1.0)
	if t > -12.0 and not warned:
		warned = true
		g.screen.say("Black clouds: a storm is coming!", "lightning-storm")
	if t > storm_long + 40.0 and Yard.hard > 0.45:  # on hard islands it comes again
		storm_at = age + 110.0
		warned = false
	if storm > 0.6:
		bolt -= d
		if bolt <= 0.0:
			bolt = Yard.r.randf_range(4.0, 9.0)
			Look.flash(Color(0.85, 0.9, 1.0, 0.5), 0.3)
			Look.shake(0.05, 0.3)


# ---- only looks -----------------------------------------------------------------------------------------------------------
func dress() -> void:
	if Look.blind:
		return
	for k in Look.OUTDOORS:
		var o: Dictionary = Look.OUTDOORS[k]
		_tables[k] = {"top": Color(o.sky[0]), "side": Color(o.sky[1]), "ground": Color(o.sky[2]), "sun_color": Color(o.sun[1]), "sun": float(o.sun[2]), "cover": float(o.clouds[0]), "cloud_lit": Color(o.clouds[1]), "cloud_dark": Color(o.clouds[2]),
			"fog": Color(o.fog[0]), "far": float(o.fog[1]), "shade": Color(o.tone[0]), "light": Color(o.tone[1]), "colors": float(o.tone[2]), "contrast": float(o.tone[3]), "fill": float(o.fill), "self": float(o.self),
			"moon": float(o.get("moon", 0.0)), "stars": float(o.get("stars", 0.0)), "nebula": float(o.get("nebula", 0.0))}
	_rain_paint = ShaderMaterial.new()
	_rain_paint.shader = Look.AIR
	for k in {"form": 0, "color": Color("c4d4ec78"), "color_b": Color("c4d4ec5c"), "fall": Vector3(wind.x * 4.5, -15.0, wind.z * 4.5), "size": Vector2(0.013, 0.45), "swing": 0.0, "turn": 0.0, "power": 1.0, "box": Vector3(26, 13, 26), "indoors": 0.0, "share": 0.0}:
		_rain_paint.set_shader_parameter(k, {"form": 0, "color": Color("c4d4ec78"), "color_b": Color("c4d4ec5c"), "fall": Vector3(wind.x * 4.5, -15.0, wind.z * 4.5), "size": Vector2(0.013, 0.45), "swing": 0.0, "turn": 0.0, "power": 1.0, "box": Vector3(26, 13, 26), "indoors": 0.0, "share": 0.0}[k])
	_rain = MeshInstance3D.new()
	_rain.mesh = Look.faces(3200)
	_rain.material_override = _rain_paint
	_rain.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_rain.visible = false
	add_child(_rain)
	_show()


func _process(_d: float) -> void:
	if not Look.blind and Engine.get_process_frames() % 6 == 0:
		_show()


func _mix(a: Dictionary, b: Dictionary, k: float) -> Dictionary:
	var o := {}
	for i in a:
		o[i] = a[i].lerp(b[i], k) if a[i] is Color else lerpf(a[i], b[i], k)
	return o


func _show() -> void:
	var l: Node3D = Look.here
	if not is_instance_valid(l) or l.env == null:
		return
	var i := 0
	while i < HOURS.size() - 2 and HOURS[i + 1][0] <= hour:
		i += 1
	var t := smoothstep(0.0, 1.0, (hour - HOURS[i][0]) / (HOURS[i + 1][0] - HOURS[i][0]))
	var m := _mix(_tables[HOURS[i][1]], _tables[HOURS[i + 1][1]], t)
	var dark := night()
	if storm > 0.0:
		var s: Dictionary = _tables.storm.duplicate()
		if m.moon > 0.5:
			for k in ["top", "side", "cloud_lit", "cloud_dark", "fog"]:
				s[k] = s[k].darkened(0.55)
			s.sun *= 0.8
			s.moon = 1.0
		m = _mix(m, s, storm * 0.9)
	var cam := g.get_viewport().get_camera_3d()
	var under: bool = cam != null and g.isle.inside.grow(-0.6).has_point(cam.global_position)
	_dark_in = move_toward(_dark_in, 1.0 if under else 0.0, 0.09)
	# the sun goes from one side to the other, then the moon
	var part := clampf((hour + 0.03) / 0.54, 0.0, 1.0) if not dark else clampf((hour - 0.52) / 0.45, 0.0, 1.0)
	var high := deg_to_rad(lerpf(13.0, 58.0 if not dark else 48.0, sin(part * PI)))
	var turn := _way + lerpf(-1.25, 1.25, part)
	var way := Vector3(sin(turn) * cos(high), sin(high), cos(turn) * cos(high))
	for k in ["top", "side", "ground", "sun_color", "cover", "cloud_lit", "cloud_dark", "moon", "stars", "nebula"]:
		l.sky.set_shader_parameter(k, m[k])
	l.sky.set_shader_parameter("sun_way", way)
	l.sky.set_shader_parameter("sun_size", 0.055 if dark else 0.034)
	l.sky.set_shader_parameter("sun_glow", 0.65 * (1.0 - 0.7 * storm))
	l.sun.basis = Basis.looking_at(-way, Vector3.UP)
	l.sun.light_color = m.sun_color
	l.sun.light_energy = 1.2 * m.sun
	l.sun.shadow_opacity = lerpf(0.92, 0.55, storm)
	l.env.ambient_light_energy = 0.72 * m.fill * lerpf(1.0, 0.24, _dark_in) * l.dress_of.get("lift", 1.0)
	l.env.fog_light_color = Look._paler(m.fog, 0.3).lerp(Color("1a1c22"), _dark_in)
	l.env.fog_density = lerpf(1.3 / maxf(m.far * lerpf(1.0, 0.7, storm), 14.0), 0.02, _dark_in)
	l.env.background_energy_multiplier = 1.0
	if l.fill:
		l.fill.light_color = Color(m.side).lerp(Color.WHITE, 0.6)
		l.fill.light_energy = lerpf(m.self, 0.35, _dark_in)
	if l.screen:
		l.screen.set_shader_parameter("shade", m.shade)
		l.screen.set_shader_parameter("light", m.light)
		l.screen.set_shader_parameter("colors", l.dress_of.screen.get("colors", 1.0) * m.colors)
		l.screen.set_shader_parameter("contrast", l.dress_of.screen.get("contrast", 1.0) * m.contrast)
	_rain.visible = storm > 0.05 and _dark_in < 0.5
	_rain_paint.set_shader_parameter("share", storm)
	if absf(storm - _was) > 0.02:
		_was = storm
		for w in g.grounds:
			w.set_shader_parameter("wet", 0.9 * storm)
		for w in g.seas:
			w.set_shader_parameter("waves", 1.0 + 1.4 * storm)
