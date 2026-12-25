extends RefCounted

const Boss := preload("res://kit/boss.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Marks := preload("res://kit/marks.gd")

const HOUR_NAMES := ["Morning", "Noon", "Evening", "Night"]
const HOUR_MOODS := {
	0: {"top": "#2f73cf", "side": "#c4dcee", "ground": "#6e7466", "sun_col": "#ffe8c8", "sun_elev": 32.0, "sun_energy": 2.35, "fog": "#c0d6e8", "fog_far": 240.0, "fill": 0.95, "stars": 0.0, "moon": 0.0, "lamps": 0.0, "cloud_lit": "#ffffff", "cloud_dark": "#93a9c8"},
	1: {"top": "#1862c8", "side": "#9cd0ee", "ground": "#6b786c", "sun_col": "#fff7e6", "sun_elev": 62.0, "sun_energy": 2.65, "fog": "#aad0ea", "fog_far": 280.0, "fill": 1.0, "stars": 0.0, "moon": 0.0, "lamps": 0.0, "cloud_lit": "#ffffff", "cloud_dark": "#8ba8ca"},
	2: {"top": "#3a4c8c", "side": "#ff9854", "ground": "#5a4642", "sun_col": "#ffba7c", "sun_elev": 14.0, "sun_energy": 2.35, "fog": "#e4aa82", "fog_far": 175.0, "fill": 0.92, "stars": 0.25, "moon": 0.0, "lamps": 1.0, "cloud_lit": "#ffb87c", "cloud_dark": "#6d527a"},
	3: {"top": "#0b173a", "side": "#2b4578", "ground": "#141d2e", "sun_col": "#9ab8f4", "sun_elev": 38.0, "sun_energy": 1.15, "fog": "#1f3258", "fog_far": 135.0, "fill": 1.35, "stars": 1.0, "moon": 1.0, "lamps": 1.8, "cloud_lit": "#5e78aa", "cloud_dark": "#101a34"},
	"storm": {"top": "#283244", "side": "#586878", "ground": "#2a3038", "sun_col": "#a8bed4", "sun_elev": 44.0, "sun_energy": 0.95, "fog": "#4d5c6c", "fog_far": 95.0, "fill": 1.2, "stars": 0.0, "moon": 0.0, "lamps": 1.6, "cloud_lit": "#7c8ba0", "cloud_dark": "#222938"},
	"dawn": {"top": "#3868b8", "side": "#ffbe88", "ground": "#6e6258", "sun_col": "#ffd8a4", "sun_elev": 22.0, "sun_energy": 2.5, "fog": "#ecc8aa", "fog_far": 240.0, "fill": 1.0, "stars": 0.0, "moon": 0.0, "lamps": 0.0, "cloud_lit": "#ffe0c0", "cloud_dark": "#8a7ea6"},
	"volcano": {"top": "#2b161c", "side": "#c46238", "ground": "#34201c", "sun_col": "#ffa874", "sun_elev": 26.0, "sun_energy": 1.9, "fog": "#8e523a", "fog_far": 120.0, "fill": 1.15, "stars": 0.0, "moon": 0.0, "lamps": 1.0, "cloud_lit": "#d88052", "cloud_dark": "#321c22"},
	"iceberg": {"top": "#4c86bc", "side": "#d8eaf4", "ground": "#a8c0d0", "sun_col": "#fff2e0", "sun_elev": 28.0, "sun_energy": 2.0, "fog": "#cde0ec", "fog_far": 165.0, "fill": 0.95, "stars": 0.0, "moon": 0.0, "lamps": 0.0, "cloud_lit": "#ffffff", "cloud_dark": "#9ab4cc"},
	"mine": {"top": "#1c283e", "side": "#344e6c", "ground": "#1a202c", "sun_col": "#8cc8e8", "sun_elev": 52.0, "sun_energy": 1.05, "fog": "#283e56", "fog_far": 90.0, "fill": 1.35, "stars": 0.0, "moon": 0.0, "lamps": 1.5, "cloud_lit": "#486888", "cloud_dark": "#182436"},
}


static func apply_mood(mood_key, town_lamps: Array, azimuth_deg := 35.0) -> void:
	if Look.blind or not is_instance_valid(Look.here):
		return
	var lh := Look.here
	var m: Dictionary = HOUR_MOODS.get(mood_key, HOUR_MOODS[0])
	if lh.sky:
		var elev := deg_to_rad(m.sun_elev)
		var az := deg_to_rad(azimuth_deg)
		var way := Vector3(0, sin(elev), -cos(elev)).rotated(Vector3.UP, az)
		lh.sky.set_shader_parameter("top", Color(m.top))
		lh.sky.set_shader_parameter("side", Color(m.side))
		lh.sky.set_shader_parameter("ground", Color(m.ground))
		lh.sky.set_shader_parameter("sun_color", Color(m.sun_col))
		lh.sky.set_shader_parameter("sun_way", way)
		lh.sky.set_shader_parameter("cloud_lit", Color(m.cloud_lit))
		lh.sky.set_shader_parameter("cloud_dark", Color(m.cloud_dark))
		lh.sky.set_shader_parameter("stars", m.stars)
		lh.sky.set_shader_parameter("moon", m.moon)
		lh.sky.set_shader_parameter("photo_light", 0.0)
		lh.sky.set_shader_parameter("sun_size", 0.055 if m.moon > 0.5 else 0.036)
		lh.sky.set_shader_parameter("sun_glow", 0.7 if m.moon < 0.5 else 0.3)
		if lh.sun:
			var low := Vector3(way.x, 0, way.z).normalized()
			var up := maxf(asin(clampf(way.y, -1, 1)), deg_to_rad(18.0))
			lh.sun.basis = Basis.looking_at(-(low * cos(up) + Vector3.UP * sin(up)), Vector3.UP)
			lh.sun.light_color = Color(m.sun_col)
			lh.sun_power = 1.1 * m.sun_energy * lh.dress_of.get("dim", 1.0)
			lh.sun.light_energy = lh.sun_power
	if lh.env:
		lh.env.fog_light_color = Color(m.fog)
		lh.env.fog_density = 1.6 / maxf(m.fog_far, 30.0)
		lh.env.ambient_light_energy = 0.72 * m.fill * lh.dress_of.get("lift", 1.0)
	for lamp in town_lamps:
		if is_instance_valid(lamp):
			lamp.light_energy = 2.6 * m.lamps
			lamp.visible = m.lamps > 0.05


class StormBoss extends Boss:
	signal storm_phase(num: int)
	signal storm_beaten()
	var crown_center := Vector3.ZERO
	var crown_radius := 10.6
	var storm_phase_num := 1
	var gale_timer := 0.0
	var _hit_cd := 0.0
	var _active := false
	var _on_gale := Callable()

	func _init(center: Vector3, radius := 10.6, on_gale := Callable()) -> void:
		crown_center = center
		crown_radius = radius
		_on_gale = on_gale
		var h_count := 15.0 + 9.0 * Yard.hard
		var cfg := {
			"look": ["ultimate_monsters/dragon_evolved", "ultimate_monsters/bluedemon"],
			"title": "Skallor, Lord of the Squall",
			"tall": 3.3,
			"wide": 1.05,
			"hearts": h_count,
			"weight": 8.0,
			"poise": 99.0,
			"flies": 0.45,
			"walk": 2.4,
			"run": 4.4,
			"turn": 4.0,
			"gap": 0.95 - 0.35 * Yard.hard,
			"arena": 12.5,
			"bleeds": "magic",
			"burns": false,
			"tint": Color(0.55, 0.72, 1.0),
			"attacks": [
				{"name": "swipe", "clip": "attack1", "wind": 0.58, "reach": 2.9, "arc": 140.0, "hurts": 0.16, "push": 6.5, "rest": 0.75},
				{"name": "wave", "do": "slam", "clip": "heavy", "wind": 0.88, "reach": 2.7, "wave": 9.8, "hurts": 0.18, "rest": 1.1, "mark": true, "wait": 3.5, "push": 7.5},
				{"name": "orb", "do": "shoot", "shot": "magic", "clip": "attack1", "wind": 0.75, "far": 18.0, "hurts": 0.16, "rest": 0.7, "wait": 2.8, "with": {"wide": 0.42, "orb": 0.42, "speed": 9.2, "back": true, "colour": Color("#62d8ff")}, "odds": 1.8},
			],
			"phases": [
				{
					"below": 0.67,
					"run": 5.0,
					"gap": 0.75 - 0.25 * Yard.hard,
					"armour": 0.65,
					"tint": Color(1.0, 0.72, 0.32),
					"calls_in": ["ghost", 1],
					"more": [
						{"name": "charge", "do": "charge", "clip": "attack2", "wind": 0.85, "dash": 11.5, "long": 14.0, "near": 3.0, "far": 15.0, "reach": 1.35, "hurts": 0.2, "push": 9.0, "open": 2.6, "rest": 0.9, "mark": true, "red": true, "wait": 4.0, "odds": 1.8},
					],
				},
				{
					"below": 0.34,
					"run": 5.5,
					"gap": 0.62 - 0.2 * Yard.hard,
					"armour": 0.55,
					"tint": Color(1.0, 0.35, 0.25),
					"more": [
						{"name": "rain", "do": "rain", "clip": "cheer", "wind": 0.85, "far": 18.0, "count": 6, "rest": 1.0, "wait": 5.5, "hurts": 0.18},
					],
				},
			],
		}
		super("dragon", cfg)

	func activate_boss() -> void:
		_active = true
		visible = true
		global_position = crown_center + Vector3(0, 0.2, -3.5)
		middle = crown_center
		open_fight()

	func _ready() -> void:
		super()
		phase.connect(func(_b, num: int):
			storm_phase_num = num + 1
			Yard.did("boss phase")
			storm_phase.emit(storm_phase_num)
			if DisplayServer.get_name() != "headless":
				Look.flash(Color("#a8d8ff"), 0.55, 0.35)
				Look.shake(0.35, 0.4)
		)
		died.connect(func(_b):
			storm_beaten.emit()
		)
		visible = false

	func take_hit(share: float, from, why := "", push := 3.0) -> bool:
		if not _active or dead or _hit_cd > 0.0:
			return false
		_hit_cd = 0.42
		return super.take_hit(share, from, why, push)

	func _physics_process(d: float) -> void:
		if not _active:
			return
		_hit_cd = maxf(0.0, _hit_cd - d)
		super(d)
		if dead:
			return
		# Keep boss safely inside the lighthouse crown parapet
		var off := global_position - crown_center
		var flat := Vector2(off.x, off.z)
		if flat.length() > crown_radius - 1.2:
			flat = flat.normalized() * (crown_radius - 1.2)
			global_position.x = crown_center.x + flat.x
			global_position.z = crown_center.z + flat.y
			if mode == "hit" and now.get("do", "") == "charge":
				mode = "open"
				time = 0.0
				if DisplayServer.get_name() != "headless":
					Marks.dizzy(self, tall + 0.4, 2.6)
		if global_position.y < crown_center.y - 1.0:
			global_position.y = crown_center.y + 0.2
		# Periodic storm gale push in Phase 2 & 3
		if storm_phase_num >= 2:
			gale_timer += d
			if gale_timer > (7.5 if storm_phase_num == 2 else 5.5):
				gale_timer = 0.0
				if _on_gale.is_valid():
					_on_gale.call(global_position)
