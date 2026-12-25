extends Node3D
## A lamp of the house: seen, switched, and known to everybody who asks how bright it is somewhere.
## kinds: ceiling chandelier sconce desk works (under a cellar ceiling) street alarm

const WARM := Color(1.0, 0.80, 0.55)
const MODELS := {"chandelier": ["lighting/chandelier_01", 0.85], "works": ["lighting/hanging_industrial_lamp", 0.7], "ball": ["lighting/modern_ceiling_lamp_01", 0.62], "lantern": ["lighting/lantern_chandelier_01", 0.72]}

static var seen := DisplayServer.get_name() != "headless"
static var glows := {}

var kind := "ceiling"
var reach := 6.0  ## metres over the floor it lights
var power := 1.0
var room := -1
var color := WARM
var high := 3.4  ## metres above the floor
var spot: SpotLight3D
var round_: OmniLight3D
var shining := []
var on := true:
	set(v):
		on = v
		for n in shining:
			n.visible = v
		if spot:
			spot.visible = v
		if round_:
			round_.visible = v


func _init(kind_ := "ceiling", how := {}) -> void:
	kind = kind_
	for k in how:
		set(k, how[k])


func _ready() -> void:
	if not seen:
		return
	match kind:
		"ceiling", "ball", "works", "lantern", "chandelier":
			var drop := 0.12
			if MODELS.has(kind):
				var m: Node3D = Lib.make(MODELS[kind][0], MODELS[kind][1] * (2.6 if high > 5.0 else 1.0))
				drop = Lib.size(m).y
				m.position.y = -drop
				add_child(m)
				for x in m.find_children("*", "MeshInstance3D", true, false):
					x.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
					x.visibility_range_begin = 1.5  # out of the way of the camera
			else:
				var d := MeshInstance3D.new()
				d.mesh = CylinderMesh.new()
				d.mesh.top_radius = 0.3
				d.mesh.bottom_radius = 0.24
				d.mesh.height = 0.1
				d.position.y = -0.05
				d.material_override = _glow(color, 1.6)
				d.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
				add_child(d)
				shining.append(d)
			spot = SpotLight3D.new()
			spot.basis = Basis.looking_at(Vector3.DOWN, Vector3.FORWARD)
			spot.position.y = -0.15
			spot.spot_range = high + reach
			spot.spot_angle = clampf(rad_to_deg(atan2(reach, high - 0.4)), 40.0, 68.0)
			spot.spot_angle_attenuation = 0.75
			spot.spot_attenuation = 0.8
			spot.light_energy = 5.5 * power * (1.7 if high > 5.0 else 1.0)
			spot.light_color = color
			spot.shadow_blur = 1.4
			spot.shadow_bias = 0.05
			spot.distance_fade_enabled = true
			spot.distance_fade_begin = 34.0
			spot.distance_fade_length = 8.0
			add_child(spot)
			_round(Vector3(0, -minf(0.55, drop * 0.6 + 0.1), 0), 1.5 * power, minf(8.5, reach + 2.2))
		"sconce":
			var m := MeshInstance3D.new()
			m.mesh = CylinderMesh.new()
			m.mesh.top_radius = 0.13
			m.mesh.bottom_radius = 0.08
			m.mesh.height = 0.24
			m.position = Vector3(0, 0, -0.14)
			m.material_override = _glow(color, 1.8)
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			add_child(m)
			shining.append(m)
			var arm := MeshInstance3D.new()
			arm.mesh = BoxMesh.new()
			arm.mesh.size = Vector3(0.09, 0.2, 0.12)
			arm.position = Vector3(0, -0.12, -0.05)
			arm.material_override = _brass()
			add_child(arm)
			_round(Vector3(0, 0.05, -0.42), 1.5 * power, reach + 0.8)
		"desk":
			_round(Vector3(0, 0.3, 0), 1.2 * power, reach)
		"street":
			_round(Vector3.ZERO, 2.4 * power, reach * 1.25)
	on = on


func _round(at: Vector3, strong: float, far: float) -> void:
	round_ = OmniLight3D.new()
	round_.position = at
	round_.light_color = color
	round_.light_energy = strong
	round_.omni_range = far
	round_.omni_attenuation = 1.1
	round_.light_specular = 0.4
	round_.distance_fade_enabled = true
	round_.distance_fade_begin = 30.0
	round_.distance_fade_length = 8.0
	add_child(round_)


static func _glow(c: Color, strong: float) -> StandardMaterial3D:
	var k := "%s %.1f" % [c.to_html(), strong]
	if not glows.has(k):
		var m := StandardMaterial3D.new()
		m.albedo_color = c
		m.emission_enabled = true
		m.emission = c
		m.emission_energy_multiplier = strong
		glows[k] = m
	return glows[k]


static func _brass() -> StandardMaterial3D:
	if not glows.has("brass"):
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.72, 0.55, 0.28)
		m.metallic = 0.8
		m.roughness = 0.35
		glows.brass = m
	return glows.brass


## How bright it is at a point on the floor below or beside it, 0 to 1, walls not counted.
func at(q: Vector3) -> float:
	if not on:
		return 0.0
	var d := Vector2(q.x - global_position.x, q.z - global_position.z).length()
	if q.y > global_position.y + 0.5 or q.y < global_position.y - high - 1.5:
		return 0.0
	return clampf(1.25 - d / reach, 0.0, 1.0)
