extends "res://play/errand_town/walker.gd"
## The night watchman: after nine nobody may be in the streets. He sees what his lantern shows him.

var game
var state := "home"
var beat := []  # the names of the spots he walks to in turn
var turn := 0
var t := 0.0
var sees := 0.0
var cone: MeshInstance3D
var light: SpotLight3D
const FAR := 8.0
const WIDE := 0.62  # radians to each side


func start(spots: Array) -> void:
	beat = spots
	body("people/ranger_man", 1.8, 0.32, {"MI_Ranger": Color("#5a78a8")})
	at(town.p.spots[beat[0]].at)
	visible = false
	solid.disabled = true
	Yard.thing(self, "watchman", {"hurts": true, "size": Vector3(0.7, 1.8, 0.7)})
	if seen:
		var q := Lib.make("lantern/oil_lamp_3df2a8d0", 0.4)
		q.position = Vector3(0.42, 0.85, -0.35)
		add_child(q)
		light = SpotLight3D.new()
		light.position = Vector3(0.3, 1.5, -0.3)
		light.rotation.x = -0.32
		light.spot_range = 12.0
		light.spot_angle = 40.0
		light.light_color = Color("#ffd890")
		light.light_energy = 5.0
		add_child(light)
		var s := SurfaceTool.new()
		s.begin(Mesh.PRIMITIVE_TRIANGLES)
		for i in 12:
			var a := lerpf(-WIDE, WIDE, i / 12.0)
			var b := lerpf(-WIDE, WIDE, (i + 1) / 12.0)
			for v in [[0.0, 0.0], [a, FAR], [b, FAR]]:
				s.set_color(Color(1, 1, 1, 0.30 if v[1] == 0.0 else 0.0))
				s.add_vertex(Vector3(sin(v[0]) * v[1], 0.06, -cos(v[0]) * v[1]))
		cone = MeshInstance3D.new()
		cone.mesh = s.commit()
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.vertex_color_use_as_albedo = true
		m.albedo_color = Color("#ffdf90")
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		cone.material_override = m
		add_child(cone)


func _physics_process(d: float) -> void:
	if state == "home":
		if game.hour >= 21.0 and gap(game.hero) > 14.0:
			state = "beat"
			visible = true
			solid.disabled = false
			game.hud.say("Nine o'clock. The watchman is out.", "lantern flame")
			Yard.did("night falls")
		elif game.hour >= 21.0:  # he starts where nobody stands
			turn = (turn + 1) % beat.size()
			at(town.p.spots[beat[turn]].at)
		return
	var h: Node3D = game.hero
	var far := gap(h)
	var o: Vector3 = global_transform.affine_inverse() * h.global_position
	var side := absf(atan2(o.x, -o.z))
	var in_light: bool = far < FAR and side < WIDE and absf(o.y) < 1.8 and h.mode != "dead" and h.safe <= 0.0
	if in_light and (not h.low or far < 3.5):
		sees = minf(1.0, sees + d * (1.1 + 1.2 * Yard.hard) * (1.6 - far / FAR))
	elif far < 1.6 and absf(o.y) < 1.5 and not h.low:
		sees = minf(1.0, sees + 2.0 * d)
	else:
		sees = maxf(0.0, sees - 0.6 * d)
	t += d
	match state:
		"beat":
			clip = "walk"
			pace = 1.7 + 0.5 * Yard.hard
			if sees > 0.25:
				way = []
				look_to(h.global_position)
				clip = "idle"
			elif way.is_empty():
				turn = (turn + 1) % beat.size()
				way = town.route(global_position, beat[turn])
			walk(d)
			if sees >= 1.0:
				state = "chase"
				t = 0.0
				game.hud.say("Halt! Who goes there?", "lantern flame")
				Yard.did("chased")
		"chase":
			clip = "run"
			pace = 4.9 + 0.7 * Yard.hard
			if absf(h.global_position.y - global_position.y) > 1.5 or town.on_mole(h.global_position):
				way = town.route(global_position, town.near(h.global_position)) if int(t * 60.0) % 30 == 0 else way
			else:
				way = [Vector3(h.global_position.x, global_position.y, h.global_position.z)]
			walk(d)
			if far < 1.5:
				state = "strike"
				t = 0.0
			elif t > 5.0 + 2.0 * Yard.hard or far > 13.0:
				state = "tired"
				t = 0.0
				sees = 0.0
				Yard.did("shake off")
		"strike":
			clip = "attack1"
			look_to(h.global_position)
			way = []
			walk(d)
			if t > 0.42 and t - d <= 0.42 and far < 1.9:
				h.take_hit(0.2, self, "struck by the night watchman", 7.0)
			if t > 1.0:
				state = "tired"
				t = 0.0
				sees = 0.0
		"tired":
			clip = "idle"
			way = []
			walk(d)
			sees = 0.0
			if t > 3.5:
				state = "beat"
				way = town.route(global_position, beat[turn])
	clip_speed = 1.3 if clip == "run" else 1.0
	show_clip()
