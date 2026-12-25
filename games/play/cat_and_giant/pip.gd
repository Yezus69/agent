extends "res://kit/hero.gd"
## Pip, as small as a thumb: runs with weight, skids, climbs cloth, hangs from edges, sails on a leaf, swims and dives,
## fights with a sewing needle, throws crumbs, carries one boat part at a time on the back.

const Make := preload("res://kit/items_make.gd")
const SETTINGS := {"tall": 1.7, "wide": 0.34, "run": 10.5, "walk": 3.8, "sneak": 1.8, "gain": 25.0, "brake": 26.0, "turn": 10.0,
	"jump": 2.0, "high_jump": 3.1, "air": 0.7, "ledge": true, "climb": 7.0, "swim": 4.4, "breath": 16.0, "glide": 2.5, "roll": 4.6, "roll_time": 0.46, "roll_safe": 0.36,
	"sprint": 14.0, "stamina": 5.0, "slide": 4.0, "weapon": "sword", "power": 0.25, "reach": 2.0, "heavy": 2.0, "block": false, "charge": 0.0, "lock": 16.0, "crouch": true, "carry": false, "push": 70.0,
	"fall_safe": 13.0, "fall_hurt": 0.035, "hard": 7.0, "dead": 1.6, "bottom": -14.0, "slope": 50.0, "step": 0.42, "mercy": 1.2}

signal crumb(from: Vector3, v: Vector3)
var game: Node3D
var burden := []  # the parts on its back, two at most
var crumbs := 3
var loud := 0.0  # how far away its noise can be heard now, metres
var soft_floor := false
var stride := 0.0  # 0 just started, 1 in full stride
var behind := 0  # how often it has pushed against the back of a cloth
var _going := Vector2.ZERO


func _init(model := "", changes := {}) -> void:
	var o := SETTINGS.duplicate(true)
	if model:
		o.model = model
	o.merge(changes, true)
	super("adventurer", o)


func _ready() -> void:
	super()
	pad.uses.append("y")


func _physics_process(d: float) -> void:
	var was_air := mode == "air"
	var high := _peak
	super(d)
	if ground_normal.y < 0.3:  # beside something that rolls the engine calls it floor and gives no normal: dividing by that is the end
		ground_normal = Vector3.UP
	if mode != "swim" and mode != "dead":
		breath = minf(1.0, breath + d / 1.5)
	loud = move_toward(loud, 0.0, 22.0 * d)
	var v := Vector2(velocity.x, velocity.z).length()
	if mode == "ground" and v > 0.7 * s.run and skidding <= 0.0:
		var way := Vector2(velocity.x, velocity.z) / v
		stride = clampf(stride + (0.8 if way.dot(_going) > 0.94 else -3.5) * d, 0.0, 1.0)
		_going = _going.lerp(way, 1.0 - exp(-7.0 * d))
	elif mode not in ["ground", "air", "roll"] or v < 0.4 * s.run:
		stride = 0.0
	if mode == "ground":
		var step := 2.0 if low or v < 2.2 else 1.15 * v
		loud = maxf(loud, step * (0.55 if soft_floor else 1.0))
		if was_air:
			loud = maxf(loud, clampf(4.0 + 1.5 * (high - global_position.y), 4.0, 24.0))
	elif mode == "roll" or skidding > 0.0:
		loud = maxf(loud, 9.0)
	if mode in ["ground", "air"] and pad.pressed("y") and crumbs > 0:
		crumbs -= 1
		look.act("throw", 0.35)
		did("throw at")
		crumb.emit(global_position + Vector3.UP * 1.5 + forward() * 0.5, forward() * 11.0 + Vector3.UP * 6.5 + Vector3(velocity.x, 0, velocity.z) * 0.6)


## Cloth holds one on its front only: behind it there is no way up, the edge it hangs from is in the way.
func _find_climb(f: Vector3) -> bool:
	var a: Vector3 = global_position + UP * 0.5 * s.tall
	var hit := _climb_ray(a, a + f * (s.wide + 0.28))
	if hit and hit.collider.has_meta("front") and hit.normal.dot(hit.collider.get_meta("front")) < 0.3:
		behind += 1
		if behind == 40 and game:
			game.hud.say("The back of the cloth is too smooth. Climb its front.")
		return false
	return super(f)


## Runs straight on: gets into its stride. Turns, jumps against things and climbing take it away again.
func _pace() -> float:
	var p := super()
	if p >= 0.98 * s.run:
		p = maxf(p, s.run * (1.0 + 0.36 * stride))
	return p * (1.0 - 0.04 * burden.size())


func shoulder(n: Node3D) -> void:
	burden.append(n)
	if n.get_parent():
		n.get_parent().remove_child(n)
	add_child(n)


func set_down(n: Node3D) -> void:
	burden.erase(n)
	remove_child(n)


func has(id: String) -> Node3D:
	for n in burden:
		if n.id == id:
			return n
	return null


## The leaf it sails on.
static func leaf() -> Node3D:
	var n := Node3D.new()
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var rows := 14
	for k in rows + 1:
		var t := float(k) / rows
		var half := 1.15 * pow(sin(PI * clampf(t * 0.94 + 0.05, 0.0, 1.0)), 0.75) * (1.0 - 0.25 * t)
		for i in 7:
			var u := (i / 6.0 - 0.5) * 2.0
			var edge := 1.0 + 0.07 * sin(t * 40.0) * absf(u)
			st.set_color(Color(0.33, 0.55, 0.15).lerp(Color(0.62, 0.78, 0.30), 0.6 * (1.0 - absf(u))) if i != 3 else Color(0.80, 0.88, 0.50))
			st.add_vertex(Vector3(u * half * edge, -0.12 + 0.42 * (1.0 - u * u) - 0.35 * t * t + 0.05 * absf(sin(u * 9.0)), (t - 0.45) * 2.7))
	for k in rows:
		for i in 6:
			var a := k * 7 + i
			for j in [a, a + 7, a + 1, a + 1, a + 7, a + 8]:
				st.add_index(j)
	st.generate_normals()
	var m := MeshInstance3D.new()
	m.mesh = st.commit()
	var q := StandardMaterial3D.new()
	q.vertex_color_use_as_albedo = true
	q.vertex_color_is_srgb = true
	q.cull_mode = BaseMaterial3D.CULL_DISABLED
	q.backlight_enabled = true
	q.backlight = Color(0.4, 0.5, 0.1)
	q.roughness = 0.6
	m.material_override = q
	n.add_child(m)
	var stem := Make.new()
	stem.color = Color(0.45, 0.55, 0.25)
	stem.tube("paint", Vector3(0, 0.2, 0.1), Vector3(0, -0.66, 0.05), 0.045)
	stem.tube("paint", Vector3(-0.3, -0.64, 0.05), Vector3(0.3, -0.64, 0.05), 0.04)
	n.add_child(stem.node())
	return n


static func needle() -> Node3D:
	var m := Make.new()
	m.color = Color(0.86, 0.88, 0.92)
	m.tube("shiny", Vector3(0, 0.1, 0), Vector3(0, 1.45, 0), 0.035, 8, 0.008)
	m.tube("shiny", Vector3(0, -0.16, 0), Vector3(0, 0.1, 0), 0.045, 8)
	m.ring("shiny", Transform3D(Basis(Vector3.RIGHT, PI / 2).scaled(Vector3(0.6, 1, 1.4)), Vector3(0, -0.3, 0)), 0.09, 0.028, 14)
	m.color = Color(0.75, 0.16, 0.14)
	m.coil("cloth", Vector3(0, -0.13, 0), 0.055, 0.2, 5.0, 0.022)
	return m.node()
