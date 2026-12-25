extends SceneTree
## Draws small pictures of what is in the library, for the sheets. Started by yard/library.py:
##   editor --path <bare project> --script res://yard/library_show.gd -- list.json folder side
## list.json: [{"id": ..., "what": ..., "move": "walk", "at": 0.3, "near": 0.2}, ...]; folder/0.png, 1.png ... are the answers.
## Only id is needed. at: a share of the movement's length; near: only the uppermost fifth of the thing.

const MANY := 40
var lib: Node


func _initialize() -> void:
	work()


func work() -> void:
	await process_frame
	var a := OS.get_cmdline_user_args()
	var list: Array = JSON.parse_string(FileAccess.get_file_as_string(a[0]))
	var side := int(a[2])
	lib = load("res://yard/lib.gd").new()
	lib.name = "Lib"
	root.add_child(lib)
	var rooms := []
	for i in mini(MANY, list.size()):
		rooms.append(room(side))
	await process_frame
	for from in range(0, list.size(), MANY):
		var some := list.slice(from, from + MANY)
		var held := []
		for i in some.size():
			held.append(show(some[i], rooms[i], side))
		for i in 4:
			await process_frame
		await RenderingServer.frame_post_draw
		for i in some.size():
			rooms[i].get_texture().get_image().save_png("%s/%d.png" % [a[1], from + i])
			if is_instance_valid(held[i]):
				held[i].free()
	quit()


func room(side: int) -> SubViewport:
	var v := SubViewport.new()
	v.size = Vector2i(side, side)
	v.own_world_3d = true
	v.msaa_3d = Viewport.MSAA_4X
	v.render_target_update_mode = SubViewport.UPDATE_ALWAYS
	var e := WorldEnvironment.new()
	e.name = "Air"
	e.environment = Environment.new()
	e.environment.background_mode = Environment.BG_COLOR
	e.environment.background_color = Color(0.62, 0.68, 0.74)
	e.environment.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	e.environment.ambient_light_color = Color(0.72, 0.76, 0.85)
	e.environment.ambient_light_energy = 0.55
	e.environment.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	v.add_child(e)
	var s := DirectionalLight3D.new()
	s.name = "Sun"
	s.light_energy = 1.25
	s.shadow_enabled = true
	s.rotation = Vector3(-0.85, PI - 0.6, 0)
	v.add_child(s)
	var c := Camera3D.new()
	c.name = "Eye"
	c.fov = 32
	v.add_child(c)
	root.add_child(v)
	return v


func show(q: Dictionary, v: SubViewport, side: int) -> Node:
	var e: Dictionary = lib._one(q.id, q.get("what", "model"))
	if e.is_empty():
		push_error("No picture of '%s': the library does not have it" % q.id)
		return null
	var eye: Camera3D = v.get_node("Eye")
	var air: Environment = v.get_node("Air").environment
	air.background_mode = Environment.BG_COLOR
	eye.fov = 32
	if e.what == "model":
		var n: Node3D = lib.make(e)
		v.add_child(n)
		var p: AnimationPlayer = lib._player(n)
		if p:
			p.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_MANUAL
			var m: String = q.get("move", "idle")
			if p.has_animation(m):
				p.play(m)
				p.seek(p.get_animation(m).length * q.get("at", 0.3), true)
				p.advance(0.0)
		var b: AABB = lib._box(n)
		var r := b.size.length() / 2
		if q.has("move"):  # room for what an arm or a fall needs
			r = maxf(0.78 * b.size.y, 0.6 * maxf(b.size.x, b.size.z))
			b = AABB(Vector3(0, 0.5 * b.size.y, 0), Vector3.ZERO)
		if q.has("near"):  # only the upper part of it: near 0.2 is the uppermost fifth
			r = q.near * b.end.y
			b = AABB(Vector3(0, b.end.y - r * 0.5, 0), Vector3.ZERO)
		var way := Vector3(0.55, 0.42, -1.0).normalized()
		eye.near = 0.02 * r
		eye.far = 20 * r + 1
		eye.position = b.get_center() + way * r / sin(deg_to_rad(16)) * 0.98
		eye.look_at(b.get_center())
		return n
	if e.what == "surface":
		var n := Node3D.new()
		var mat: StandardMaterial3D = lib.surface(e.id, null, 1.0)
		for k in 2:
			var m := MeshInstance3D.new()
			m.mesh = SphereMesh.new() if k == 0 else BoxMesh.new()
			if k == 0:
				m.mesh.radius = 0.55
				m.mesh.height = 1.1
				m.position = Vector3(0, 0.55, 0)
			else:
				m.mesh.size = Vector3(3, 0.2, 3)
				m.position = Vector3(0, -0.1, 0)
			m.material_override = mat
			n.add_child(m)
		v.add_child(n)
		eye.near = 0.05
		eye.far = 50
		eye.position = Vector3(0.9, 1.5, -2.6)
		eye.look_at(Vector3(0, 0.38, 0))
		return n
	if e.what == "sky":
		var n := Node3D.new()
		v.add_child(n)
		air.background_mode = Environment.BG_SKY
		air.background_energy_multiplier = 0.6
		air.sky = lib.sky(e.id)
		eye.near = 0.05
		eye.far = 50
		eye.position = Vector3.ZERO
		var d: Vector3 = -air.sky.get_meta("sun")  # a little beside the sun
		eye.look_at((Vector3(d.x, 0, d.z).normalized().rotated(Vector3.UP, 0.8) + Vector3(0, 0.35, 0)).normalized() if Vector2(d.x, d.z).length() > 0.05 else Vector3(0, 0.35, -1))
		eye.fov = 85
		return n
	if e.what == "icon":
		var t := TextureRect.new()
		t.texture = lib.icon(e.id)
		t.expand_mode = TextureRect.EXPAND_IGNORE_SIZE
		t.size = Vector2(side, side)
		v.add_child(t)
		return t
	var t := Label.new()
	t.text = "Gold 125\nPress A!"
	t.add_theme_font_override("font", lib.font(e.id))
	t.add_theme_font_size_override("font_size", side / 6)
	t.position = Vector2(6, side / 5.0)
	v.add_child(t)
	return t
