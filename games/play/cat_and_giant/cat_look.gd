extends Node3D
## How the cat looks and moves: her model gets bones here, and poses made of a few numbers; legs find the ground by themselves.
## Only for the picture: nothing here decides anything.

const K := 1.55
var cat: Node3D
var wet := 0.0
var bones: Skeleton3D
var skin_mats := []
var rest := {}  # bone -> its point
var now := {}  # the pose as it is
var gait := 0.0
var t := 0.0
var lids := []
var zzz := 0.0
var tint := Color(0.86, 0.84, 0.82)

const POSE := {"hip": 0.0, "hip_z": 0.0, "hip_turn": 0.0, "chest": 0.0, "chest_z": 0.0, "chest_turn": 0.0, "neck": 0.0, "head": 0.0, "head_yaw": 0.0, "sway": 0.0,
	"tail": 0.0, "curl": 0.0, "wag": 0.1, "wag_fast": 1.5, "fl": Vector3.ZERO, "fr": Vector3.ZERO, "hl": Vector3.ZERO, "hr": Vector3.ZERO, "lid": 0.0, "swing": 1.0, "breath": 0.02}


func _ready() -> void:
	var dark: bool = cat.game.rooms.q.randf() < 0.3
	var model: Node3D = Lib.make("cat/spooky_cat_1e1c77e3" if dark else "cat/grey_cat_f1b87a3c")
	if dark:
		rest = {"hips": Vector3(0, 2.9, 1.6), "chest": Vector3(0, 2.7, -1.1), "neck": Vector3(0, 3.1, -2.2), "head": Vector3(0, 3.5, -2.9), "nose": Vector3(0, 3.3, -3.9),
			"tail1": Vector3(0, 3.4, 2.0), "tail2": Vector3(0, 4.3, 2.8), "tail3": Vector3(0, 5.4, 3.3), "tail4": Vector3(0, 6.4, 3.6),
			"f_top": Vector3(0.52, 2.2, -1.6), "f_mid": Vector3(0.55, 1.15, -1.45), "f_foot": Vector3(0.52, 0.2, -1.9), "h_top": Vector3(0.55, 2.3, 1.6), "h_mid": Vector3(0.6, 1.15, 1.45), "h_foot": Vector3(0.52, 0.2, 1.7), "eye": Vector3(0.29, 3.535, -3.445)}
	else:
		rest = {"hips": Vector3(0, 3.5, 1.9), "chest": Vector3(0, 3.2, -1.3), "neck": Vector3(0, 3.7, -2.1), "head": Vector3(0, 4.4, -2.7), "nose": Vector3(0, 4.3, -3.9),
			"tail1": Vector3(0, 4.1, 2.6), "tail2": Vector3(0, 4.7, 3.3), "tail3": Vector3(0, 5.5, 3.7), "tail4": Vector3(0, 6.3, 3.0),
			"f_top": Vector3(0.78, 2.6, -1.65), "f_mid": Vector3(0.8, 1.35, -1.5), "f_foot": Vector3(0.8, 0.25, -1.8), "h_top": Vector3(0.75, 2.8, 2.0), "h_mid": Vector3(0.8, 1.5, 1.8), "h_foot": Vector3(0.8, 0.25, 2.3), "eye": Vector3(0.28, 4.675, -3.475)}
	bones = Skeleton3D.new()
	bones.scale = Vector3.ONE * K
	add_child(bones)
	for k in ["hips", "spine", "chest", "neck", "head", "tail0", "tail1", "tail2", "tail3", "fl1", "fl2", "fl3", "fr1", "fr2", "fr3", "hl1", "hl2", "hl3", "hr1", "hr2", "hr3"]:
		bones.add_bone(k)
	for k in ["hips", "chest", "neck", "head", "tail1", "tail2", "tail3"]:
		_rest(k, rest[k])
	_rest("spine", (rest.hips + rest.chest) * 0.5)
	_rest("tail0", rest.tail1)
	if dark:
		tint = Color(1.0, 0.88, 0.76)
	for s in [["l", -1.0], ["r", 1.0]]:
		for e in ["f", "h"]:
			var m := Vector3(s[1], 1, 1)
			_rest(e + s[0] + "1", rest[e + "_top"] * m)
			_rest(e + s[0] + "2", rest[e + "_mid"] * m)
			_rest(e + s[0] + "3", rest[e + "_foot"] * m)
	for m in model.find_children("*", "MeshInstance3D", true, false):
		_bind(model, m)
	model.free()
	for s in [-1.0, 1.0]:
		if not dark:  # the lids of the grey one are painted onto her skin
			var lid := Decal.new()
			lid.texture_albedo = _shut_eye()
			lid.size = Vector3(0.34, 0.6, 0.25)
			var on := BoneAttachment3D.new()
			bones.add_child(on)
			on.bone_name = "head"
			lid.transform = Transform3D(Basis(Vector3.LEFT, Vector3.FORWARD, Vector3.DOWN), Vector3(rest.eye.x * s, rest.eye.y, rest.eye.z) - rest.head)
			on.add_child(lid)
			lids.append(lid)
			continue
		var l := MeshInstance3D.new()
		var b := SphereMesh.new()
		b.radius = 0.18 if dark else 0.155
		b.height = 0.36 if dark else 0.26
		l.mesh = b
		var q := StandardMaterial3D.new()
		q.albedo_color = Color(0.075, 0.08, 0.095) if dark else Color(0.52, 0.49, 0.45)
		q.roughness = 1.0
		l.material_override = q
		var slit := MeshInstance3D.new()  # where the lids meet
		slit.mesh = b
		slit.scale = Vector3(1.02, 0.09, 1.05)
		slit.position.y = -0.03
		var dq := StandardMaterial3D.new()
		dq.albedo_color = Color(0.02, 0.02, 0.025) if dark else Color(0.14, 0.12, 0.11)
		slit.material_override = dq
		l.add_child(slit)
		var a := BoneAttachment3D.new()
		bones.add_child(a)
		a.bone_name = "head"
		l.position = Vector3(rest.eye.x * s, rest.eye.y, rest.eye.z) - rest.head
		a.add_child(l)
		lids.append(l)
		if dark:  # her eyes are plain gold: they need pupils
			var pupil := MeshInstance3D.new()
			var ps := SphereMesh.new()
			ps.radius = 0.157
			ps.height = 0.314
			pupil.mesh = ps
			var pm := StandardMaterial3D.new()
			pm.albedo_color = Color(0.01, 0.01, 0.015)
			pm.roughness = 0.12
			pupil.material_override = pm
			pupil.position = Vector3(rest.eye.x * s, rest.eye.y, rest.eye.z) - rest.head
			pupil.scale = Vector3(0.30, 0.88, 1.035)  # a slit that lies on the ball of the eye
			pupil.rotation.y = -0.12 * s
			a.add_child(pupil)
	now = POSE.duplicate()


## A shut eye: fur and the line where the lids meet.
func _shut_eye() -> ImageTexture:
	var im := Image.create(64, 48, false, Image.FORMAT_RGBA8)
	for x in 64:
		for y in 48:
			var a := (x - 31.5) / 30.0
			var b := (y - 23.5) / 22.0
			var line := 1.0 - smoothstep(0.06, 0.17, absf(b - (0.42 - 0.62 * a * a)))
			var c := Color(0.60, 0.585, 0.54).darkened(0.12 * maxf(0.0, -b)).lerp(Color(0.10, 0.08, 0.07), line if absf(a) < 0.92 else 0.0)
			c.a = 1.0 - smoothstep(0.72, 1.0, a * a + b * b)
			im.set_pixel(x, y, c)
	im.generate_mipmaps()
	return ImageTexture.create_from_image(im)


func _rest(k: String, p: Vector3) -> void:
	var i := bones.find_bone(k)
	bones.set_bone_rest(i, Transform3D(Basis.IDENTITY, p))
	bones.set_bone_pose_position(i, p)
	rest[k] = p


## Gives every point of the mesh the bones it follows.
func _bind(model: Node3D, m: MeshInstance3D) -> void:
	var into := Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 20.0), Vector3.ZERO) * (model.global_transform.affine_inverse() if model.is_inside_tree() else Transform3D.IDENTITY)
	var t_ := m.transform
	var up := m.get_parent()
	while up != model and up is Node3D:
		t_ = (up as Node3D).transform * t_
		up = up.get_parent()
	t_ = Transform3D(Basis.IDENTITY.scaled(Vector3.ONE * 20.0), Vector3.ZERO) * t_
	var mesh := ArrayMesh.new()
	var lines := {"hips": [rest.hips, rest.hips + Vector3(0, 0, 0.7), 1.0], "spine": [rest.hips.lerp(rest.chest, 0.3), rest.hips.lerp(rest.chest, 0.7), 1.0], "chest": [rest.chest + Vector3(0, 0, 0.3), rest.chest + Vector3(0, 0, -0.7), 1.0],
		"neck": [rest.neck, rest.head, 0.8], "head": [rest.head + Vector3(0, 0.05, -0.2), rest.nose, 0.55], "tail1": [rest.tail1, rest.tail2, 0.35], "tail2": [rest.tail2, rest.tail3, 0.35], "tail3": [rest.tail3, rest.tail4, 0.35]}
	for s in ["l", "r"]:
		for e in ["f", "h"]:
			lines[e + s + "1"] = [rest[e + s + "1"], rest[e + s + "2"], 0.55]
			lines[e + s + "2"] = [rest[e + s + "2"], rest[e + s + "3"], 0.4]
			lines[e + s + "3"] = [rest[e + s + "3"], rest[e + s + "3"] + Vector3(0, -0.15, -0.3), 0.35]
	var low: float = rest.f_top.y
	for k in m.mesh.get_surface_count():
		var a: Array = m.mesh.surface_get_arrays(k)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var n: PackedVector3Array = a[Mesh.ARRAY_NORMAL]
		var bi := PackedInt32Array()
		var bw := PackedFloat32Array()
		bi.resize(v.size() * 4)
		bw.resize(v.size() * 4)
		var nb := (t_.basis.inverse().transposed()).orthonormalized()
		for i in v.size():
			var p: Vector3 = t_ * v[i]
			v[i] = p
			n[i] = (nb * n[i]).normalized()
			var some := []
			var in_tail := _tail(p)
			for b in lines:
				var leg: bool = b.length() == 3
				if leg and (b[1] == "l") != (p.x < 0.0) and absf(p.x) > 0.02:
					continue
				if leg and p.y > low + 0.7:
					continue
				if not leg and not b.begins_with("tail") and p.y < 0.62 * low:
					continue
				if b.begins_with("tail"):
					continue
				if b in ["head", "neck"] and p.z > rest.neck.z + 0.4:
					continue
				var far: float = Geometry3D.get_closest_point_to_segment(p, lines[b][0], lines[b][1]).distance_to(p) / lines[b][2]
				some.append([pow(maxf(far, 0.05), -4.0), bones.find_bone(b)])
			if some.is_empty():
				some.append([1.0, bones.find_bone("spine")])
			some.sort_custom(func(x, y): return x[0] > y[0])
			var sum := 0.0
			for j in mini(4, some.size()):
				sum += some[j][0]
			if not in_tail.is_empty():  # the tail grows softly out of the rump
				var body: float = 1.0 - in_tail.much
				some = [[body * some[0][0] / maxf(sum, 0.0001), some[0][1]]] + in_tail.bones.map(func(x): return [x[0] * in_tail.much, bones.find_bone(x[1])])
				sum = 0.0
				for j in mini(4, some.size()):
					sum += some[j][0]
			for j in 4:
				bi[i * 4 + j] = some[j][1] if j < some.size() else 0
				bw[i * 4 + j] = some[j][0] / sum if j < some.size() else 0.0
		a[Mesh.ARRAY_VERTEX] = v
		a[Mesh.ARRAY_NORMAL] = n
		for j in [Mesh.ARRAY_TANGENT, Mesh.ARRAY_TEX_UV2, Mesh.ARRAY_CUSTOM0, Mesh.ARRAY_CUSTOM1, Mesh.ARRAY_CUSTOM2, Mesh.ARRAY_CUSTOM3]:
			a[j] = null
		a[Mesh.ARRAY_BONES] = bi
		a[Mesh.ARRAY_WEIGHTS] = bw
		mesh.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a)
		var q: Material = m.get_active_material(k)
		if q is StandardMaterial3D:
			q = q.duplicate()
			q.metallic = 0.0
			q.roughness = 0.85
			q.normal_enabled = false
			q.rim_enabled = true
			q.rim = 0.35
			q.rim_tint = 0.6
			skin_mats.append(q)
		mesh.surface_set_material(mesh.get_surface_count() - 1, q)
	var o := MeshInstance3D.new()
	o.mesh = mesh
	bones.add_child(o)
	o.skin = bones.create_skin_from_rest_transforms()
	o.skeleton = o.get_path_to(bones)
	o.custom_aabb = AABB(Vector3(-8, -2, -8), Vector3(16, 14, 16))
	skin_node = o


## Where on the tail a point of the skin lies, and which bones move it there. {}: not on the tail.
func _tail(p: Vector3) -> Dictionary:
	var J: Array[Vector3] = [rest.tail1, rest.tail2, rest.tail3, rest.tail4]
	if p.z < J[0].z - 0.5:
		return {}
	var best := 1e9
	var s := 0.0
	var along := 0.0
	for i in 3:
		var long := J[i].distance_to(J[i + 1])
		var way := (J[i + 1] - J[i]) / long
		var u := (p - J[i]).dot(way)
		var far := p.distance_to(J[i] + way * clampf(u, 0.0 if i else -0.4, long if i < 2 else 9.0))
		if far < best:
			best = far
			s = along + (u if i == 0 else maxf(u, 0.0))
		along += long
	var near := 1.0 - smoothstep(0.44, 0.66, best)
	near = maxf(near, smoothstep(0.35, 0.8, p.y - J[0].y))  # what stands above the rump is tail, however it is bent
	var much := near * smoothstep(-0.42, 0.0, s)
	if much < 0.01:
		return {}
	var a := J[0].distance_to(J[1])
	var b := a + J[1].distance_to(J[2])
	var k1 := smoothstep(0.0, 0.6, s)
	var k2 := smoothstep(a - 0.35, a + 0.35, s)
	var k3 := smoothstep(b - 0.35, b + 0.35, s)
	return {"much": much, "bones": [[1.0 - k1, "tail0"], [k1 * (1.0 - k2), "tail1"], [k2 * (1.0 - k3), "tail2"]] if k3 < 0.01 else [[k1 * (1.0 - k2), "tail1"], [k2 * (1.0 - k3), "tail2"], [k3, "tail3"]]}


func _pose() -> Dictionary:
	var o := POSE.duplicate()
	var low: float = rest.f_top.y
	var k: float = low / 2.6
	match cat.mode:
		"sleep":
			o.merge({"hip": -2.0 * k, "chest": -1.95 * k, "neck": 0.95, "head": -0.55, "tail": 1.9, "curl": 1.0, "wag": 0.03, "wag_fast": 0.6, "lid": 1.0, "breath": 0.09,
				"fl": Vector3(0.25, 0, -0.5), "fr": Vector3(-0.25, 0, -0.5), "hl": Vector3(0.0, 0, -0.9), "hr": Vector3(0.0, 0, -0.9)}, true)
			if t - zzz > 2.4 and cat.game.hero and cat.game.hero.global_position.distance_to(cat.global_position) < 60.0:
				zzz = t
				cat.Marks.say(cat, "z z z", 7.0, Color(0.85, 0.9, 1.0), 1.9)
		"wake":
			var s: float = clampf(cat.time / 1.6, 0.0, 1.0)
			o.merge({"hip": -2.0 * k * (1.0 - s), "chest": -1.95 * k * (1.0 - 0.6 * s), "neck": 0.3, "head": -0.4, "tail": 0.6 * (1.0 - s), "curl": 1.0 - s, "lid": 1.0 - smoothstep(0.1, 0.5, s),
				"fl": Vector3(0, 0, -1.0 * s), "fr": Vector3(0, 0, -1.0 * s)}, true)
		"look", "watch":
			o.merge({"hip": -1.75 * k, "hip_turn": 0.62, "hip_z": -0.7, "chest": 0.15, "chest_turn": 0.62, "chest_z": 0.35, "neck": 0.35, "head": 0.30 if cat.mode == "look" else -0.05, "tail": 1.25, "curl": 0.55, "wag": 0.12,
				"hl": Vector3(-0.1, 0, -1.0), "hr": Vector3(0.1, 0, -1.0), "fl": Vector3(0.1, 0, 0.55), "fr": Vector3(-0.1, 0, 0.55), "head_yaw": 0.5 * sin(t * 1.3) if cat.mode == "look" else 0.0}, true)
		"crouch":
			o.merge({"hip": -0.75 * k, "chest": -1.35 * k, "neck": 0.55, "head": -0.5, "tail": 0.9, "wag": 0.5, "wag_fast": 9.0, "sway": 0.28 * sin(t * 17.0), "fl": Vector3(0, 0, -0.5), "fr": Vector3(0, 0, -0.5), "hl": Vector3(0, 0, -0.35), "hr": Vector3(0, 0, -0.35)}, true)
		"leap":
			var s: float = clampf(cat.time / 0.56, 0.0, 1.0)
			var up := 1.0 - 2.0 * s
			o.merge({"hip": 0.1, "hip_turn": 0.35 * up, "chest": 0.35 * up, "chest_turn": 0.35 * up, "neck": 0.2, "head": -0.2, "tail": 1.1, "fl": Vector3(0, 1.9 - 1.6 * s, -1.9), "fr": Vector3(0, 1.8 - 1.6 * s, -1.9), "hl": Vector3(0, 0.9 * sin(s * PI), 1.6 - 1.8 * s), "hr": Vector3(0, 0.9 * sin(s * PI), 1.6 - 1.8 * s), "swing": 0.0}, true)
		"land":
			var s: float = 1.0 - clampf(cat.time / 0.7, 0.0, 1.0)
			o.merge({"hip": -0.3 * s, "chest": -1.0 * s, "neck": 0.5, "head": -0.3, "wag": 0.35, "wag_fast": 5.0}, true)
		"swipe":
			var w := 0.62 - 0.2 * Yard.hard
			var s: float = cat.time / w
			var lift := Vector3(0.35, 2.3 * smoothstep(0.0, 0.7, s), -0.4) if s < 1.0 else Vector3(-0.9 * smoothstep(1.0, 1.25, s), 0.25, -2.3)
			o.merge({"hip": -0.9 * k, "hip_turn": 0.2, "chest": -0.2, "chest_turn": 0.1, "neck": 0.35, "head": -0.3, "tail": 1.0, "wag": 0.4, "wag_fast": 6.0, "fr": lift}, true)
		"wet":
			o.merge({"hip": -0.5 * k, "chest": -0.6 * k, "neck": 0.5, "head": -0.45, "tail": 1.6, "wag": 0.05}, true)
		"hunt", "come", "search":
			o.merge({"hip": -0.35 * k, "chest": -0.55 * k, "neck": 0.55, "head": -0.5, "tail": 1.25, "wag": 0.25, "wag_fast": 3.0}, true)
		"eat":
			if cat.time > 99.0:
				o.merge({"chest": -1.2 * k, "hip": -0.4 * k, "neck": 1.05, "head": -0.1 + 0.12 * sin(t * 9.0), "fl": Vector3(-0.2, 0, -0.2), "fr": Vector3(0.2, 0, -0.2)}, true)
	return o


var skin_node: MeshInstance3D


## Only when she really stands between the eye and the hero does one see through her.
func _see_through(d: float) -> void:
	var cam := get_viewport().get_camera_3d()
	if cam == null or skin_node == null or cat.game.hero == null:
		return
	var a := cam.global_position
	var b: Vector3 = cat.game.hero.global_position + Vector3.UP * 0.9
	var thin := 0.0
	for q: Vector3 in [Vector3(0, 6.6, -5.4), Vector3(0, 4.6, -3.2), Vector3(0, 4.6, 0), Vector3(0, 4.6, 3.0)]:
		var p: Vector3 = cat.global_transform * q
		var at := Geometry3D.get_closest_point_to_segment(p, a, b)
		if a.distance_to(p) < 4.2:  # the eye itself is in her fur
			thin = 0.93
		elif at.distance_to(p) < 2.9 and at.distance_to(b) > 1.6:
			thin = maxf(thin, 0.68)
	skin_node.transparency = move_toward(skin_node.transparency, thin, (9.0 if thin > skin_node.transparency else 3.0) * d)


func _process(d: float) -> void:
	_see_through(d)
	if bones == null:
		return
	t += d
	var o := _pose()
	var fast := 7.0
	if cat.mode in ["leap", "swipe", "land"]:
		fast = 18.0
	var k := 1.0 - exp(-fast * d)
	for n in o:
		now[n] = lerp(now[n], o[n], k)
	wet = maxf(0.0, wet - d * 0.05)
	for q in skin_mats:
		q.roughness = 0.85 - 0.3 * wet
		q.albedo_color = tint.darkened(0.45 * wet)
	# steps
	var v: float = cat.pace / K
	var run := smoothstep(3.4, 6.0, v)
	var long := lerpf(1.7, 3.4, run)  # how far a foot comes in one step
	gait += v * d / (long * lerpf(1.6, 2.1, run))
	var much: float = smoothstep(0.2, 1.6, v) * now.swing
	var phases := {"hl": 0.0, "fl": lerpf(0.25, 0.45, run), "hr": lerpf(0.5, 0.12, run), "fr": lerpf(0.75, 0.57, run)}
	var bob: float = sin(gait * TAU * 2.0) * 0.07 * much * (1.0 - run) + sin(gait * TAU) * 0.22 * much * run
	var br: float = sin(t * (1.6 if cat.mode == "sleep" else 3.0)) * now.breath
	var sway := Vector3(now.sway, 0, 0)
	var B := {}
	var hips := Transform3D(Basis(Vector3.UP, now.sway * 0.35) * Basis(Vector3.RIGHT, now.hip_turn + 0.10 * run * much * sin(gait * TAU + 0.8)), rest.hips + Vector3(0, now.hip + bob, now.hip_z) + sway)
	var chest := Transform3D(Basis(Vector3.RIGHT, now.chest_turn - 0.10 * run * much * sin(gait * TAU + 0.8)), rest.chest + Vector3(0, now.chest + br - bob * 0.6, now.chest_z) + sway * 0.2)
	B["hips"] = hips
	B["chest"] = chest
	var mid := hips.interpolate_with(chest, 0.5)
	var bow := (hips.origin - chest.origin)
	mid.origin = (hips * (rest.spine - rest.hips) + chest * (rest.spine - rest.chest)) * 0.5 + Vector3.UP * (br + 0.12 * clampf(rest.hips.distance_to(rest.chest) - bow.length(), 0.0, 2.0))
	B["spine"] = mid
	var neck := Transform3D(chest.basis * Basis(Vector3.RIGHT, -now.neck), chest * (rest.neck - rest.chest))
	B["neck"] = neck
	B["head"] = Transform3D(Basis(Vector3.UP, now.head_yaw) * neck.basis * Basis(Vector3.RIGHT, -now.head), neck * (rest.head - rest.neck))
	var tb := hips.basis
	var tp: Vector3 = hips * (rest.tail1 - rest.hips)
	for i in 3:
		var w: float = sin(t * now.wag_fast - i * 0.9) * now.wag
		var bend := Basis(Vector3.UP, w + now.curl * 0.9) * Basis(Vector3.RIGHT, now.tail * [0.8, 0.45, -0.35][i])
		if i == 0:
			B["tail0"] = Transform3D(tb * Basis(Quaternion.IDENTITY.slerp(bend.get_rotation_quaternion(), 0.5)), tp)
		tb = tb * bend
		B["tail%d" % (i + 1)] = Transform3D(tb, tp)
		tp += tb * (rest["tail%d" % (i + 2)] - rest["tail%d" % (i + 1)])
	for leg in ["fl", "fr", "hl", "hr"]:
		var body: Transform3D = chest if leg[0] == "f" else hips
		var root: Vector3 = rest.chest if leg[0] == "f" else rest.hips
		var a: Vector3 = body * (rest[leg + "1"] - root)
		var ph := fposmod(gait + phases[leg], 1.0)
		var duty := lerpf(0.62, 0.42, run)
		var z := 0.0
		var y := 0.0
		if ph < duty:
			z = lerpf(-0.5, 0.5, ph / duty) * long
		else:
			var s := (ph - duty) / (1.0 - duty)
			z = lerpf(0.5, -0.5, smoothstep(0.0, 1.0, s)) * long
			y = sin(s * PI) * lerpf(0.45, 0.85, run)
		var foot: Vector3 = rest[leg + "3"] + now[leg] + Vector3(0, y, z) * much
		_leg(B, leg, a, foot, 1.0 if leg[0] == "h" else -1.0)
	for n in B:
		var i := bones.find_bone(n)
		bones.set_bone_pose_position(i, B[n].origin)
		bones.set_bone_pose_rotation(i, B[n].basis.get_rotation_quaternion())
	for l in lids:
		var blink := 1.0 if fposmod(t, 4.3) < 0.13 else 0.0
		var s := maxf(now.lid, blink)
		l.visible = s > 0.05
		if l is Decal:
			l.modulate.a = s
		else:
			l.scale = Vector3(1.0, maxf(s, 0.1), 1.0)
	rotation.x = -0.35 * (1.0 - 2.0 * clampf(cat.time / 0.56, 0.0, 1.0)) * -1.0 if cat.mode == "leap" else 0.0


## Two bones that reach for the foot; the knee bends forward (hind, way 1) or back (front, way -1).
func _leg(B: Dictionary, leg: String, a: Vector3, foot: Vector3, way: float) -> void:
	var r1: Vector3 = rest[leg + "1"]
	var r2: Vector3 = rest[leg + "2"]
	var r3: Vector3 = rest[leg + "3"]
	var l1 := r1.distance_to(r2)
	var l2 := r2.distance_to(r3)
	var to := foot - a
	var far := clampf(to.length(), 0.35, (l1 + l2) * 0.999)
	var dir := to.normalized()
	if to.length() > (l1 + l2) * 0.999:
		foot = a + dir * far
	var ahead := Vector3(0, 0, -way)
	var side := (ahead - dir * ahead.dot(dir)).normalized()
	var c := clampf((l1 * l1 + far * far - l2 * l2) / (2.0 * l1 * far), -1.0, 1.0)
	var knee := a + dir * l1 * c + side * l1 * sqrt(1.0 - c * c)
	var q1 := Basis(Quaternion((r2 - r1).normalized(), (knee - a).normalized()))
	var q2 := Basis(Quaternion((r3 - r2).normalized(), (foot - knee).normalized()))
	B[leg + "1"] = Transform3D(q1, a)
	B[leg + "2"] = Transform3D(q2, knee)
	B[leg + "3"] = Transform3D(Basis(Vector3.RIGHT, clampf(foot.y * -0.25, -0.7, 0.0)), foot)
