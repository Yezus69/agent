extends SceneTree
## Turns raw files into the ready ones of lib/. Started by yard/library.py, many at once, with the official editor binary:
##   editor --headless --path <bare project> --script res://yard/library_tool.gd -- jobs.json answers.jsonl
## jobs.json is a list; each job says what to "do":
##   model: file, part (only these nodes of it), most (triangles), out, tall (metres) or scale, turn (degrees about y), pivot ("keep" or "mid"), big (largest texture side),
##          clips {plain name: [names in the file, best first]}, share (a clip file made by "clips"), drop (names of parts to throw away),
##          rename (parts of the skeleton that must be called as in the shared clips), body (height of the head's top in the file, 0: measured)
##          add: clothes, hair, heads of other files on the same bones; trunk: only the stem of it is solid; lost: the file forgot bones that keep still;
##          own: takes no movements from others
##   clips: files, clips, out   one library of movements that every creature with the same bones shares
##   master: files, clips, out  the figure whose movements complete those of all other two-legged ones
##   picture: file, out, big, kind ("colour", "normal", "plain", "icon", "sky")
##   font: file, out
## One line of json goes to answers.jsonl for every job, also for the failed ones.

const LOOPS := ["idle", "walk", "run", "sprint", "sneak", "fall", "block", "aim", "carry", "climb", "swim", "sit", "wave", "cheer", "sleep", "eat", "fly"]
const TRAVEL := ["walk", "run", "sprint", "sneak", "roll", "climb", "swim", "fly", "attack1", "attack2", "attack3", "heavy", "jump", "land", "hit"]

var made := {}  # picture -> the file it went to


func _process(_d: float) -> bool:
	var a := OS.get_cmdline_user_args()
	var jobs: Array = JSON.parse_string(FileAccess.get_file_as_string(a[0]))
	var out := FileAccess.open(a[1], FileAccess.WRITE)
	for j in jobs:
		var t := Time.get_ticks_msec()
		var o := {}
		match j.do:
			"model": o = model(j)
			"clips": o = clips(j)
			"master": o = master_file(j)
			"picture": o = picture(j)
			"font": o = font(j)
		o.id = j.id
		o.ms = Time.get_ticks_msec() - t
		out.store_line(JSON.stringify(o))
		out.flush()
	out.close()
	return true


# ---- models --------------------------------------------------------------------------------------------------------
## part: only what hangs on the nodes of these names; most: how many triangles there may be at most.
func read(file: String, lods := true, part := [], most := 40000) -> Node3D:
	var fbx := file.get_extension().to_lower() == "fbx"
	var doc: GLTFDocument = FBXDocument.new() if fbx else GLTFDocument.new()
	var st: GLTFState = FBXState.new() if fbx else GLTFState.new()
	st.handle_binary_image = 3  # keep the pictures as they are
	if doc.append_from_file(file, st, 0, file.get_base_dir()) != OK:
		return null
	if part:
		var used := {}
		var nodes: Array = st.json.nodes
		for n in nodes:
			if n.get("name", "") in part:
				var open := [n]
				while open:
					var x: Dictionary = open.pop_back()
					if x.has("mesh"):
						used[int(x.mesh)] = true
					for c in x.get("children", []):
						open.append(nodes[int(c)])
		for i in st.meshes.size():
			if not used.has(i):
				st.meshes[i].mesh.clear()
	if lods:
		var all := 0
		for m in st.meshes:
			all += count(m.mesh)
		for m in st.meshes:
			if count(m.mesh) > 300:
				m.mesh.generate_lods(25.0, 60.0, [])
				if all > most:
					m.mesh = thin(m.mesh, float(most) / all)
					m.mesh.generate_lods(25.0, 60.0, [])
	return doc.generate_scene(st, 30, false, false)


func count(im: ImporterMesh) -> int:
	var n := 0
	for i in im.get_surface_count():
		if im.get_surface_primitive_type(i) == Mesh.PRIMITIVE_TRIANGLES:
			var a := im.get_surface_arrays(i)
			n += (a[Mesh.ARRAY_INDEX].size() if a[Mesh.ARRAY_INDEX] else a[Mesh.ARRAY_VERTEX].size()) / 3
	return n


## The same mesh with about this share of its triangles, taken from its coarser copies.
func thin(im: ImporterMesh, share: float) -> ImporterMesh:
	var out := ImporterMesh.new()
	for i in im.get_surface_count():
		var a := im.get_surface_arrays(i)
		var ix = a[Mesh.ARRAY_INDEX]
		if ix and im.get_surface_primitive_type(i) == Mesh.PRIMITIVE_TRIANGLES and im.get_blend_shape_count() == 0:
			var goal := maxi(int(ix.size() * share), 1500)
			for l in im.get_surface_lod_count(i):
				if ix.size() <= goal * 1.6:
					break
				ix = im.get_surface_lod_indices(i, l)
			var to := {}
			var old := PackedInt32Array()
			var now := PackedInt32Array()
			for q in ix:
				if not to.has(q):
					to[q] = old.size()
					old.append(q)
				now.append(to[q])
			var n: int = a[Mesh.ARRAY_VERTEX].size()
			for k in Mesh.ARRAY_INDEX:
				if a[k] == null or a[k].size() == 0:
					continue
				var per: int = a[k].size() / n
				var c = a[k].duplicate()
				c.resize(old.size() * per)
				for q in old.size():
					for e in per:
						c[q * per + e] = a[k][old[q] * per + e]
				a[k] = c
			a[Mesh.ARRAY_INDEX] = now
		out.add_surface(im.get_surface_primitive_type(i), a, [], {}, im.get_surface_material(i), im.get_surface_name(i), im.get_surface_format(i))
	return out


func model(j: Dictionary) -> Dictionary:
	var raw := read(j.file, true, j.get("part", []), int(j.get("most", 40000)))
	if raw == null:
		return {"bad": "cannot read"}
	var root := Node3D.new()
	root.name = str(j.id).get_file().to_pascal_case().validate_node_name()
	var look := Node3D.new()
	look.name = "Look"
	root.add_child(look)
	get_root().add_child(root)
	for c in raw.get_children():
		raw.remove_child(c)
		c.owner = null
		look.add_child(c)
	if look.get_child_count() == 0 and raw is MeshInstance3D:
		look.add_child(raw)
	elif raw.transform != Transform3D.IDENTITY:
		look.transform = raw.transform
	for n in look.find_children("*", "", true, false):
		n.owner = null
	for n in look.find_children("*", "", true, false):
		if is_instance_valid(n) and (n is Camera3D or n is Light3D or str(n.name) in j.get("drop", []) or n is MeshInstance3D and (n.mesh == null or n.mesh.get_surface_count() == 0)):
			if n.get_child_count() == 0 or str(n.name) in j.get("drop", []):
				n.get_parent().remove_child(n)
				n.free()
	var bones: Skeleton3D = null
	for s in look.find_children("*", "Skeleton3D", true, false):
		if bones == null or s.get_bone_count() > bones.get_bone_count():
			bones = s
	for f in j.get("add", []):
		dress(bones, f)
	# movements
	var turn := Basis(Vector3.UP, deg_to_rad(j.get("turn", 180.0)))
	if j.has("stand"):  # stands wrong in the file: turned about x first
		turn = turn * Basis(Vector3.RIGHT, deg_to_rad(j.stand))
	var dip := 0.0
	var player: AnimationPlayer = null
	for p in look.find_children("*", "AnimationPlayer", true, false):
		player = p
	var have := []
	if j.get("share", "") and bones:
		if player:
			player.get_parent().remove_child(player)
			player.free()
		player = AnimationPlayer.new()
		player.name = "Moves"
		root.add_child(player)
		bones.name = "Bones"
		player.root_node = player.get_path_to(bones.get_parent())
		var lib: AnimationLibrary = load(j.share)
		player.add_animation_library("", lib)
		have = Array(lib.get_animation_list()).map(func(s): return str(s))
	elif bones and (player or human(bones) and not j.get("own", false)):
		if player and j.get("lost", false):
			refill(player)
		var lib := gather([[player, bones]] if player else [], j.get("clips", {}))
		if human(bones) and not j.get("own", false):
			complete(lib, bones)
		if on_bones_only(lib, bones, player):
			if player:
				player.get_parent().remove_child(player)
				player.free()
			bones.name = "Bones"
			for n in lib.get_animation_list():
				var a := lib.get_animation(n)
				for i in a.get_track_count():
					a.track_set_path(i, NodePath("Bones:" + a.track_get_path(i).get_subname(0)))
			player = AnimationPlayer.new()
			player.name = "Moves"
			root.add_child(player)
			player.root_node = player.get_path_to(bones.get_parent())
			player.add_animation_library("", lib)
			dip = raise(player, bones, look, turn.inverse() * Vector3.UP)
			player.remove_animation_library("")
			player.add_animation_library("", once(lib))
			have = Array(lib.get_animation_list()).map(func(s): return str(s))
		else:
			player.get_parent().remove_child(player)
			look.add_child(player)
			player.name = "Moves"
			player.root_node = NodePath("..")
			player.remove_animation_library("")
			player.add_animation_library("", lib)
			if lib.get_animation_list().size() > 0:
				dip = raise(player, bones, look, turn.inverse() * Vector3.UP)
			have = Array(lib.get_animation_list()).map(func(s): return str(s))
	elif player:
		var lib := gather([[player, bones]], j.get("clips", {}))
		player.get_parent().remove_child(player)
		look.add_child(player)
		player.name = "Moves"
		player.root_node = NodePath("..")
		player.remove_animation_library("")
		if lib.get_animation_list().size() > 0:
			player.add_animation_library("", lib)
		else:
			look.remove_child(player)
			player.free()
			player = null
		have = Array(lib.get_animation_list()).map(func(s): return str(s))
	var stance := []
	if bones:
		for i in bones.get_bone_count():
			stance.append(bones.get_bone_pose(i))
	# size, taken in the resting stance
	if player and player.has_animation("idle"):
		player.play("idle")
		player.seek(0.0, true)
		player.advance(0.0)
		if bones:
			bones.force_update_all_bone_transforms()
	var pts := PackedVector3Array()
	var tris := 0
	for m in look.find_children("*", "MeshInstance3D", true, false):
		if m.mesh is ArrayMesh:
			for i in m.mesh.get_surface_count():
				tris += (m.mesh.surface_get_array_index_len(i) if m.mesh.surface_get_array_index_len(i) > 0 else m.mesh.surface_get_array_len(i)) / 3
			pts.append_array(points(m))
	if pts.is_empty():
		root.free()
		raw.free()
		return {"bad": "nothing to see"}
	var lo := Vector3.INF
	var hi := -Vector3.INF
	for p in pts:
		var q := turn * p
		lo = lo.min(q)
		hi = hi.max(q)
	var body: float = j.get("body", 0.0) if j.get("body", 0.0) > 0 else hi.y - lo.y
	var big := hi - lo
	var k: float = j.get("scale", 1.0)
	if j.get("tall", 0.0) > 0:
		k = j.tall / maxf(body, 1e-5)
	elif j.get("long", 0.0) > 0:
		k = j.long / maxf(big[big.max_axis_index()], 1e-5)
	var mid := Vector3((lo.x + hi.x) / 2, lo.y, (lo.z + hi.z) / 2)
	if j.get("pivot", "mid") == "keep":  # where the maker put the middle, as long as that is under the thing
		if lo.x <= 0 and hi.x >= 0 and lo.z <= 0 and hi.z >= 0:
			mid.x = 0
			mid.z = 0
		if absf(lo.y) < 0.08 * big.y:
			mid.y = 0
	mid.y -= dip  # what flies up and down stays above the ground
	var fit := Transform3D(turn.scaled(Vector3.ONE * k), -mid * k)
	look.transform = fit * look.transform
	lo = (lo - mid) * k
	hi = (hi - mid) * k
	# what a solid body may use
	var all := PackedVector3Array()
	var step := maxi(1, pts.size() / 12000)
	for i in range(0, pts.size(), step):
		all.append(fit * pts[i])
	root.set_meta("box", AABB(lo, hi - lo))
	root.set_meta("hull", hull(all))
	if bones == null:
		root.set_meta("faces", faces(look))
	if bones:
		var names := {}
		for i in bones.get_bone_count():
			names[bones.get_bone_name(i)] = i
		root.set_meta("bones", root.get_path_to(bones))
	if j.get("trunk", false):
		root.set_meta("trunk", trunk(all, hi.y))
	# where the maker had the origin: a hand holds a sword there
	root.set_meta("grip", fit.origin)
	# pictures
	var seen := {}
	for m in look.find_children("*", "MeshInstance3D", true, false):
		m.lod_bias = 1.0
		for i in m.mesh.get_surface_count():
			for mat in [m.mesh.surface_get_material(i), m.get_surface_override_material(i)]:
				if mat is BaseMaterial3D and not seen.has(mat):
					seen[mat] = true
					paint(mat, int(j.get("big", 1024)), j)
	if player:
		player.stop()
	if bones:
		for i in bones.get_bone_count():
			bones.set_bone_pose(i, stance[i])
	own(root, root)
	var pack := PackedScene.new()
	pack.pack(root)
	var e := keep(pack, j.out)
	root.free()
	raw.free()
	if e != OK:
		return {"bad": "cannot save %d" % e}
	return {"size": [snappedf(hi.x - lo.x, 0.001), snappedf(hi.y - lo.y, 0.001), snappedf(hi.z - lo.z, 0.001)], "body": snappedf(body * k, 0.001), "scale": snappedf(k, 0.0001),
		"tris": tris, "clips": have, "bones": bones.get_bone_count() if bones else 0}


func own(n: Node, root: Node) -> void:
	for c in n.get_children():
		c.owner = root
		own(c, root)


## Every corner of a part as it stands now, bent by the bones, in the space of the scene.
func points(m: MeshInstance3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	var s: Skeleton3D = m.get_node_or_null(m.skeleton) as Skeleton3D
	for i in m.mesh.get_surface_count():
		var a: Array = m.mesh.surface_get_arrays(i)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		if s and m.skin and a[Mesh.ARRAY_BONES]:
			var b = a[Mesh.ARRAY_BONES]
			var w = a[Mesh.ARRAY_WEIGHTS]
			var per: int = b.size() / v.size()
			var t := []
			for q in m.skin.get_bind_count():
				var at := m.skin.get_bind_bone(q)
				if at < 0:
					at = s.find_bone(m.skin.get_bind_name(q))
				t.append(s.global_transform * s.get_bone_global_pose(at) * m.skin.get_bind_pose(q))
			for q in v.size():
				var p := Vector3.ZERO
				var sum := 0.0
				for c in per:
					var x: float = w[q * per + c]
					if x > 0.01:
						p += x * (t[b[q * per + c]] * v[q])
						sum += x
				out.append(p / sum if sum > 0 else s.global_transform * v[q])
		else:
			out.append_array(m.global_transform * v)
	return out


## At most 60 of the outermost corners.
func hull(v: PackedVector3Array) -> PackedVector3Array:
	var out := {}
	var ways := []
	for x in [-1, 0, 1]:
		for y in [-1, 0, 1]:
			for z in [-1, 0, 1]:
				if x or y or z:
					ways.append(Vector3(x, y, z).normalized())
	for i in 34:
		var y := 1.0 - 2.0 * (i + 0.5) / 34
		var t := i * 2.39996
		ways.append(Vector3(cos(t) * sqrt(1 - y * y), y, sin(t) * sqrt(1 - y * y)))
	for w in ways:
		var best := -INF
		var at := Vector3.ZERO
		for p in v:
			var d := p.dot(w)
			if d > best:
				best = d
				at = p
		out[at.snapped(Vector3.ONE * 0.001)] = true
	return PackedVector3Array(out.keys())


## How thick a tree is where one walks into it, and how high it stands: (radius, height).
func trunk(v: PackedVector3Array, tall: float) -> Vector2:
	var low := []
	var mid := Vector2.ZERO
	for p in v:
		if p.y < 0.12 * tall:
			low.append(Vector2(p.x, p.z))
			mid += low[-1]
	if low.is_empty():
		return Vector2(0.03 * tall, tall)
	mid /= low.size()
	var far := low.map(func(p): return p.length())
	far.sort()
	return Vector2(clampf(far[far.size() / 2], 0.012 * tall, 0.09 * tall), tall)


## The triangles of the still parts, coarser when there are many.
func faces(n: Node) -> PackedVector3Array:
	var out := PackedVector3Array()
	for m in n.find_children("*", "MeshInstance3D", true, false):
		for i in m.mesh.get_surface_count():
			if m.mesh.surface_get_primitive_type(i) != Mesh.PRIMITIVE_TRIANGLES:
				continue
			var a: Array = m.mesh.surface_get_arrays(i)
			var v: PackedVector3Array = m.global_transform * (a[Mesh.ARRAY_VERTEX] as PackedVector3Array)
			var ix = a[Mesh.ARRAY_INDEX]
			if ix and ix.size() > 6000:
				var im := ImporterMesh.new()
				im.add_surface(Mesh.PRIMITIVE_TRIANGLES, a)
				im.generate_lods(25.0, 60.0, [])
				for l in im.get_surface_lod_count(0):
					ix = im.get_surface_lod_indices(0, l)
					if ix.size() < 6000:
						break
			if ix:
				for q in ix:
					out.append(v[q])
			else:
				out.append_array(v)
	return out


# ---- movements -----------------------------------------------------------------------------------------------------
## from: [[player, bones], ...]; names: {plain: [names in the files, best first]}. What is not in the table keeps its own name in small letters.
func gather(from: Array, names: Dictionary) -> AnimationLibrary:
	var lib := AnimationLibrary.new()
	var taken := {}
	var every := {}
	for f in from:
		var p: AnimationPlayer = f[0]
		for n in p.get_animation_list():
			var a := p.get_animation(n)
			if a.length > 0.02 and a.get_track_count() > 0 and not every.has(str(n)):
				every[str(n)] = [a, p, f[1]]
	var bare := {}  # what a pack calls it without the armature and the creature in front of it: Armature|TRex_Bite is bite
	var front := {}
	for e in every:
		var b: String = e.get_slice("|", e.get_slice_count("|") - 1).strip_edges().to_lower()
		if not bare.has(b):
			bare[b] = e
		front[b.get_slice("_", 0)] = front.get(b.get_slice("_", 0), 0) + 1
	for e in every:
		var b: String = e.get_slice("|", e.get_slice_count("|") - 1).strip_edges().to_lower()
		if b.contains("_") and front[b.get_slice("_", 0)] > 0.6 * every.size() and not bare.has(b.substr(b.find("_") + 1)):
			bare[b.substr(b.find("_") + 1)] = e
	for plain in names:
		for n in names[plain]:
			var hit: String = bare.get(str(n).to_lower(), "")
			if hit:
				taken[hit] = true
				var a: Animation = every[hit][0].duplicate(true)
				tidy(a, plain, every[hit][1], every[hit][2])
				a.optimize(0.004, 0.004, 4)
				lib.add_animation(plain, a)
				break
	return lib


## Some files forgot the bones that keep still in a movement, and so an arm sticks out. When at least three
## other movements of the figure begin with one and the same turn of that bone, that is how it is held.
func refill(p: AnimationPlayer) -> void:
	var first := {}  # bone -> {movement: its turn at the start}
	for n in p.get_animation_list():
		var a := p.get_animation(n)
		for i in a.get_track_count():
			if a.track_get_type(i) == Animation.TYPE_ROTATION_3D:
				first.get_or_add(a.track_get_path(i), {})[n] = a.track_get_key_value(i, 0)
	for path in first:
		var best := []
		for q in first[path].values():
			var same: Array = first[path].values().filter(func(x): return absf(q.dot(x)) > 0.9995)
			if same.size() > best.size():
				best = same
		if best.size() < 3:
			continue
		for n in p.get_animation_list():
			if not first[path].has(n):
				var a := p.get_animation(n)
				a.rotation_track_insert_key(a.add_track(Animation.TYPE_ROTATION_3D), 0.0, best[0])
				a.track_set_path(a.get_track_count() - 1, path)


## Loops what must loop, takes the travelling out, throws away what never moves.
func tidy(a: Animation, plain: String, p: AnimationPlayer, bones: Skeleton3D) -> void:
	a.loop_mode = Animation.LOOP_LINEAR if plain in LOOPS else Animation.LOOP_NONE
	var root := p.get_node(p.root_node)
	for i in range(a.get_track_count() - 1, -1, -1):
		var kind := a.track_get_type(i)
		var path := a.track_get_path(i)
		if kind == Animation.TYPE_SCALE_3D and path.get_subname_count() > 0:
			var still := true
			for k in a.track_get_key_count(i):
				if not (a.track_get_key_value(i, k) as Vector3).is_equal_approx(a.track_get_key_value(i, 0)):
					still = false
					break
			if still and (a.track_get_key_value(i, 0) as Vector3).distance_to(Vector3.ONE) < 0.01:
				a.remove_track(i)
				continue
		if kind == Animation.TYPE_POSITION_3D and path.get_subname_count() > 0 and bones and root.get_node_or_null(NodePath(path.get_concatenated_names())) == bones:
			var b := bones.find_bone(path.get_subname(0))
			if b < 0:
				a.remove_track(i)
				continue
			var up_from := bones.global_basis if bones.get_bone_parent(b) < 0 else bones.global_basis * bones.get_bone_global_rest(bones.get_bone_parent(b)).basis
			var top := bones.get_bone_parent(b) < 0
			var mover := top or bones.get_bone_parent(bones.get_bone_parent(b)) < 0 and bones.get_bone_name(b).to_lower().contains("hip") or bones.get_bone_name(b).to_lower() in ["pelvis", "hips"]
			if mover and a.track_get_key_count(i) > 1:
				ground(a, i, up_from, plain in TRAVEL, top and bones.get_bone_name(b).to_lower() in ["root", "armature"])


## Holds a position track on the spot: only the way over the ground goes, the bobbing up and down stays.
func ground(a: Animation, i: int, from: Basis, travel: bool, all: bool) -> void:
	var n := a.track_get_key_count(i)
	var first: Vector3 = from * (a.track_get_key_value(i, 0) as Vector3)
	var last: Vector3 = from * (a.track_get_key_value(i, n - 1) as Vector3)
	var way := Vector3(last.x - first.x, 0, last.z - first.z)
	if not all and (not travel or way.length() < 0.02 * maxf(first.length(), 0.01)):
		return
	var back := from.inverse()
	for k in n:
		var t := a.track_get_key_time(i, k) / maxf(a.length, 0.001)
		var v: Vector3 = from * (a.track_get_key_value(i, k) as Vector3)
		if all:
			v.x = first.x
			v.z = first.z
		else:
			v -= way * t
		a.track_set_key_value(i, k, back * v)


## The ground is where a figure stands: no movement may sink into it, and who dies lies on it. Plays all of them, and where the lowest
## corner gets under the ground the whole skeleton is raised. On two legs only body and legs count, not arms and what they swing, and a
## big head by half (else the body would float beside it). up: which way is up here.
## Answers how far a figure that floats up and down goes below its first moment while it is idle.
func raise(p: AnimationPlayer, bones: Skeleton3D, look: Node3D, up: Vector3) -> float:
	var ends := []  # [bone, the outermost corners of what hangs on it, whether it is the head]; what a hand holds does not count
	var two_legs := human(bones)
	var part := parts(bones) if two_legs else {}
	var arms := ["shoulder_l", "shoulder_r", "arm_l", "arm_r", "fore_l", "fore_r", "hand_l", "hand_r"].filter(func(x): return part.has(x)).map(func(x): return part[x])
	for m in look.find_children("*", "MeshInstance3D", true, false):
		if m.skin == null or m.get_node_or_null(m.skeleton) != bones:
			continue
		var by := {}
		for i in m.mesh.get_surface_count():
			var a: Array = m.mesh.surface_get_arrays(i)
			if not a[Mesh.ARRAY_BONES]:
				continue
			var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
			var hangs = a[Mesh.ARRAY_BONES]
			var much = a[Mesh.ARRAY_WEIGHTS]
			var per: int = hangs.size() / v.size()
			for q in range(0, v.size(), maxi(1, v.size() / 4000)):
				var best := q * per
				for c in range(q * per + 1, q * per + per):
					if much[c] > much[best]:
						best = c
				by.get_or_add(hangs[best], []).append(v[q])
		for q in by:
			var b: int = m.skin.get_bind_bone(q)
			var some := PackedVector3Array(by[q])
			var grow := 1000.0 / maxf(m.get_aabb().get_longest_axis_size(), 1e-6)  # hull counts in thousandths, and some files are tiny
			some = Transform3D(Basis.from_scale(Vector3.ONE / grow), Vector3.ZERO) * hull(Transform3D(Basis.from_scale(Vector3.ONE * grow), Vector3.ZERO) * some)
			b = b if b >= 0 else bones.find_bone(m.skin.get_bind_name(q))
			var of := b
			while of >= 0 and of not in arms and of != part.get("head", -2):
				of = bones.get_bone_parent(of)
			if of not in arms:
				ends.append([b, m.skin.get_bind_pose(q) * some, of >= 0])
	if ends.is_empty():
		return 0.0
	var stance := range(bones.get_bone_count()).map(func(i): return bones.get_bone_pose(i))
	var reach := func(n: String, t: float) -> Vector3:  # lowest corner of the body, lowest of the head, highest of all at this moment
		if n:
			p.play(n)
			p.seek(t, true)
			p.advance(0.0)
			bones.force_update_all_bone_transforms()
		var y := Vector3(INF, INF, -INF)
		for e in ends:
			var at: Transform3D = bones.global_transform * bones.get_bone_global_pose(e[0])
			for c in e[1]:
				var h := up.dot(at * c)
				y = Vector3(y.x, minf(y.y, h), maxf(y.z, h)) if e[2] else Vector3(minf(y.x, h), y.y, maxf(y.z, h))
		return y
	var first: Vector3 = reach.call("idle" if p.has_animation("idle") else "", 0.0)
	var floor_ := minf(first.x, first.y)
	var tall := first.z - floor_
	var dip := 0.0
	if p.has_animation("idle"):
		for i in 8:
			var y: Vector3 = reach.call("idle", p.get_animation("idle").length * i / 8.0)
			dip = maxf(dip, floor_ - minf(y.x, y.y))
	dip = dip if dip > 0.03 * tall else 0.0
	floor_ -= dip + 0.01 * tall
	var lifts := {}
	for n in p.get_animation_list():
		var some := []
		for i in 9:
			var y: Vector3 = reach.call(n, p.get_animation(n).length * i / 8.0 * 0.999)
			some.append(snappedf(maxf(0.0, maxf(floor_ - y.x, 0.5 * (floor_ - y.y))), 0.01 * tall))
		if p.get_animation(n).loop_mode == Animation.LOOP_NONE and n not in ["die", "sad", "roll", "land", "hit", "slide", "wake", "spawn"]:  # a blow may reach into the ground
			some.fill(some.min())
		if n != "idle" and some.max() > 0.03 * tall:
			lifts[n] = some
	p.stop()
	for i in stance.size():
		bones.set_bone_pose(i, stance[i])
	if lifts.is_empty():
		return dip
	var way := bones.global_basis.inverse() * up
	var front := str(p.get_node(p.root_node).get_path_to(bones)) + ":"
	for n in p.get_animation_list():  # all of them, so that the next movement puts it down again
		var a := p.get_animation(n)
		for b in bones.get_bone_count():
			if bones.get_bone_parent(b) >= 0:
				continue
			var i := a.find_track(NodePath(front + bones.get_bone_name(b)), Animation.TYPE_POSITION_3D)
			if i < 0:
				i = a.add_track(Animation.TYPE_POSITION_3D)
				a.track_set_path(i, NodePath(front + bones.get_bone_name(b)))
				a.position_track_insert_key(i, 0.0, stance[b].origin)
			if not lifts.has(n):
				continue
			var keys := {}
			for k in a.track_get_key_count(i):
				keys[a.track_get_key_time(i, k)] = a.track_get_key_value(i, k)
			for k in 9:
				var t := a.length * k / 8.0
				keys[t] = a.position_track_interpolate(i, t)
			for t in keys:
				var k := clampf(t / a.length, 0.0, 1.0) * 8.0
				a.position_track_insert_key(i, t, keys[t] + way * lerpf(lifts[n][int(k)], lifts[n][mini(int(k) + 1, 8)], k - int(k)))
	return dip


func on_bones_only(lib: AnimationLibrary, bones: Skeleton3D, p: AnimationPlayer) -> bool:
	for n in lib.get_animation_list():
		var a := lib.get_animation(n)
		for i in a.get_track_count():
			var path := a.track_get_path(i)
			if path.get_subname_count() == 0 or a.track_get_type(i) not in [Animation.TYPE_POSITION_3D, Animation.TYPE_ROTATION_3D, Animation.TYPE_SCALE_3D]:
				return false
			if path.get_concatenated_names() != "*" and p and p.get_node(p.root_node).get_node_or_null(NodePath(path.get_concatenated_names())) != bones:
				return false
	return lib.get_animation_list().size() > 0


## The same movements are kept once, however many figures use them.
func once(lib: AnimationLibrary) -> AnimationLibrary:
	var t := ""
	for n in lib.get_animation_list():
		var a := lib.get_animation(n)
		t += "%s %.3f %d;" % [n, a.length, a.get_track_count()]
		for i in a.get_track_count():
			var k := a.track_get_key_count(i)
			t += "%s %d %s %s," % [a.track_get_path(i), k, str(a.track_get_key_value(i, 0)).left(30), str(a.track_get_key_value(i, k / 2)).left(30)]
	var at := "res://lib/clips/%s.res" % t.sha1_text().left(16)
	if not FileAccess.file_exists(at):
		keep(lib, at)
	return load(at)


# ---- one set of movements for every two-legged figure --------------------------------------------------------------
var master := {}  # part -> bone, rests and movements of the figure that can do everything
var master_bones: Skeleton3D
var master_lib: AnimationLibrary

const LIMBS := {"arm_l": "fore_l", "fore_l": "hand_l", "arm_r": "fore_r", "fore_r": "hand_r", "thigh_l": "shin_l", "shin_l": "foot_l", "thigh_r": "shin_r", "shin_r": "foot_r"}
const PARTS := {"hips": "hips", "pelvis": "hips", "spine": "spine", "spine01": "spine", "spine001": "spine", "abdomen": "spine", "spine02": "spine2", "spine002": "spine2", "spine03": "chest", "spine003": "chest", "chest": "chest", "torso": "chest",
	"neck": "neck", "neck01": "neck", "head": "head", "head2": "head", "shoulder": "shoulder", "clavicle": "shoulder", "upperarm": "arm", "lowerarm": "fore", "forearm": "fore", "hand": "hand", "wrist": "hand", "fist": "hand", "palm": "hand",
	"thigh": "thigh", "upperleg": "thigh", "calf": "shin", "shin": "shin", "lowerleg": "shin", "foot": "foot"}


## part -> number of the bone
func parts(b: Skeleton3D) -> Dictionary:
	var out := {}
	var order := []
	for i in b.get_bone_count():
		order.append(b.get_bone_name(i).to_lower())
	for i in order.size():
		var n: String = order[i].get_slice(":", order[i].get_slice_count(":") - 1).trim_prefix("mixamorig_").trim_prefix("def-").trim_prefix("bip01 ")
		if n.contains("_") and n.get_slice("_", n.get_slice_count("_") - 1).is_valid_int() and n.get_slice("_", n.get_slice_count("_") - 1).length() > 1:
			n = n.left(n.rfind("_"))  # a number some collections add
		var side := ""
		for s in ["left", "right"]:  # LeftUpLeg, LeftLeg, LeftArm, LeftForeArm
			if n.begins_with(s) and n.length() > s.length():
				side = "_" + s[0]
				n = {"upleg": "thigh", "leg": "shin", "arm": "upperarm"}.get(n.trim_prefix(s), n.trim_prefix(s))
		for s in ["l", "r"]:
			if side == "" and (n.ends_with("." + s) or n.ends_with("_" + s)):
				side = "_" + s
				n = n.left(-2)
		n = n.replace("_", "").replace(".", "").replace(" ", "")
		var p: String = PARTS.get(n, "")
		if n == "torso" and order.has("chest"):
			p = "spine2"
		if p == "":
			for f in ["index", "middle", "ring", "pinky", "thumb"]:
				var m: String = n.trim_prefix("f").replace("0", "")
				if m in [f + "1", f + "2", f + "3"]:
					p = m
		if p and not out.has(p + side):
			out[p + side] = i
	return out


func human(b: Skeleton3D) -> bool:
	var p := parts(b)
	for k in ["hips", "head", "arm_l", "arm_r", "fore_l", "fore_r", "thigh_l", "thigh_r", "shin_l", "shin_r"]:
		if not p.has(k):
			return false
	return true


## The figure of the Universal Animation Library with its movements by their plain names (jobs name the files).
func learn_master() -> bool:
	if master_lib:
		return true
	if not FileAccess.file_exists("res://lib/clips/master.scn"):
		return false
	var s: Node = load("res://lib/clips/master.scn").instantiate()
	get_root().add_child(s)
	master_bones = s.find_children("*", "Skeleton3D", true, false)[0]
	master_lib = s.find_children("*", "AnimationPlayer", true, false)[0].get_animation_library("")
	return true


## Movements a figure lacks are taken over from the figure that has them all.
func complete(lib: AnimationLibrary, b: Skeleton3D) -> void:
	if not learn_master():
		return
	var from := parts(master_bones)
	var to := parts(b)
	for n in master_lib.get_animation_list():
		if lib.has_animation(n):
			continue
		lib.add_animation(n, over(master_lib.get_animation(n), master_bones, from, b, to, lib.get_animation("idle") if lib.has_animation("idle") else null))


func turn_of(t: Transform3D) -> Quaternion:
	return t.basis.orthonormalized().get_rotation_quaternion()


## A pose of all bones at one moment, in the space of the scene.
func pose_at(a: Animation, b: Skeleton3D, tracks: Dictionary, t: float, order: Array) -> Array:
	var out := []
	out.resize(b.get_bone_count())
	for i in order:
		var r := b.get_bone_rest(i)
		var p := r.origin
		var q := r.basis.get_rotation_quaternion()
		if tracks.has(i):
			if tracks[i][0] >= 0:
				p = a.position_track_interpolate(tracks[i][0], t)
			if tracks[i][1] >= 0:
				q = a.rotation_track_interpolate(tracks[i][1], t)
		var up := b.get_bone_parent(i)
		out[i] = (out[up] if up >= 0 else b.global_transform) * Transform3D(Basis(q), p)
	return out


func tracks_of(a: Animation, b: Skeleton3D) -> Dictionary:
	var out := {}
	for i in a.get_track_count():
		if a.track_get_path(i).get_subname_count() == 0:
			continue
		var k := b.find_bone(a.track_get_path(i).get_subname(0))
		if k < 0:
			continue
		if not out.has(k):
			out[k] = [-1, -1]
		if a.track_get_type(i) == Animation.TYPE_POSITION_3D:
			out[k][0] = i
		elif a.track_get_type(i) == Animation.TYPE_ROTATION_3D:
			out[k][1] = i
	return out


func order_of(b: Skeleton3D) -> Array:
	var out := Array(b.get_parentless_bones())
	var i := 0
	while i < out.size():
		out.append_array(Array(b.get_bone_children(out[i])))
		i += 1
	return out


## The movement a of one figure for another: every limb points the same way, the hips go up and down as far as the legs are long.
func over(a: Animation, s: Skeleton3D, sp: Dictionary, d: Skeleton3D, dp: Dictionary, calm: Animation) -> Animation:
	var so := order_of(s)
	var dorder := order_of(d)
	var st := tracks_of(a, s)
	var sr := pose_at(a, s, {}, 0, so)
	var dr := pose_at(a, d, {}, 0, dorder)
	var ct := tracks_of(calm, d) if calm else {}
	var of := {}  # bone of d -> part
	for p in dp:
		of[dp[p]] = p
	# how the resting limbs of the two differ
	var bend := {}
	for p in LIMBS:
		if dp.has(p) and dp.has(LIMBS[p]) and sp.has(p) and sp.has(LIMBS[p]):
			var x: Vector3 = (dr[dp[LIMBS[p]]].origin - dr[dp[p]].origin).normalized()
			var y: Vector3 = (sr[sp[LIMBS[p]]].origin - sr[sp[p]].origin).normalized()
			bend[p] = Quaternion(x, y) if x.dot(y) > -0.999 else Quaternion.IDENTITY
	for q in ["_l", "_r"]:
		var h: Quaternion = bend.get("fore" + q, Quaternion.IDENTITY)
		bend["hand" + q] = h
		for f in ["index", "middle", "ring", "pinky", "thumb"]:
			for i in [1, 2, 3]:
				bend["%s%d%s" % [f, i, q]] = h
	var above := {}  # what a bone hangs on, whatever its maker hung it on: some hang legs, arms and hips side by side on a bone that nobody moves
	for q in ["", "_l", "_r"]:
		for x in [["spine", "hips"], ["spine2", "spine", "hips"], ["chest", "spine2", "spine", "hips"], ["neck", "chest", "spine2", "spine", "hips"], ["head", "neck", "chest", "spine2", "spine", "hips"]] if q == "" else [
				["thigh", "hips"], ["shin", "thigh"], ["foot", "shin"], ["shoulder", "chest", "spine2", "spine", "hips"], ["arm", "shoulder", "chest", "spine2", "spine", "hips"], ["fore", "arm"], ["hand", "fore"]]:
			if not dp.has(x[0] + q):
				continue
			for y in x.slice(1):
				var on: int = dp.get(y + q, dp.get(y, -1))
				if on < 0:
					continue
				var up := d.get_bone_parent(dp[x[0] + q])
				while up >= 0 and up != on:
					up = d.get_bone_parent(up)
				if up < 0:
					above[dp[x[0] + q]] = on
				break
	var order := []  # each after what it hangs on
	var left := dorder.duplicate()
	while left:
		var ready := left.filter(func(i): return (d.get_bone_parent(i) < 0 or d.get_bone_parent(i) in order) and (not above.has(i) or above[i] in order))
		if ready.is_empty():  # a ring: as the maker hung them
			for i in left:
				above.erase(i)
			continue
		order.append_array(ready)
		left = left.filter(func(i): return i not in ready)
	var late := above.keys()
	var high: float = maxf(dr[dp.hips].origin.y, 0.01) / maxf(sr[sp.hips].origin.y, 0.01)
	var out := Animation.new()
	out.length = a.length
	out.loop_mode = a.loop_mode
	var tr := {}
	for i in order:
		tr[i] = [-1, out.add_track(Animation.TYPE_ROTATION_3D)]
		out.track_set_path(tr[i][1], NodePath("*:" + d.get_bone_name(i)))
		if i == dp.hips or i in late:
			tr[i][0] = out.add_track(Animation.TYPE_POSITION_3D)
			out.track_set_path(tr[i][0], NodePath("*:" + d.get_bone_name(i)))
	var n := maxi(2, ceili(a.length * 24) + 1)
	var before := {}
	for f in n:
		var t := a.length * f / (n - 1)
		var src := pose_at(a, s, st, t, so)
		var g := []
		g.resize(d.get_bone_count())
		for i in order:
			var up := d.get_bone_parent(i)
			var on: Transform3D = g[up] if up >= 0 else d.global_transform
			var r := d.get_bone_rest(i)
			var p: String = of.get(i, "")
			var now: Transform3D
			if p and sp.has(p):
				var q: Quaternion = turn_of(src[sp[p]]) * turn_of(sr[sp[p]]).inverse() * bend.get(p, Quaternion.IDENTITY) * turn_of(dr[i])
				var at: Vector3 = on * r.origin
				if i == dp.hips:
					at = dr[i].origin + (src[sp.hips].origin - sr[sp.hips].origin) * high
				elif i in late:
					at = g[above[i]] * (dr[above[i]].affine_inverse() * dr[i].origin)
				now = Transform3D(Basis(q).scaled(dr[i].basis.get_scale()), at)
			else:
				var q := r.basis.get_rotation_quaternion()
				if ct.has(i) and ct[i][1] >= 0 and d.get_bone_children(i).size() < 2 and up >= 0 and up != d.get_parentless_bones()[0]:
					q = calm.rotation_track_interpolate(ct[i][1], 0.0)
				now = on * Transform3D(Basis(q).scaled(r.basis.get_scale()), r.origin)
			g[i] = now
			var mine: Transform3D = on.affine_inverse() * now
			var q := turn_of(mine)
			if before.has(i) and before[i].dot(q) < 0:
				q = -q
			if not before.has(i) or f == n - 1 or before[i].angle_to(q) > 0.004:
				out.rotation_track_insert_key(tr[i][1], t, q)
				before[i] = q
			if tr[i][0] >= 0:
				out.position_track_insert_key(tr[i][0], t, mine.origin)
	return out


## Puts the clothes, hair or head of another file onto these bones. f: file, only: keep what hangs on these parts, colour.
func dress(bones: Skeleton3D, f: Dictionary) -> void:
	var s := read(f.file)
	if s == null:
		return
	get_root().add_child(s)
	var theirs: Skeleton3D = s.find_children("*", "Skeleton3D", true, false)[0]
	for m in s.find_children("*", "MeshInstance3D", true, false):
		if f.has("parts") and not f.parts.any(func(x): return str(m.name).contains(x)):
			continue
		var skin := Skin.new()
		for i in m.skin.get_bind_count():
			var n: String = m.skin.get_bind_name(i)
			if n == "":
				n = theirs.get_bone_name(m.skin.get_bind_bone(i))
			skin.add_named_bind(n, m.skin.get_bind_pose(i))
		if f.has("only"):
			m.mesh = keep_part(m, theirs, f.only, f.get("above", 0.0))
		var c := MeshInstance3D.new()
		c.name = m.name
		c.mesh = m.mesh
		c.skin = skin
		bones.add_child(c)
		c.skeleton = NodePath("..")
		var colour: String = f.get("brow", "") if str(m.name).contains("Eyebrow") else f.get("colour", "")
		if colour:
			for i in c.mesh.get_surface_count():
				var mat := (c.mesh.surface_get_material(i) as BaseMaterial3D).duplicate() as BaseMaterial3D
				mat.albedo_color = Color(colour)
				c.set_surface_override_material(i, mat)
	s.free()


## Only the triangles that hang on the named bones (and lie above a height).
func keep_part(m: MeshInstance3D, b: Skeleton3D, names: Array, above: float) -> ArrayMesh:
	var out := ArrayMesh.new()
	var good := {}
	for i in m.skin.get_bind_count():
		var n: String = m.skin.get_bind_name(i)
		if n == "":
			n = b.get_bone_name(m.skin.get_bind_bone(i))
		good[i] = n in names
	for i in m.mesh.get_surface_count():
		var a: Array = m.mesh.surface_get_arrays(i)
		var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
		var per: int = a[Mesh.ARRAY_BONES].size() / v.size()
		var ok := PackedByteArray()
		ok.resize(v.size())
		for q in v.size():
			var sum := 0.0
			for c in per:
				if good[a[Mesh.ARRAY_BONES][q * per + c]]:
					sum += a[Mesh.ARRAY_WEIGHTS][q * per + c]
			ok[q] = int(sum > 0.35 and v[q].y >= above)
		var ix := PackedInt32Array()
		var old: PackedInt32Array = a[Mesh.ARRAY_INDEX]
		for q in range(0, old.size(), 3):
			if ok[old[q]] and ok[old[q + 1]] and ok[old[q + 2]]:
				ix.append_array([old[q], old[q + 1], old[q + 2]])
		if ix.is_empty():
			continue
		a[Mesh.ARRAY_INDEX] = ix
		for k in [Mesh.ARRAY_COLOR, Mesh.ARRAY_CUSTOM0, Mesh.ARRAY_CUSTOM1, Mesh.ARRAY_CUSTOM2, Mesh.ARRAY_CUSTOM3]:
			a[k] = null
		out.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a, [], {}, Mesh.ARRAY_FLAG_USE_8_BONE_WEIGHTS if per == 8 else 0)
		out.surface_set_material(out.get_surface_count() - 1, m.mesh.surface_get_material(i))
	return out


## The figure that can do everything: the first file with its movements, those of the others brought over to it, and what they lack, made here.
func master_file(j: Dictionary) -> Dictionary:
	var s: Node3D
	var bones: Skeleton3D
	var p: AnimationPlayer
	var lib: AnimationLibrary
	for f in j.files:
		var q := read(f, false)
		get_root().add_child(q)
		var b: Skeleton3D = q.find_children("*", "Skeleton3D", true, false)[0]
		var own_: AnimationPlayer = q.find_children("*", "AnimationPlayer", true, false)[0]
		var some := gather([[own_, b]], j.clips)
		for n in some.get_animation_list():
			var a := some.get_animation(n)
			for i in a.get_track_count():
				a.track_set_path(i, NodePath("*:" + a.track_get_path(i).get_subname(0)))
		if s == null:
			s = q
			bones = b
			p = own_
			lib = some
			continue
		for n in some.get_animation_list():
			if not lib.has_animation(n):
				lib.add_animation(n, over(some.get_animation(n), b, parts(b), bones, parts(bones), null))
	lib.add_animation("climb", drawn(bones, lib.get_animation("idle"), 1.0, true, CLIMB))
	lib.add_animation("wave", drawn(bones, lib.get_animation("idle"), 0.9, true, WAVE))
	if lib.has_animation("sleep"):  # only the lying at its start
		var a := lib.get_animation("sleep")
		for i in a.get_track_count():
			while a.track_get_key_count(i) > 1:
				a.track_remove_key(i, a.track_get_key_count(i) - 1)
		a.length = 1.0
		a.loop_mode = Animation.LOOP_LINEAR
	for m in s.find_children("*", "MeshInstance3D", true, false):
		m.free()
	p.remove_animation_library("")
	p.add_animation_library("", lib)
	own(s, s)
	var pack := PackedScene.new()
	pack.pack(s)
	var e := keep(pack, j.out)
	return {"clips": Array(lib.get_animation_list()).map(func(x): return str(x))} if e == OK else {"bad": "cannot save"}


# where limbs point at moments of a movement (share of its length); the figure looks along +z here, its left is +x
const CLIMB := {
	"arm_r": [[0.0, Vector3(-0.3, 0.8, 0.55)], [0.5, Vector3(-0.35, -0.25, 0.9)]], "fore_r": [[0.0, Vector3(0.12, 0.85, 0.5)], [0.5, Vector3(0.1, 0.75, 0.65)]],
	"arm_l": [[0.0, Vector3(0.35, -0.25, 0.9)], [0.5, Vector3(0.3, 0.8, 0.55)]], "fore_l": [[0.0, Vector3(-0.1, 0.75, 0.65)], [0.5, Vector3(-0.12, 0.85, 0.5)]],
	"thigh_r": [[0.0, Vector3(-0.15, -0.95, 0.3)], [0.5, Vector3(-0.25, -0.35, 0.9)]], "shin_r": [[0.0, Vector3(0.0, -0.98, -0.1)], [0.5, Vector3(0.05, -0.95, -0.25)]],
	"thigh_l": [[0.0, Vector3(0.25, -0.35, 0.9)], [0.5, Vector3(0.15, -0.95, 0.3)]], "shin_l": [[0.0, Vector3(-0.05, -0.95, -0.25)], [0.5, Vector3(0.0, -0.98, -0.1)]],
}
const WAVE := {"arm_r": [[0.0, Vector3(-0.8, 0.5, 0.25)], [0.5, Vector3(-0.8, 0.55, 0.25)]], "fore_r": [[0.0, Vector3(-0.55, 0.83, 0.1)], [0.5, Vector3(0.45, 0.88, 0.15)]]}


func drawn(b: Skeleton3D, calm: Animation, long: float, loop: bool, ways: Dictionary) -> Animation:
	var p := parts(b)
	var order := order_of(b)
	var rest := pose_at(calm, b, {}, 0, order)
	var ct := tracks_of(calm, b)
	var out := Animation.new()
	out.length = long
	out.loop_mode = Animation.LOOP_LINEAR if loop else Animation.LOOP_NONE
	var tr := {}
	for i in order:
		tr[i] = [out.add_track(Animation.TYPE_POSITION_3D) if i == p.hips else -1, out.add_track(Animation.TYPE_ROTATION_3D)]
		for k in tr[i]:
			if k >= 0:
				out.track_set_path(k, NodePath("*:" + b.get_bone_name(i)))
	var before := {}
	for f in 25:
		var x := f / 24.0
		var stand := pose_at(calm, b, ct, 0.0, order)
		var g := []
		g.resize(b.get_bone_count())
		for i in order:
			var up := b.get_bone_parent(i)
			var on: Transform3D = g[up] if up >= 0 else b.global_transform
			var was: Transform3D = (stand[up] if up >= 0 else b.global_transform).affine_inverse() * stand[i]
			g[i] = on * was
			for k in ways:
				if p[k] == i:
					var w: Array = ways[k]
					var y := 0.5 - 0.5 * cos(TAU * x)  # there and back
					var to: Vector3 = (w[0][1] as Vector3).normalized().slerp((w[1][1] as Vector3).normalized(), y)
					var is_: Vector3 = (rest[p[LIMBS[k]]].origin - rest[i].origin).normalized()
					g[i] = Transform3D(Basis(Quaternion(is_, to) * turn_of(rest[i])).scaled(rest[i].basis.get_scale()), g[i].origin)
			var mine: Transform3D = on.affine_inverse() * g[i]
			var q := turn_of(mine)
			if before.has(i) and before[i].dot(q) < 0:
				q = -q
			before[i] = q
			out.rotation_track_insert_key(tr[i][1], x * long, q)
			if i == p.hips:
				out.position_track_insert_key(tr[i][0], x * long, mine.origin)
	return out


func clips(j: Dictionary) -> Dictionary:
	var from := []
	var held := []
	for f in j.files:
		var s := read(f, false)
		if s == null:
			continue
		get_root().add_child(s)
		held.append(s)
		var bones: Skeleton3D = null
		for b in s.find_children("*", "Skeleton3D", true, false):
			if bones == null or b.get_bone_count() > bones.get_bone_count():
				bones = b
		for p in s.find_children("*", "AnimationPlayer", true, false):
			from.append([p, bones])
	var lib := gather(from, j.clips)
	for n in lib.get_animation_list():
		var a := lib.get_animation(n)
		for i in range(a.get_track_count() - 1, -1, -1):
			var path := a.track_get_path(i)
			if path.get_subname_count() == 0:
				a.remove_track(i)
			else:
				a.track_set_path(i, NodePath("*:" + path.get_subname(0)))
	if held and from[0][1] and human(from[0][1]):
		complete(lib, from[0][1])
	for n in lib.get_animation_list():
		var a := lib.get_animation(n)
		for i in a.get_track_count():
			a.track_set_path(i, NodePath("Bones:" + a.track_get_path(i).get_subname(0)))
	var e := keep(lib, j.out)
	for s in held:
		s.free()
	return {"clips": Array(lib.get_animation_list()).map(func(s): return str(s))} if e == OK else {"bad": "cannot save"}


# ---- pictures ------------------------------------------------------------------------------------------------------
func paint(m: BaseMaterial3D, big: int, j: Dictionary) -> void:
	if m.metallic_texture == null and is_equal_approx(m.metallic, 0.4):  # a leftover of how these packs were turned into files: makes all look dirty
		m.metallic = 0.0
		m.roughness = maxf(m.roughness, 0.75)
	if m.shading_mode == BaseMaterial3D.SHADING_MODE_UNSHADED:  # it would shine in the dark
		m.shading_mode = BaseMaterial3D.SHADING_MODE_PER_PIXEL
		m.roughness = 0.9
		m.metallic = 0.0
	if m.resource_name == "Skin" and m.albedo_texture == null and m.albedo_color.v < 0.2:
		m.albedo_color = Color(["#e3b08c", "#c98d66", "#8d5a3b", "#f0c6a3", "#6d4530"][abs(str(j.id).hash()) % 5])
	for slot in [BaseMaterial3D.TEXTURE_ALBEDO, BaseMaterial3D.TEXTURE_NORMAL, BaseMaterial3D.TEXTURE_ROUGHNESS, BaseMaterial3D.TEXTURE_METALLIC, BaseMaterial3D.TEXTURE_AMBIENT_OCCLUSION, BaseMaterial3D.TEXTURE_EMISSION]:
		var t := m.get_texture(slot)
		if t == null:
			continue
		var kind := "colour" if slot in [BaseMaterial3D.TEXTURE_ALBEDO, BaseMaterial3D.TEXTURE_EMISSION] else ("normal" if slot == BaseMaterial3D.TEXTURE_NORMAL else "plain")
		var im := t.get_image()
		if im == null or im.is_empty():
			m.set_texture(slot, null)
			continue
		if slot == BaseMaterial3D.TEXTURE_ALBEDO and m.transparency != BaseMaterial3D.TRANSPARENCY_DISABLED:
			im = sheer(m, im)
		m.set_texture(slot, press(im, big, kind))
	if m.transparency in [BaseMaterial3D.TRANSPARENCY_ALPHA, BaseMaterial3D.TRANSPARENCY_ALPHA_DEPTH_PRE_PASS] and m.albedo_texture == null and m.albedo_color.a > 0.98:
		m.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED
	if j.get("style", "") == "toon":
		m.metallic_specular = minf(m.metallic_specular, 0.3)


## Leaves and fences are cut out rather than blended: that keeps their shadows and their order right.
## Where the see-through part got lost on the way and only black is left around the leaves, black is made see-through again.
func sheer(m: BaseMaterial3D, im: Image) -> Image:
	im = im.duplicate()
	if im.is_compressed():
		im.decompress()
	if im.detect_alpha() == Image.ALPHA_NONE and m.albedo_color.a > 0.98:
		var s := im.duplicate() as Image
		s.clear_mipmaps()
		s.convert(Image.FORMAT_RGBA8)
		s.resize(mini(512, s.get_width()), mini(512, s.get_height()), Image.INTERPOLATE_BILINEAR)
		var d := s.get_data()
		var black := 0
		for i in range(0, d.size(), 4):
			var v := maxi(d[i], maxi(d[i + 1], d[i + 2]))
			d[i + 3] = clampi((v - 10) * 18, 0, 255)
			black += int(v < 12)
		if black * 4 < 0.12 * d.size():
			m.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED
			return im
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		m.alpha_scissor_threshold = 0.4
		return Image.create_from_data(s.get_width(), s.get_height(), false, Image.FORMAT_RGBA8, d)
	var c := im.duplicate() as Image
	c.convert(Image.FORMAT_RGBA8)
	c.resize(64, 64, Image.INTERPOLATE_NEAREST)
	var half := 0
	var low := 0
	for x in 64:
		for y in 64:
			var a := c.get_pixel(x, y).a
			half += int(a > 0.15 and a < 0.85)
			low += int(a < 0.5)
	if low == 0 and half == 0 and m.albedo_color.a > 0.98:
		m.transparency = BaseMaterial3D.TRANSPARENCY_DISABLED
	elif m.transparency in [BaseMaterial3D.TRANSPARENCY_ALPHA, BaseMaterial3D.TRANSPARENCY_ALPHA_DEPTH_PRE_PASS] and half < 0.12 * 4096 and m.albedo_color.a > 0.9:
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR
		m.alpha_scissor_threshold = 0.4
	return im


## The picture small enough, with its smaller copies, squeezed for the card, kept once however many things use it.
func press(im: Image, big: int, kind: String) -> Texture2D:
	var key := kind + str(big) + str(im.get_width()) + hash_of(im.get_data())
	var at := "res://lib/tex/%s.res" % key.sha1_text().substr(0, 20)
	if made.has(at):
		return made[at]
	if not FileAccess.file_exists(at):
		keep(ready_picture(im.duplicate(), big, kind), at)
	made[at] = load(at)
	return made[at]


func hash_of(b: PackedByteArray) -> String:
	var h := HashingContext.new()
	h.start(HashingContext.HASH_SHA1)
	h.update(b)
	return h.finish().hex_encode()


func ready_picture(im: Image, big: int, kind: String) -> Texture2D:
	if im.is_compressed():
		im.decompress()
	im.clear_mipmaps()
	var w := im.get_width()
	var h := im.get_height()
	var k := minf(1.0, float(big) / maxi(w, h))
	# sides of 4, 8, 16 ... so that the squeezing and the smaller copies work
	var nw := clampi(nearest_po2(int(w * k * 0.75)), 4, 4096) if kind != "icon" else w
	var nh := clampi(nearest_po2(int(h * k * 0.75)), 4, 4096) if kind != "icon" else h
	if nw != w or nh != h:
		im.resize(nw, nh, Image.INTERPOLATE_LANCZOS if im.get_format() < Image.FORMAT_RF else Image.INTERPOLATE_BILINEAR)
	if kind == "icon":
		im.resize(big, big, Image.INTERPOLATE_LANCZOS)
		im.convert(Image.FORMAT_LA8)
		im.generate_mipmaps()
	elif kind == "sky":
		im.convert(Image.FORMAT_RGBH)
		im.generate_mipmaps()
		im.compress(Image.COMPRESS_BPTC, Image.COMPRESS_SOURCE_GENERIC)
	elif kind == "normal":
		im.convert(Image.FORMAT_RGB8)
		im.generate_mipmaps(true)
		im.compress(Image.COMPRESS_S3TC, Image.COMPRESS_SOURCE_NORMAL)
	else:
		im.convert(Image.FORMAT_RGBA8 if im.detect_alpha() != Image.ALPHA_NONE else Image.FORMAT_RGB8)
		if im.get_format() == Image.FORMAT_RGBA8:
			im.fix_alpha_edges()
		im.generate_mipmaps()
		im.compress(Image.COMPRESS_S3TC, Image.COMPRESS_SOURCE_GENERIC)
	return ImageTexture.create_from_image(im)


func picture(j: Dictionary) -> Dictionary:
	var im := Image.load_from_file(j.file)
	if im == null or im.is_empty():
		return {"bad": "cannot read"}
	var t := ready_picture(im, int(j.get("big", 1024)), j.kind)
	return {"wide": t.get_width()} if keep(t, j.out) == OK else {"bad": "cannot save"}


func font(j: Dictionary) -> Dictionary:
	var f := FontFile.new()
	if f.load_dynamic_font(j.file) != OK:
		return {"bad": "cannot read"}
	f.generate_mipmaps = true
	return {"name": f.get_font_name()} if keep(f, j.out) == OK else {"bad": "cannot save"}


## Written beside its place first, so that nobody ever reads half a file.
func keep(what: Resource, at: String) -> int:
	DirAccess.make_dir_recursive_absolute(ProjectSettings.globalize_path(at.get_base_dir()))
	var by := at.get_base_dir() + "/part_%d_" % OS.get_process_id() + at.get_file()
	var e := ResourceSaver.save(what, by, ResourceSaver.FLAG_COMPRESS)
	if e != OK:
		return e
	return DirAccess.rename_absolute(ProjectSettings.globalize_path(by), ProjectSettings.globalize_path(at))
