extends Node
## THE LIBRARY: 11,000 models, 420 creatures and machines that move, surfaces, skies, letters and icons, found by plain words.
## See what there is before you choose: lib/sheets/kinds.txt (every kind and how many, in which look), lib/sheets/<kind>.jpg (their pictures with the
## id and the size under each), lib/sheets/moves_*.jpg (what the creatures can do).
##
##   func build(r):
##       Lib.style = "toon"                                     # the look of this game: "toon", "painted", "real" or "retro"; first thing in build
##       var tree := Lib.make(Lib.pick("tree", r), 6.0)         # one by chance, 6 m tall
##       tree.position = Vector3(4, 0, 2)
##       add_child(Lib.solid(tree))                             # with a body one bumps into; from now on move the body that it gives back
##       wolf = Lib.make("wolf"); add_child(wolf)               # always the same one; Lib.make("dungeon_remastered/chest") by its id
##       floor.material_override = Lib.surface("planks", r)     # on any shape, without seams
##       environment.sky = Lib.sky("sunset", r); Lib.sun(environment.sky, my_directional_light)
##   func _physics_process(_d):
##       Lib.play(wolf, "run")                                  # every step; the clip goes on until you ask for another
##
## FINDING   Every word must fit the kind, the words, the pack, the style or the id of a thing. Best fit first: the very kind ("chest"), then things of that
##           kind with more words ("gold chest"), then kinds that contain it, then all the rest. Things in the look of Lib.style come before the others, and a
##           word that is a look ("toon tree") asks for it. Lib.make on words takes the first, Lib.pick one of the best by chance, Lib.find gives all.
##           "dog", "man", "dragon" give living ones; those that cannot walk are of the kind "still dog". Where kinds.txt knows only things (giraffe), none moves.
##           An entry has id, what, kind, words (one text), style, size (metres), clips (its movements), rigged, file.
## THINGS    In metres and at true size (a chest 0.6 m, a person 1.7 m, a tree 4 to 12 m); the origin is the middle of the underside, the front looks to -z,
##           y is up. Pieces of building sets keep the grid of their maker, so that they fit together. tall makes a thing that high, for creatures without
##           hat and horns. Turn, move and scale the node as you like.
## BODIES    Lib.solid(node, "box" | "hull" | "mesh"): a box is cheapest, a hull follows rocks, mesh is for stairs, arches and walls with doors (what has
##           bones gets a hull instead). Trees get only their trunk, as high as the tree. Lib.shape gives only the shape, for a body or a zone of your
##           own. For creatures that walk take a capsule of your own.
## MOVEMENTS idle walk run sprint sneak fall block aim carry climb swim sit wave cheer sleep eat fly go round and round;
##           jump land roll hit die attack1 attack2 attack3 heavy cast shoot pick throw run once and keep their last pose: after the seconds Lib.play
##           answered, ask for "idle" again. 188 two-legged figures have all of them but fly, the others what their maker gave them (100 cannot die); when one is
##           missing the next best is taken (run for sprint). Lib.has says whether it is really there, Lib.can which one would be taken. Some have more: "clips".
##           Movements stay on the spot: move the node yourself. Its height is the ground for all of them: who dies lies on it (let what flies fall
##           first). The feet do not slide when a person of true build walks at 1.1 m/s, runs at 3.0 and sprints at 3.7, a cartoon figure with short
##           legs at 0.6 and 2.4; for other speeds give the last number: Lib.play(n, "run", 0.15, my_speed / 3.0).
##           Whole people who can do everything: "people/ranger_man", _2, _3, "people/ranger_woman", "people/villager_man", "people/villager_woman" and so on.
## SURFACES  Lib.surface(words, r, metres, look) for floors, walls and rocks of your own: photographs as they are, "toon" in few clear tones, "painted" with soft
##           strokes, "retro" with big pixels; the look is that of Lib.style if you give none. metres: how much one repeat covers, 0 for its true size.
##           The same words and metres give the same material again: duplicate() it before you change its colour.
## SKIES     Lib.sky(words, r): "clear", "clouds", "overcast", "fog", "sunset", "sunrise", "night", or a place around you: "forest", "city", "indoor".
##           All are made to be used at energy 1 with the light as Lib.sun sets it; they are photographs, so for a cartoon world look at kit/look.gd first.
## LETTERS   Lib.font("readable" | "bold" | "comic" | "medieval" | "pixel" | "scifi" | "handwritten" | "spooky" | "western"), Lib.icon("heart"): white, to be coloured.
## NO EYES   Without pictures (Lib.dark) nothing is animated and no picture is loaded; sizes, bodies, clips and seconds are the same. Never decide anything by where
##           a hand is or by a signal of the animation player: count the seconds that Lib.play gives.
## MISTAKES  An unknown name gives a pink and black box and an error that names what is close to it.
## COST      The first of a kind takes 1 to 20 ms and 1 to 5 MB, every other one 0.1 ms. Load what you need in build.

const LESS := {  # what to take when a creature cannot do a thing
	"sprint": ["run", "walk"], "run": ["walk", "sprint", "fly", "swim", "idle"], "walk": ["run", "fly", "swim", "idle"], "sneak": ["crouch", "walk", "run"], "fly": ["run", "walk", "swim", "idle"],
	"jump": ["fall", "roll"], "fall": ["jump", "fly", "idle"], "land": ["idle"], "roll": ["dodge_back", "jump", "run"], "hit": ["block", "idle"], "die": ["sad", "sleep", "hit"],
	"attack1": ["attack2", "punch", "attack3", "heavy", "shoot", "hit"], "attack2": ["attack1", "kick", "attack3", "heavy", "shoot"], "attack3": ["attack2", "attack1", "heavy", "shoot"], "heavy": ["attack3", "attack2", "attack1", "shoot"],
	"block": ["guard_idle", "crouch", "idle"], "cast": ["summon", "throw", "shoot", "attack1"], "shoot": ["aim", "cast", "throw", "attack1"], "aim": ["guard_idle", "idle"], "pick": ["interact", "use", "attack1", "idle"], "throw": ["cast", "attack1"],
	"carry": ["walk", "idle"], "climb": ["sneak", "walk"], "swim": ["crawl", "sneak", "walk", "fly", "idle"], "sit": ["sleep", "crouch", "idle"], "wave": ["cheer", "yes", "idle"], "cheer": ["wave", "yes", "jump"], "sleep": ["sit", "idle"], "eat": ["use", "pick", "idle"], "idle": ["fly", "swim", "walk", "run"],
}
const KINDS := ["model", "surface", "sky", "font", "icon"]
const STYLES := ["toon", "painted", "real", "retro"]
const NEAR := {"toon": "painted", "painted": "toon", "real": "painted", "retro": "toon"}  # which look goes best with a game when there is nothing in its own
const NONE := [0.0, 0.0, 0.0]
const KEYS := {"kind": "kind", "file": "file", "size": "size", "clips": "clips", "rigged": "rigged", "tris": "tris", "body": "body", "colour": "colour", "normal": "normal", "arm": "arm", "shade": "shade"}  # so that all entries share these words and stay small

var style := "":  # set it when a game starts ("toon", "painted", "real", "retro") and everything without a style of its own comes in this one where there is one; forgotten with every new game
	set(s):
		style = s
		_life = _now()
var dark := DisplayServer.get_name() == "headless"  # nobody looks: no pictures are loaded and nothing is animated, all else is the same
var all: Array:  # every entry (0.1 s the first time); who made a thing and under which licence stands in lib/catalog.json
	get:
		return range(_ids.size()).map(entry)
var by_id: Dictionary:  # id -> entry, the same (Lib.find(id) is much lighter when you want only one)
	get:
		if _by_id.is_empty():
			for i in _ids.size():
				_by_id[_ids[i]] = entry(i)
		return _by_id
# the catalog, one place in every list for each entry
var _what := PackedByteArray()
var _style := PackedByteArray()
var _count := PackedByteArray()
var _at := PackedInt32Array()
var _kind := PackedStringArray()
var _words := PackedStringArray()
var _ids := PackedStringArray()
var _text := PackedByteArray()
var _by_id := {}
var _place := {}  # id -> number
var _read := {}  # number -> entry already read
var _found := {}
var _shapes := {}
var _held := {}  # scenes, surfaces and skies already loaded
var _blank: Blank
var _life := -1


func _ready() -> void:
	if dark and _blank == null:
		_blank = Blank.new()
		ResourceLoader.add_resource_format_loader(_blank, true)
	var f := FileAccess.open("res://lib/catalog.bin", FileAccess.READ)
	if f == null:
		push_error("The library is empty: run python -m yard.library")
		return
	var n := f.get_buffer(32).to_int32_array()
	_what = f.get_buffer(n[0])
	_style = f.get_buffer(n[1])
	_count = f.get_buffer(n[2])
	_at = f.get_buffer(n[3]).to_int32_array()
	_kind = f.get_buffer(n[4]).get_string_from_utf8().split("\n")
	_words = f.get_buffer(n[5]).get_string_from_utf8().split("\n")
	_ids = f.get_buffer(n[6]).get_string_from_utf8().split("\n")
	_text = f.get_buffer(n[7])


func _exit_tree() -> void:
	if _blank:
		ResourceLoader.remove_resource_format_loader(_blank)
		_blank = null


## Without pictures every picture of the library is an empty one.
class Blank extends ResourceFormatLoader:
	func _get_recognized_extensions() -> PackedStringArray:
		return ["res"]

	func _recognize_path(path: String, _type: StringName) -> bool:
		return path.begins_with("res://lib/tex/")

	func _handles_type(_type: StringName) -> bool:
		return true

	func _get_resource_type(path: String) -> String:
		return "PlaceholderTexture2D" if path.begins_with("res://lib/tex/") else ""

	func _load(_path: String, _original: String, _sub: bool, _cache: int) -> Variant:
		return PlaceholderTexture2D.new()


# ---- finding -------------------------------------------------------------------------------------------------------
## All entries that carry these words, best fit first. style_: "toon", "painted", "real", "retro" or "" for any. what: "model", "surface", "sky", "font", "icon".
func find(words: String, style_ := "", what := "model") -> Array:
	return _ranked(words, style_, what).map(func(x): return entry(x[1]))


## One of the best fits by chance; {} if there is none.
func pick(words: String, r: RandomNumberGenerator, style_ := "", what := "model") -> Dictionary:
	var some := _best(_ranked(words, style_, what))
	return entry(some[r.randi() % some.size()][1]) if some else {}


## The entry with this number.
func entry(i: int) -> Dictionary:
	if not _read.has(i):
		var e := {"id": _ids[i], "what": KINDS[_what[i]], "style": STYLES[_style[i]], "words": _words[i], "size": NONE, "clips": [], "rigged": false}
		var more: Dictionary = JSON.parse_string(_text.slice(_at[i], _at[i + 1]).get_string_from_utf8())
		for k in more:
			e[KEYS.get(k, k)] = more[k]
		_read[i] = e
	return _read[i]


## [[how well it fits, number], ...], best first; those in the style of this game come before the others.
func _ranked(words: String, style_: String, what: String) -> Array:
	_new_game()
	var key := "%s|%s|%s|%s" % [words, style_, what, style]
	if _found.has(key):
		return _found[key]
	var out := []
	var q := split(words)
	if not _place.has(words):
		var at := _ids.find(words)
		var name_ := words
		while at < 0 and name_.contains("/") and name_.get_slice("_", name_.get_slice_count("_") - 1).is_valid_int():
			name_ = name_.left(name_.rfind("_"))  # the pieces of some plants were put together: pack/plant_d_3 is pack/plant_d now
			at = _ids.find(name_)
		if at >= 0 and name_ != words:
			push_warning("Lib: '%s' is called '%s' now" % [words, name_])
		_place[words] = at
	if _place[words] >= 0:
		out.append([9.0, _place[words]])
	elif q:
		var w := KINDS.find(what)
		var s := STYLES.find(style_)
		var look := style if style else ("real" if what == "surface" else "")
		var mine := STYLES.find(look)
		var near := STYLES.find(NEAR.get(look, ""))
		var asked := s < 0 and q.size() > 1 and Array(q).any(func(x): return x in STYLES)
		for i in _what.size():
			if _what[i] != w or s >= 0 and _style[i] != s:
				continue
			var fit := _fit(i, q)
			if fit > 0:
				var extra := 0.0
				if s < 0 and not asked and mine >= 0:
					extra = 0.5 if _style[i] == mine else (0.25 if _style[i] == near else 0.0)
				if what == "icon" and split(_ids[i].get_file()) == q:  # "heart" is the whole heart, not the broken one
					extra = 1.0
				out.append([fit + extra, i])
		out.sort_custom(func(a, b): return a[0] > b[0] or a[0] == b[0] and a[1] < b[1])
	_found[key] = out
	return out


func _best(some: Array) -> Array:
	return some.filter(func(x): return x[0] == some[0][0]) if some else some


## 4: this is its kind, 3: the kind and more words, 2: part of the kind, 1: only among its words, 0: no.
func _fit(i: int, q: PackedStringArray) -> int:
	var in_kind := 0
	for w in q:
		var t := " " + w + " "
		if _kind[i].contains(t):
			in_kind += 1
		elif not _words[i].contains(t):
			return 0
	if in_kind == _count[i]:
		return 4 if in_kind == q.size() else 3
	return 2 if in_kind > 0 else 1


## Plain small words without the s of the many.
func split(s: String) -> PackedStringArray:
	var out := PackedStringArray()
	for w in s.to_lower().replace("_", " ").replace("/", " ").replace("-", " ").replace(".", " ").replace(",", " ").split(" ", false):
		if w.length() > 3 and w.ends_with("s") and not w.ends_with("ss"):
			w = w.left(-1)
		if w not in out:
			out.append(w)
	return out


func _one(what: Variant, kind_of := "model") -> Dictionary:
	if what is Dictionary:
		return what
	var some := _ranked(str(what), "", kind_of)
	return entry(some[0][1]) if some else {}


func _new_game() -> void:
	if _now() != _life:
		style = ""


func _now() -> int:
	var y := get_node_or_null("/root/Yard") if is_inside_tree() else null
	return y.life if y else -1


# ---- things --------------------------------------------------------------------------------------------------------
## An entry, an id or words -> the thing, ready to stand in the world. tall: metres, 0 for its true size.
func make(what: Variant, tall := 0.0) -> Node3D:
	var e := _one(what)
	if e.is_empty():
		return _stand_in(str(what), tall)
	if not _held.has(e.id):
		_held[e.id] = load("res://lib/" + e.file)
	if _held[e.id] == null:
		return _stand_in(e.id, tall)
	var n: Node3D = _held[e.id].instantiate()
	var k: float = tall / maxf(e.get("body", e.size[1]), 0.001) if tall > 0.0 else 1.0
	if k != 1.0:
		var look: Node3D = n.get_node("Look")
		look.transform = Transform3D(Basis.from_scale(Vector3.ONE * k)) * look.transform
	n.set_meta("lib", e.id)
	n.set_meta("k", k)
	n.set_meta("entry", e)
	n.add_to_group("lib")
	var p := _player(n)
	if p:
		p.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_PHYSICS
		if dark:
			p.active = false
		elif can(n, "idle"):
			p.autoplay = can(n, "idle")
	return n


## Nobody can miss it, and the log says what was wrong.
func _stand_in(name_: String, tall: float) -> Node3D:
	push_error("Lib has nothing called '%s'. Close to it: %s" % [name_, ", ".join(_close(name_))])
	var n := Node3D.new()
	var m := MeshInstance3D.new()
	m.name = "Look"
	m.mesh = BoxMesh.new()
	m.mesh.size = Vector3.ONE * (tall if tall > 0 else 1.0)
	m.position.y = m.mesh.size.y / 2
	var im := Image.create(2, 2, false, Image.FORMAT_RGB8)
	im.fill(Color.BLACK)
	im.set_pixel(0, 0, Color(1, 0, 1))
	im.set_pixel(1, 1, Color(1, 0, 1))
	var mat := StandardMaterial3D.new()
	mat.albedo_texture = ImageTexture.create_from_image(im)
	mat.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST
	mat.uv1_scale = Vector3(6, 4, 1)
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.material_override = mat
	n.add_child(m)
	return n


func _close(name_: String, what := "model") -> Array:
	var best := {}
	var q := split(name_)
	for i in _ids.size():
		if _what[i] != KINDS.find(what):
			continue
		var k := _kind[i].strip_edges()
		if best.has(k):
			continue
		var s: float = name_.to_lower().similarity(k)
		for w in q:
			s = maxf(s, 0.75 if _kind[i].contains(" " + w + " ") else (0.6 if _words[i].contains(" " + w + " ") else 0.9 * w.similarity(k)))
		best[k] = s
	var names := best.keys()
	names.sort_custom(func(a, b): return best[a] > best[b])
	return names.slice(0, 8)


## How big a thing from Lib.make is now, in metres (width, height, depth).
func size(node: Node3D) -> Vector3:
	return _box(node).size


func _box(node: Node3D) -> AABB:
	if node.has_meta("box"):
		var b: AABB = node.get_meta("box")
		var k: float = node.get_meta("k", 1.0)
		return AABB(b.position * k, b.size * k)
	var out := AABB()
	var first := true
	for m in node.find_children("*", "MeshInstance3D", true, false) + ([node] if node is MeshInstance3D else []):
		var t := Transform3D.IDENTITY
		var at: Node = m
		while at != node and at is Node3D:
			t = at.transform * t
			at = at.get_parent()
		var b: AABB = t * m.get_aabb()
		out = b if first else out.merge(b)
		first = false
	return out


## Puts a thing into a body that cannot be walked through and returns that body; it stands where the thing stood.
## "box" is cheapest, "hull" follows the outline (rocks), "mesh" every triangle (arches, stairs, walls with doors). Trees get only their trunk.
func solid(node: Node3D, how := "box") -> StaticBody3D:
	var b := StaticBody3D.new()
	if node.name:
		b.name = node.name
	var up := node.get_parent()
	var s := node.transform.basis.get_scale()
	b.transform = Transform3D(node.transform.basis.orthonormalized(), node.position)
	node.transform = Transform3D(Basis.from_scale(s), Vector3.ZERO)
	if up:
		up.remove_child(node)
		up.add_child(b)
	b.add_child(node)
	b.add_child(shape(node, how, s))
	return b


## Only the shape, to put into a body or a zone of your own (the origin is the same as that of the thing).
func shape(node: Node3D, how := "box", more := Vector3.ONE) -> CollisionShape3D:
	var c := CollisionShape3D.new()
	var k: Vector3 = Vector3.ONE * node.get_meta("k", 1.0) * more
	if how == "mesh" and node.has_meta("bones"):  # its triangles move
		how = "hull"
	var key := "%s|%s|%s" % [node.get_meta("lib", node.get_instance_id()), how, k]
	var trunk: Vector2 = node.get_meta("trunk", Vector2.ZERO)
	if trunk.x > 0.0 and how != "mesh":
		if not _shapes.has(key):
			var y := CylinderShape3D.new()
			y.radius = maxf(trunk.x * k.x, 0.05)
			y.height = trunk.y * k.y
			_shapes[key] = y
		c.shape = _shapes[key]
		c.position.y = c.shape.height / 2
		return c
	var b := _box(node)
	if how == "box":
		if not _shapes.has(key):
			var q := BoxShape3D.new()
			q.size = (b.size * more).max(Vector3.ONE * 0.02)
			_shapes[key] = q
		c.shape = _shapes[key]
		c.position = b.get_center() * more
		return c
	if not _shapes.has(key):
		var v := PackedVector3Array()
		if how == "hull" and node.has_meta("hull"):
			v = node.get_meta("hull")
		elif node.has_meta("faces"):
			v = node.get_meta("faces")
		else:
			k = more
			for m in node.find_children("*", "MeshInstance3D", true, false):
				var t := Transform3D.IDENTITY
				var at: Node = m
				while at != node and at is Node3D:
					t = at.transform * t
					at = at.get_parent()
				v.append_array(t * m.mesh.get_faces())
		v = Transform3D(Basis.from_scale(k)) * v
		if how == "hull":
			var h := ConvexPolygonShape3D.new()
			h.points = v
			_shapes[key] = h
		else:
			var h := ConcavePolygonShape3D.new()
			h.set_faces(v)
			_shapes[key] = h
	c.shape = _shapes[key]
	return c


# ---- movements -----------------------------------------------------------------------------------------------------
## Moves a creature. May be called every step: what is under way goes on; a blow asked for anew starts anew.
## Answers how long the movement takes in seconds (0 if it cannot move at all).
func play(node: Node, move: String, blend := 0.15, speed := 1.0) -> float:
	var p := _player(node)
	if p == null:
		return 0.0
	var m := can(node, move)
	if m == "":
		return 0.0
	var now := Engine.get_physics_frames()
	var asked: int = p.get_meta("asked", -9)
	var same: bool = p.get_meta("move", "") == move
	p.set_meta("asked", now)
	p.set_meta("move", move)
	var a := p.get_animation(m)
	var s := speed
	if m != move and move in ["sprint", "run"] and m in ["walk", "run"]:
		s *= 1.5
	if not dark:
		if not same or a.loop_mode == Animation.LOOP_NONE and now - asked > 2:
			if p.current_animation == m and a.loop_mode == Animation.LOOP_NONE:
				p.stop(true)
			p.play(m, blend, s)
		else:
			p.speed_scale = 1.0
			if p.is_playing() and p.current_animation == m and not is_equal_approx(p.get_playing_speed(), s):
				p.play(m, -1, s)
	return a.length / maxf(absf(s), 0.01)


## Whether it really has this movement.
func has(node: Node, move: String) -> bool:
	var p := _player(node)
	return p != null and p.has_animation(move)


## The movement it would use for this one: itself, the next best, or "".
func can(node: Node, move: String) -> String:
	var p := _player(node)
	if p == null:
		return ""
	for m in [move] + LESS.get(move, ["idle"]):
		if p.has_animation(m):
			return m
	return ""


func _player(node: Node) -> AnimationPlayer:
	if node == null:
		return null
	if node.has_meta("moves"):
		return node.get_node_or_null(node.get_meta("moves"))
	for p in ([node] if node is AnimationPlayer else []) + node.find_children("*", "AnimationPlayer", true, false):
		node.set_meta("moves", node.get_path_to(p))
		return p
	return null


# ---- surfaces, skies, letters --------------------------------------------------------------------------------------
## A surface that fits any shape without seams; one repeat covers that many metres (0: as large as it truly is).
## Real unless the game has set Lib.style, or a style is asked for: Lib.surface("grass", r, 3.0, "toon").
func surface(words: String, r: RandomNumberGenerator = null, metres := 0.0, style_ := "") -> StandardMaterial3D:
	var e := _some("surface", words, r, style_, ["concrete", "dirt", "stone wall"])
	var key := "%s|%s" % [e.get("id", ""), metres]
	if _held.has(key):
		return _held[key]
	var m := StandardMaterial3D.new()
	_held[key] = m
	if metres <= 0.0:
		metres = clampf(e.size[0], 1.0, 5.0) if e else 2.0
	m.uv1_triplanar = true
	m.uv1_world_triplanar = true
	m.uv1_scale = Vector3.ONE / metres
	if e.is_empty():
		m.albedo_color = Color(0.55, 0.5, 0.44)
		return m
	m.albedo_texture = load("res://lib/" + e.colour)
	m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_NEAREST_WITH_MIPMAPS if e.style == "retro" else BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
	m.roughness = 0.95
	m.metallic_specular = 0.5 if e.style == "real" else 0.25
	if e.get("normal"):
		m.normal_enabled = true
		m.normal_texture = load("res://lib/" + e.normal)
	if e.get("arm"):
		var t: Texture2D = load("res://lib/" + e.arm)
		m.ao_enabled = true
		m.ao_texture = t
		m.ao_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_RED
		m.roughness = 1.0
		m.roughness_texture = t
		m.roughness_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_GREEN
		m.metallic = 1.0
		m.metallic_texture = t
		m.metallic_texture_channel = BaseMaterial3D.TEXTURE_CHANNEL_BLUE
	m.set_meta("lib", e.id)
	return m


## A sky all around: only sky where there is one for the words, else one with land or a room in it ("forest", "indoor").
## get_meta("sun") is the way its light falls, get_meta("sun_colour"), get_meta("sun_power") the rest; Lib.sun does it for you.
func sky(words: String, r: RandomNumberGenerator = null) -> Sky:
	var open := []
	for more in [" pure day", " pure"]:
		if open.is_empty():
			open = _best(_ranked(words + more, "", "sky"))
	var e := entry(open[r.randi() % open.size() if r else 0][1]) if open else _some("sky", words, r, "", ["day", "clear", "sky"])
	var s := Sky.new()
	if e.is_empty():
		s.sky_material = ProceduralSkyMaterial.new()
		return s
	var m := PanoramaSkyMaterial.new()
	m.panorama = load("res://lib/" + e.file)
	s.sky_material = m
	s.radiance_size = Sky.RADIANCE_SIZE_128
	for k in ["sun", "sun_colour", "sun_power", "ambient", "horizon"]:
		if e.has(k):
			var v = e[k]
			s.set_meta(k, Vector3(v[0], v[1], v[2]) if k == "sun" else (Color(v[0], v[1], v[2]) if v is Array else v))
	s.set_meta("lib", e.id)
	return s


## Aims and colours a sun light as this sky has it.
func sun(s: Sky, light: DirectionalLight3D) -> void:
	if s.has_meta("sun"):
		var way: Vector3 = s.get_meta("sun")
		light.basis = Basis.looking_at(way, Vector3.UP if absf(way.y) < 0.99 else Vector3.RIGHT)
		light.light_color = s.get_meta("sun_colour", Color.WHITE)
		light.light_energy = s.get_meta("sun_power", 1.0)


func font(words: String, r: RandomNumberGenerator = null) -> Font:
	var e := _some("font", words, r, "", ["readable", "sans"])
	return load("res://lib/" + e.file) if e else ThemeDB.fallback_font


func icon(words: String) -> Texture2D:
	var e := _some("icon", words, null, "", [])
	return load("res://lib/" + e.file) if e else PlaceholderTexture2D.new()


## The best fit for the words; when nothing has them all, one that has most of them.
func _some(what: String, words: String, r: RandomNumberGenerator, style_: String, else_: Array) -> Dictionary:
	var some := _ranked(words, style_, what)
	if some.is_empty():
		var q := split(words)
		var mine := STYLES.find(style_ if style_ else (style if style else ("real" if what == "surface" else "")))
		var best := 0.0
		for i in _what.size():
			if _what[i] != KINDS.find(what) or mine >= 0 and _style[i] != mine and what == "surface":
				continue
			var s := 0.0
			for k in q.size():
				var t := " " + q[k] + " "
				s += (1.5 if k == q.size() - 1 else 1.0) * (2.0 if _kind[i].contains(t) else (1.0 if _words[i].contains(t) else 0.0))
			if s > best:
				best = s
				some = []
			if s == best and s > 0:
				some.append([1.0, i])
		if some.is_empty():
			push_error("Lib has no %s called '%s'. Close to it: %s" % [what, words, ", ".join(_close(words, what))])
			for w in else_:
				if some.is_empty():
					some = _ranked(w, style_, what)
	some = _best(some)
	return entry(some[r.randi() % some.size() if r else 0][1]) if some else {}
