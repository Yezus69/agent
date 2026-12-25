extends Node3D
## How a body made with hero.gd looks: its model, which movement it plays and how fast, leaning, dust, trails, sparks, the shadow under it.
## Nothing here decides anything; without pictures it stands still. Made by the hero itself (hero.look). A game may use:
##     hero.look.play("cheer", 1.2)      a movement once, over that many seconds (0: its own time)
##     hero.look.hold("right", "golden sword")     what is in a hand ("right" "left"): words for the library, "" for nothing
##     hero.look.tint(Color.RED, 0.3)    a flash all over
##     hero.look.model                   the node made by Lib.make

const Limbs := preload("res://kit/hero_limbs.gd")
const Arms := preload("res://kit/hero_arms.gd")
const Marks := preload("res://kit/marks.gd")
const INSTEAD := {  # what to play when a model does not know a movement
	"sprint": ["run", "walk"], "run": ["sprint", "walk", "fly"], "walk": ["run", "fly"], "sneak": ["walk"], "crouch": ["sneak"], "crawl": ["sneak", "walk"], "jump": ["fall"], "fall": ["jump", "idle"], "land": ["idle"],
	"swim": ["fly", "fall", "walk"], "float": ["swim", "fly", "fall", "idle"], "climb": ["idle"], "hang": ["fall", "idle"], "glide": ["fall", "idle"], "push": ["walk"], "roll": ["jump", "run"], "slide": ["sit", "crouch", "fall"],
	"attack1": ["attack2", "heavy", "throw"], "attack2": ["attack1"], "attack3": ["heavy", "attack1"], "heavy": ["attack3", "attack1"], "spin": ["heavy", "attack2", "attack1"], "punch1": ["attack1"], "punch2": ["attack2", "attack1"], "kick": ["attack3", "attack1"],
	"block": ["idle"], "aim": ["idle"], "shoot": ["aim", "attack1"], "reload": ["pick", "aim"], "pick": ["sneak", "idle"], "use": ["pick", "attack1"], "throw": ["attack1"], "hit": ["idle"], "die": ["hit"], "carry": ["walk"]}
const STRIDE := {"walk": 1.5, "run": 4.4, "sprint": 6.5, "sneak": 1.0, "crawl": 0.9, "push": 1.2, "carry": 1.4, "swim": 1.6, "climb": 1.2, "fly": 3.0}

static var TOOLS := RegEx.create_from_string("sword|shield|axe|knife|pistol|rifle|smg|sniper|revolver|shotgun|cannon|launcher|^ak|shovel|staff|crossbow|^bow|mug|wand|spellbook|throwable|quiver_")
const USUAL := {"sword": {"right": "adventurers_2.0/sword_1handed"}, "shield": {"left": "adventurers_2.0/shield_round"}, "bow": {"left": "adventurers_2.0/bow_withstring"}, "gun": {"right": "toonshootergamekit/ak47"}}

var hero: CharacterBody3D
var model: Node3D
var limbs: SkeletonModifier3D
var arms: Node3D  # two hands in first person
var seen := DisplayServer.get_name() != "headless"
var hidden := false  # the camera looks out of its eyes
var _body := Node3D.new()  # leans, squashes
var _now := ""
var _once := 0.0
var _once_name := ""
var _strides := {}
var _lifts := {}
var _wrong := {}
static var _settled := {}
var _player: AnimationPlayer
var _skin: Array = []
var _over: StandardMaterial3D
var _tint := 0.0
var _tint_all := 0.2
var _was := Vector3.ZERO
var _lean := Vector2.ZERO
var _squash := 0.0
var _brief := []  # [node, seconds left]
var _slash: MeshInstance3D
var _slash_t := 9.0
var _blob: MeshInstance3D
var _wing: Node3D
static var _turned := {}  # how each weapon of the library must be turned to lie in the hand
var _arrow: MeshInstance3D
var _front: Node3D  # what hangs before the eyes in first person
var _dart: Node3D
var _kick := 0.0
var _beat := 0.0
var _rise := 0.0
var _held := {}
var _spin := 0.0
var _turns := Vector2(1, 0.42)


func _ready() -> void:
	top_level = false
	add_child(_body)
	var m = hero.s.model
	if m is Node3D:
		model = m
	elif m is Dictionary or m is String and m != "":
		model = Lib.make(m, hero.s.tall)
	if hero.s.hands:
		arms = Arms.new()
		arms.hero = hero
		add_child(arms)
	if model == null:
		return
	_body.add_child(model)
	if not seen:
		for p in model.find_children("*", "AnimationMixer", true, false):
			p.active = false
		return
	var ps := model.find_children("*", "AnimationPlayer", true, false)
	_player = ps[0] if ps else null
	if _player:
		_player.deterministic = true  # movements leave out what does not move: without this a foot would stay as the last one left it
	_skin = model.find_children("*", "MeshInstance3D", true, false)
	_over = StandardMaterial3D.new()
	_over.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	_over.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	_over.albedo_color = Color(1, 0.2, 0.15, 0)
	var k := model.find_children("*", "Skeleton3D", true, false)
	if k:
		limbs = Limbs.new()
		limbs.hero = hero
		k[0].add_child(limbs)
	for tool in _skin.duplicate():  # what some people of the library have in their hands by themselves
		if TOOLS.search(tool.name.to_lower()):
			tool.visible = false
			_skin.erase(tool)
	dress()
	_measure()


# ---- movements ------------------------------------------------------------------------------------------------------
func _knows(k: String) -> bool:
	return Lib.has(model, k) and not _wrong.has(k)


func _name(k: String) -> String:
	if _knows(k):
		return k
	for o in INSTEAD.get(k, []):
		if _knows(o):
			return o
	return ""


func _play(k: String, blend := 0.15, speed := 1.0) -> void:
	var n := _name(k)
	if n:
		Lib.play(model, n, blend, speed)
	_now = k


## A movement once. seconds: how long it shall take.
func play(k: String, seconds := 0.0) -> void:
	if not seen or model == null or _name(k) == "":
		return
	var n := _name(k)
	if n == _once_name:  # the same again: from its start
		_player.stop(true)
	var long: float = Lib.play(model, n, 0.07)
	if seconds > 0.0:
		Lib.play(model, n, 0.07, long / seconds)
	_once_name = n
	_now = ""
	_once = seconds if seconds > 0.0 else long


func act(k: String, seconds: float) -> void:
	play(k, seconds)


## How many metres a second the feet cover when a movement plays at its own speed, measured on the feet themselves.
func _measure() -> void:
	var sk := model.find_children("*", "Skeleton3D", true, false)
	if sk.is_empty() or _player == null or not is_inside_tree():
		return
	var bones: Skeleton3D = sk[0]
	var feet := []
	for i in bones.get_bone_count():
		var n := bones.get_bone_name(i).to_lower()
		if "foot" in n and "ik" not in n and "roll" not in n:
			feet.append(i)
	_settle(bones, feet)
	if feet.is_empty():
		return
	for k in ["walk", "run", "sprint", "sneak", "push"]:
		if not _knows(k):
			continue
		Lib.play(model, k, 0.0, 1.0)
		var long := _player.current_animation_length
		if long < 0.1:
			continue
		var at := []
		for i in 25:
			_player.seek(long * i / 24.0, true)
			at.append(feet.map(func(b): return global_transform.affine_inverse() * bones.global_transform * bones.get_bone_global_pose(b).origin))
		var fast := 0.0
		for f in feet.size():
			var lowest := 1e9
			var highest := -1e9
			for q in at:
				lowest = minf(lowest, q[f].y)
				highest = maxf(highest, q[f].y)
			var sum := 0.0
			var n := 0
			for i in 24:
				var v: float = (at[i + 1][f].z - at[i][f].z) / (long / 24.0)
				if at[i][f].y < lowest + 0.3 * (highest - lowest) and v > 0.0:
					sum += v
					n += 1
			fast = maxf(fast, sum / maxi(n, 1))
		if fast > 0.3:
			_strides[k] = fast
	_now = ""


## Some movements of the library hang in the air or sink into the ground, a few stand on their head. For those made on the ground: how far
## each must be lifted at nine moments (in body heights); one that is upside down is never played.
func _settle(bones: Skeleton3D, feet: Array) -> void:
	var key := str(model.get_meta("lib", model.get_instance_id()))
	if not _settled.has(key):
		var low := {}  # bone -> how far the flesh reaches below it
		var head := -1
		var hips := -1
		for i in bones.get_bone_count():
			var n := bones.get_bone_name(i).to_lower()
			if "ik" in n or "end" in n or "target" in n:
				continue
			for w: String in ["head", "hips", "pelvis", "hand", "wrist", "lowerleg", "lower_leg", "shin", "upperarm", "upper_arm"]:
				if w in n and not low.has(i):
					low[i] = {"head": 0.1, "hips": 0.09, "pelvis": 0.09, "hand": 0.03, "wrist": 0.03}.get(w, 0.06)
			if head < 0 and "head" in n:
				head = i
			if hips < 0 and ("hips" in n or "pelvis" in n):
				hips = i
		var to_me := global_transform.affine_inverse() * bones.global_transform
		var t: float = hero.s.tall
		var lifts := {}
		var wrong := {}
		if _knows("idle") and feet:
			Lib.play(model, "idle", 0.0, 1.0)
			_player.seek(0.0, true)
			for f in feet:
				low[f] = (to_me * bones.get_bone_global_pose(f).origin).y / t
		for k in ["slide", "sit", "crouch", "crawl", "sneak", "push", "carry", "land", "roll", "block", "aim", "pick", "hit", "die"]:
			if not Lib.has(model, k) or low.is_empty():
				continue
			Lib.play(model, k, 0.0, 1.0)
			var long := _player.current_animation_length
			var each := PackedFloat32Array()
			for i in 9:
				_player.seek(minf(long * i / 8.0, long - 0.01), true)
				var lowest := 9.0
				for b in low:
					lowest = minf(lowest, (to_me * bones.get_bone_global_pose(b).origin).y / t - low[b])
				each.append(clampf(-lowest, -0.6, 0.6))
				if i == 4 and k not in ["roll", "die", "hit"] and head >= 0:
					var top: float = (to_me * bones.get_bone_global_pose(head).origin).y
					for b in feet + ([hips] if hips >= 0 else []):
						if (to_me * bones.get_bone_global_pose(b).origin).y > top:
							wrong[k] = true
			lifts[k] = each
		_settled[key] = [lifts, wrong]
	_lifts = _settled[key][0]
	_wrong = _settled[key][1]


func _lift() -> float:
	var k: String = _player.assigned_animation if _player else ""
	if not _lifts.has(k):
		return 0.0
	var x := 8.0
	if _player.is_playing():
		x = clampf(_player.current_animation_position / maxf(_player.current_animation_length, 0.01), 0.0, 1.0) * 8.0
	var i := mini(int(x), 7)
	return lerpf(_lifts[k][i], _lifts[k][i + 1], x - i) * hero.s.tall


func stride(k: String) -> float:
	return _strides.get(k, STRIDE.get(k, 1.5) * hero.s.tall / 1.7)


func step(d: float) -> void:
	if not seen:
		return
	_effects(d)
	_mark_foe()
	if arms and arms.fixed.is_empty():
		arms.step(d)
	_in_view(d)
	position.y = hero.soft
	if model == null:
		return
	_body.visible = not hidden
	var away: bool = hero.mode in ["climb", "ledge", "pull", "swim", "swing"] or hero.gliding or hero.hands.holds != null  # both hands are needed
	for k in _held:
		_held[k].visible = not away
	_once -= d
	var v: Vector3 = hero.velocity
	var flat := Vector2(v.x, v.z).length()
	_choose(v, flat)
	# lean into speeding up and into bends, squash a little on landing
	var a: Vector3 = (v - _was) / maxf(d, 0.001) if d > 0.0 else Vector3.ZERO
	_was = v
	var here := a.rotated(Vector3.UP, -hero.face)
	var want := Vector2(clampf(here.z * 0.006, -0.16, 0.16), clampf(-here.x * 0.007, -0.2, 0.2)) if hero.mode in ["ground", "air"] else Vector2.ZERO
	_lean = _lean.lerp(want, 1.0 - exp(-9.0 * d))
	var tilt := Vector3(_lean.x, 0, _lean.y)
	var lift := _lift() if hero.mode in ["ground", "roll", "stun", "dead", "off"] else 0.0
	match hero.mode:
		"swim":
			var under: float = -hero.view_up if hero.s.free or hero._depth > hero.s.tall else 0.0
			if not hero.s.free and not _knows("swim"):
				tilt.x = -1.15 if flat > 0.6 else -0.35
				lift = 0.55 * hero.s.tall if flat > 0.6 else 0.1
			tilt.x += clampf(atan2(-v.y, maxf(flat, 0.6)) * -1.0, -1.1, 1.1) * float(under != 0.0) * 0.8
		"swing":
			if is_instance_valid(hero.hold.get("rope")):  # hangs in line with the rope
				tilt.x = 0.8 * asin(clampf(hero.hold.rope.at.dot(hero.forward()), -1.0, 1.0))
		"roll":
			if not _knows("roll"):
				tilt.x = -TAU * hero.time / hero.s.roll_time
				lift = 0.4 * hero.s.tall
		"ground":
			if hero.s.tall < 1.1 and hero.ground_normal.y < 0.999:  # four feet follow the slope
				tilt.x += asin(clampf(hero.ground_normal.dot(hero.forward()) * -1.0, -0.8, 0.8)) * 0.9
	if hero.skidding > 0.0:
		tilt.x += 0.3
	if (hero.skidding > 0.0 or hero.sliding) and hero._ticks % 5 == 0:
		puff(hero.global_position, 0.35)
	_spin = maxf(0.0, _spin - d)
	if _spin > 0.0:
		var part := 1.0 - _spin / absf(_turns.y)
		tilt.x -= TAU * _turns.x * part
		lift = 0.45 * hero.s.tall * sin(PI * part)
	_squash = move_toward(_squash, 0.0, 1.4 * d)
	_body.rotation = Vector3(lerp_angle(_body.rotation.x, tilt.x, 1.0 - exp(-14.0 * d)) if _spin <= 0.0 and hero.mode != "roll" else tilt.x, 0, _body.rotation.z + (tilt.z - _body.rotation.z) * 0.3)
	_body.position.y = lerpf(_body.position.y, lift, 1.0 - exp(-12.0 * d)) if _spin <= 0.0 else lift
	_body.scale = Vector3(1.0 + 0.5 * _squash, 1.0 - _squash, 1.0 + 0.5 * _squash)
	# hurt: a flash, then a faint pulse while nothing can hurt it
	_tint = maxf(0.0, _tint - d)
	var glow := _tint / _tint_all
	if glow <= 0.0 and hero.safe > 0.0 and hero.mode != "dead":
		_over.albedo_color = Color(1, 1, 1, 0)
		glow = 0.35 if int(hero.safe * 10.0) % 2 == 0 else 0.0
	_over.albedo_color.a = 0.75 * glow
	if (glow > 0.0) != (_skin.size() > 0 and is_instance_valid(_skin[0]) and _skin[0].material_overlay != null):
		for m in _skin:
			if is_instance_valid(m):
				m.material_overlay = _over if glow > 0.0 else null


func _choose(v: Vector3, flat: float) -> void:
	if hero.fight.now and _once > 0.0 or _once > 0.0 and hero.mode in ["ground", "air", "swim", "stun"]:
		return
	match hero.mode:
		"ground", "off":
			if hero.fight.aiming:
				_go("aim" if flat < 0.4 else "walk" if not _knows("aimwalk") else "aimwalk", flat)
			elif hero.pushing > 0.0:
				_go("push", flat)
			elif hero.skidding > 0.0:
				_play("land" if _knows("land") else "idle", 0.08)
			elif hero.sliding:
				_play("slide", 0.1)
			elif flat < 0.12:
				_play("block" if hero.fight.blocking else "crouch" if hero.low else "idle", 0.2)
			elif hero.low and flat > 4.0:
				_play("slide", 0.1)
			elif hero.low:
				_go("crawl" if _knows("crawl") else "sneak", flat)
			elif hero.hands.holds and hero.s.hands == "" and _knows("carry") and flat < 3.0:
				_go("carry", flat)
			elif flat < 1.2 * hero.s.sneak and _knows("sneak") and hero.s.sneak < 2.0:
				_go("walk" if stride("walk") < 1.8 * flat else "sneak", flat)
			elif flat < 0.5 * (stride("walk") * 1.35 + stride("run") * 0.75):
				_go("walk", flat)
			elif hero.sprinting or flat > 1.25 * stride("run") and _knows("sprint"):
				_go("sprint", flat)
			else:
				_go("run", flat)
		"air":
			_play("glide" if hero.gliding else "slide" if hero.sliding else "jump" if v.y > 1.0 else "fall", 0.12)
		"wall", "ledge", "swing":
			_play("hang", 0.1)
		"pull", "climb":
			_play("climb", 0.15, clampf(v.length() / stride("climb"), 0.0, 2.5))
		"swim":
			if flat + absf(v.y) < 0.5:
				_play("float", 0.3)
			else:
				_play("swim", 0.25, clampf((flat + absf(v.y)) / stride("swim"), 0.5, 2.5))
		"roll":
			if _now != "roll":
				play("roll", hero.s.roll_time)
				_now = "roll"
		"pound":
			_play("fall", 0.05)
		"stun":
			_play("hit", 0.05)
		"dead":
			_play("die", 0.1)


func _go(k: String, flat: float) -> void:
	_play(k, 0.18, clampf(flat / stride(k), 0.35, 3.0))


# ---- what happens to it ----------------------------------------------------------------------------------------------
func jump(how: String) -> void:
	if not seen:
		return
	_squash = -0.1
	_once = 0.0
	if how in ["double", "triple", "high"]:  # somersaults: how many turns (backwards below 0), how long
		_turns = {"double": Vector2(1, 0.42), "triple": Vector2(2, 0.8), "high": Vector2(-1, 0.6)}[how]
		_spin = _turns.y
	if how != "hop":
		puff(hero.global_position, 0.4)


func land(speed: float) -> void:
	if not seen or model == null:
		return
	_squash = clampf(speed * 0.012, 0.0, 0.2)
	if speed > 5.0:
		puff(hero.global_position, clampf(speed / 16.0, 0.35, 1.1))
	if hero.wish.length() < 0.2 and _knows("land") and hero.mode == "ground":
		play("land", 0.28)


func boom() -> void:
	puff(hero.global_position, 1.6)
	Marks.wave(hero.get_parent(), hero.global_position, 2.2, 0.3, Color(1.0, 0.85, 0.6), 0.4)


func splash() -> void:
	Marks.burst(hero.get_parent(), Vector3(hero.global_position.x, hero.surface, hero.global_position.z), "splash", 1.2)


func hit(from: Vector3) -> void:
	tint(Color(1, 0.15, 0.1), 0.22)
	spark(hero.chest().lerp(from, 0.15))
	if hero.mode in ["ground", "air"]:
		play("hit", 0.35)


func back() -> void:
	_now = ""
	_once = 0.0


func tint(c: Color, seconds: float) -> void:
	if _over:
		_over.albedo_color = c
	_tint = seconds
	_tint_all = seconds


func fend(parried: bool) -> void:
	spark(hero.chest() + hero.forward() * 0.55, 1.5 if parried else 0.7, Color(1, 1, 0.6) if parried else Color(0.7, 0.85, 1.0))
	if parried:
		tint(Color(1, 0.95, 0.6), 0.15)


func blow(b: Dictionary) -> void:
	if not seen or model == null:
		return
	play(b.play, (b.wind + b.hit) * 1.9)
	_slash_t = -b.wind
	if _slash == null:
		_slash = MeshInstance3D.new()
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		m.vertex_color_use_as_albedo = true
		_slash.material_override = m
		_slash.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(_slash)
	_slash.mesh = _fan(b.arc, hero.s.reach * b.reach + 0.2)
	_slash.visible = false
	_slash.position.y = hero.s.tall * 0.55
	_slash.rotation = Vector3(0.12, 0, {"attack1": 0.45, "attack2": -0.35, "attack3": 1.25, "heavy": 1.4}.get(b.play, 0.0))
	_slash.set_meta("long", b.hit + 0.06)
	_slash.set_meta("on", hero.s.weapon == "sword")


## A sickle of light: brightest at its rim and where the blade is now, gone where it came from.
func _fan(arc: float, far: float) -> ArrayMesh:
	var v := PackedVector3Array()
	var c := PackedColorArray()
	var i := PackedInt32Array()
	var n := 24
	for k in n + 1:
		var part := float(k) / n
		var a := deg_to_rad(minf(arc, 320.0)) * (part - 0.5)
		var dir := Vector3(sin(a), 0, -cos(a))
		var thick := sin(PI * pow(part, 0.7)) * 0.42 + 0.02
		v.append_array([dir * far * (1.0 - thick), dir * far * (1.0 - 0.35 * thick), dir * far])
		var b := smoothstep(0.0, 0.5, part)
		c.append_array([Color(0.5, 0.75, 1.0, 0.0), Color(0.75, 0.9, 1.0, 0.42 * b), Color(1, 1, 1, 0.75 * b)])
		if k < n:
			var o := 3 * k
			i.append_array([o, o + 1, o + 3, o + 1, o + 4, o + 3, o + 1, o + 2, o + 4, o + 2, o + 5, o + 4])
	return _mesh(v, c, i)


func _mesh(v: PackedVector3Array, c: PackedColorArray, i: PackedInt32Array) -> ArrayMesh:
	var m := ArrayMesh.new()
	var q := []
	q.resize(Mesh.ARRAY_MAX)
	q[Mesh.ARRAY_VERTEX] = v
	q[Mesh.ARRAY_COLOR] = c
	q[Mesh.ARRAY_INDEX] = i
	m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, q)
	return m


## A shot from a gun: a star of fire at the barrel, a streak, sparks where it ends.
func shot(from: Vector3, to: Vector3, met: bool) -> void:
	if not seen:
		return
	_kick = 1.0
	if model:
		act("shoot", 0.25)
	if hidden and is_instance_valid(_front):
		from = _front.global_transform * Vector3(0.17, -0.15, -1.0)
	var long := from.distance_to(to)
	var way := (to - from).normalized()
	if long < 0.5 or absf(way.y) > 0.99:
		return
	var streak := BoxMesh.new()
	streak.size = Vector3(0.018, 0.018, long * 0.6)
	_flare(streak, _light(Color(1, 0.85, 0.5), 3.0), from + way * long * 0.62, to, 0.06)
	for k in 3:
		var tongue := PrismMesh.new()
		tongue.size = Vector3(0.1, 0.34 if k == 0 else 0.2, 0.03)
		var f := _flare(tongue, _light(Color(1, 0.75, 0.3), 4.0), from + way * 0.12, to, 0.05)
		f.rotate_object_local(Vector3.BACK, k * TAU / 3 + 0.4)
		f.rotate_object_local(Vector3.RIGHT, -PI / 2)
	if met:
		spark(to, 0.6)


func _flare(mesh: Mesh, m: Material, at: Vector3, to: Vector3, seconds: float) -> MeshInstance3D:
	var s := MeshInstance3D.new()
	s.mesh = mesh
	s.material_override = m
	s.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	s.top_level = true
	add_child(s)
	s.look_at_from_position(at, to)
	_brief.append([s, seconds])
	return s


func _light(c: Color, much: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.albedo_color = Color(c.r * much, c.g * much, c.b * much)
	return m


# ---- little clouds, sparks, the shadow under it ------------------------------------------------------------------------
func puff(at: Vector3, big := 0.6) -> void:
	Marks.burst(hero.get_parent(), at + Vector3.UP * 0.1, "dust", big)


func spark(at: Vector3, big := 0.8, c = null) -> void:
	Marks.burst(hero.get_parent(), at, "sparks", big, c)


func _effects(d: float) -> void:
	for p in _brief.duplicate():
		p[1] -= d
		if p[1] <= 0.0:
			p[0].queue_free()
			_brief.erase(p)
	if _slash and _slash_t < 1.0:
		_slash_t += d
		var long: float = _slash.get_meta("long")
		_slash.visible = _slash_t > 0.0 and _slash_t < long and _slash.get_meta("on") and not hidden
		var k := clampf(_slash_t / long, 0.0, 1.0)
		_slash.scale = Vector3.ONE * (0.9 + 0.12 * k)
		_slash.transparency = smoothstep(0.55, 1.0, k)
		_slash.rotation.y = 0.9 * (0.5 - k)
	_shadow()
	_glider()
	if hero.mode == "ground" and hero.sprinting and hero._ticks % 9 == 0:
		puff(hero.global_position, 0.35)
	if hero.mode == "wall" and hero._ticks % 8 == 0:
		puff(hero.global_position + Vector3.UP * hero.s.tall * 0.6 - hero._wall_n * hero.s.wide, 0.3)


## A little arrow over the head of the one locked on to.
func _mark_foe() -> void:
	var foe = hero.foe if hero == Yard.me else null
	if not is_instance_valid(foe):
		if _arrow:
			_arrow.visible = false
		return
	if _arrow == null:
		_arrow = MeshInstance3D.new()
		_arrow.mesh = PrismMesh.new()
		_arrow.mesh.size = Vector3(0.3, 0.24, 0.12)
		_arrow.material_override = _light(Color(1, 0.8, 0.15), 1.3)
		_arrow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_arrow.top_level = true
		add_child(_arrow)
	_arrow.visible = true
	var high: float = foe.get("tall") if foe.get("tall") is float else 1.7
	_arrow.global_position = foe.global_position + Vector3.UP * (high * 1.12 + 0.35 + 0.05 * sin(hero._ticks * 0.12))
	_arrow.rotation = Vector3(PI, hero.view, 0)


## Looking out of its eyes with a weapon: the weapon and the hands that hold it hang on the camera.
func _in_view(d: float) -> void:
	var kind: String = hero.s.shoot if USUAL.has(hero.s.shoot) else "sword" if hero.s.weapon == "sword" else ""
	var on: bool = hidden and kind != "" and hero.s.hands == "" and hero.mode not in ["climb", "ledge", "pull", "swim", "dead", "off"] and hero.hands.holds == null
	if _front == null or not is_instance_valid(_front):
		if not on:
			return
		var cam := get_viewport().get_camera_3d()
		if cam == null:
			return
		_front = Node3D.new()
		cam.add_child(_front)
		_front.set_meta("kind", "")
	if on and _front.get_meta("kind") != kind + str(hero.s.holds):
		_front.set_meta("kind", kind + str(hero.s.holds))
		for c in _front.get_children():
			c.queue_free()
		var side := "left" if kind == "bow" else "right"
		var words = hero.s.holds.get(side, USUAL[kind][side])
		var thing := Lib.make(words)
		var turn := Node3D.new()
		_front.add_child(turn)
		turn.add_child(thing)
		var two := Arms.new()
		two.hero = hero
		if kind == "gun":
			_level(thing, kind)
			var size := Lib.size(thing)
			var k := clampf(0.72 / maxf(maxf(size.x, size.z), 0.1), 0.4, 1.0) if maxf(size.x, size.z) > 0.72 else 1.0
			var high := size.y * k  # its sights stay just under the middle of the picture
			turn.transform = Transform3D((Basis(Vector3.UP, 0.05) * Basis(Vector3.RIGHT, -PI / 2)).scaled(Vector3.ONE * k), Vector3(0.17, -0.12 - 0.55 * high, -0.5))
			_rise = 0.12 - 0.045
			var fore := clampf(0.42 * maxf(size.x, size.z) * k, 0.03, 0.3)
			two.fixed = {"right": Transform3D(Basis(), Vector3(0.18, -0.15 - 0.55 * high, -0.46)), "left": Transform3D(Basis(), Vector3(0.12, -0.15 - 0.55 * high, -0.5 - fore))}
		elif kind == "bow":
			_level(thing, kind)
			turn.transform = Transform3D(Basis(Vector3.BACK, 0.45), Vector3(-0.07, -0.16, -0.66))
			two.fixed = {"left": Transform3D(Basis(), Vector3(-0.07, -0.18, -0.64)), "right": Transform3D(Basis(), Vector3(0.05, -0.16, -0.45))}
			_dart = Lib.make("adventurers_2.0/arrow_bow")
			_front.add_child(_dart)
		else:
			thing.position.y = -0.14
			turn.transform = Transform3D(Basis.from_euler(Vector3(-0.55, 0, -0.15)), Vector3(0.26, -0.26, -0.5))
			two.fixed = {"right": Transform3D(Basis(), Vector3(0.26, -0.27, -0.47))}
		_front.add_child(two)
		arms = two
		for m in _front.find_children("*", "GeometryInstance3D", true, false):
			m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	_front.visible = on
	if not on:
		return
	arms.step(d)
	_kick = move_toward(_kick, 0.0, 6.0 * d)
	var v := Vector2(hero.velocity.x, hero.velocity.z).length() / maxf(hero.s.run, 1.0) * float(hero.mode == "ground")
	_beat += d * (6.0 + 5.0 * v)
	var at := Vector3(0.012 * v * sin(_beat), 0.01 * v * absf(cos(_beat)) - 0.012, 0.07 * _kick)
	var turned := Vector3(0.06 * _kick - (0.5 if hero.fight.reloading > 0.0 else 0.0), 0, 0)
	if kind == "gun" and hero.fight.aiming:
		at += Vector3(-0.17, _rise, 0.05)
		turned.y -= 0.05
	elif kind == "bow" and hero.fight.draw > 0.0:
		var pull: Transform3D = Transform3D(Basis(), Vector3(0.05, -0.16, -0.5 + 0.22 * hero.fight.draw))
		arms.fixed.right = pull
	if kind == "bow" and is_instance_valid(_dart):
		_dart.visible = hero.fight.draw > 0.0
		var nock: Vector3 = arms.fixed.right.origin + Vector3(0, 0.045, -0.02)
		var way: Vector3 = (Vector3(-0.03, -0.1, -0.68) - nock).normalized()
		_dart.position = nock + way * 0.33
		_dart.basis = Basis.looking_at(way)
	if kind == "sword" and hero.fight.now:
		var b: Dictionary = hero.fight.now
		var k: float = hero.fight.t / b.wind if hero.fight.t < b.wind else 1.0 + (hero.fight.t - b.wind) / b.hit
		var across := lerpf(0.0, -0.7, clampf(k, 0, 1)) if k < 1.0 else lerpf(-0.7, 1.5, clampf(k - 1.0, 0, 1))
		turned += Vector3(-0.5 * sin(clampf(k * 0.5, 0, 1) * PI), across, 0.0)
	_front.position = _front.position.lerp(at, 1.0 - exp(-18.0 * d))
	_front.rotation = _front.rotation.lerp(turned, 1.0 - exp(-24.0 * d))


func _shadow() -> void:  # tells where it will come down
	var up: bool = hero.mode in ["air", "pound"] and not hidden
	if _blob == null:
		if not up:
			return
		_blob = MeshInstance3D.new()
		_blob.mesh = QuadMesh.new()
		_blob.mesh.size = Vector2.ONE * 2.6 * hero.s.wide
		_blob.mesh.orientation = PlaneMesh.FACE_Y
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		var g := GradientTexture2D.new()
		g.gradient = Gradient.new()
		g.gradient.colors = PackedColorArray([Color(0, 0, 0, 0.75), Color(0, 0, 0, 0.6), Color(0, 0, 0, 0)])
		g.gradient.offsets = PackedFloat32Array([0.0, 0.6, 1.0])
		g.fill = GradientTexture2D.FILL_RADIAL
		g.fill_from = Vector2(0.5, 0.5)
		g.fill_to = Vector2(1.0, 0.5)
		m.albedo_texture = g
		_blob.material_override = m
		_blob.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		_blob.top_level = true
		add_child(_blob)
	_blob.visible = up
	if up:
		var q := PhysicsRayQueryParameters3D.create(hero.global_position + Vector3.UP * 0.2, hero.global_position - Vector3.UP * 25.0, 9, [hero.get_rid()])
		var g := get_world_3d().direct_space_state.intersect_ray(q)
		_blob.visible = not g.is_empty()
		if g:
			var n: Vector3 = g.normal
			_blob.global_transform = Transform3D(Basis(Quaternion(Vector3.UP, n)) if n.y > 0.1 else Basis(), g.position + n * 0.03)


func _glider() -> void:
	if not hero.gliding:
		if _wing:
			_wing.visible = false
		return
	if _wing == null:
		_wing = Node3D.new()
		var cloth := MeshInstance3D.new()
		cloth.mesh = _sail()
		var m := StandardMaterial3D.new()
		m.albedo_color = Color(0.85, 0.32, 0.22)
		m.cull_mode = BaseMaterial3D.CULL_DISABLED
		m.roughness = 0.9
		m.vertex_color_use_as_albedo = true
		cloth.material_override = m
		_wing.add_child(cloth)
		for side in [-1.0, 1.0]:
			var bar := MeshInstance3D.new()
			bar.mesh = CylinderMesh.new()
			bar.mesh.top_radius = 0.02
			bar.mesh.bottom_radius = 0.02
			bar.mesh.height = 0.62
			var w := StandardMaterial3D.new()
			w.albedo_color = Color(0.42, 0.28, 0.16)
			bar.material_override = w
			bar.position = Vector3(0.24 * side, -0.24, 0)
			_wing.add_child(bar)
		add_child(_wing)
	_wing.visible = true
	_wing.position.y = hero.s.tall * 1.42
	_wing.rotation.x = -0.12


func _sail() -> ArrayMesh:  # a cloth bent over a frame, in stripes
	var v := PackedVector3Array()
	var c := PackedColorArray()
	var i := PackedInt32Array()
	var n := 12
	for k in n + 1:
		var x := (float(k) / n - 0.5) * 2.0
		for z in 3:
			var w := [0.55, 0.0, -0.75][z] as float
			v.append(Vector3(x * 1.15, 0.34 * (1.0 - x * x) + (0.0 if z != 1 else 0.08), w * (1.0 - 0.35 * absf(x))))
			c.append(Color(1, 1, 1) if (k / 2) % 2 == 0 else Color(1.0, 0.8, 0.45))
		if k < n:
			for z in 2:
				var a := 3 * k + z
				i.append_array([a, a + 1, a + 3, a + 1, a + 4, a + 3])
	var st := SurfaceTool.new()
	st.create_from(_mesh(v, c, i), 0)
	st.generate_normals()
	return st.commit()


# ---- what it holds ----------------------------------------------------------------------------------------------------
## Arms it as the settings say: "holds": {"right": "golden sword", "left": "shield square"}, else what goes with its weapon.
func dress() -> void:
	if not seen or model == null:
		return
	if limbs:
		limbs.gun = null
	var h: Dictionary = {}
	var s: Dictionary = hero.s
	if s.weapon == "sword":
		h.merge(USUAL.sword)
		if s.block:
			h.merge(USUAL.shield)
	if USUAL.has(s.shoot):
		h.merge(USUAL[s.shoot], true)
	h.merge(s.holds, true)
	for side in ["right", "left"]:
		hold(side, h.get(side, ""), s.shoot if USUAL.has(s.shoot) and USUAL[s.shoot].has(side) else "")


func hold(side: String, words, kind := "") -> void:
	if _held.has(side) and is_instance_valid(_held[side]):
		_held[side].queue_free()
	_held.erase(side)
	if not seen or model == null or not words:
		return
	var i := _bone(["handslot", "hand", "wrist", "fist", "palm", "middle1", "lowerarm"], side[0])
	if i < 0:
		return
	var thing: Node3D = words if words is Node3D else Lib.make(words)
	var bones: Skeleton3D = model.find_children("*", "Skeleton3D", true, false)[0]
	var a := BoneAttachment3D.new()
	bones.add_child(a)
	a.bone_idx = i
	_held[side] = a
	# In its rest the model stretches its arms sideways: there a blade points ahead and a shield looks up. That is true for every skeleton.
	var to_model := model.global_transform.affine_inverse() * bones.global_transform
	var rest := to_model * bones.get_bone_global_rest(i)
	var size := Lib.size(thing)
	var grip := Node3D.new()
	a.add_child(grip)
	grip.add_child(thing)
	var turn := Basis.from_euler(Vector3(-PI / 2, 0, 0))  # up becomes ahead
	if kind:
		_level(thing, kind)
	elif "shield" in str(words):
		var before := to_model * bones.get_bone_global_rest(maxi(bones.get_bone_parent(i), 0))
		var arm := rest.origin - before.origin
		arm = arm.normalized() if arm.length() > 0.01 else Vector3(-1 if side == "left" else 1, 0, 0)
		var out := Vector3.UP - arm * arm.y
		out = out.normalized() if out.length() > 0.2 else Vector3(-1 if side == "left" else 1, 0, 0)
		turn = Basis.looking_at(out, -arm)
		thing.position = Vector3(0, -0.5 * size.y, -0.06)
	else:
		thing.position.y = -(0.4 if size.y > 1.5 else 0.12) * size.y
	grip.transform = Transform3D(rest.basis.inverse() * turn, Vector3.ZERO)
	grip.scale_object_local(Vector3.ONE * clampf(hero.s.tall / 1.7, 0.4, 1.6))
	if kind and limbs:
		grip.set_meta("easy", grip.transform)
		grip.set_meta("fore", clampf(0.42 * maxf(size.x, size.z), 0.03, 0.32) * grip.scale.x)  # where the other hand takes hold
		limbs.gun = grip


## Guns and bows lie any way in the library: afterwards the barrel points up (+y, its sights to +z), a bow stands (+y) with its string to +z.
func _level(thing: Node3D, kind: String) -> void:
	var key: String = str(thing.get_meta("lib", thing.get_instance_id())) + kind
	if not _turned.has(key):
		_turned[key] = _how_to_hold(_points(thing), kind)
	var wrap := Node3D.new()
	thing.get_parent().add_child(wrap)
	thing.get_parent().remove_child(thing)
	wrap.add_child(thing)
	wrap.transform = _turned[key]


## All corners of a thing as they lie now, moved by its bones too.
func _points(thing: Node3D) -> PackedVector3Array:
	var out := PackedVector3Array()
	for m in thing.find_children("*", "MeshInstance3D", true, false):
		var bones: Skeleton3D = m.get_node_or_null(m.skeleton) if m.skin else null
		var t := Transform3D.IDENTITY
		var at: Node = bones if bones else m
		while at != thing and at is Node3D:
			t = at.transform * t
			at = at.get_parent()
		for k in m.mesh.get_surface_count():
			var a: Array = m.mesh.surface_get_arrays(k)
			var v: PackedVector3Array = a[Mesh.ARRAY_VERTEX]
			if bones == null or a[Mesh.ARRAY_BONES] == null:
				out.append_array(t * v)
				continue
			var each := []  # how each bone carries its corners
			for i in m.skin.get_bind_count():
				var b: int = m.skin.get_bind_bone(i)
				if b < 0:
					b = bones.find_bone(m.skin.get_bind_name(i))
				each.append(t * bones.get_bone_global_pose(maxi(b, 0)) * m.skin.get_bind_pose(i))
			var many: int = a[Mesh.ARRAY_BONES].size() / v.size()
			for i in v.size():
				var best := 0
				for j in many:
					if a[Mesh.ARRAY_WEIGHTS][i * many + j] > a[Mesh.ARRAY_WEIGHTS][i * many + best]:
						best = j
				out.append(each[a[Mesh.ARRAY_BONES][i * many + best]] * v[i])
	return out


## Library guns and bows lie in all directions. The turn that brings the grip to the origin, a gun's barrel to +y and its sights to +z,
## a bow upright with its belly to -z.
func _how_to_hold(points: PackedVector3Array, kind: String) -> Transform3D:
	if points.size() < 3:
		return Transform3D.IDENTITY
	if kind == "bow":
		var mid := Vector3.ZERO
		for p in points:
			mid += p / points.size()
		var tips := [mid, mid]  # the two points farthest apart
		for k in 2:
			var from: Vector3 = mid if k == 0 else tips[0]
			for p in points:
				if p.distance_squared_to(from) > tips[k].distance_squared_to(from):
					tips[k] = p
		var up: Vector3 = (tips[1] - tips[0]).normalized()
		if up.y < 0.0:
			up = -up
		var half: Vector3 = (tips[0] + tips[1]) * 0.5
		var long: float = tips[0].distance_to(tips[1])
		var most := 0.0
		var out := Vector3.ZERO
		for p in points:  # the belly: what stands out farthest from the line between the tips, near the middle
			var v := p - half
			var along := v.dot(up)
			v -= up * along
			if absf(along) < 0.2 * long and v.length() > most:
				most = v.length()
				out = v
		out = out.normalized() if most > 0.01 else up.cross(Vector3.RIGHT if absf(up.x) < 0.9 else Vector3.BACK).normalized()
		var turn := Basis(up.cross(-out), up, -out).inverse()
		return Transform3D(turn, -(turn * (half + out * maxf(0.0, most - 0.03))))
	var box := AABB(points[0], Vector3.ZERO)
	for p in points:
		box = box.expand(p)
	var axis := box.get_longest_axis_index()
	if axis == 1:
		axis = 0 if box.size.x > box.size.z else 2
	var long: float = box.size[axis]
	var middle := box.get_center()
	var ends := {-1: [0.0, 0, 1.0, 0.0], 1: [0.0, 0, 1.0, 0.0]}  # each end: sum of heights, how many, lowest, highest
	var low := Vector2.ZERO
	for p in points:
		var k: float = (p[axis] - middle[axis]) / long
		var y := (p.y - box.position.y) / box.size.y
		if absf(k) > 0.4:
			var e: Array = ends[int(signf(k))]
			ends[int(signf(k))] = [e[0] + y, e[1] + 1, minf(e[2], y), maxf(e[3], y)]
		if y < 0.3:
			low += Vector2(k, 1)
	var up: float = ends[1][0] / maxi(ends[1][1], 1) - ends[-1][0] / maxi(ends[-1][1], 1)  # the barrel's end lies high
	var thin: float = (ends[-1][3] - ends[-1][2]) - (ends[1][3] - ends[1][2])  # and is thin
	var back := -low.x / maxf(low.y, 1.0)  # the grip and the stock hang down behind
	var ahead := Vector3.ZERO
	ahead[axis] = 1.0 if up + thin + 1.5 * back >= 0.0 else -1.0
	var grip := middle - ahead * 0.22 * long
	grip.y = box.position.y + 0.45 * box.size.y
	var turn := Basis(Vector3.RIGHT, PI / 2) * Basis.looking_at(ahead, Vector3.UP).inverse()
	return Transform3D(turn, -(turn * grip))


func _bone(words: Array, side: String) -> int:
	var sk := model.find_children("*", "Skeleton3D", true, false)
	if sk.is_empty():
		return -1
	var bones: Skeleton3D = sk[0]
	var ends := [".r", "_r", "-r", "right"] if side == "r" else [".l", "_l", "-l", "left"]
	for w in words:
		for i in bones.get_bone_count():
			var n := bones.get_bone_name(i).to_lower()
			if w in n and "ik" not in n and (n.ends_with(ends[0]) or n.ends_with(ends[1]) or n.ends_with(ends[2]) or ends[3] in n):
				return i
	return -1
