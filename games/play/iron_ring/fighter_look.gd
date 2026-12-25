extends "res://kit/hero_look.gd"
## How a fighter looks: colours of his clothes, hat and armour, what he holds, blows one can read (raised quickly, held during the
## wind-up, through at the moment it counts), a guard kept up while the feet walk, falls, sand, the flask. Only looks.

const MyLimbs := preload("res://play/iron_ring/fighter_limbs.gd")
const THINGS := {
	"sword": {"right": "fantasy_props_megakit/sword_bronze", "left": "shield/shield_a2f8f755"},
	"spear": {"right": "spear/spear_ab94d5f0"},
	"hammer": {"right": "hammer/war_hammer_10496d40"},
	"fists": {},
}
static var dyed := {}  # recoloured cloth, kept for the whole program

var _rate := 1.0  # the speed the kit has given the clip of the blow
var _long := 1.0
var _blow := {}
var _cup: Node3D
var _twist := 0.0
var _warn := 0.0  # seconds he still glows: this blow goes through every guard
var _angry := false


func _ready() -> void:
	super()
	if not seen or model == null:
		return
	if limbs:
		var bones := limbs.get_parent()
		limbs.queue_free()
		limbs = MyLimbs.new()
		limbs.hero = hero
		bones.add_child(limbs)
		if _player:
			for k in ["guard_idle", "block"]:
				if _knows(k):
					Lib.play(model, k, 0.0, 1.0)
					_player.seek(0.4 * _player.current_animation_length, true)
					limbs.learn(k)
			_now = ""
	wear(hero.looks)


## what: {"cloth": [hue 0-1 the green or brown parts get, saturation, brightness], "hair": Color, "skin": Color, "hat": [id, size, up, ahead], "mail": [id, size, up, ahead], "holds": {...}}
func wear(what: Dictionary) -> void:
	if not seen or model == null:
		return
	for m in _skin:
		if not m is MeshInstance3D or m.mesh == null:
			continue
		for i in m.mesh.get_surface_count():
			var q: Material = m.get_active_material(i)
			if not q is BaseMaterial3D:
				continue
			var n := str(q.resource_name)
			if what.has("cloth") and ("Ranger" in n or "Peasant" in n) and q.albedo_texture:
				var c: BaseMaterial3D = q.duplicate()
				c.albedo_texture = dye(q.albedo_texture, what.cloth)
				c.roughness = maxf(c.roughness, 0.75)
				m.set_surface_override_material(i, c)
			elif what.has("hair") and ("Hair" in n or "Eyebrow" in n):
				var c: BaseMaterial3D = q.duplicate()
				c.albedo_color = what.hair
				m.set_surface_override_material(i, c)
			elif what.has("skin") and ("Male" in n or "Female" in n or "Superhero" in n):
				var c: BaseMaterial3D = q.duplicate()
				c.albedo_color = what.skin
				m.set_surface_override_material(i, c)
	for part in ["hat", "mail"]:
		if what.has(part):
			hang(what[part], "Head" if part == "hat" else "spine_03")


## Fixes a thing to a bone so that it stands upright when the model does. how: [id, height, metres up, metres ahead, turn]
func hang(how: Array, bone: String) -> void:
	var bones: Skeleton3D = model.find_children("*", "Skeleton3D", true, false)[0]
	var i := bones.find_bone(bone)
	if i < 0:
		return
	var a := BoneAttachment3D.new()
	bones.add_child(a)
	a.bone_idx = i
	var thing := Lib.make(how[0], how[1])
	var rest := model.global_transform.affine_inverse() * bones.global_transform * bones.get_bone_global_rest(i)
	var grip := Node3D.new()
	a.add_child(grip)
	grip.transform = Transform3D(rest.basis.orthonormalized().inverse(), rest.basis.orthonormalized().inverse() * Vector3(0, how[2], -how[3]))
	grip.add_child(thing)
	thing.rotation.y = how[4] if how.size() > 4 else 0.0


## The same cloth in another colour: green and brown parts turn to the hue, everything else stays.
static func dye(t: Texture2D, how: Array) -> Texture2D:
	var key := "%s|%s" % [t.get_rid().get_id(), str(how)]
	if dyed.has(key):
		return dyed[key]
	var im: Image = t.get_image()
	if im.is_compressed():
		im.decompress()
	im.convert(Image.FORMAT_RGB8)
	im.clear_mipmaps()
	im.resize(320, 320)
	var data := im.get_data()
	var table := {}
	for k in range(0, data.size(), 3):
		var c := (data[k] >> 3) << 10 | (data[k + 1] >> 3) << 5 | data[k + 2] >> 3
		var out = table.get(c)
		if out == null:
			var q := Color8(data[k], data[k + 1], data[k + 2])
			if q.s > 0.18:
				var green := q.h > 0.18 and q.h < 0.48
				if green:
					q = Color.from_hsv(how[0], clampf(q.s * how[1], 0, 1), clampf(q.v * how[2], 0, 1))
				elif how.size() > 3:  # leather too
					q = Color.from_hsv(how[3], clampf(q.s * how[1], 0, 1), clampf(q.v * how[2], 0, 1))
			elif how.size() > 3 and q.v > 0.3:  # linen
				q = Color.from_hsv(how[0], clampf(0.55 * how[1], 0, 1), clampf(q.v * how[2], 0, 1))
			out = [q.r8, q.g8, q.b8]
			table[c] = out
		data[k] = out[0]
		data[k + 1] = out[1]
		data[k + 2] = out[2]
	im = Image.create_from_data(320, 320, false, Image.FORMAT_RGB8, data)
	im.generate_mipmaps()
	dyed[key] = ImageTexture.create_from_image(im)
	return dyed[key]


func dress() -> void:
	if not seen or model == null:
		return
	var h: Dictionary = THINGS[hero.arms].duplicate()
	h.merge(hero.looks.get("holds", {}), true)
	for side in ["right", "left"]:
		var w = h.get(side, "")
		if w is Array:  # [id, height, upside down]
			var n := Lib.make(w[0], w[1])
			if w.size() > 2 and w[2]:
				var wrap := Node3D.new()
				wrap.add_child(n)
				n.transform = Transform3D(Basis(Vector3.RIGHT, PI), Vector3(0, w[1], 0)) * n.transform
				n = wrap
			n.name = w[0].replace("/", "_")
			hold(side, n)
		else:
			hold(side, w)


# ---- blows ------------------------------------------------------------------------------------------------------------
func blow(b: Dictionary) -> void:
	if not seen or model == null or _player == null:
		return
	super(b)
	_blow = b
	_long = _player.current_animation_length
	_rate = _long / maxf((b.wind + b.hit) * 1.9, 0.01)
	_once = b.wind + b.hit + 0.8 * b.rest
	if _slash:
		_slash.set_meta("on", b.has("arc") and b.get("do", "") == "" and hero.arms != "fists")
		if b.get("thrust", false):
			_slash.mesh = _lance(hero.s.reach * b.reach + 0.3)
		_slash.rotation = Vector3(0.1, 0, b.get("tilt", 0.0))
	if b.get("through", false) or b.get("do", "") in ["grab", "wave"]:  # no shield helps against this
		if hero != Yard.me:
			_warn = b.wind + 0.6 * b.hit
			Marks.say(hero, "!", hero.s.tall * 1.15, Color(1.0, 0.25, 0.1), b.wind)


## The champion's second wind: what he holds glows from now on.
func anger() -> void:
	_angry = true
	for side in _held:
		if is_instance_valid(_held[side]):
			Marks.glow(_held[side], Color(1.0, 0.42, 0.08), 0.3)


## Where in the clip the body is, t seconds into the blow.
func _moment(t: float) -> float:
	var at: float = minf(_blow.get("at", 0.3 * _long), 0.9 * _long)
	var w: float = _blow.wind
	var up := minf(0.4 * w, 0.22)
	if t < up:
		return 0.62 * at * t / up
	if t < 0.86 * w:
		return at * lerpf(0.62, 0.72, (t - up) / maxf(0.86 * w - up, 0.01))
	var through := w + 0.3 * float(_blow.hit)
	if t < through:
		return at * lerpf(0.72, 1.0, (t - 0.86 * w) / (through - 0.86 * w))
	return minf(_long, at + (t - through) * 1.15)


func _lance(far: float) -> ArrayMesh:  # a thin spear of light
	var v := PackedVector3Array()
	var c := PackedColorArray()
	var i := PackedInt32Array()
	for e in [Vector3.RIGHT, Vector3.UP]:
		var k := v.size()
		v.append_array([Vector3(0, 0, -0.35 * far), e * 0.075 + Vector3(0, 0, -0.8 * far), Vector3(0, 0, -far * 1.02), e * -0.075 + Vector3(0, 0, -0.8 * far)])
		c.append_array([Color(0.6, 0.8, 1, 0), Color(0.85, 0.95, 1, 0.35), Color(1, 1, 1, 0.85), Color(0.85, 0.95, 1, 0.35)])
		i.append_array([k, k + 1, k + 2, k, k + 2, k + 3])
	return _mesh(v, c, i)


func step(d: float) -> void:
	if not seen or model == null:
		return
	if d <= 0.0:  # the short halt when a blow lands
		if _player:
			_player.speed_scale = 0.0
		return
	super(d)
	if _over:  # a shimmer over the body, not a paper cut-out
		_over.albedo_color.a = minf(_over.albedo_color.a, 0.045 if _over.albedo_color.g > 0.95 else 0.3)
	if _warn > 0.0:
		_warn -= d
		if hero.mode in ["dead", "stun"]:
			_warn = 0.0
		Marks.glow(model, Color(1.0, 0.15, 0.05), 0.4 if _warn > 0.0 else 0.0)
		if _warn <= 0.0 and _angry:
			anger()
	if hero.fight.now and _once > 0.0 and _player and _blow:
		var t: float = hero.fight.t
		_player.speed_scale = maxf(0.0, (_moment(t + d) - _moment(t)) / d / _rate)
	elif _player:
		_player.speed_scale = 1.0
	var to := 0.0
	if hero.mode == "roll":
		to = wrapf(atan2(-hero._to.x, -hero._to.z) - hero.face, -PI, PI)
		_twist = to
	elif hero.mode == "ground" and not hero.fight.busy():
		var v: Vector3 = hero.velocity
		if Vector2(v.x, v.z).length() > 0.4 and is_instance_valid(hero.foe) and not hero.sprinting:
			to = wrapf(atan2(-v.x, -v.z) - hero.face, -PI, PI)
			if absf(to) > 1.75:  # backwards
				to = wrapf(to - PI, -PI, PI)
		_twist = lerp_angle(_twist, to, 1.0 - exp(-10.0 * d))
	else:
		_twist = lerp_angle(_twist, 0.0, 1.0 - exp(-14.0 * d))
	_body.rotation.y = _twist
	if limbs:
		limbs.twist = 0.0 if hero.mode == "roll" else -_twist
	_upright()
	if hero.blind > 0.0 and hero._ticks % 30 == 0:
		Marks.burst(hero.get_parent(), hero.eye(), "dust", 0.5)


## A long shield stays upright whatever the arm does, and before the body when he stands on guard.
func _upright() -> void:
	var a = _held.get("left")
	if not is_instance_valid(a) or a.get_child_count() == 0:
		return
	var grip: Node3D = a.get_child(0)
	if not grip.has_meta("rest"):
		var size: Vector3 = Lib.size(grip.get_child(0))
		grip.set_meta("rest", grip.transform)
		grip.set_meta("long", size.y > 1.25 * size.x)
	if not grip.get_meta("long"):
		return
	if hero.mode in ["dead", "roll"] or hero.lying > 0.0:
		grip.transform = grip.get_meta("rest")
		return
	var ahead: Vector3 = hero.forward()
	var out := (ahead * (1.0 if hero.stance else 0.3) + Vector3.UP.cross(ahead) * (0.3 if hero.stance else 1.0)).normalized()
	grip.global_basis = Basis.looking_at(out, Vector3.UP).scaled(grip.global_basis.get_scale())


func _go(k: String, flat: float) -> void:
	var v: Vector3 = hero.velocity
	var back: bool = is_instance_valid(hero.foe) and not hero.sprinting and v.dot(hero.forward()) < -0.17 * v.length()
	_play(k, 0.18, clampf(flat / stride(k), 0.35, 3.0) * (-1.0 if back else 1.0))


func _choose(v: Vector3, flat: float) -> void:
	if hero.lying > 0.0 and hero.mode != "dead":
		return
	if hero.glad and hero.mode == "ground" and flat < 0.2 and _once <= 0.0:
		_play("cheer", 0.2)
		return
	if hero.mode == "ground" and flat < 0.12 and _once <= 0.0 and (hero.stance or is_instance_valid(hero.foe)):
		_play("block" if hero.fight.blocking else "guard_idle", 0.2)
		return
	super(v, flat)


func fall() -> void:
	if seen and model:
		play("die", 1.35)
		_once = hero.lying


# ---- signs -------------------------------------------------------------------------------------------------------------
func heal() -> void:
	tint(Color(0.4, 1.0, 0.45), 0.4)
	Marks.burst(hero.get_parent(), hero.chest(), "magic", 1.3, Color(0.45, 1.0, 0.5))


func shattered() -> void:
	Marks.burst(hero.get_parent(), hero.chest() + hero.forward() * 0.4, "stars", 1.4)
	Marks.dizzy(hero, hero.s.tall + 0.15, 1.1)


func sand() -> void:
	Marks.burst(hero.get_parent(), hero.eye(), "dust", 1.2, Color(0.85, 0.7, 0.42))
	Marks.dizzy(hero, hero.s.tall + 0.15, 2.2)


func toss_sand(way: Vector3) -> void:
	for k in 4:
		Marks.burst(hero.get_parent(), hero.chest() + way * (0.7 + 0.8 * k) + Vector3.UP * 0.25, "dust", 0.7 + 0.25 * k, Color(0.88, 0.74, 0.46))


func spin_last(n) -> void:
	if n is RigidBody3D:
		n.angular_velocity = hero.forward().cross(Vector3.UP) * -7.0


## The flask at the mouth.
func cup(on: bool) -> void:
	if not seen or model == null:
		return
	if is_instance_valid(_cup):
		_cup.queue_free()
		_cup = null
	if on:
		var bones: Skeleton3D = model.find_children("*", "Skeleton3D", true, false)[0]
		var i := bones.find_bone("hand_l")
		if i < 0:
			return
		_cup = BoneAttachment3D.new()
		bones.add_child(_cup)
		_cup.bone_idx = i
		var m := Lib.make("fantasy_props_megakit/potion_2", 0.24)
		_cup.add_child(m)
