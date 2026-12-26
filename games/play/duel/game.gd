extends "res://yard/game.gd"
## DUEL. One foe in a ring of stone. Every foe has habits of its own: how long it holds a blow back, what follows on what, how long it
## stands open afterwards. Nobody can know them the first time; who remembers what he died of wins the next time.
## The number of a life says which foe (life / 64) and which try (the rest). The same foe always has the same looks and habits, the ring,
## the light and the camera are new every time. Foes from APART on are creatures no other foe is made of.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Boss := preload("res://play/duel/foe.gd")
const Look := preload("res://kit/look.gd")
const Hud := preload("res://kit/hud.gd")
const APART := 1 << 20
const CLIPS := ["attack1", "attack2", "attack3", "heavy", "kick", "punch", "chop", "slam", "slice", "stab", "bite", "cast"]
const MODES := ["chase", "wind", "hit", "rest", "open", "roar", "hurt", "dead"]
const NOBODY := ["hair", "sleeves", "shirt", "boots", "trousers", "shoulder armour", "hood", "outfit", "eyebrows", "beard"]  # pieces of a wardrobe that move like people
const WAYS := ["swing", "lunge", "slam", "leap", "charge", "spin"]
const BODY := ["ground", "air", "roll", "stun", "dead"]
const FLOORS := ["stone floor", "cobblestone", "grass", "sand", "dirt", "snow", "wood planks", "marble", "mossy stone", "brick", "gravel", "tiles"]
const WALLS := ["stone wall", "brick wall", "castle wall", "rock", "wood planks", "mossy stone wall"]

static var cast := [[], []]  # who can be a foe: for practice, apart
static var ground := {}

var hero: CharacterBody3D
var foe: CharacterBody3D
var cam: Camera3D
var habits := {}
var full := 1.0
var ring := 12.0


func about() -> Dictionary:
	return {
		"title": "Duel",
		"manual": "One foe stands in the ring. Beat it before it beats you. Watch how it draws back before it strikes: roll at the moment the blow falls and it goes through you, or hold the shield up against what does not glow red. Afterwards it stands open for a while. Every foe has its own habits.",
		"buttons": Hero.buttons("swordsman", {"sprint": 0.0}),
		"steer": "camera", "skills": [6, 7, 9], "minutes": 1,
	}


static func _cast(apart: bool) -> Array:
	if cast[0].is_empty():
		for e in Lib.all:
			if e.what == "model" and e.rigged and not e.kind in NOBODY and "attack1" in e.clips and "idle" in e.clips and "walk" in e.clips and e.get("tris", 0) < 14000:
				cast[int(hash(e.id) % 5 == 0)].append(e)
	return cast[int(apart)]


## hard: 0 a short fight against somebody slow and weak, 1 a long one in which three or four blows are the end, 2 longer still, and two are
static func habits_of(id: int, hard: float) -> Dictionary:
	var c := RandomNumberGenerator.new()
	c.seed = id * 7919 + 11
	var who := _cast(id >= APART)
	var e: Dictionary = who[c.randi() % who.size()]
	var tall := c.randf_range(1.8, 3.4)
	var wide := clampf(0.5 * tall * minf(e.size[0], e.size[2]) / maxf(e.size[1], 0.1), 0.4, 1.2)
	var clips := CLIPS.filter(func(k): return k in e.clips)
	for i in clips.size():
		var j := c.randi_range(i, clips.size() - 1)
		var k = clips[i]
		clips[i] = clips[j]
		clips[j] = k
	var many := mini(clips.size(), 2 + c.randi() % 3)
	var blows := []
	for i in many:
		var a := {"name": "b%d" % i, "clip": clips[i], "wind": c.randf_range(0.45, 1.0), "hurts": lerpf(0.16, 0.34, hard) * c.randf_range(0.85, 1.15), "rest": c.randf_range(0.5, 1.8), "push": 5.0, "red": c.randf() < 0.5,
			"late": 0.0 if c.randf() < 0.3 else c.randf_range(0.25, 1.4), "do": "swing" if i == 0 else WAYS[c.rand_weighted(PackedFloat32Array([4, 2, 2, 1.5, 1, 1]))]}
		match a.do:
			"swing": a.merge({"reach": wide + c.randf_range(1.8, 3.2), "arc": c.randf_range(90, 200)})
			"lunge": a.merge({"reach": 0.9, "dash": c.randf_range(8, 13), "hit": 0.4, "near": 2.0, "far": wide + c.randf_range(4, 6.5)})
			"slam": a.merge({"reach": wide + c.randf_range(2.0, 3.4), "wave": c.randf_range(6, 9) if c.randf() < 0.5 else 0.0})
			"leap": a.merge({"reach": wide + 1.0, "air": c.randf_range(0.6, 1.0), "near": 2.5, "far": 9.0, "wave": c.randf_range(5, 8) if c.randf() < 0.4 else 0.0})
			"charge": a.merge({"reach": 0.9, "dash": c.randf_range(9, 13), "long": 16.0, "near": 3.0, "far": 14.0, "open": c.randf_range(1.0, 2.5)})
			"spin": a.merge({"reach": wide + 1.2, "hit": c.randf_range(0.8, 1.6), "dash": c.randf_range(2.5, 4.5), "far": wide + 2.5})
		blows.append(a)
	for i in many - 1:  # what follows on what: always a later one, so that every row ends
		if c.randf() < 0.45:
			blows[i].then = "b%d" % c.randi_range(i + 1, many - 1)
			blows[i].rest = c.randf_range(0.05, 0.35)
	var h := {"look": e.id, "tall": tall, "wide": wide, "hearts": lerpf(6.0, 50.0, hard) * c.randf_range(0.8, 1.2), "weight": 6.0, "poise": 99.0, "walk": c.randf_range(1.4, 2.2), "run": c.randf_range(4.0, 6.5), "turn": c.randf_range(3.5, 7.0),
		"gap": lerpf(1.4, 0.4, minf(hard, 1.0)) * c.randf_range(0.7, 1.3), "level": minf(hard, 1.0), "press": c.randf() < 0.6, "circle": c.randf(), "arena": 40.0, "title": str(e.kind).capitalize(), "attacks": blows, "heals": false,
		"tint": Color.from_hsv(c.randf(), c.randf_range(0.0, 0.35), 1.0), "secret": ["", "", "back", "after", "heavy", "parry"][c.randi() % 6]}
	match h.secret:  # room to do what it takes
		"back":
			h.merge({"weak": "back", "turn": c.randf_range(1.6, 2.6), "hearts": 0.5 * h.hearts}, true)
			for a in blows:
				a.rest += 0.5
		"after", "heavy":
			h.hearts *= 0.6
			for a in blows:
				a.rest += 0.3
		"parry":
			h.hearts *= 0.6
			for a in blows:
				a.red = false
	return h


func _solid(shape: Shape3D, mesh: Mesh, at: Transform3D, skin: Material) -> void:
	var b := StaticBody3D.new()
	var q := CollisionShape3D.new()
	q.shape = shape
	b.add_child(q)
	var m := MeshInstance3D.new()
	m.mesh = mesh
	m.material_override = skin
	b.add_child(m)
	b.transform = at
	add_child(b)


func build(r: RandomNumberGenerator) -> void:
	ring = r.randf_range(9.0, 14.0)
	var disc := CylinderMesh.new()
	disc.top_radius = ring + 6.0
	disc.bottom_radius = ring + 6.0
	disc.height = 1.0
	disc.radial_segments = 24
	var floor_ := CylinderShape3D.new()
	floor_.radius = ring + 6.0
	floor_.height = 1.0
	_solid(floor_, disc, Transform3D(Basis(), Vector3(0, -0.5, 0)), Lib.surface(FLOORS[r.randi() % FLOORS.size()], r, r.randf_range(1.5, 4.0)))
	var skin := Lib.surface(WALLS[r.randi() % WALLS.size()], r, r.randf_range(1.5, 3.5))
	var sides := r.randi_range(6, 14)
	var high := r.randf_range(1.2, 4.0)
	for i in sides:
		var a := TAU * i / sides
		var size := Vector3(2.0 * (ring + 0.5) * tan(PI / sides) + 0.6, high, 1.0)
		var box := BoxShape3D.new()
		box.size = size
		var mesh := BoxMesh.new()
		mesh.size = size
		_solid(box, mesh, Transform3D(Basis(Vector3.UP, a), Vector3(sin(a), 0, cos(a)) * (ring + 0.5) + Vector3(0, high / 2.0, 0)), skin)
	habits = _habits()
	foe = _foe()
	full = habits.hearts
	hero = Hero.new("swordsman", {"model": Lib.pick(["knight", "ranger man", "ranger woman", "villager man", "viking", "ninja", "pirate", "soldier"][r.randi() % 8], r), "run": r.randf_range(4.4, 5.4), "sprint": 0.0, "roll": r.randf_range(3.4, 4.4),
		"roll_safe": r.randf_range(0.28, 0.36), "stamina": r.randf_range(3.5, 6.0), "jump": r.randf_range(1.0, 1.4), "power": r.randf_range(0.22, 0.3), "dead": 0.0, "lock": 60.0})
	var yaw := r.randf() * TAU
	hero.position = Vector3(sin(yaw), 0.0, cos(yaw)) * 0.55 * ring
	hero.rotation.y = yaw
	add_child(hero)
	foe.position = -hero.position
	foe.rotation.y = yaw + PI
	add_child(foe)
	cam = Cam.new(hero, {"kind": "behind", "distance": r.randf_range(4.0, 6.5), "height": r.randf_range(0.2, 0.9), "tilt": r.randf_range(-0.4, -0.15), "fov": r.randf_range(55, 75)})
	add_child(cam)
	Look.dress(self, r, {"where": "outdoors", "style": ["real", "painted", "cel", "clay"][r.randi() % 4]})
	add_child(Hud.any(r, {"pause": false, "hints": false}))
	hero.foe = foe
	hero.died.connect(func(_why): Yard.over(false, "beaten"))
	foe.died.connect(func(_f): Yard.gain(1.0, "beat the foe"); Yard.over(true))


func _habits() -> Dictionary:
	return habits_of(Yard.number / 64, Yard.hard)


func _foe() -> CharacterBody3D:
	return Boss.new("", habits)


func _physics_process(_d: float) -> void:
	if is_instance_valid(foe) and not foe.fighting and not foe.dead and hero.mode != "dead" and hero.is_on_floor():
		foe.open_fight()


## Seconds until the blow it is making reaches the hero; below 0: there is none.
func harm_in() -> float:
	var a: Dictionary = foe.now
	if a.is_empty() or not foe.mode in ["wind", "hit"]:
		return -1.0
	var to := hero.global_position - foe.global_position
	var far := maxf(0.0, Vector2(to.x, to.z).length() - a.reach - 0.3)
	var t: float = a.wind + a.late - foe.time if foe.mode == "wind" else -foe.time
	match a.do:
		"lunge", "charge": t = maxf(t, 0.0) + maxf(0.0, far - foe.wide) / a.dash
		"leap": t += a.air
		"spin": t = maxf(t, 0.0)
	return t if t > -0.05 else -1.0


## Seconds until a ring over the ground reaches the hero, below 0: none.
func ring_in() -> float:
	var least := -1.0
	for s in get_tree().get_nodes_in_group("shots"):
		if s.get("kind") == "wave" and is_instance_valid(s):
			var gone: float = s.speed * s.age if "age" in s else 0.0
			var to: float = (hero.global_position - s.global_position).length() - gone
			if to > 0.0 and gone + to < s.far and (least < 0.0 or to / s.speed < least):
				least = to / s.speed
	return least


## What somebody who knows this foe would say about it as a whole.
func lore() -> String:
	return foe.SECRETS[foe.secret][Yard.number % 3] if foe.secret else ""


## What somebody who knows this foe would call out at this very moment.
func counsel() -> String:
	if foe.dead or hero.mode == "dead":
		return ""
	var wave := ring_in()
	if wave >= 0.0 and wave < 0.25:
		return "jump"
	var t := harm_in()
	if t >= 0.0:
		return "" if t > 0.22 else "raise the shield" if foe.secret == "parry" else "roll"
	if foe.secret == "parry" and foe.mode != "open":
		return "wait" if foe.mode == "rest" else ""
	if foe.mode == "rest":
		if foe.now.then:
			return "wait"
		var many := int((foe.now.rest - foe.time + 0.1) / 0.45)
		return ["", "strike", "strike twice", "strike three times"][clampi(many, 0, 3)]
	if foe.mode == "open":
		return "strike three times"
	return ""


## For the critic and the lessons.
func facts() -> PackedFloat32Array:
	var o := PackedFloat32Array()
	o.resize(56)
	var a: Dictionary = foe.now
	var on: bool = foe.mode in ["wind", "hit", "rest"] and not a.is_empty()
	var eye := cam.global_basis.inverse()
	var to: Vector3 = eye * (foe.global_position - hero.global_position)
	var f: Vector3 = eye * foe.forward()
	var v: Vector3 = eye * foe.velocity
	o[0] = maxi(MODES.find(foe.mode), 0) if not foe.dead else 7
	o[1] = int(a.name.trim_prefix("b")) if on else -1
	o[2] = foe.time
	o[3] = harm_in()
	o[4] = a.rest - foe.time if on and foe.mode == "rest" else 0.0
	o[5] = float(on and a.red)
	o[6] = WAYS.find(a.do) if on else -1
	o[7] = foe.hearts / full
	o[8] = hero.wind
	o[9] = maxi(BODY.find(hero.mode), 0)
	o[10] = hero.time
	o[11] = 1.0 if hero.fight.busy() else 0.0
	o[12] = float(hero.fight.blocking)
	o[13] = to.x
	o[14] = to.y
	o[15] = -to.z
	o[16] = f.x
	o[17] = -f.z
	o[18] = v.x
	o[19] = -v.z
	o[20] = ring_in()
	o[21] = foe.wide
	o[22] = foe.tall
	o[23] = float(on and a.then != "")
	o[24] = hero.safe
	o[25] = 1.0 if hero.is_on_floor() else 0.0
	o[26] = foe.landed
	o[27] = ["", "back", "after", "heavy", "parry"].find(foe.secret)
	# how it stands there, as somebody without a name for it would see it: the same pose always gives the same numbers
	var pose: int = hash(habits.look + (a.clip if on else "move" if foe.velocity.length() > 0.5 else "idle"))
	var k: float = 1.0 if not on else clampf(foe.time / (0.35 * a.wind), 0.0, 1.0) if foe.mode == "wind" else 1.0
	if on and foe.mode != "wind":
		pose = hash(pose + (1 if foe.mode == "hit" else 2))
	for i in 16:
		pose = (pose * 1103515245 + 12345) & 0x7FFFFFFF
		o[32 + i] = k * (float(pose >> 8 & 0xFFFF) / 32768.0 - 1.0)
	return o


func wants() -> Array:
	return [foe.want()]
