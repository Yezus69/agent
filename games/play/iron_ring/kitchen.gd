extends Node3D
## The cookhouse: a kitchen nobody has shown you. The recipe hangs on the wall, its parts lie in closed places, wood goes under the pot
## first, the parts go in in the order of the recipe, then the pot takes its time and nobody waits for it: too early it is water, too late it is coal.

const Marks := preload("res://kit/marks.gd")
const Use := preload("res://play/iron_ring/use.gd")
const Loose := preload("res://play/iron_ring/loose.gd")
const FOODS := {
	"carrot": ["fantasy_props_megakit/carrot", 0.46], "mushroom": ["ultimatecrops/mushroom_3", 0.32], "cheese": ["restaurant_bits/food_ingredient_cheese", 0.2],
	"ham": ["restaurant_bits/food_ingredient_ham", 0.26], "pumpkin": ["pumpkin/pumpkin_lowpoly_4ba264c5", 0.36], "cabbage": ["cabbage/cabbage_from_poly_by_google_c8022f0b", 0.28],
	"onion": ["onion/onion_1eb9bc82", 0.26], "fish": ["sushirestaurantkit/dead_salmon", 0.42],
}

signal served(sips: int, good: float)

var g: Node3D
var p: Node3D
var r: RandomNumberGenerator
var w := {}
var recipe := []
var stores := []  # the closed places
var pot := Vector3(-2.9, 0, 1.15)  # in here
var pot_use: Node3D
var board: Node3D
var pile: Node3D
var needs_wood := false
var laid := false
var lit := false
var inside := []
var cooking := 0.0
var need := 16.0  # seconds
var window := 16.0
var burnt := false
var done := false
var brew: MeshInstance3D
var _broth: StandardMaterial3D  # its own colours: another style may draw the brew with a shader that follows them
var fire: Node3D
var steam := 0.0


func build(game: Node3D, place: Node3D, chance: RandomNumberGenerator, words: Dictionary, wide: float) -> void:
	g = game
	p = place
	r = chance
	w = words
	var h: float = Yard.hard
	needs_wood = h > 0.3
	need = lerpf(13.0, 22.0, h)
	window = lerpf(22.0, 11.0, h)
	var all := FOODS.keys()
	for i in 2 if h < 0.35 else 3:
		recipe.append(all.pop_at(r.randi() % all.size()))
	_house(wide)
	# what is where
	var inn := recipe.duplicate()
	while inn.size() < 5:
		inn.append(all.pop_at(r.randi() % all.size()) if r.randf() < 0.6 and all.size() > 1 else "")
	for i in range(inn.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var t = inn[i]
		inn[i] = inn[j]
		inn[j] = t
	var kinds := ["cupboard", "drawers", "tall", "chest", "cask"]
	var spots := [Vector3(-1.0, 0, 0.62), Vector3(0.4, 0, 0.62), Vector3(1.8, 0, 0.62), Vector3(3.45, 0, 1.7), Vector3(3.5, 0, 3.3)]
	if r.randf() < 0.5:
		kinds = ["drawers", "cupboard", "tall", "cask", "chest"]
	for i in 5:
		var s := Store.new()
		add_child(s)
		s.position = spots[i]
		if i > 2:
			s.rotation.y = -PI / 2
		s.set_up(self, kinds[i], inn[i])
		stores.append(s)
	pot_use = Use.at(self, pot + Vector3(0, 0, 0.35), "Look into the pot", _at_pot, 1.9, _into_pot)
	Yard.thing(pot_use, "cooking pot", {"use": true, "size": Vector3(1.0, 1.1, 1.0)})


func _house(wide: float) -> void:
	var was: Transform3D = p.frame
	p.frame = global_transform
	var x1 := minf(wide / 2 - 0.5, 4.6)
	p.quad(w.step, Vector3(-x1, 0.015, 5.4), Vector3(x1, 0.015, 5.4), Vector3(x1, 0.015, 0.3), Vector3(-x1, 0.015, 0.3))
	for e in [-1.0, 1.0]:
		p.box(Vector3(e * (x1 - 0.1), 0, 5.2), Vector3(0.24, 3.24, 0.24), w.wood)
		p.box(Vector3(e * (x1 - 0.1), 0, 5.2), Vector3(0.42, 0.22, 0.42), w.trim, 0.0, "b", false)
		p.beam(Vector3(e * (x1 - 0.1), 2.55, 5.2), Vector3(e * (x1 - 0.9), 3.27, 5.2), 0.14, 0.14, w.wood)
		p.wall(Vector3(e * (x1 - 0.1), 0, 0.3), Vector3(e * (x1 - 0.1), 0, 2.4 if e > 0 else 1.9), 2.6, 0.22, {"right": w.wood, "left": w.wood, "trim": w.wood, "top": true})
	p.beam(Vector3(-x1 - 0.2, 3.36, 5.2), Vector3(x1 + 0.2, 3.36, 5.2), 0.24, 0.26, w.wood)
	# the roof leans on the wall
	var a := Vector3(-x1 - 0.4, 3.4, 5.9)  # high enough that one looks in under it
	var b := Vector3(x1 + 0.4, 3.4, 5.9)
	var c := Vector3(x1 + 0.4, 4.2, 0.2)
	var d := Vector3(-x1 - 0.4, 4.2, 0.2)
	var up := Vector3(0, 0.16, 0)
	p.quad(w.roof, a + up, b + up, c + up, d + up)
	p.quad(w.wood, b, a, d, c, 0.6, 0.6)
	p.quad(w.roof, a, b, b + up, a + up)
	for q in [[a, d], [c, b]]:
		p.quad(w.wood, q[0], q[1], q[1] + up, q[0] + up)
	for i in 6:
		var x := lerpf(-x1, x1, i / 5.0)
		p.beam(Vector3(x, 3.36, 5.7), Vector3(x, 4.12, 0.3), 0.12, 0.16, w.wood)
	var f := ConvexPolygonShape3D.new()
	f.points = PackedVector3Array([a, b, c, d, a + up, b + up, c + up, d + up])
	p.shape(f, Transform3D())
	# the hearth
	var h := Vector3(-2.9, 0, 0.35)
	for e in [-1.0, 1.0]:
		p.box(h + Vector3(e * 0.82, 0, 0.45), Vector3(0.34, 1.75, 1.0), w.trim, 0.0, "b")
	p.box(h + Vector3(0, 0, 0.45), Vector3(1.4, 0.16, 1.1), w.trim, 0.0, "b", false)
	p.box(h + Vector3(0, 1.75, 0.5), Vector3(2.15, 0.4, 1.15), w.trim)
	p.box(h + Vector3(0, 2.15, 0.32), Vector3(1.4, 0.7, 0.8), w.wall, 0.0, "b", false)
	p.box(h + Vector3(0, 2.8, 0.25), Vector3(0.95, 2.6, 0.6), w.wall, 0.0, "b", false)
	p.box(h + Vector3(0, 5.4, 0.25), Vector3(1.15, 0.2, 0.8), w.trim, 0.0, "", false)
	p.quad(p.surface("burned ground 01"), h + Vector3(-0.65, 0.17, 0.04), h + Vector3(0.65, 0.17, 0.04), h + Vector3(0.65, 1.75, 0.04), h + Vector3(-0.65, 1.75, 0.04), 0.5, 0.3)
	p.prop("fantasy_props_megakit/cauldron", pot + Vector3(0, 0.34, 0), 0.4, 0.78, "none")
	p.block(pot, Vector3(0.95, 1.1, 0.95))
	for k in 3:
		p.beam(pot + Vector3(sin(k * 2.1) * 0.5, 0.17, cos(k * 2.1) * 0.5), pot + Vector3(sin(k * 2.1) * 0.3, 0.5, cos(k * 2.1) * 0.3), 0.05, 0.05, "rusty metal")
	# table and clutter
	p.prop("fantasy_props_megakit/table_large", Vector3(0.7, 0, 3.0), 0.0, 0.0, "box")
	var top := 0.815
	for q in [["fantasy_props_megakit/table_plate", -0.3, 0.25], ["fantasy_props_megakit/table_plate", 1.5, -0.2], ["fantasy_props_megakit/table_knife", 0.1, 0.2], ["fantasy_props_megakit/candlestick_triple", 0.75, -0.1], ["fantasy_props_megakit/table_spoon", 1.2, 0.2], ["ultimatefood/bread", 1.75, 0.25], ["fantasy_props_megakit/bottle_1", -0.45, -0.25]]:
		p.prop(q[0], Vector3(q[1], top, 3.0 + q[2]), q[1] * 2.0, 0.0, "none")
	for i in 5:
		p.prop(["fantasy_props_megakit/pot_1", "fantasy_props_megakit/smallbottles_1", "fantasy_props_megakit/mug", "fantasy_props_megakit/vase_4", "fantasy_props_megakit/potion_2"][i], Vector3(1.35 + i * 0.42, 2.0, 0.55), i, 0.22, "none")
	p.box(Vector3(2.2, 1.94, 0.52), Vector3(2.4, 0.06, 0.36), w.wood, 0.0, "", false)
	for x in [1.2, 3.2]:
		p.beam(Vector3(x, 1.7, 0.36), Vector3(x, 1.94, 0.62), 0.05, 0.05, w.wood)
	p.lamp(Vector3(0.3, 2.0, 1.9), Color(1.0, 0.8, 0.56), 1.7, 6.5)
	p.prop("fantasy_props_megakit/lantern_wall", Vector3(x1 - 0.32, 1.2, 1.2), -PI / 2, 0.0, "none")
	p.frame = was
	if needs_wood:
		pile = Loose.make(g, "log", global_transform * Vector3(-4.0, 0.02, 2.7), 0.4)
		pile.word = "wood"
		for i in 2:
			Loose.make(g, "log", global_transform * Vector3(-4.0, 0.02 + 0.27 * (i + 1), 2.7 + 0.03 * i), 0.4 + rotation.y)
	for i in 2:
		Loose.make(g, "stool", global_transform * Vector3(-0.2 + 1.7 * i, 0.02, 4.05), i)
	Loose.make(g, "bucket", global_transform * Vector3(-1.6, 0.02, 3.4), 0.0)
	# the recipe
	board = Node3D.new()
	add_child(board)
	board.position = Vector3(-0.35, 1.35, 0.4)
	Yard.thing(board, "recipe", {"good": true, "size": Vector3(1.3, 0.8, 0.2)})
	if p.seen:
		var plate := MeshInstance3D.new()
		plate.mesh = BoxMesh.new()
		plate.mesh.size = Vector3(0.62 * recipe.size() + 0.2, 0.85, 0.06)
		plate.material_override = _own(w.wood)
		plate.position = Vector3(0, 0.45, 0)
		board.add_child(plate)
		var paper := MeshInstance3D.new()
		paper.mesh = QuadMesh.new()
		paper.mesh.size = Vector2(0.62 * recipe.size() + 0.05, 0.72)
		paper.material_override = _own("plaster #ead9ae")
		paper.position = Vector3(0, 0.45, 0.04)
		board.add_child(paper)
		for i in recipe.size():
			var m := Lib.make(FOODS[recipe[i]][0], 0.34)
			board.add_child(m)
			m.position = Vector3((i - (recipe.size() - 1) / 2.0) * 0.6, 0.3, 0.12)
			m.scale.z = 0.4
			var l := Label3D.new()
			l.text = str(i + 1)
			l.font = Lib.font("cinzel")
			l.font_size = 64
			l.pixel_size = 0.0028
			l.modulate = Color(0.45, 0.08, 0.05)
			l.position = Vector3((i - (recipe.size() - 1) / 2.0) * 0.6 - 0.2, 0.68, 0.07)
			board.add_child(l)
		brew = MeshInstance3D.new()
		var c2 := CylinderMesh.new()
		c2.top_radius = 0.36
		c2.bottom_radius = 0.3
		c2.height = 0.05
		brew.mesh = c2
		var m2 := StandardMaterial3D.new()
		m2.albedo_color = Color(0.25, 0.4, 0.5)
		m2.roughness = 0.15
		brew.material_override = m2
		_broth = m2
		brew.position = pot + Vector3(0, 0.97, 0)
		add_child(brew)
	fire = Node3D.new()
	add_child(fire)
	fire.position = pot + Vector3(0, 0.12, 0)


static var stood := {}


## Boards that stand: the same wood turned by a quarter.
func boards(words: String) -> Material:
	var m: StandardMaterial3D = _own(words)
	if Lib.dark or m.albedo_texture == null:
		return m
	if not stood.has(words):
		var im: Image = m.albedo_texture.get_image()
		if im.is_compressed():
			im.decompress()
		im.clear_mipmaps()
		im.rotate_90(CLOCKWISE)
		im.generate_mipmaps()
		stood[words] = ImageTexture.create_from_image(im)
	m.albedo_texture = stood[words]
	m.normal_enabled = false
	m.ao_enabled = false
	return m


func _own(words: String) -> Material:  # for things that move: the pattern goes with them
	var m: StandardMaterial3D = Lib.surface(words.split(" *#")[0].split(" #")[0], null, 1.0).duplicate()
	m.uv1_world_triplanar = false
	if "#" in words:
		m.albedo_color = Color(words.split("#")[1])
	return m


# ---- the pot ------------------------------------------------------------------------------------------------------------
func _into_pot(by: Node3D, thing: Node3D) -> bool:
	if done:
		return false
	if thing.get("word") in ["wood", "log"] and not laid and needs_wood:
		laid = true
		thing.remove_from_group("carry")
		thing.freeze = true
		thing.collision_layer = 0
		thing.collision_mask = 0
		thing.global_transform = global_transform * Transform3D(Basis(Vector3.UP, 0.7), pot + Vector3(0.05, 0.16, 0.1))
		Yard.did("put down")
		Yard.did("prepare")
		g.hud.say("Wood lies under the pot. Now light it.", "")
		return true
	if thing is Food and lit and cooking <= 0.0:
		inside.append(thing.word)
		thing.gone_in(global_transform * (pot + Vector3(0, 0.95, 0)))
		Yard.did("put down")
		Marks.burst(g, to_global(pot + Vector3(0, 1.1, 0)), "splash", 0.7)
		if inside.size() >= recipe.size():
			cooking = 0.001
			Yard.did("cook")
			g.hud.say("It cooks. Come back in %d seconds." % int(need), "")
		_colour()
		return true
	if thing is Food and not lit:
		g.hud.say("The pot is cold. Light the fire first.", "")
	return false


func _at_pot(_by: Node3D) -> void:
	if done:
		return
	if burnt:
		_again()
		return
	if not lit:
		if needs_wood and not laid:
			g.hud.say("There is no wood under the pot.", "")
			return
		lit = true
		Yard.did("light")
		Yard.did("turn knob")
		for k in 3:
			var e := Node3D.new()
			fire.add_child(e)
			e.position = Vector3(sin(k * 2.1), 0, cos(k * 2.1)) * 0.26
			Marks.flame(e, 0.55)
		if p.seen:
			var l := OmniLight3D.new()
			l.light_color = Color(1.0, 0.6, 0.28)
			l.light_energy = 2.6
			l.omni_range = 6.0
			l.position = Vector3(0, 0.5, 0.9)
			fire.add_child(l)
		return
	if cooking >= need:
		done = true
		var good := 0.0
		for i in recipe.size():
			good += float(inside[i] == recipe[i]) / recipe.size()
		Yard.did("serve")
		Yard.did("pour")
		if cooking < need + window:
			Yard.did("in time")
		served.emit(maxi(2, roundi(lerpf(5.0, 3.0, Yard.hard))), good)
		_colour()
	elif cooking > 0.0:
		Yard.did("stir")
		g.hud.say("Not yet: %d s." % ceili(need - cooking), "")
	else:
		g.hud.say("It still needs %d of the recipe." % (recipe.size() - inside.size()), "")


func _again() -> void:
	burnt = false
	cooking = 0.0
	inside.clear()
	g.hud.say("Burnt to coal. Start again.", "")
	for s in stores:
		s.refill()
	_colour()


func _colour() -> void:
	if brew == null:
		return
	_broth.albedo_color = Color(0.06, 0.05, 0.05) if burnt else Color(0.25, 0.4, 0.5) if inside.is_empty() else Color(0.55, 0.42, 0.22) if cooking < need else Color(0.85, 0.5, 0.16)
	brew.visible = not done


func _physics_process(d: float) -> void:
	if cooking > 0.0 and not done:
		var was := cooking
		cooking += d
		if was < need and cooking >= need:
			_colour()
			g.hud.say("The stew is ready! Fill your flask.", "")
			Marks.say(pot_use, "!", 1.6, Color(0.5, 1.0, 0.4), 3.0)
		if was < need + window and cooking >= need + window:
			burnt = true
			_colour()
			g.hud.say("The stew has burnt.", "")
	steam -= d
	if steam <= 0.0 and lit and not done:
		steam = 0.7
		Marks.burst(g, to_global(pot + Vector3(0, 1.2, 0)), "smoke", 0.5 if not burnt else 1.0, Color(0.9, 0.92, 0.95, 0.35) if not burnt else Color(0.12, 0.1, 0.1, 0.7))


## What somebody who knows this kitchen does next; {} while there is nothing to do but wait.
func want(me: Node3D) -> Dictionary:
	if done:
		return {}
	var held = me.hands.holds
	var to: Node3D = pot_use
	var left := 0
	var n := recipe.size()
	if burnt:
		left = 3 * n + 4
	elif cooking > 0.0:
		var way: float = me.global_position.distance_to(pot_use.global_position)
		if cooking < need - 1.0 - way / 4.0:
			return {}
		left = 1
	else:
		left = 1 + 3 * (n - inside.size()) + 2 * int(needs_wood and not laid) + int(not lit)
		if needs_wood and not laid:
			if held != null and held.get("word") in ["wood", "log"]:
				left -= 1
			elif held == null:
				to = pile
		elif lit:
			var next: String = recipe[inside.size()]
			if held != null and held.get("word") == next:
				left -= 2
			else:
				for s in stores:
					if s.has(next):
						to = s
						if s.open:
							left -= 1
				if held != null:
					left += 1
	var far := func() -> float: return 7.0 * left + minf(6.5, Vector2(to.global_position.x - me.global_position.x, to.global_position.z - me.global_position.z).length())
	var o := {"what": "the fighter's stew", "verb": "cook", "at": to, "radius": 1.0, "far": far}
	var gap := to.global_position - me.global_position
	gap.y = 0.0
	if gap.length() < 1.45 and (gap.length() < 0.5 or gap.normalized().dot(me.forward()) > 0.3) and me.hands._in in [0.0, 1.0] or held != null and gap.length() < 1.6:
		o.press = "x"
	return o


## Something for the pot.
class Food extends RigidBody3D:
	var word := ""
	var home: Node3D

	func picked(by: Node3D) -> void:
		by.hands._kept[get_instance_id()].frozen = false
		by.hands._kept[get_instance_id()].layer = 8
		by.hands._kept[get_instance_id()].mask = 13
		if home:
			home.holds = null
			home = null
		Yard.did("take")

	func hint() -> String:
		return "Take the " + word

	func gone_in(_at: Vector3) -> void:
		remove_from_group("carry")
		visible = false
		freeze = true
		collision_layer = 0
		collision_mask = 0


## A closed place: doors swing, drawers slide, lids turn. One use opens it, the next takes what lies inside.
class Store extends Node3D:
	var k: Node3D  # the kitchen
	var kind := ""
	var word := ""
	var holds: RigidBody3D
	var open := false
	var parts := []  # [node, axis or way, how far, "turn" or "slide"]
	var _at := 0.0
	var reach := 1.6
	var shelf := Vector3.ZERO

	func set_up(kitchen: Node3D, what: String, inn: String) -> void:
		k = kitchen
		kind = what
		add_to_group("use")
		add_to_group("usable")
		var size := {"cupboard": Vector3(1.15, 0.95, 0.5), "tall": Vector3(1.0, 1.75, 0.5), "drawers": Vector3(1.05, 0.95, 0.5), "chest": Vector3(1.1, 0.62, 0.62), "cask": Vector3(0.74, 0.9, 0.74)}[what] as Vector3
		var b := StaticBody3D.new()
		var c := CollisionShape3D.new()
		c.shape = BoxShape3D.new()
		c.shape.size = size
		c.position.y = size.y / 2
		b.add_child(c)
		add_child(b)
		shelf = {"cupboard": Vector3(0, 0.45, 0.12), "tall": Vector3(0, 0.85, 0.12), "drawers": Vector3(0, 0.66, 0.42), "chest": Vector3(0, 0.36, 0.0), "cask": Vector3(0, 0.62, 0.0)}[what]
		if k.p.seen:
			_draw(size)
		_fill(inn)
		Yard.thing(self, what, {"use": true, "size": size})

	func _fill(inn: String) -> void:
		word = inn
		if inn == "":
			return
		holds = Food.new()
		holds.word = inn
		holds.name = inn
		holds.home = self
		var f: Array = FOODS[inn]
		var m := Lib.make(f[0], f[1])
		holds.add_child(m)
		var s := CollisionShape3D.new()
		s.shape = BoxShape3D.new()
		var z := Lib.size(m)
		s.shape.size = z.max(Vector3.ONE * 0.12)
		s.position.y = z.y / 2
		holds.add_child(s)
		holds.mass = 1.5
		holds.freeze = true
		holds.collision_layer = 0
		holds.collision_mask = 0
		k.g.add_child(holds)
		holds.global_transform = global_transform * Transform3D(Basis(), shelf)

	func refill() -> void:
		open = false
		if holds == null and word:
			_fill(word)

	func has(food: String) -> bool:
		return holds != null and holds.word == food

	func hint() -> String:
		return "Open" if not open else "Take the " + holds.word if holds else "Empty"

	func use(by: Node3D) -> void:
		if not open:
			open = true
			Yard.did("open drawer" if kind == "drawers" else "chest" if kind == "chest" else "open")
			if holds == null:
				k.g.hud.say("Nothing in here.", "")
		elif holds:
			by.hands.take(holds)
			Yard.did("find hidden")

	func _physics_process(d: float) -> void:
		var to := 1.0 if open else 0.0
		if _at != to:
			_at = move_toward(_at, to, 2.6 * d)
			var e := smoothstep(0.0, 1.0, _at)
			for q in parts:
				if q[3] == "turn":
					q[0].basis = Basis(q[1], q[2] * e)
				else:
					q[0].position = q[4] + q[1] * q[2] * e
			if kind == "drawers" and holds:
				holds.global_transform = global_transform * Transform3D(Basis(), shelf - Vector3(0, 0, 0.42) * (1.0 - e))

	func _piece(size: Vector3, at: Vector3, m: Material, parent: Node3D = self) -> MeshInstance3D:
		var o := MeshInstance3D.new()
		o.mesh = BoxMesh.new()
		o.mesh.size = size
		o.material_override = m
		o.position = at
		parent.add_child(o)
		return o

	func _draw(size: Vector3) -> void:
		var wood: Material = k._own(k.w.wood)
		var dark: Material = k._own("dark wood")
		var iron: Material = k._own("rusty metal 02")
		var t := 0.05
		var x := size.x / 2
		var y := size.y
		var z := size.z / 2
		if kind in ["cupboard", "tall", "drawers"]:
			_piece(Vector3(t, y, size.z), Vector3(-x + t / 2, y / 2, 0), wood)
			_piece(Vector3(t, y, size.z), Vector3(x - t / 2, y / 2, 0), wood)
			_piece(Vector3(size.x, y, t), Vector3(0, y / 2, -z + t / 2), dark)
			_piece(Vector3(size.x + 0.08, 0.06, size.z + 0.08), Vector3(0, y, 0), wood)
			_piece(Vector3(size.x, 0.08, size.z), Vector3(0, 0.05, 0), wood)
			for q in [0.42] if kind == "cupboard" else [0.42, 0.82, 1.28] if kind == "tall" else []:
				_piece(Vector3(size.x - 0.08, 0.03, size.z - 0.06), Vector3(0, q, 0), wood)
		match kind:
			"cupboard", "tall":
				for e in [-1.0, 1.0]:
					var pin := Node3D.new()
					add_child(pin)
					pin.position = Vector3(e * x, 0, z)
					_piece(Vector3(x - 0.02, y - 0.14, 0.04), Vector3(-e * x / 2, y / 2 + 0.02, 0.02), wood, pin)
					for q in [0.2, y - 0.2]:
						_piece(Vector3(x * 0.7, 0.05, 0.015), Vector3(-e * x * 0.38, q, 0.045), iron, pin)
					_piece(Vector3(0.04, 0.14, 0.05), Vector3(-e * (x - 0.1), y / 2, 0.06), iron, pin)
					parts.append([pin, Vector3.UP, e * 1.9, "turn"])
			"drawers":
				for i in 3:
					var box := Node3D.new()
					add_child(box)
					var hy := 0.16 + 0.29 * i
					box.position = Vector3(0, hy, 0)
					_piece(Vector3(size.x - 0.12, 0.26, 0.04), Vector3(0, 0.13, z), wood, box)
					_piece(Vector3(size.x - 0.16, 0.03, size.z - 0.06), Vector3(0, 0.02, 0), dark, box)
					for e in [-1.0, 1.0]:
						_piece(Vector3(0.03, 0.16, size.z - 0.06), Vector3(e * (x - 0.09), 0.09, 0), dark, box)
						_piece(Vector3(0.1, 0.05, 0.05), Vector3(e * 0.22, 0.14, z + 0.04), iron, box)
					if i == 2:
						parts.append([box, Vector3(0, 0, 1), 0.42, "slide", box.position])
			"chest":
				_piece(Vector3(size.x, 0.06, size.z), Vector3(0, 0.05, 0), dark)
				for e in [-1.0, 1.0]:
					_piece(Vector3(0.05, 0.42, size.z), Vector3(e * (x - 0.03), 0.22, 0), wood)
					_piece(Vector3(size.x, 0.42, 0.05), Vector3(0, 0.22, e * (z - 0.03)), wood)
					_piece(Vector3(0.07, 0.44, size.z + 0.02), Vector3(e * x * 0.6, 0.22, 0), iron)
				var lid := Node3D.new()
				add_child(lid)
				lid.position = Vector3(0, 0.43, -z)
				_piece(Vector3(size.x + 0.04, 0.09, size.z + 0.04), Vector3(0, 0.045, z), wood, lid)
				_piece(Vector3(size.x * 0.96, 0.07, size.z * 0.7), Vector3(0, 0.12, z), wood, lid)
				for e in [-1.0, 1.0]:
					_piece(Vector3(0.075, 0.19, size.z + 0.06), Vector3(e * x * 0.6, 0.075, z), iron, lid)
				_piece(Vector3(0.12, 0.16, 0.04), Vector3(0, 0.0, size.z + 0.03), iron, lid)
				parts.append([lid, Vector3.RIGHT, -1.75, "turn"])
			"cask":
				var n := 12
				for i in n:
					var a := TAU * i / n
					var s := _piece(Vector3(0.21, y, 0.04), Vector3(sin(a) * 0.36, y / 2, cos(a) * 0.36), wood)
					s.rotation.y = a
				for q in [0.15, y - 0.15]:
					for i in n:
						var a := TAU * i / n
						var s := _piece(Vector3(0.225, 0.06, 0.02), Vector3(sin(a) * 0.387, q, cos(a) * 0.387), iron)
						s.rotation.y = a
				_piece(Vector3(0.55, 0.03, 0.55), Vector3(0, 0.55, 0), dark)
				var lid := Node3D.new()
				add_child(lid)
				lid.position = Vector3(0, y, -0.38)
				var disc := MeshInstance3D.new()
				disc.mesh = CylinderMesh.new()
				disc.mesh.top_radius = 0.4
				disc.mesh.bottom_radius = 0.4
				disc.mesh.height = 0.05
				disc.mesh.radial_segments = 14
				disc.material_override = wood
				disc.position = Vector3(0, 0.03, 0.38)
				lid.add_child(disc)
				_piece(Vector3(0.3, 0.05, 0.07), Vector3(0, 0.08, 0.38), iron, lid)
				parts.append([lid, Vector3.RIGHT, -1.9, "turn"])
