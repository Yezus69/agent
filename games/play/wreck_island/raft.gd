extends Node3D
## THE RAFT: built of five parts on two skids at the water's edge, pushed off, then sailed: it is heavy, the wind has a say, rocks break it.

const Look := preload("res://kit/look.gd")
const Things := preload("res://play/wreck_island/things.gd")
const Make := preload("res://play/wreck_island/make.gd")
const LONG := 3.7  # its logs
const DECK := 0.42  # height of its deck above its underside

var g: Node3D
var state := "build"  # build slide sail wreck
var need := 3
var logs := 0
var lashed := false
var pitched := false
var mast := false
var stores := false
var meals := 1
var reach := 2.7
var hull := 1.0
var yaw := 0.0
var velocity := Vector3.ZERO
var out := Vector3.FORWARD
var home := Transform3D()
var gave := {}  # what has been counted already
var _t := 0.0
var _hit := 0.0
var _body := StaticBody3D.new()
var _look := Node3D.new()
var _sail: MeshInstance3D


func _init(game: Node3D) -> void:
	g = game
	need = 3 + roundi(1.6 * Yard.hard)
	meals = 1 if Yard.hard < 0.5 else 2


func _ready() -> void:
	add_to_group("use")
	home = transform
	out = -global_basis.z
	yaw = rotation.y
	add_child(_look)
	_body.collision_layer = 8
	_body.collision_mask = 0
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(1.7, 0.3, 2.9)
	c.position.y = 0.15
	_body.add_child(c)
	add_child(_body)
	if Make.seen:  # the slip stays on the beach
		var slip := Node3D.new()
		g.add_child.call_deferred(slip)
		slip.transform = transform
		var bark := Make.paint(g, "bark brown", Color(1.0, 0.92, 0.85), Vector3(2, 2.4, 1))
		for x in [-0.95, 0.95]:  # skids down to the water
			Make.part(slip, Make.pole(6.4, 0.11, 8), bark, Vector3(x, -0.06, -1.2), Vector3(PI / 2 - 0.03, 0, 0))
		for q in [Vector3(-1.75, 0.35, -2.1), Vector3(1.75, 0.35, -2.1), Vector3(-1.75, 0.35, 2.1), Vector3(1.75, 0.35, 2.1)]:
			Make.part(slip, Make.pole(1.1, 0.05, 6, 0.7), bark, q)
			Make.part(slip, Make.pole(0.12, 0.075, 7), Make.paint(g, "", Color("c03a2c")), q + Vector3(0, 0.42, 0))
	Yard.thing(self, "raft", {"good": true, "use": true, "size": Vector3(2.4, 0.8, LONG)})
	show_parts()


func parts() -> Array:  # for the screen: [icon, done, text]
	return [["log", logs >= need, "%d/%d" % [logs, need]], ["rope-coil", lashed, ""], ["cauldron", pitched, ""], ["sailboat", mast, ""], ["barrel", stores, ""]]


func done() -> int:
	return parts().filter(func(q): return q[1]).size()


func hint() -> String:
	if state != "build":
		return ""
	var holds = g.hero.hands.holds
	if holds is Things.Log:
		return "Lay the log down (%d of %d)" % [logs + 1, need] if logs < need else "It has logs enough"
	if holds is Things.HotPot:
		return "Pour the pitch over the seams" if lashed else "Lash the logs first"
	if holds is Things.Mast:
		return "Set up the mast" if lashed else "Lash the logs first"
	if logs < need:
		return "The raft needs %d more logs" % (need - logs) if need - logs > 1 else "The raft needs one more log"
	if not lashed:
		return "Lash the logs with rope" if g.pack.has("rope") else "The logs must be lashed. Make rope"
	if not stores and full():
		return "Stow water and food"
	if done() == 5:
		return "Push the raft into the sea!"
	return "Missing: " + ", ".join(missing())


func full() -> bool:
	return g.pack.skin >= 3 and g.pack.has("meat", meals)


func missing() -> Array:
	var o := []
	if not pitched:
		o.append("pitch")
	if not mast:
		o.append("mast and sail")
	if not stores:
		o.append("water and roast meat")
	return o


func take(_by, thing) -> bool:
	if state != "build":
		return false
	if thing is Things.Log and logs < need:
		logs += 1
		_store_away(thing)
		Look.burst("dust", global_position + Vector3(0, 0.4, 0))
		Yard.did("put down")
		Yard.did("stack")
		_count("log %d" % logs, 0.12 / need, "log %d of the raft" % logs)
		show_parts()
		return true
	if thing is Things.HotPot:
		if not lashed:
			g.screen.say("Lash the logs with rope first.", "rope-coil")
			return false
		if thing.heat < 0.12:
			g.screen.say("The pitch has set. Warm it over the fire again.", "cauldron")
			return false
		pitched = true
		g.pack.pot = true
		Yard.did("pour")
		Look.burst("smoke", global_position + Vector3(0, 0.6, 0))
		_store_away(thing)
		thing.queue_free()
		_count("pitch", 0.10, "the raft is tight")
		show_parts()
		return true
	if thing is Things.Mast:
		if not lashed:
			g.screen.say("Lash the logs with rope first.", "rope-coil")
			return false
		mast = true
		_store_away(thing)
		Yard.did("come back with it")
		_count("mast", 0.07, "mast and sail stand")
		show_parts()
		return true
	return false


func _store_away(thing: Node3D) -> void:
	Yard.forget(thing)
	thing.remove_from_group("carry")
	g.floats.erase(thing)
	thing.visible = false
	if thing is RigidBody3D:
		thing.freeze = true
		thing.collision_layer = 0
		thing.collision_mask = 0
		thing.global_position = global_position


func _count(what: String, share: float, why: String) -> void:
	if not gave.has(what):
		gave[what] = true
		Yard.gain(share, why)
		g.screen.say(why.capitalize().replace("Of The", "of the") + "!", "check-mark")


func idle() -> bool:  # nothing to do at it just now
	return not (logs >= need and not lashed and g.pack.has("rope") or lashed and not stores and full() or done() == 5)


func use(_by) -> void:
	if state != "build":
		return
	if logs >= need and not lashed and g.pack.has("rope"):
		g.pack.spend_one("rope")
		lashed = true
		Yard.did("tie")
		_count("rope", 0.08, "the logs hold together")
	elif lashed and not stores and full():
		g.pack.skin = -1
		g.pack.goods.meat -= meals
		stores = true
		Yard.did("put down")
		_count("stores", 0.08, "water and food are aboard")
	elif done() == 5:
		launch()
	else:
		g.screen.say(hint() + ".", "sailboat")
	show_parts()


func launch() -> void:
	state = "slide"
	_t = 0.0
	remove_from_group("use")
	_body.collision_layer = 0
	Yard.did("push")
	Yard.did("ride")
	Yard.did("float")
	_count("launch", 0.04, "the raft floats")
	g.hero.stop(true)
	g.cam.s.distance = 8.5
	g.cam.s.height = 1.4
	_seat()
	g.cam.snap()
	g.screen.say("Steer for the gap between the red flags!", "sailboat")


func _physics_process(d: float) -> void:
	if state == "build":
		return
	_t += d
	_hit -= d
	if state == "slide":
		var k := smoothstep(0.0, 1.0, clampf(_t / 2.2, 0.0, 1.0))
		var q: Vector3 = home.origin + out * 9.5 * k
		q.y = lerpf(home.origin.y, _sea(q), k)
		global_position = q
		velocity = out * 4.0 * k
		if _t > 2.2:
			state = "sail"
			Look.burst("splash", global_position, {"size": 2.0})
		_seat()
		return
	if state != "sail":
		return
	var stick := Input.get_vector("left", "right", "forward", "back")
	var cam := get_viewport().get_camera_3d()
	var view := cam.global_rotation.y if cam else yaw
	var way := Vector3(stick.x, 0, stick.y).rotated(Vector3.UP, view)
	var storm: float = g.sky.storm
	if way.length() > 0.2:
		var turn := wrapf(atan2(-way.x, -way.z) - yaw, -PI, PI)
		yaw += clampf(turn * 1.8, -1.0, 1.0) * lerpf(1.35, 1.0, Yard.hard) * d
	var ahead := Vector3(-sin(yaw), 0, -cos(yaw))
	var blow: float = ahead.dot(g.sky.wind)
	var speed := (3.7 + 0.9 * blow) * minf(way.length(), 1.0) * (1.0 + 0.25 * storm)
	var drift: Vector3 = g.sky.wind * (0.25 + 0.7 * storm) + ahead.cross(Vector3.UP) * sin(_t * 0.7) * (0.15 + 0.6 * storm)
	velocity = velocity.lerp(ahead * speed + drift, 1.0 - exp(-1.1 * d))
	var q := global_position + velocity * d
	for rock in g.isle.reefs:
		var off := Vector3(q.x - rock.x, 0, q.z - rock.z)
		var near: float = rock.y + 1.25
		if off.length_squared() < near * near:
			var n := off.normalized()
			var hard := maxf(0.0, -velocity.dot(n))
			q += n * (near - off.length())
			velocity = velocity.bounce(n) * 0.45 if hard > 0.2 else velocity
			if _hit <= 0.0 and hard > 0.7:
				_hit = 1.0
				hull -= lerpf(0.2, 0.36, Yard.hard) * clampf(hard / 3.0, 0.5, 1.3)
				Yard.hurt(0.1, "the raft hit a rock")
				Look.shake(0.3, 0.4)
				Look.burst("chips", global_position + Vector3(0, 0.4, 0) - n, {"size": 1.6})
				Look.burst("splash", global_position - n, {"size": 1.6})
				g.screen.say("The raft hit a rock! It will not stand much more." if hull > 0.0 else "The raft breaks apart!", "wave-crest")
	if g.isle.land.y(q.x, q.z) > -0.75 and _t > 4.0 and g.isle.land.y(q.x, q.z) > g.isle.land.y(global_position.x, global_position.z):
		q = global_position
		velocity *= 0.5
	q.y = lerpf(global_position.y, _sea(q), 0.2)
	global_position = q
	rotation = Vector3(0.05 * sin(_t * 1.7) * (1.0 + 2.0 * storm), yaw, 0.045 * sin(_t * 1.3 + 1.0) * (1.0 + 2.0 * storm))
	_seat()
	if hull <= 0.0:
		_break()
	elif Vector2(q.x, q.z).length() > g.isle.reef + 8.5:
		state = "free"
		g.leave()


func _process(_d: float) -> void:
	if _sail and state == "sail":  # seen from the front it would hide the one who sails
		var cam := get_viewport().get_camera_3d()
		_sail.transparency = 0.6 if cam and (global_transform.affine_inverse() * cam.global_position).z < -0.7 else 0.0


func _sea(q: Vector3) -> float:
	return -0.09 + (0.05 + 0.12 * g.sky.storm) * sin(_t * 1.5 + 0.3 * q.x)


func _seat() -> void:
	var h: Node3D = g.hero
	h.global_position = global_transform * Vector3(0.3, DECK, 1.05)
	h.face = yaw
	h.rotation.y = yaw
	h.velocity = Vector3.ZERO


func _break() -> void:
	state = "build"
	hull = 1.0
	velocity = Vector3.ZERO
	g.cam.s.distance = g.VIEW.distance
	g.cam.s.height = g.VIEW.height
	g.hero.stop(false)
	g.hero.die("the raft broke on the reef")
	transform = home
	yaw = rotation.y
	add_to_group("use")
	_body.collision_layer = 8
	if Yard.hard > 0.5:
		lashed = false  # the sea brings the logs back, but the rope is gone
	g.screen.say("The tide brings the raft back to the beach.", "sailboat")
	show_parts()


# ---- how it looks -----------------------------------------------------------------------------------------------------------
func show_parts() -> void:
	if not Make.seen:
		return
	for c in _look.get_children():
		c.queue_free()
	_sail = null
	var bark := Make.paint(g, "bark brown", Color(1.0, 0.92, 0.85), Vector3(2, 2.4, 1))
	var wood := Make.paint(g, "weathered brown planks", Color(1.05, 0.95, 0.82), Vector3(1, 2, 1))
	var twine := Make.paint(g, "", Color("cda766"))
	var black := Make.paint(g, "", Color("15110e"))
	var wide := 2.3 / need
	var ghost := ShaderMaterial.new()
	ghost.shader = preload("res://play/wreck_island/ghost.gdshader")
	for i in need:
		var x := (i - (need - 1) / 2.0) * wide
		if i < logs:
			Make.log_look(g, _look, LONG - 0.25 * (i % 2), minf(wide * 0.5, 0.36), Vector3(x, 0.22, 0.1 * (i % 2)), Vector3(0, PI / 2, 0))
		else:
			Make.part(_look, Make.pole(LONG, minf(wide * 0.5, 0.36) * 0.95, 10), ghost, Vector3(x, 0.24, 0), Vector3(PI / 2, 0, 0))
	if lashed:
		for z in [-1.35, 0.0, 1.35]:
			Make.part(_look, Make.pole(2.6, 0.075, 7), bark, Vector3(0, 0.56, z), Vector3(0, 0, PI / 2))
			for i in need:
				var x := (i - (need - 1) / 2.0) * wide
				for s in [-0.1, 0.1]:
					Make.part(_look, Make.pole(0.06, 0.12, 8), twine, Vector3(x + s, 0.56, z), Vector3(0.5, 0, PI / 2 + s * 3.0))
		for i in 5:  # planks to stand on
			var b := BoxMesh.new()
			b.size = Vector3(2.0, 0.05, 0.24)
			Make.part(_look, b, wood, Vector3(0.02 * sin(i * 3.0), 0.4 + 0.24, 0.32 + 0.27 * i), Vector3(0, 0.03 * sin(i * 5.0), 0))
	if pitched:
		for i in need - 1:
			var b := BoxMesh.new()
			b.size = Vector3(0.12, 0.1, LONG - 0.4)
			Make.part(_look, b, black, Vector3((i - (need - 2) / 2.0) * wide, 0.36, 0))
	if mast:
		Make.part(_look, Make.pole(4.2, 0.085, 9, 0.7), bark, Vector3(0, 2.3, -0.55))
		Make.part(_look, Make.pole(2.5, 0.05, 7), bark, Vector3(0, 4.0, -0.66), Vector3(0, 0, PI / 2))
		Make.part(_look, Make.pole(2.3, 0.045, 7), bark, Vector3(0, 1.75, -0.66), Vector3(0, 0, PI / 2))
		_sail = MeshInstance3D.new()
		var p := PlaneMesh.new()
		p.size = Vector2(2.3, 2.2)
		p.subdivide_width = 10
		p.subdivide_depth = 10
		p.orientation = PlaneMesh.FACE_Z
		var all := p.get_mesh_arrays()  # one point far below: so the camera takes it for something large and does not make it thin
		all[Mesh.ARRAY_TANGENT] = null
		all[Mesh.ARRAY_VERTEX].append(Vector3(0, -16, 0))
		all[Mesh.ARRAY_NORMAL].append(Vector3.UP)
		all[Mesh.ARRAY_TEX_UV].append(Vector2.ZERO)
		var n_: int = all[Mesh.ARRAY_VERTEX].size() - 1
		all[Mesh.ARRAY_INDEX].append_array(PackedInt32Array([n_, n_, n_]))
		var am := ArrayMesh.new()
		am.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, all)
		_sail.mesh = am
		var m := ShaderMaterial.new()
		m.shader = preload("res://play/wreck_island/sail.gdshader")
		m.set_shader_parameter("tex", Lib.surface("hessian", null, 0.0).albedo_texture)
		_sail.material_override = m
		_sail.position = Vector3(0, 2.88, -0.72)
		_look.add_child(_sail)
		for s in [-1.0, 1.0]:  # stays
			var a := Vector3(s * 1.05, 0.45, 1.2)
			var b := Vector3(0, 4.2, -0.55)
			var n := Make.part(_look, Make.pole(a.distance_to(b), 0.014, 4), twine, (a + b) / 2)
			n.basis = Basis(Quaternion(Vector3.UP, (b - a).normalized()))
	if stores:
		var b: Node3D = Lib.make("fantasy_props_megakit/barrel", 0.62)
		b.position = Vector3(-0.72, 0.62, 1.25)
		_look.add_child(b)
		var c: Node3D = Lib.make("fantasy_props_megakit/crate_wooden", 0.45)
		c.position = Vector3(-0.75, 0.62, 0.55)
		c.rotation.y = 0.3
		_look.add_child(c)
	if state != "build" or done() == 5:  # the steering oar
		var n := Make.part(_look, Make.pole(2.9, 0.045, 7), bark, Vector3(0.55, 0.85, 2.0), Vector3(-1.05, 0, 0))
		n.rotation = Vector3(1.05, 0, 0)
		var blade := BoxMesh.new()
		blade.size = Vector3(0.05, 0.7, 0.24)
		Make.part(_look, blade, wood, Vector3(0.55, 0.1, 3.15), Vector3(1.05, 0, 0))
