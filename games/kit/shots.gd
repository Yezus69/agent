extends Node3D
## SHOTS: whatever flies or spreads and hurts: arrows, bolts, fireballs, magic, bombs, thrown rocks, shock waves over the ground,
## spikes, burning pools, beams. For foes, for bosses and for the player's own bow or wand alike.
##
##     const Shots := preload("res://kit/shots.gd")
##     Shots.fire("arrow", self, from, to, {"by": foe, "hurts": 0.1})     # from the bow to a point (or a body) it flies at
##     Shots.fire("fireball", self, hand, aim, {"by": hero, "side": "me", "hurts": 0.5})   # the player's: takes two hearts from a foe
##     Shots.fire("rock", self, hand, spot, {"by": boss})                 # lobbed so that it comes down there, the ground shows where
##     Shots.fire("wave", self, feet, feet, {"by": boss, "far": 9.0})     # a ring over the ground: jump over it
##     Shots.fire("spikes", self, spot, spot, {"by": mage, "wait": 0.8})  # the ground is marked, 0.8 s later it stabs
##     Shots.fire("falling", self, spot, spot, {"by": boss})              # the same, but a rock comes down from above
##     Shots.fire("beam", self, eye, player, {"by": boss, "arc": 130.0})  # a thin line shows where it starts, then it sweeps across; walls stop it
##
## The fourth thing changes any number of the kind (see KINDS): speed (m/s), drop (how it falls, m/s2), wide (m), hurts (share of
## a person's health; 0.25 is one heart of a foe), push, life (s), blast (m it bursts to, 0: does not burst), home (how fast it
## turns after its target, 1/s), look (words for the library), tall, colour, far (m a wave runs), wait (s an area warns before it
## strikes), stay (s a pool burns), back (true: a blow of the sword sends it back), pierce (goes through bodies).
## side: whose it is. "me" is the player and those who help him; what is of one side never hurts that side. by: who sent it.
## A thing that can be sent back is in the group "shots" and has take_hit() and turn_back(by) like a foe.
##
## strike(who, share, from, why, push) is the one way a blow lands on anybody: take_hit(share, from, why, push) if the body has it,
## else, for the player, Yard.hurt. True if it really hurt. against(tree, side) is everybody that side fights. A body that is no
## foe of foe.gd (a rival made with hero.gd) belongs to a side by set_meta("side", "red") and add_to_group("fighter").

const Marks := preload("res://kit/marks.gd")
const SOLID := 1 | 8  # ground and walls, things
const KINDS := {
	"arrow": {"speed": 19.0, "drop": 3.0, "wide": 0.14, "hurts": 0.1, "push": 2.0, "look": "arrow", "tall": 0.0, "stick": 2.5, "end": "sparks"},
	"bolt": {"speed": 26.0, "wide": 0.15, "hurts": 0.08, "push": 2.0, "colour": Color(1.0, 0.85, 0.3), "orb": 0.1, "end": "sparks"},
	"fireball": {"speed": 10.0, "wide": 0.3, "hurts": 0.14, "push": 4.0, "colour": Color(1.0, 0.45, 0.1), "orb": 0.3, "blast": 1.3, "burns": 2.0, "back": true, "end": "sparks"},
	"magic": {"speed": 7.5, "wide": 0.28, "hurts": 0.12, "push": 3.0, "colour": Color(0.55, 0.35, 1.0), "orb": 0.24, "home": 1.1, "life": 5.0, "back": true, "end": "magic"},
	"ice": {"speed": 12.0, "wide": 0.25, "hurts": 0.1, "push": 2.0, "colour": Color(0.5, 0.85, 1.0), "orb": 0.2, "end": "splash"},
	"rock": {"speed": 11.0, "drop": 16.0, "wide": 0.45, "hurts": 0.18, "push": 6.0, "look": "rock", "tall": 0.8, "blast": 1.6, "lob": true, "back": true, "end": "dust"},
	"bomb": {"speed": 8.0, "drop": 16.0, "wide": 0.3, "hurts": 0.25, "push": 8.0, "look": "bomb", "tall": 0.5, "blast": 2.4, "lob": true, "fuse": 0.9, "back": true, "end": "smoke"},
	"wave": {"speed": 8.0, "far": 8.0, "wide": 0.45, "hurts": 0.14, "push": 5.0, "low": 0.4, "colour": Color(1.0, 0.6, 0.2)},
	"spikes": {"wait": 0.8, "blast": 1.3, "hurts": 0.15, "push": 3.0, "colour": Color(0.75, 0.4, 1.0), "end": "magic", "stay": 0.0},
	"falling": {"wait": 1.1, "blast": 1.4, "hurts": 0.16, "push": 4.0, "colour": Color(1.0, 0.45, 0.15), "look": "rock", "tall": 1.2, "end": "dust", "stay": 0.0},
	"beam": {"wait": 0.7, "life": 1.5, "arc": 130.0, "far": 16.0, "wide": 0.22, "hurts": 0.18, "push": 5.0, "colour": Color(1.0, 0.3, 0.15)},
	"fire": {"wait": 0.7, "blast": 1.6, "hurts": 0.07, "push": 0.0, "colour": Color(1.0, 0.4, 0.1), "end": "sparks", "stay": 3.0},
}

var kind := ""
var side := "foe"
var by: Node3D
var why := ""
var at := Vector3.ZERO  # what it flies at
var body: Node3D
var speed := 10.0
var drop := 0.0
var wide := 0.2
var hurts := 0.1
var push := 3.0
var life := 4.0
var blast := 0.0
var home := 0.0
var look := ""
var tall := 0.0
var colour := Color(1, 0.7, 0.3)
var orb := 0.0
var far := 8.0
var low := 0.0
var wait := 0.0
var stay := 0.0
var fuse := 0.0
var stick := 0.0
var burns := 0.0
var lob := false
var back := false
var pierce := false
var end := "sparks"
var velocity := Vector3.ZERO
var age := 0.0
var done := false
var _sender: Node3D  # who sent it before it was sent back
var hit_them := []
var mark: Node3D
var skin: Node3D
var ray := PhysicsRayQueryParameters3D.new()


static func fire(what: String, parent: Node, from: Vector3, to, change := {}) -> Node3D:
	var s: Node3D = load("res://kit/shots.gd").new()
	s.kind = what
	var all: Dictionary = KINDS[what].duplicate()
	all.merge(change, true)
	if to is Node3D:
		s.body = to
		s.at = _heart(to)
	else:
		s.at = to
	for k in all:
		s.set(k, all[k])
	if s.why == "":
		s.why = "hit by %s %s" % ["the" if what in ["fire", "ice", "magic", "spikes"] else "a" if what != "arrow" and what != "ice" else "an", what]
	s.position = from
	parent.add_child(s)
	return s


## The one way a blow lands on anybody.
static func strike(who: Node3D, share: float, from, why_: String, push_ := 3.0) -> bool:
	if not is_instance_valid(who):
		return false
	if who.has_method("take_hit"):
		return who.take_hit(share, from, why_, push_) != false
	if who == Yard.me:
		Yard.hurt(share, why_)
		return true
	return false


## Which side somebody is on.
static func camp(who: Node) -> String:
	var s = who.get("side")
	return s if s is String else who.get_meta("side", "me" if who == Yard.me else "")


## Everybody who can be hurt by this side.
static func against(tree: SceneTree, side_: String) -> Array:
	var out := []
	for f in tree.get_nodes_in_group(&"fighter"):
		if camp(f) != side_ and f.get("dead") != true:
			out.append(f)
	if side_ != "me" and is_instance_valid(Yard.me) and not Yard.me.is_in_group(&"fighter"):
		out.append(Yard.me)
	return out


static func height(who: Node3D) -> float:
	return Yard.tall if who == Yard.me else float(who.get("tall")) if "tall" in who else 1.7


static func _heart(who: Node3D) -> Vector3:
	return who.global_position + Vector3(0, 0.55 * height(who), 0)


func _ready() -> void:
	ray.collision_mask = SOLID
	global_position = position
	if kind == "beam":
		life += wait
		_beam_start()
		return
	if kind == "wave":
		life = far / speed
		global_position = _floor(global_position)
		Marks.wave(get_parent(), global_position, far, life, colour, 0.85)
		return
	if wait > 0.0:
		life = wait + stay + 0.3
		mark = Marks.ground(self, "circle", _floor(global_position), 0.0, blast, 0.0, colour)
		return
	var to := at - global_position
	if lob:
		var flat := Vector3(to.x, 0, to.z)
		var t := clampf(flat.length() / speed, 0.6, 1.5)
		velocity = flat / t + Vector3(0, to.y / t + 0.5 * drop * t, 0)
		mark = Marks.ground(self, "circle", _floor(at), 0.0, blast, 0.0, colour if colour.r > 0.9 else Color(1, 0.3, 0.1))
		life = maxf(life, t + fuse + 1.0)
		wait = 0.0
		age = 0.0
		set_meta("lands", t)
	else:
		velocity = to.normalized() * speed
		if drop > 0.0:
			velocity.y += 0.5 * drop * to.length() / speed
	if back:  # something for the sword to meet
		add_to_group(&"shots")
		var b := AnimatableBody3D.new()
		b.collision_layer = 8
		b.collision_mask = 0
		var c := CollisionShape3D.new()
		c.shape = SphereShape3D.new()
		c.shape.radius = maxf(wide, 0.3)
		b.add_child(c)
		add_child(b)
		ray.exclude = [b.get_rid()]
	_dress()


func _dress() -> void:
	if not Marks.seen:
		return
	skin = Node3D.new()
	add_child(skin)
	if look != "":
		var m = Lib.make(look, tall)
		if m:
			skin.add_child(m)
			if kind == "arrow":
				m.basis = Basis(Vector3.RIGHT, -PI / 2)
				m.position.z = 0.35
			elif tall > 0.0:
				m.position.y = -tall / 2.0
	if orb > 0.0:
		var ball := MeshInstance3D.new()
		ball.mesh = QuadMesh.new()
		ball.mesh.size = Vector2.ONE * orb * 5.0
		if not Marks.kept.has("orb"):
			var p := ShaderMaterial.new()
			p.shader = Shader.new()
			p.shader.code = ORB
			Marks.kept["orb"] = p
		ball.material_override = Marks.kept["orb"]
		ball.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		ball.set_instance_shader_parameter("tint", colour)
		skin.add_child(ball)
		var l := OmniLight3D.new()
		l.light_color = colour
		l.light_energy = 2.0
		l.omni_range = 5.0
		skin.add_child(l)
	_face()


func _face() -> void:
	if skin and velocity.length() > 0.5 and absf(velocity.normalized().y) < 0.99:
		skin.look_at(skin.global_position + velocity)


func _physics_process(d: float) -> void:
	age += d
	if age > life:
		queue_free()
		return
	if done:
		return
	if kind == "wave":
		_wave()
	elif kind == "beam":
		_beam()
	elif wait > 0.0:
		_area()
	else:
		_fly(d)


## A ring that runs outwards; whoever is in the air when it passes is safe.
func _wave() -> void:
	var r := far * age / life
	for w in against(get_tree(), side):
		if w in hit_them:
			continue
		var to: Vector3 = w.global_position - global_position
		if absf(Vector2(to.x, to.z).length() - r) < wide and to.y < low and to.y > -1.0:
			hit_them.append(w)
			_land(w)


## A line of light that sweeps across: first thin and harmless where it will start, then strong, from there to the other side.
var arc := 0.0
var _yaw := 0.0
var _way := 1.0
var _off := Vector3.ZERO
var _ray_mesh: MeshInstance3D


func _beam_start() -> void:
	var to := at - global_position
	_way = 1.0 if randf() < 0.5 else -1.0
	_yaw = atan2(-to.x, -to.z)
	_off = global_position - by.global_position if is_instance_valid(by) else Vector3.ZERO
	at.y = to.y / maxf(1.0, Vector2(to.x, to.z).length())  # how much it falls on a metre
	if not Marks.seen:
		return
	_ray_mesh = MeshInstance3D.new()
	var c := CylinderMesh.new()
	c.top_radius = 1.0
	c.bottom_radius = 1.0
	c.height = 1.0
	c.radial_segments = 10
	_ray_mesh.mesh = c
	var m := StandardMaterial3D.new()
	m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	m.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	m.albedo_color = colour
	_ray_mesh.material_override = m
	_ray_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(_ray_mesh)
	skin = OmniLight3D.new()
	skin.light_color = colour
	skin.light_energy = 3.0
	skin.omni_range = 5.0
	add_child(skin)


func _beam() -> void:
	if is_instance_valid(by):
		global_position = by.global_position + _off
		if by.get("dead") == true or by.get("mode") in ["open", "flung"]:
			queue_free()
			return
	var k := clampf((age - wait) / (life - wait), 0.0, 1.0)
	var yaw := _yaw + _way * deg_to_rad(arc) * (k - 0.5)
	var f := Vector3(-sin(yaw), at.y, -cos(yaw)).normalized()
	ray.from = global_position
	ray.to = global_position + f * far
	var hit := get_world_3d().direct_space_state.intersect_ray(ray)
	var end_at: Vector3 = hit.position if hit else ray.to
	if _ray_mesh:
		var thick := 0.03 if age < wait else wide * (0.9 + 0.2 * sin(age * 60.0))
		_ray_mesh.global_position = (global_position + end_at) / 2.0
		_ray_mesh.global_basis = Basis.looking_at(f, Vector3.UP) * Basis(Vector3.RIGHT, PI / 2) * Basis.from_scale(Vector3(thick, global_position.distance_to(end_at), thick))
		skin.global_position = end_at - f * 0.2
		if age > wait and int(age * 60.0) % 5 == 0:
			Marks.burst(get_parent(), end_at, "sparks", 1.2, colour)
	if age < wait:
		return
	for w in against(get_tree(), side):
		if w in hit_them:
			continue
		var foot: Vector3 = w.global_position
		var p := Geometry3D.get_closest_points_between_segments(global_position, end_at, foot + Vector3(0, 0.2, 0), foot + Vector3(0, height(w) - 0.1, 0))
		if p[0].distance_to(p[1]) < wide + 0.3:
			hit_them.append(w)
			_land(w)


## The ground is marked, then it strikes, and may go on burning.
func _area() -> void:
	if mark:
		mark.fill = minf(age / wait, 1.0)
	if look != "" and Marks.seen and age < wait and wait - age < 0.8:
		if skin == null:
			skin = Lib.make(look, tall)
			add_child(skin)
			life = wait + 1.2
		skin.position.y = 18.0 * (wait - age) * (wait - age + 0.6)
		skin.rotation = Vector3(age * 2.0, age * 3.0, 0)
	if age < wait:
		return
	if hit_them.is_empty() and not has_meta("struck"):
		set_meta("struck", 1)
		if mark and stay <= 0.0:
			mark.queue_free()
			mark = null
		Marks.burst(get_parent(), global_position + Vector3(0, 0.4, 0), end, 1.6, colour)
		if stay > 0.0:
			for k in 5:
				var f := Marks.flame(self, 0.75 + 0.35 * (k % 3), colour, k == 0)
				if f:
					f.position = Vector3(cos(k * 1.257), 0, sin(k * 1.257)) * blast * 0.6
		elif Marks.seen and look == "":
			_spike_up()
	if age < wait + 0.12 or stay > 0.0 and int(age * 60.0) % 30 == 0:
		for w in against(get_tree(), side):
			var to: Vector3 = w.global_position - global_position
			if Vector2(to.x, to.z).length() < blast + 0.25 and absf(to.y) < 1.2 and (w not in hit_them or stay > 0.0 and age > wait + 0.12):
				hit_them.append(w)
				_land(w)


func _spike_up() -> void:
	for k in 7:
		var m := MeshInstance3D.new()
		var c := CylinderMesh.new()
		c.top_radius = 0.0
		c.bottom_radius = 0.13
		c.height = 1.1 + 0.25 * (k % 3)
		c.radial_segments = 5
		c.rings = 1
		m.mesh = c
		var p := StandardMaterial3D.new()
		p.albedo_color = colour.darkened(0.45)
		p.emission_enabled = true
		p.emission = colour
		p.emission_energy_multiplier = 0.7
		p.metallic = 0.3
		p.roughness = 0.35
		m.material_override = p
		m.position = Vector3(cos(k * 1.05), 0, sin(k * 1.05)) * blast * (0.55 if k else 0.0) + Vector3(0, 0.45, 0)
		m.rotation = Vector3(0.25 * sin(k * 2.1), k * 1.3, 0.25 * cos(k * 1.7))
		add_child(m)


func _fly(d: float) -> void:
	if home > 0.0 and is_instance_valid(body):
		velocity = velocity.normalized().slerp((_heart(body) - global_position).normalized(), minf(1.0, home * d)) * speed
	velocity.y -= drop * d
	var from := global_position
	var to := from + velocity * d
	if mark:
		mark.global_position = _floor(at)
		mark.fill = minf(age / float(get_meta("lands", 1.0)), 1.0)
	for w in against(get_tree(), side):
		if w in hit_them:
			continue
		var foot: Vector3 = w.global_position
		var tall_ := height(w)
		var p := Geometry3D.get_closest_points_between_segments(from, to, foot + Vector3(0, 0.25, 0), foot + Vector3(0, maxf(0.3, tall_ - 0.25), 0))
		if p[0].distance_to(p[1]) < wide + (float(w.get("wide")) if "wide" in w else 0.35):
			hit_them.append(w)
			_land(w)
			if not pierce:
				_burst(p[0], w)
				return
	ray.from = from
	ray.to = to + velocity.normalized() * wide * 0.5
	var hit := get_world_3d().direct_space_state.intersect_ray(ray)
	if hit:
		if hit.collider.has_method("take_hit") and hit.collider not in hit_them:
			hit.collider.take_hit(hurts, by if is_instance_valid(by) else from, why, push)
		if stick > 0.0:
			global_position = hit.position - velocity.normalized() * 0.15
			done = true
			life = age + stick
			return
		global_position = hit.position + hit.normal * wide
		if fuse > 0.0:
			velocity = Vector3.ZERO
			drop = 0.0
			fuse -= d
			if fuse > 0.0:
				return
		_burst(global_position, null)
		return
	global_position = to
	if skin and drop > 0.0 and lob:
		skin.rotate_object_local(Vector3.RIGHT, -6.0 * d)
	else:
		_face()


func _land(w: Node3D) -> void:
	var got := strike(w, hurts, by if is_instance_valid(by) and not lob and kind != "wave" else global_position, why, push)
	if got and burns > 0.0 and w.has_method("burn"):
		w.burn(burns)
	if w == _sender and w.has_method("returned"):
		w.returned(by)


func _burst(p: Vector3, first: Node3D) -> void:
	done = true
	life = age
	Marks.burst(get_parent(), p, end, 1.0 + blast * 0.6, colour if orb > 0.0 else null)
	if blast > 0.0:
		Marks.burst(get_parent(), p, "smoke" if kind == "bomb" else "dust", blast)
		for w in against(get_tree(), side) if kind != "bomb" else against(get_tree(), ""):
			if w != first and w not in hit_them and w.global_position.distance_to(p) < blast + 0.3:
				_land(w)


## A blow of the sword against it.
func take_hit(_amount := 1.0, _from = null, _why := "", _push := 0.0) -> bool:
	if not back or done or age < 0.1:
		return false
	turn_back(Yard.me)
	return true


## It flies back to where it came from and now hurts the other side.
func turn_back(who: Node3D) -> void:
	var first := by
	_sender = first
	by = who
	side = camp(who)
	hurts = maxf(hurts, 0.5)
	hit_them = []
	age = 0.0
	body = first if is_instance_valid(first) else null
	at = _heart(body) if body else global_position - velocity
	home = 3.0 if body else 0.0
	drop = 0.0
	lob = false
	fuse = 0.0
	speed = maxf(speed, 12.0) * 1.3
	velocity = (at - global_position).normalized() * speed
	if mark:
		mark.queue_free()
		mark = null
	Marks.burst(get_parent(), global_position, "stars")


func _floor(p: Vector3) -> Vector3:
	ray.from = p + Vector3(0, 1.0, 0)
	ray.to = p - Vector3(0, 12.0, 0)
	var hit := get_world_3d().direct_space_state.intersect_ray(ray)
	return hit.position if hit else p


const ORB := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never, blend_mix;
instance uniform vec4 tint : source_color = vec4(1.0, 0.5, 0.1, 1.0);
void vertex() {
	vec4 v = MODELVIEW_MATRIX * vec4(0.0, 0.0, 0.0, 1.0);
	POSITION = PROJECTION_MATRIX * (v + vec4(VERTEX.xy, 0.0, 0.0));
}
void fragment() {
	vec2 p = (UV - 0.5) * 2.0;
	float r = length(p);
	float a = atan(p.y, p.x);
	float ray = 0.5 + 0.5 * sin(a * 7.0 + TIME * 9.0) * sin(a * 3.0 - TIME * 6.0);
	float ball = smoothstep(0.42, 0.34, r + 0.05 * ray);
	float core = smoothstep(0.3, 0.05, r);
	float halo = pow(max(0.0, 1.0 - r), 2.2) * (0.55 + 0.6 * ray);
	ALBEDO = mix(tint.rgb * 1.15, mix(tint.rgb, vec3(1.0, 1.0, 0.85), 0.85) * 1.35, core);
	ALPHA = clamp(ball + halo, 0.0, 1.0);
}
"""
