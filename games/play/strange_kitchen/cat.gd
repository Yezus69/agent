extends AnimatableBody3D
## The cat of the house. It sleeps, comes when there is food about and wants to be underfoot, begs, jumps on the worktop and pushes
## something over the edge. Who feeds it has peace. Stepping on it hurts the friendship of all.

const UP := Vector3.UP
const FUR := "shader_type spatial; render_mode cull_back; uniform sampler2D tex : source_color, filter_linear_mipmap; uniform vec4 tint : source_color = vec4(1.0); uniform bool has_tex = false; uniform vec3 half; instance uniform float go = 0.0; instance uniform float curl = 0.0; instance uniform float phase = 0.0; void vertex() { vec3 p = VERTEX; float leg = 1.0 - smoothstep(0.0, half.y * 0.95, p.y); float front = p.z < 0.0 ? 1.0 : -1.0; float side = p.x < 0.0 ? 1.0 : -1.0; float s = sin(phase + (front * side > 0.0 ? 0.0 : 3.14159)); p.z += s * go * leg * half.y * 0.5; p.y += max(0.0, cos(phase + (front * side > 0.0 ? 0.0 : 3.14159))) * go * leg * half.y * 0.16; float tail = smoothstep(half.z * 0.55, half.z, p.z) * step(half.y, p.y); p.x += tail * sin(TIME * 2.3) * half.x * 1.1; p.y -= curl * half.y * 0.62 * smoothstep(0.0, half.y * 1.2, p.y) ; VERTEX = p; } void fragment() { vec3 c = tint.rgb; if (has_tex) c *= texture(tex, UV).rgb; ALBEDO = c; ROUGHNESS = 0.92; RIM = 0.25; RIM_TINT = 0.6; }"

var game: Node3D
var model: Node3D
var skins := []
var mode := "sleep"
var clock := 6.0
var goal := Vector3.ZERO
var yaw := 0.0
var pace := 0.0
var steps := 0.0
var hop := {}  # a jump: from, to, t
var fed := false
var wild := 0.3  # how often it makes mischief
var prey: Node3D
var height := 0.3
var label := "the cat"
var hurt_for := 0.0
var lean := 0.0


func setup(game_: Node3D, id: String) -> void:
	game = game_
	name = "Cat"
	collision_layer = 4
	collision_mask = 0
	sync_to_physics = false
	model = Lib.make(id, height)
	add_child(model)
	var c := CollisionShape3D.new()
	var s := BoxShape3D.new()
	s.size = Vector3(0.14, 0.28, 0.4)
	c.shape = s
	c.position.y = 0.15
	add_child(c)
	if DisplayServer.get_name() == "headless":
		return
	var shader := Shader.new()
	shader.code = FUR
	for m in model.find_children("*", "MeshInstance3D", true, false):
		var box: AABB = m.mesh.get_aabb()
		for i in m.mesh.get_surface_count():
			var old = m.get_active_material(i)
			var n := ShaderMaterial.new()
			n.shader = shader
			if old is BaseMaterial3D:
				n.set_shader_parameter("tint", old.albedo_color)
				if old.albedo_texture:
					n.set_shader_parameter("tex", old.albedo_texture)
					n.set_shader_parameter("has_tex", true)
			n.set_shader_parameter("half", box.size * 0.5)
			m.set_surface_override_material(i, n)
		skins.append(m)


func point() -> Vector3:
	return global_position + UP * 0.2


func shoo(from: Vector3) -> void:
	if mode in ["eat", "hop"]:
		return
	var away := global_position - from
	away.y = 0.0
	mode = "flee"
	clock = 2.2
	goal = _free(global_position + away.normalized() * 2.4)
	pace = 2.6
	if global_position.y > 0.5:
		_jump(_free(global_position + away.normalized() * 0.6 + Vector3(0, -global_position.y, 0)))


func feed(at: Vector3) -> void:
	fed = true
	mode = "go eat"
	goal = at
	pace = 1.4


## The robot pushes against it, gently: after a moment it goes away by itself.
func nudged(d: float, robot: Node3D) -> void:
	lean += d
	if lean < 0.3 or mode in ["eat", "hop", "flee"]:
		return
	lean = 0.0
	var away := global_position - robot.global_position
	away.y = 0.0
	mode = "flee"
	clock = 1.6
	goal = _free(global_position + away.normalized().rotated(UP, 1.2 if game.chance.randf() < 0.5 else -1.2) * 1.3)
	pace = 1.7


func stepped_on() -> void:
	mode = "flee"
	clock = 3.0
	hurt_for = 1.0
	goal = _free(global_position + Vector3(game.chance.randf_range(-2, 2), 0, game.chance.randf_range(-2, 2)))
	pace = 3.0


func _free(p: Vector3) -> Vector3:
	for k in 12:
		var q := p + (Vector3(game.chance.randf_range(-1, 1), 0, game.chance.randf_range(-1, 1)) * 0.12 * k)
		if game.house.on_map(q):
			return Vector3(q.x, 0.0, q.z)
	return game.home.cat_at


func _jump(to: Vector3) -> void:
	hop = {"from": global_position, "to": to, "t": 0.0, "then": mode}
	mode = "hop"


func step(d: float, robot: Node3D) -> void:
	clock -= d
	hurt_for = maxf(0.0, hurt_for - d)
	lean = maxf(0.0, lean - 0.3 * d)
	var r_: Vector3 = robot.global_position - global_position
	r_.y = 0.0
	var smell: bool = game.smells() and game.house.inside("kitchen", robot.global_position)
	match mode:
		"hop":
			hop.t += d / 0.45
			var t: float = minf(hop.t, 1.0)
			global_position = hop.from.lerp(hop.to, t) + UP * (0.35 * 4.0 * t * (1.0 - t))
			var f: Vector3 = hop.to - hop.from
			yaw = lerp_angle(yaw, atan2(-f.x, -f.z), 0.2)
			if t >= 1.0:
				mode = hop.then
		"sleep":
			pace = 0.0
			if clock <= 0.0 and (smell or game.chance.randf() < 0.3 * d):
				mode = "follow"
				clock = 14.0
		"follow":
			var ahead: Vector3 = robot.global_position + robot.ahead() * 0.62 + robot.velocity * 0.35
			goal = Vector3(ahead.x, 0, ahead.z)
			pace = 1.55 + 0.7 * wild
			if (goal - global_position).length() < 0.12:
				pace = 0.0
			if not game.house.on_map(goal):
				pace = 0.0
			if clock <= 0.0:
				if game.chance.randf() < wild and _find_prey():
					mode = "stalk"
					clock = 9.0
				else:
					mode = "sit"
					clock = game.chance.randf_range(4.0, 12.0) * (1.4 - wild)
		"sit":
			pace = 0.0
			yaw = lerp_angle(yaw, atan2(-r_.x, -r_.z), 1.0 - exp(-4.0 * d))
			if clock <= 0.0:
				mode = "follow" if smell else "home"
				clock = 12.0
		"home":
			goal = game.home.cat_at
			pace = 1.0
			if global_position.distance_to(goal) < 0.2:
				mode = "sleep"
				clock = game.chance.randf_range(8.0, 20.0)
		"stalk":  # under the worktop, then up, then one push of the paw
			if not is_instance_valid(prey) or prey.hand != "" or prey.home or clock <= 0.0:
				mode = "sit"
				clock = 3.0
			else:
				goal = _below(prey)
				pace = 1.6
				if Vector2(goal.x - global_position.x, goal.z - global_position.z).length() < 0.2:
					_jump(prey.global_position + (global_position - prey.global_position) * Vector3(0.0, 0, 0.0) + _along(prey) * 0.3)
					hop.then = "push"
					clock = 1.6 + 1.6 * (1.0 - wild)
		"push":
			pace = 0.0
			if is_instance_valid(prey) and prey.hand == "" and prey.place == null:
				var f: Vector3 = prey.global_position - global_position
				yaw = lerp_angle(yaw, atan2(-f.x, -f.z), 1.0 - exp(-6.0 * d))
				if clock <= 0.0:
					prey.loose()
					prey.collision_mask = 1 | 8 | 32
					var out: Vector3 = _out(prey)
					prey.linear_velocity = out * 1.25 + UP * 0.2
					game.tell("The cat pushed the %s off!" % prey.label)
					prey = null
					clock = 1.0
			elif clock <= 0.0:
				mode = "sit"
				_jump(_free(global_position + Vector3(0, -global_position.y, 0) + (robot.global_position - global_position).normalized() * 0.7))
				hop.then = "home"
		"flee":
			if clock <= 0.0 or (goal - global_position).length() < 0.2:
				mode = "sit"
				clock = 5.0
				pace = 0.0
		"go eat":
			if Vector2(goal.x - global_position.x, goal.z - global_position.z).length() < 0.34:
				mode = "eat"
				pace = 0.0
		"eat":
			pace = 0.0
	if pace > 0.05 and mode != "hop":
		var to := goal - global_position
		to.y = 0.0
		if to.length() > 0.06:
			var dir := to.normalized()
			var next := global_position + dir * minf(pace * d, to.length())
			if not game.house.on_map(next) and game.house.on_map(global_position):
				var side := dir.cross(UP)
				for s: float in [1.0, -1.0]:
					var q := global_position + (dir * 0.2 + side * s).normalized() * pace * d
					if game.house.on_map(q):
						next = q
						break
			var v := next - global_position
			global_position = Vector3(next.x, move_toward(global_position.y, 0.0, 3.0 * d), next.z)
			if v.length() > 0.0005:
				yaw = lerp_angle(yaw, atan2(-v.x, -v.z), 1.0 - exp(-9.0 * d))
			steps += pace * d
	rotation.y = yaw
	for m in skins:
		m.set_instance_shader_parameter("go", clampf(pace * 0.8, 0.0, 1.0) if mode != "sleep" else 0.0)
		m.set_instance_shader_parameter("phase", steps * 17.0)
		m.set_instance_shader_parameter("curl", 1.0 if mode == "sleep" else (0.35 if mode == "eat" else 0.0))


func _find_prey() -> bool:
	var best: Node3D = null
	var near := 3.4
	for t in game.things:
		if t.hand == "" and t.home == null and t.place == null and t.visible and t.kind in ["cup", "salt", "bowl", "plate", "odd", "whisk", "spatula", "eggs"] and t.global_position.y > 0.8 and t.global_position.y < 1.0 and not t.holds_food() and t.size.y < 0.32 and _on_top(t):
			if t.dear and game.calm:
				continue
			var l: float = t.global_position.distance_to(global_position)
			if l < near:
				near = l
				best = t
	prey = best
	return best != null


func _on_top(t: Node3D) -> bool:
	return game.kitchen.tops.any(func(p): return p.at.distance_to(t.global_position) < 0.5)


func _top(t: Node3D) -> Dictionary:
	var best := {}
	var l := 9.0
	for p in game.kitchen.tops:
		var q: float = p.at.distance_to(t.global_position)
		if q < l:
			l = q
			best = p
	return best


func _out(t: Node3D) -> Vector3:
	return Basis(UP, _top(t).get("yaw", 0.0)) * Vector3(0, 0, 1)


func _along(t: Node3D) -> Vector3:
	return Basis(UP, _top(t).get("yaw", 0.0)) * Vector3(1, 0, 0) - _out(t) * 0.3


func _below(t: Node3D) -> Vector3:
	var p: Vector3 = t.global_position + _out(t) * 0.75
	return Vector3(p.x, 0, p.z)
