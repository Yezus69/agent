extends Node3D
## The Final Sanctum Arena & The Strong One: a 3-phase boss behind the last door who must be grabbed (X) and thrown (B) THREE times!

const Place := preload("res://kit/place.gd")
const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const Hub := preload("res://play/nine_doors/hub.gd")

signal throw_landed(throws_done: int, total_throws: int)
signal crown_claimed

var origin := Vector3.ZERO
var boss_def := {}
var hub_def := {}
var lex := {}
var hard := 0.5
var start_pos := Vector3.ZERO
var start_yaw := 0.0

var throws_left := 3
var total_throws := 3
var boss_node: Node3D
var boss_visual: Node3D
var boss_pos := Vector3.ZERO
var boss_vel := Vector3.ZERO
var boss_face := 0.0
var boss_mode := "intro"  # intro, stalk, wind_slam, wind_charge, charge, dizzy, held, thrown, recover, dead
var boss_t := 0.0
var boss_phase := 1
var dizzy_stars: Node3D
var warn_ring: Node3D
var wave_ring: Node3D
var wave_pos := Vector3.ZERO
var wave_r := 0.0
var wave_hit := false
var pylons := []  # [{pos, node, intact, glow}]
var crown_star: Node3D
var crown_local := Vector3(0, 0.6, 0)
var arena_gears := []
var active_fight := false
var _hud: Node
var _seen := DisplayServer.get_name() != "headless"
var _attack_idx := 0
var _combo_left := 1


func build(arena_origin: Vector3, r: RandomNumberGenerator, b_def: Dictionary, h_def: Dictionary, style_lib: String, lexicon: Dictionary, diff: float) -> void:
	origin = arena_origin
	position = arena_origin
	boss_def = b_def
	hub_def = h_def
	lex = lexicon
	hard = diff
	name = "FinalSanctumArena"

	var place := Place.new()
	add_child(place)
	place.start(r, {"style": style_lib})

	var rad := r.randf_range(14.0, 15.6)
	# Seed-varied Crown Shrine spot so every layout has a distinct climax geometry & win position!
	var crown_ang := r.randf_range(-0.85, 0.85) + PI
	crown_local = Vector3(sin(crown_ang) * r.randf_range(2.5, 6.5), 0.75, cos(crown_ang) * r.randf_range(2.5, 6.5))

	# Grand circular floating Sanctum Arena dressed uniquely to match the Hub Hall!
	place.turned(Vector3(0, -1.2, 0), [[rad + 0.8, 0.0], [rad + 0.8, 1.2]], hub_def.floor, 20)
	place.turned(Vector3(0, -2.8, 0), [[rad * 0.72, 0.0], [rad + 0.4, 1.6]], hub_def.wall, 16)
	place.turned(Vector3(0, 0.0, 0), [[4.2, 0.0], [4.0, 0.14]], hub_def.trim, 16)
	if _seen:
		var rm := Make.new()
		rm.color = hub_def.accent
		rm.ring("gold", Vector3(0, 0.04, 0), rad - 0.5, 0.12, 32)
		rm.ring("gold", Vector3(0, 0.04, 0), 4.3, 0.10, 24)
		add_child(rm.node())
		# Bespoke surround vista matching the Hub architecture!
		if hub_def.id == "volcano":
			var lm := ShaderMaterial.new()
			lm.shader = preload("res://kit/place_lava.gdshader")
			lm.set_shader_parameter("flow", Vector2(0.05, 0.03))
			var pm := PlaneMesh.new()
			pm.size = Vector2(180.0, 180.0)
			var lmi := MeshInstance3D.new()
			lmi.mesh = pm
			lmi.material_override = lm
			lmi.position.y = -4.2
			add_child(lmi)
		elif hub_def.id == "ship":
			var wm := ShaderMaterial.new()
			wm.shader = preload("res://kit/place_water.gdshader")
			wm.set_shader_parameter("flow", Vector2(0.14, 0.07))
			var pm := PlaneMesh.new()
			pm.size = Vector2(200.0, 200.0)
			var wmi := MeshInstance3D.new()
			wmi.mesh = pm
			wmi.material_override = wm
			wmi.position.y = -3.8
			add_child(wmi)
		elif hub_def.id == "clockwork":
			var bg := Lib.make("gear/simple_gear_48c52f2e", 9.0)
			if bg:
				bg.position = Vector3(0, -0.35, 0)
				bg.rotation.x = PI * 0.5
				add_child(bg)
				arena_gears.append([bg, 0.25])
		elif hub_def.id == "station":
			var om := Make.new()
			om.color = Color("48e2ff")
			om.ring("glow", Transform3D(Basis(Vector3.RIGHT, 0.25), Vector3(0, 8.5, -2.0)), rad + 2.5, 0.18, 32)
			add_child(om.node())

	# 3 Glowing Rune Pylons positioned evenly around the rim (throw the boss into them or over the rim!)
	var p_twist := r.randf_range(-0.25, 0.25)
	for k in 3:
		var a := p_twist + PI * 0.33 + TAU * k / 3.0
		var p_loc := Vector3(sin(a) * (rad - 1.4), 0.0, cos(a) * (rad - 1.4))
		var pnode := _make_pylon(p_loc)
		pylons.append({"pos": origin + p_loc, "local": p_loc, "node": pnode, "intact": true})
		place.spot("boss_pylon_%d" % k, p_loc * 0.82 + Vector3(0, 0.15, 0), 2.2)

	# Perimeter healing hearts & lightweight loose crates that scatter dynamically during the boss showdown!
	for k in 2:
		var a := PI * 0.5 + k * PI
		Items.heart(self, Vector3(sin(a) * (rad - 3.0), 0.15, cos(a) * (rad - 3.0)), {"heals": 0.45})
	for k in 4:
		var a := PI * 0.25 + k * PI * 0.5
		var rb := Hub.make_loose_body("barrel" if k % 2 == 0 else "crate", r, 6.0)
		rb.position = Vector3(sin(a) * 6.5, 0.1, cos(a) * 6.5)
		add_child(rb)

	# Dramatic torchlight pillars outside rim + overhead fight lighting so boss silhouettes shine!
	for k in 6:
		var a := TAU * k / 6.0
		var op := Vector3(sin(a) * (rad + 4.8), -2.5, cos(a) * (rad + 4.8))
		place.pillar(op, 11.5, 1.45, hub_def.pillar, 8)
		Look.lamp("fire", self, op + Vector3(0, 11.7, 0), {"power": 2.8, "reach": 20.0})
		if hub_def.id == "castle":
			place.prop("dungeon_remastered/banner_red" if k % 2 == 0 else "dungeon_remastered/banner_blue", op + Vector3(-sin(a) * 1.1, 4.2, -cos(a) * 1.1), atan2(-sin(a), -cos(a)), 3.2, "none")
	Look.lamp("glow", self, Vector3(0, 9.5, 0), {"color": Color("fff0d4"), "power": 3.2, "reach": 32.0})

	start_pos = origin + Vector3(0, 0.15, rad - 3.2)
	start_yaw = 0.0
	place.spot("boss_start", Vector3(0, 0.15, rad - 3.2), 2.0)
	place.spot("boss_center", Vector3(0, 0.15, 0), 2.8)
	place.road("boss_start", "boss_center", "walk")
	for k in 3:
		place.road("boss_center", "boss_pylon_%d" % k, "walk")
		place.road("boss_pylon_%d" % k, "boss_pylon_%d" % ((k + 1) % 3), "walk")

	_build_boss_body()
	place.done(false)
	for k in place.spots:
		Yard.spot(k, origin + place.spots[k].at, place.spots[k].radius)
	for e in place.roads:
		Yard.road(e.a, e.b, e.how, e.open, e.both)


func _make_pylon(at: Vector3) -> Node3D:
	var n := Node3D.new()
	n.position = at
	add_child(n)
	if _seen:
		var m := Make.new()
		m.color = Color("3a3846")
		m.box("stone", Vector3(0, 0.9, 0), Vector3(1.5, 1.8, 1.5), 0.08)
		m.color = Color("ff4828")
		m.ball("glow", Vector3(0, 2.2, 0), 0.55)
		m.ring("gold", Vector3(0, 1.85, 0), 0.72, 0.07, 16)
		n.add_child(m.node())
		Look.lamp("glow", n, Vector3(0, 2.2, 0), {"color": Color("ff5828"), "power": 2.0, "reach": 8.0})
	return n


func _build_boss_body() -> void:
	boss_node = Node3D.new()
	boss_node.name = "TheStrongOne"
	boss_pos = origin + Vector3(0, 0.0, -3.5)
	boss_node.position = Vector3(0, 0.0, -3.5)
	add_child(boss_node)

	boss_visual = Lib.make(boss_def.model, boss_def.tall)
	if boss_visual == null:
		var m := Make.new()
		m.color = boss_def.tint
		m.box("stone", Vector3(0, boss_def.tall * 0.5, 0), Vector3(1.8, boss_def.tall, 1.5), 0.15)
		boss_visual = m.node()
	boss_node.add_child(boss_visual)

	# Visual dizzy crown & attack warning ring
	if _seen:
		dizzy_stars = Node3D.new()
		dizzy_stars.position.y = boss_def.tall + 0.45
		var dm := Make.new()
		dm.color = Color("ffe040")
		for k in 3:
			var a := TAU * k / 3.0
			dm.cut("gold", Vector3(sin(a) * 0.85, 0, cos(a) * 0.85), Make.star(0.24, 0.5), 0.08, 0.02)
		dizzy_stars.add_child(dm.node())
		dizzy_stars.visible = false
		boss_node.add_child(dizzy_stars)

		warn_ring = Look.ring(boss_node, Color("ff5820"), 3.2)
		warn_ring.visible = false
		wave_ring = Look.ring(self, Color("ff8030"), 1.0)
		wave_ring.visible = false

	Yard.thing(boss_node, boss_def.name, {"hurts": true, "use": true, "size": Vector3(2.2, boss_def.tall, 2.2)})


func begin_fight(hud: Node) -> void:
	_hud = hud
	active_fight = true
	if boss_mode == "intro":
		boss_mode = "stalk"
		boss_t = 0.0
		_combo_left = 1
	if _hud:
		_hud.boss(boss_def.name, float(throws_left) / float(total_throws))


func stop_fight() -> void:
	active_fight = false
	if _hud:
		_hud.boss("")


func reset_on_player_death() -> void:
	if boss_mode == "dead":
		return
	if boss_mode == "held":
		boss_mode = "stalk"
	boss_pos = origin + Vector3(0, 0.0, -3.5)
	boss_vel = Vector3.ZERO
	boss_t = 0.0
	_combo_left = boss_phase
	if is_instance_valid(boss_node):
		boss_node.global_position = boss_pos


func _physics_process(d: float) -> void:
	for g in arena_gears:
		if is_instance_valid(g[0]):
			g[0].rotation.z += g[1] * d
	if not active_fight or boss_mode == "dead" or not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	boss_t += d

	# Expanding shockwave ring hazard (jump over it! 100% deterministic in drawn & headless!)
	if wave_r > 0.0:
		wave_r += d * lerpf(6.5, 9.5, hard)
		if is_instance_valid(wave_ring):
			wave_ring.visible = true
			wave_ring.scale = Vector3.ONE * wave_r * 2.0
		var dist_h := Vector2(hero.global_position.x - wave_pos.x, hero.global_position.z - wave_pos.z).length()
		if not wave_hit and absf(dist_h - wave_r) < 0.85 and hero.global_position.y < origin.y + 0.95:
			wave_hit = true
			hero.take_hit(lerpf(0.16, 0.28, hard), boss_node, "shockwave of " + boss_def.name, 7.0)
		if wave_r > 13.5:
			wave_r = 0.0
			if is_instance_valid(wave_ring):
				wave_ring.visible = false

	var to_hero := hero.global_position - boss_pos
	var flat_hero := Vector3(to_hero.x, 0, to_hero.z)
	var d_hero := flat_hero.length()

	if is_instance_valid(dizzy_stars):
		dizzy_stars.visible = boss_mode == "dizzy"
		if dizzy_stars.visible:
			dizzy_stars.rotation.y += 4.5 * d

	match boss_mode:
		"stalk":
			if is_instance_valid(warn_ring):
				warn_ring.visible = false
			var spd := lerpf(2.6, 4.0, hard) + (boss_phase - 1) * 0.6
			if d_hero > 2.2:
				var dir := flat_hero.normalized()
				boss_pos += dir * spd * d
				boss_face = rotate_toward(boss_face, atan2(-dir.x, -dir.z), 3.8 * d)
				Lib.play(boss_visual, "run", 0.15, spd / 2.6)
			else:
				Lib.play(boss_visual, "idle")
			_clamp_to_arena()
			# Skillful aerial stomp on the boss's head stuns it early!
			if _check_player_stomp(hero):
				return
			var wait_attack := maxf(0.75, lerpf(1.9, 1.15, hard) - (boss_phase - 1) * 0.22)
			if boss_t > wait_attack and d_hero < 13.5:
				_attack_idx += 1
				if _attack_idx % 2 == 0 or d_hero > 5.8:
					boss_mode = "wind_charge"
				else:
					boss_mode = "wind_slam"
				boss_t = 0.0

		"wind_slam":
			var wind := lerpf(1.05, 0.72, hard)
			if d_hero > 0.2:
				boss_face = rotate_toward(boss_face, atan2(-flat_hero.x, -flat_hero.z), 3.4 * d)
			if is_instance_valid(warn_ring):
				warn_ring.visible = true
			Lib.play(boss_visual, "heavy", 0.12, 0.7)
			if boss_t >= wind:
				if is_instance_valid(warn_ring):
					warn_ring.visible = false
				Look.burst("explosion", boss_pos + Vector3(0, 0.4, 0), {"size": 1.2, "color": Color("ff9040")})
				Look.shake(0.30, 0.3)
				if d_hero < 3.4 and hero.global_position.y < origin.y + 1.4:
					hero.take_hit(lerpf(0.18, 0.30, hard), boss_node, "slammed by " + boss_def.name, 8.5)
				# Launch shockwave ring to jump over!
				wave_pos = boss_pos
				if is_instance_valid(wave_ring):
					wave_ring.global_position = wave_pos + Vector3(0, 0.08, 0)
				wave_r = 1.4
				wave_hit = false
				Yard.did("dodge a strike")
				_combo_left -= 1
				if _combo_left <= 0:
					boss_mode = "dizzy"
					boss_t = 0.0
				else:
					boss_mode = "stalk"
					boss_t = 0.35

		"wind_charge":
			var wind := lerpf(0.95, 0.65, hard)
			if boss_t < wind * 0.65 and d_hero > 0.2:
				boss_face = rotate_toward(boss_face, atan2(-flat_hero.x, -flat_hero.z), 5.0 * d)
			if is_instance_valid(warn_ring):
				warn_ring.visible = true
			Lib.play(boss_visual, "attack2", 0.12, 0.6)
			if boss_t >= wind:
				if is_instance_valid(warn_ring):
					warn_ring.visible = false
				boss_vel = Vector3(-sin(boss_face), 0, -cos(boss_face)) * (lerpf(10.0, 13.5, hard) + (boss_phase - 1) * 1.2)
				boss_mode = "charge"
				boss_t = 0.0

		"charge":
			boss_pos += boss_vel * d
			Lib.play(boss_visual, "run", 0.1, 2.2)
			if d_hero < 1.85 and hero.global_position.y < origin.y + 2.0:
				hero.take_hit(lerpf(0.20, 0.32, hard), boss_node, "charged by " + boss_def.name, 9.5)
				boss_mode = "recover"
				boss_t = 0.0
			var r_center := Vector2(boss_pos.x - origin.x, boss_pos.z - origin.z).length()
			if r_center >= 12.2 or boss_t > 1.55:
				_clamp_to_arena()
				Look.burst("dust", boss_pos + Vector3(0, 1.0, 0), {"size": 1.3})
				Look.shake(0.25, 0.25)
				boss_vel = Vector3.ZERO
				_combo_left -= 1
				if _combo_left <= 0:
					boss_mode = "dizzy"
					boss_t = 0.0
					Yard.did("stun")
				else:
					boss_mode = "stalk"
					boss_t = 0.35

		"dizzy":
			Lib.play(boss_visual, "hit", 0.2, 0.6)
			var dizzy_len := lerpf(5.8, 4.0, hard)
			# Player presses X (use) within 3.2m to GRAB the boss!
			if d_hero < 3.2 and Input.is_action_just_pressed("x"):
				_grab_boss(hero)
				return
			if boss_t > dizzy_len:
				_combo_left = boss_phase
				boss_mode = "stalk"
				boss_t = 0.0

		"held":
			# Hero hoists/swings the Strong One! Hold forward/turn and press B (or X) to HURL!
			var h_fwd := Vector3(-sin(hero.face), 0, -cos(hero.face))
			boss_pos = hero.global_position + h_fwd * 1.35 + Vector3(0, hero.tall * 0.55, 0)
			boss_face = hero.face
			Lib.play(boss_visual, "fall", 0.12, 1.3)
			if boss_t > 0.25 and (Input.is_action_just_pressed("b") or Input.is_action_just_pressed("zr") or (boss_t > 0.45 and Input.is_action_just_pressed("x"))):
				_hurl_boss(hero)
				return
			if boss_t > 5.0:
				# Boss wriggles free if held too long
				boss_pos.y = origin.y
				boss_mode = "stalk"
				boss_t = 0.0

		"thrown":
			boss_vel.y -= 22.0 * d
			boss_pos += boss_vel * d
			boss_face += 9.0 * d
			Lib.play(boss_visual, "fall", 0.1, 1.8)
			# Check impact with any intact Rune Pylon OR flying past the arena rim!
			var hit_pylon: Dictionary = {}
			for py in pylons:
				if py.intact and Vector2(boss_pos.x - py.pos.x, boss_pos.z - py.pos.z).length() < 3.4:
					hit_pylon = py
					break
			var out_rim := Vector2(boss_pos.x - origin.x, boss_pos.z - origin.z).length() > 13.6
			if not hit_pylon.is_empty() or out_rim:
				_register_boss_throw(hit_pylon)
				return
			if boss_pos.y <= origin.y:
				boss_pos.y = origin.y
				# If landed near a pylon or edge still reward clean throw if near edge > 10.5m, else bounce to recover
				if Vector2(boss_pos.x - origin.x, boss_pos.z - origin.z).length() > 10.2:
					_register_boss_throw({})
				else:
					Look.burst("dust", boss_pos + Vector3(0, 0.5, 0), {"size": 1.2})
					boss_vel = Vector3.ZERO
					boss_mode = "dizzy"
					boss_t = 1.5

		"recover":
			Lib.play(boss_visual, "cheer", 0.15, 1.1)
			if boss_t > 1.85:
				_combo_left = boss_phase
				boss_mode = "stalk"
				boss_t = 0.0

	if is_instance_valid(boss_node):
		boss_node.global_position = boss_pos
		boss_node.rotation.y = boss_face


func _check_player_stomp(hero: Node3D) -> bool:
	var flat_d := Vector2(hero.global_position.x - boss_pos.x, hero.global_position.z - boss_pos.z).length()
	if flat_d < 1.65 and hero.global_position.y > boss_pos.y + boss_def.tall * 0.62 and hero.velocity.y < -1.0:
		hero.velocity.y = 10.5
		Look.blink(boss_visual, Color.WHITE, 0.2)
		Look.burst("hit", boss_pos + Vector3(0, boss_def.tall, 0), {"size": 1.2})
		boss_mode = "dizzy"
		boss_t = 0.0
		Yard.did("stomp")
		Yard.did("stun")
		return true
	return false


func _try_back_grab(hero: Node3D) -> bool:
	var to_h := hero.global_position - boss_pos
	var flat_d := Vector2(to_h.x, to_h.z).length()
	if flat_d < 2.6 and Input.is_action_just_pressed("x"):
		var b_fwd := Vector3(-sin(boss_face), 0, -cos(boss_face))
		if Vector3(to_h.x, 0, to_h.z).normalized().dot(b_fwd) < -0.15:
			_grab_boss(hero)
			return true
	return false


func _grab_boss(hero: Node3D) -> void:
	boss_mode = "held"
	boss_t = 0.0
	Look.burst("sparks", boss_pos + Vector3(0, 1.4, 0), {"size": 1.0, "color": Color("ffe060")})
	Yard.did("carry")
	if _hud:
		_hud.say("Aim at a pylon & press B to %s!" % lex.boss_verb.to_lower())


func _hurl_boss(hero: Node3D) -> void:
	var dir := Vector3(-sin(hero.face), 0, -cos(hero.face))
	# Slight aim assist toward an intact pylon if player is roughly facing it
	var best_p := _nearest_pylon(hero.global_position)
	if not best_p.is_empty():
		var to_p := Vector3(best_p.pos.x - boss_pos.x, 0, best_p.pos.z - boss_pos.z)
		if to_p.length() > 0.5 and to_p.normalized().dot(dir) > 0.45:
			dir = dir.lerp(to_p.normalized(), 0.55).normalized()
	boss_vel = dir * 18.5 + Vector3(0, 6.2, 0)
	boss_mode = "thrown"
	boss_t = 0.0
	Look.burst("sparks", boss_pos + Vector3(0, 1.0, 0), {"size": 1.2})
	Yard.did("throw")


func _register_boss_throw(hit_pylon: Dictionary) -> void:
	throws_left -= 1
	var done_n := total_throws - throws_left
	if not hit_pylon.is_empty():
		hit_pylon.intact = false
		if is_instance_valid(hit_pylon.node):
			hit_pylon.node.visible = false
	Look.burst("explosion", boss_pos + Vector3(0, 1.2, 0), {"size": 2.0, "color": Color("ff9030")})
	Look.shake(0.45, 0.45)
	Look.blink(boss_visual, Color("ff5030"), 0.35)
	Yard.did("throw at")
	Yard.did("boss phase")
	throw_landed.emit(done_n, total_throws)
	if _hud:
		_hud.boss(boss_def.name, float(throws_left) / float(total_throws))
		_hud.pop("%d / %d THROWS!" % [done_n, total_throws], boss_pos + Vector3(0, 2.5, 0), Color("ffe050"))

	if throws_left <= 0:
		boss_mode = "dead"
		active_fight = false
		if is_instance_valid(boss_node):
			boss_node.visible = false
			Yard.forget(boss_node)
		if is_instance_valid(wave_ring):
			wave_ring.visible = false
		if _hud:
			_hud.boss("")
			_hud.say("Victory! Claim the %s!" % lex.crown, "star")
		Yard.did("down a foe")
		_spawn_crown_star()
	else:
		boss_phase += 1
		_combo_left = boss_phase
		# Boss leaps furiously back to center for next phase with a dramatic rage shockwave!
		boss_pos = origin + Vector3(0, 0.0, -2.0)
		boss_vel = Vector3.ZERO
		boss_mode = "recover"
		boss_t = 0.0
		wave_pos = boss_pos
		wave_r = 1.6
		wave_hit = false
		if is_instance_valid(wave_ring):
			wave_ring.global_position = wave_pos + Vector3(0, 0.08, 0)


func _spawn_crown_star() -> void:
	var at := crown_local
	crown_star = Items.star(self, at, {"name": lex.crown, "tall": 1.25, "shine": false, "then": func(_by):
		Look.burst("confetti", origin + at + Vector3(0, 1.2, 0), {"size": 2.0})
		crown_claimed.emit()})
	Look.ring(crown_star, Color("ffe050"), 1.2)
	Look.beacon(crown_star, Color("ffe050"), 15.0, 1.15)


func _nearest_pylon(from_p: Vector3) -> Dictionary:
	var best := {}
	var best_d := 1e9
	for py in pylons:
		if py.intact:
			var dd := from_p.distance_to(py.pos)
			if dd < best_d:
				best_d = dd
				best = py
	return best


func _clamp_to_arena() -> void:
	var off := Vector2(boss_pos.x - origin.x, boss_pos.z - origin.z)
	if off.length() > 12.6:
		off = off.normalized() * 12.6
		boss_pos.x = origin.x + off.x
		boss_pos.z = origin.z + off.y
	boss_pos.y = origin.y


func want() -> Dictionary:
	if is_instance_valid(crown_star) and not crown_star.done:
		return {"what": "claim " + lex.crown, "verb": "take", "at": crown_star, "radius": 0.6}
	if boss_mode == "dead":
		return {}
	var hero := Yard.me
	if boss_mode == "held":
		var py := _nearest_pylon(hero.global_position)
		var target_pos: Vector3 = py.pos if not py.is_empty() else origin + Vector3(0, 0.2, -13.5)
		var w := {
			"what": "throw " + boss_def.name,
			"verb": "throw",
			"at": target_pos,
			"radius": 2.8,
			"far": func(): return hero.global_position.distance_to(target_pos) + 16.0 * float(throws_left),
		}
		if hero.global_position.distance_to(target_pos) < 8.5:
			w["press"] = "b"
		return w
	if boss_mode == "dizzy":
		var w := {
			"what": "grab " + boss_def.name,
			"verb": "grab",
			"at": boss_pos,
			"radius": 2.2,
			"far": func(): return hero.global_position.distance_to(boss_pos) + 16.0 * float(throws_left) + 9.0,
		}
		if hero.global_position.distance_to(boss_pos) < 3.0:
			w["press"] = "x"
		return w
	if boss_mode in ["wind_slam", "wind_charge", "charge"]:
		var away := hero.global_position - boss_pos
		away.y = 0.0
		var side_v := away.normalized().rotated(Vector3.UP, PI * 0.45) if away.length() > 0.2 else Vector3.RIGHT
		var dodge := boss_pos + side_v * 5.8
		var off := Vector2(dodge.x - origin.x, dodge.z - origin.z)
		if off.length() > 11.0:
			off = off.normalized() * 11.0
			dodge = Vector3(origin.x + off.x, origin.y + 0.15, origin.z + off.y)
		return {
			"what": "dodge " + boss_def.name,
			"verb": "dodge",
			"at": dodge,
			"radius": 1.4,
			"far": func(): return hero.global_position.distance_to(dodge) + 16.0 * float(throws_left) + 11.5,
		}
	# Stalk / recover: bait & circle safely at medium distance until the boss finishes its flurry & gets dizzy!
	var away_s := hero.global_position - boss_pos
	away_s.y = 0.0
	var strafe := away_s.normalized().rotated(Vector3.UP, 0.55) if away_s.length() > 0.3 else Vector3.BACK
	var bait_pos := boss_pos + strafe * 5.2
	var off_b := Vector2(bait_pos.x - origin.x, bait_pos.z - origin.z)
	if off_b.length() > 11.2:
		off_b = off_b.normalized() * 11.2
		bait_pos = Vector3(origin.x + off_b.x, origin.y + 0.15, origin.z + off_b.y)
	return {
		"what": "bait " + boss_def.name,
		"verb": "dodge",
		"at": bait_pos,
		"radius": 1.6,
		"far": func(): return hero.global_position.distance_to(bait_pos) + 16.0 * float(throws_left) + 13.0 + float(_combo_left) * 2.0,
	}
