extends Node
## All 12 iconic Deeds for Nine Doors worlds: Summit, Sleeper, Race, Eight Red, Slide, Lost Little One, Waterfall, Cannon Island, Raise Water, Clock, Pound Posts, Tiptoe.

const Items := preload("res://kit/items.gd")
const Look := preload("res://kit/look.gd")
const Make := preload("res://kit/items_make.gd")
const Rival := preload("res://kit/rival.gd")
const Catalog := preload("res://play/nine_doors/catalog.gd")

signal star_collected(world_idx: int)
signal milestone_message(text: String)

var world: Node3D
var deed_id := ""
var deed_def := {}
var lex := {}
var hard := 0.5
var world_idx := 0
var star_node: Node3D
var star_spawned := false
var star_taken := false
var _seen := DisplayServer.get_name() != "headless"
var _t := 0.0
var _hud: Node

# State fields used across the 12 deeds
var _red_nodes := []
var _red_target_i := -1
var _red_got := 0

var _sleeper_node: Node3D
var _sleeper_vis: Node3D
var _sleeper_pos := Vector3.ZERO
var _sleeper_vel := Vector3.ZERO
var _sleeper_face := 0.0
var _sleeper_mode := "sleep"  # sleep, stalk, wind, dizzy, held, thrown, dead
var _sleeper_t := 0.0
var _sleeper_throws := 1
var _sleeper_dizzy_vis: Node3D
var _sleeper_warn: Node3D
var _sleeper_zzz: Label3D

var _racer: Node3D
var _race_state := "idle"  # idle, running, won, lost
var _race_wp := 1
var _race_rival_wp := 1
var _race_rival_pos := Vector3.ZERO
var _race_start_prompt: Node3D

var _slide_done := false
var _slide_rings := []

var _mother_node: Node3D
var _baby_body: RigidBody3D
var _baby_delivered := false

var _grotto_opened := false
var _grotto_chest: Node3D

var _cannon_chest: Node3D
var _powder_body: RigidBody3D
var _cannon_node: Node3D
var _cannon_loaded := false
var _cannon_fired := false
var _cannon_lbl: Label3D

var _cog_body: RigidBody3D
var _pump_node: Node3D
var _pump_mended := false
var _water_rising := false
var _water_raised := false
var _water_t := 0.0
var _pump_lbl: Label3D

var _clock_active := false
var _clock_left := 0.0
var _clock_max := 28.0
var _clock_switch: Node3D

var _posts := []  # [{node, stem, pos, pounded, ring}]
var _posts_left := 0
var _vault_cage: Node3D
var _was_pounding := false

var _keeper_node: Node3D
var _keeper_vis: Node3D
var _keeper_pos := Vector3.ZERO
var _keeper_face := 0.0
var _keeper_wp := 0
var _keeper_state := "walk"  # walk, look, alert, done
var _keeper_t := 0.0
var _keeper_alert_lbl: Label3D
var _vault_door: Node3D
var _vault_open := false


func setup(w: Node3D, idx: int, d_def: Dictionary, r: RandomNumberGenerator, lexicon: Dictionary, diff: float, hud: Node) -> void:
	world = w
	world_idx = idx
	deed_def = d_def
	deed_id = d_def.id
	lex = lexicon
	hard = diff
	_hud = hud
	name = "Deed_%s" % deed_id
	world.add_child(self)

	match deed_id:
		"summit":
			_init_summit()
		"sleeper":
			_init_sleeper(r)
		"race":
			_init_race(r)
		"eight_red":
			_init_eight_red()
		"slide":
			_init_slide()
		"lost_one":
			_init_lost_one(r)
		"waterfall":
			_init_waterfall()
		"cannon":
			_init_cannon(r)
		"raise_water":
			_init_raise_water()
		"clock":
			_init_clock()
		"posts":
			_init_posts()
		"tiptoe":
			_init_tiptoe(r)


func _spawn_star(global_at: Vector3) -> void:
	if star_spawned:
		return
	star_spawned = true
	var loc: Vector3 = global_at - world.origin
	star_node = Items.star(world, loc, {"name": lex.star, "tall": 1.05, "shine": false, "then": func(_by):
		if star_taken:
			return
		star_taken = true
		Look.burst("confetti", global_at + Vector3(0, 1.0, 0), {"size": 1.6})
		Look.burst("shine", global_at + Vector3(0, 0.8, 0), {"size": 1.4})
		star_collected.emit(world_idx)})
	Look.ring(star_node, Color("ffe45c"), 0.85)
	Look.beacon(star_node, Color("ffe45c"), 11.0, 0.85)
	Look.burst("shine", global_at + Vector3(0, 0.8, 0), {"size": 1.4})


# ---- 1. SUMMIT ----
func _init_summit() -> void:
	_spawn_star(world.anchors.star_pos)


# ---- 2. SLEEPER ----
func _init_sleeper(r: RandomNumberGenerator) -> void:
	var sdef: Dictionary = Catalog.SLEEPERS[r.randi() % Catalog.SLEEPERS.size()]
	_sleeper_throws = 1 if hard < 0.4 else 2
	_sleeper_pos = world.anchors.ring_center
	_sleeper_node = Node3D.new()
	_sleeper_node.name = "SleeperGiant"
	_sleeper_node.position = _sleeper_pos - world.origin
	world.add_child(_sleeper_node)
	_sleeper_vis = Lib.make(sdef.model, sdef.tall)
	if _sleeper_vis == null:
		var m := Make.new()
		m.color = Color("708898")
		m.box("stone", Vector3(0, sdef.tall * 0.5, 0), Vector3(1.5, sdef.tall, 1.4), 0.12)
		_sleeper_vis = m.node()
	_sleeper_node.add_child(_sleeper_vis)
	if _seen:
		_sleeper_dizzy_vis = Node3D.new()
		_sleeper_dizzy_vis.position.y = sdef.tall + 0.4
		var dm := Make.new()
		dm.color = Color("ffe040")
		for k in 3:
			var a := TAU * k / 3.0
			dm.cut("gold", Vector3(sin(a) * 0.7, 0, cos(a) * 0.7), Make.star(0.2, 0.5), 0.06, 0.02)
		_sleeper_dizzy_vis.add_child(dm.node())
		_sleeper_dizzy_vis.visible = false
		_sleeper_node.add_child(_sleeper_dizzy_vis)
		_sleeper_warn = Look.ring(_sleeper_node, Color("ff6028"), 2.8)
		_sleeper_warn.visible = false
		_sleeper_zzz = Label3D.new()
		_sleeper_zzz.text = "Zzz... (Approach to wake)"
		_sleeper_zzz.position.y = sdef.tall + 0.55
		_sleeper_zzz.font_size = 42
		_sleeper_zzz.outline_size = 12
		_sleeper_zzz.pixel_size = 0.0055
		_sleeper_zzz.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		_sleeper_zzz.modulate = Color("d8ecff")
		_sleeper_node.add_child(_sleeper_zzz)
	# Glowing target pylons around the battle ring
	for py in world.anchors.pylons:
		if _seen:
			var pn := Node3D.new()
			pn.position = py - world.origin
			var pm := Make.new()
			pm.color = Color("464250")
			pm.box("stone", Vector3(0, 0.85, 0), Vector3(1.2, 1.7, 1.2), 0.06)
			pm.color = Color("ff5828")
			pm.ball("glow", Vector3(0, 2.0, 0), 0.45)
			pn.add_child(pm.node())
			world.add_child(pn)
	Yard.thing(_sleeper_node, sdef.name, {"hurts": true, "use": true, "size": Vector3(1.8, sdef.tall, 1.8)})


func _step_sleeper(d: float) -> void:
	if _sleeper_mode == "dead" or not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	_sleeper_t += d
	var to_h := hero.global_position - _sleeper_pos
	var flat_d := Vector2(to_h.x, to_h.z).length()
	if is_instance_valid(_sleeper_dizzy_vis):
		_sleeper_dizzy_vis.visible = _sleeper_mode == "dizzy"
		if _sleeper_dizzy_vis.visible:
			_sleeper_dizzy_vis.rotation.y += 4.2 * d
	if is_instance_valid(_sleeper_zzz):
		_sleeper_zzz.visible = _sleeper_mode == "sleep"
	match _sleeper_mode:
		"sleep":
			Lib.play(_sleeper_vis, "sleep")
			if flat_d < 7.2 and absf(to_h.y) < 3.0:
				_sleeper_mode = "dizzy" if flat_d < 3.5 else "stalk"
				_sleeper_t = 0.0
				Look.burst("dust", _sleeper_pos + Vector3(0, 1.2, 0), {"size": 1.1})
				milestone_message.emit("Sleeper awake! Grab (X) & throw (B)!")
		"stalk":
			if is_instance_valid(_sleeper_warn):
				_sleeper_warn.visible = false
			var spd := lerpf(2.0, 3.2, hard)
			if flat_d > 2.0:
				var dir := Vector3(to_h.x, 0, to_h.z).normalized()
				_sleeper_pos += dir * spd * d
				_sleeper_face = rotate_toward(_sleeper_face, atan2(-dir.x, -dir.z), 3.2 * d)
				Lib.play(_sleeper_vis, "run", 0.15, spd / 2.5)
			# Keep on ring
			var rc: Vector3 = world.anchors.ring_center
			var off := Vector2(_sleeper_pos.x - rc.x, _sleeper_pos.z - rc.z)
			if off.length() > 8.6:
				off = off.normalized() * 8.6
				_sleeper_pos.x = rc.x + off.x
				_sleeper_pos.z = rc.z + off.y
			# Back-grab or stomp
			if flat_d < 2.5 and Input.is_action_just_pressed("x"):
				var f := Vector3(-sin(_sleeper_face), 0, -cos(_sleeper_face))
				if Vector3(to_h.x, 0, to_h.z).normalized().dot(f) < 0.0:
					_sleeper_mode = "held"
					_sleeper_t = 0.0
					Yard.did("carry")
					return
			if flat_d < 1.5 and hero.global_position.y > _sleeper_pos.y + 1.5 and hero.velocity.y < -1.0:
				hero.velocity.y = 9.5
				_sleeper_mode = "dizzy"
				_sleeper_t = 0.0
				Yard.did("stomp")
				Yard.did("stun")
				return
			if _sleeper_t > lerpf(2.0, 1.3, hard) and flat_d < 8.5:
				_sleeper_mode = "wind"
				_sleeper_t = 0.0
		"wind":
			if is_instance_valid(_sleeper_warn):
				_sleeper_warn.visible = true
			Lib.play(_sleeper_vis, "heavy", 0.12, 0.7)
			if _sleeper_t > lerpf(1.05, 0.72, hard):
				if is_instance_valid(_sleeper_warn):
					_sleeper_warn.visible = false
				Look.burst("explosion", _sleeper_pos + Vector3(0, 0.4, 0), {"size": 1.0})
				if flat_d < 3.1 and absf(to_h.y) < 1.3:
					hero.take_hit(lerpf(0.15, 0.25, hard), _sleeper_node, "slammed by the Sleeper", 7.5)
				_sleeper_mode = "dizzy"
				_sleeper_t = 0.0
				Yard.did("dodge a strike")
		"dizzy":
			Lib.play(_sleeper_vis, "hit", 0.2, 0.6)
			if flat_d < 3.2 and Input.is_action_just_pressed("x"):
				_sleeper_mode = "held"
				_sleeper_t = 0.0
				Yard.did("carry")
				milestone_message.emit("Press B to hurl the Sleeper!")
				return
			if _sleeper_t > lerpf(5.8, 3.8, hard):
				_sleeper_mode = "stalk"
				_sleeper_t = 0.0
		"held":
			var hf := Vector3(-sin(hero.face), 0, -cos(hero.face))
			_sleeper_pos = hero.global_position + hf * 1.3 + Vector3(0, hero.tall * 0.52, 0)
			_sleeper_face = hero.face
			Lib.play(_sleeper_vis, "fall", 0.1, 1.3)
			if _sleeper_t > 0.22 and (Input.is_action_just_pressed("b") or Input.is_action_just_pressed("zr") or (_sleeper_t > 0.45 and Input.is_action_just_pressed("x"))):
				_sleeper_vel = hf * 17.5 + Vector3(0, 6.0, 0)
				_sleeper_mode = "thrown"
				_sleeper_t = 0.0
				Yard.did("throw")
				return
		"thrown":
			_sleeper_vel.y -= 22.0 * d
			_sleeper_pos += _sleeper_vel * d
			_sleeper_face += 8.0 * d
			var rc: Vector3 = world.anchors.ring_center
			var off := Vector2(_sleeper_pos.x - rc.x, _sleeper_pos.z - rc.z).length()
			if off > 7.8 or _sleeper_pos.y <= rc.y - 0.5:
				_sleeper_throws -= 1
				Look.burst("explosion", _sleeper_pos + Vector3(0, 1.0, 0), {"size": 1.6})
				Look.shake(0.35, 0.35)
				Yard.did("throw at")
				Yard.treat("sleeper thrown")
				if _sleeper_throws <= 0:
					_sleeper_mode = "dead"
					_sleeper_node.visible = false
					Yard.forget(_sleeper_node)
					Yard.did("down a foe")
					_spawn_star(rc + Vector3(0, 0.55, 0))
					milestone_message.emit("Sleeper beaten! Claim the %s!" % lex.star)
				else:
					_sleeper_pos = rc
					_sleeper_vel = Vector3.ZERO
					_sleeper_mode = "stalk"
					_sleeper_t = 0.0
	if is_instance_valid(_sleeper_node):
		_sleeper_node.global_position = _sleeper_pos
		_sleeper_node.rotation.y = _sleeper_face


# ---- 3. RACE ----
func _init_race(r: RandomNumberGenerator) -> void:
	var rdef: Dictionary = Catalog.RACERS[r.randi() % Catalog.RACERS.size()]
	var start_wp: Vector3 = world.anchors.race_pts[0]
	_race_rival_pos = start_wp + Vector3(1.8, 0.0, 1.2)
	_racer = Node3D.new()
	_racer.name = rdef.name.validate_node_name()
	_racer.position = _race_rival_pos - world.origin
	world.add_child(_racer)
	var vis := Lib.make(rdef.model, 1.72)
	if vis:
		_racer.add_child(vis)
		_racer.set_meta("vis", vis)
	if _seen:
		var lbl := Label3D.new()
		lbl.text = "%s\nPress X to Race!" % rdef.name
		lbl.position.y = 2.2
		lbl.font_size = 42
		lbl.outline_size = 12
		lbl.pixel_size = 0.0055
		lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lbl.modulate = Color("ffe070")
		_racer.add_child(lbl)
		_racer.set_meta("lbl", lbl)
	Yard.thing(_racer, rdef.name, {"good": true, "use": true, "size": Vector3(0.8, 1.72, 0.8)})


func _step_race(d: float) -> void:
	if not is_instance_valid(Yard.me) or _race_state == "won":
		return
	var hero := Yard.me
	var pts: Array = world.anchors.race_pts
	var vis: Node3D = _racer.get_meta("vis") if _racer.has_meta("vis") else null
	var lbl: Label3D = _racer.get_meta("lbl") if _racer.has_meta("lbl") else null
	if _race_state == "idle":
		if vis:
			Lib.play(vis, "wave")
		var d_r := hero.global_position.distance_to(_race_rival_pos)
		if d_r < 3.4 and (Input.is_action_just_pressed("x") or d_r < 1.8):
			_race_state = "running"
			_race_wp = 1
			_race_rival_wp = 1
			Yard.did("talk")
			Yard.did("race")
			Yard.treat("race started")
			if lbl:
				lbl.text = "Catch me if you can!"
			milestone_message.emit("RACE ON! Beat the rival downhill!")
	elif _race_state == "running":
		# Advance rival smoothly along downhill waypoints (speed scales cleanly with Yard.hard!)
		var rival_spd := lerpf(4.4, 6.8, hard)
		if _race_rival_wp < pts.size():
			var tgt: Vector3 = pts[_race_rival_wp]
			var to := tgt - _race_rival_pos
			if to.length() < 1.6:
				_race_rival_wp += 1
			else:
				var dir := to.normalized()
				_race_rival_pos += dir * rival_spd * d
				_racer.global_position = _race_rival_pos
				_racer.rotation.y = atan2(-dir.x, -dir.z)
				if vis:
					Lib.play(vis, "run", 0.12, rival_spd / 3.0)
		# Advance player waypoint
		while _race_wp < pts.size() - 1 and hero.global_position.distance_to(pts[_race_wp]) < 5.5:
			_race_wp += 1
		var fin: Vector3 = world.anchors.finish_pos
		if hero.global_position.distance_to(fin) < 4.5:
			_race_state = "won"
			Yard.did("outplay")
			if lbl:
				lbl.text = "Impossible! Take the prize..."
			_spawn_star(fin + Vector3(0, 0.55, 0))
			milestone_message.emit("YOU WON! Claim the %s!" % lex.star)
		elif _race_rival_wp >= pts.size():
			# Rival won — reset smoothly back to crest for instant rematch!
			_race_state = "idle"
			_race_rival_pos = pts[0] + Vector3(1.8, 0.0, 1.2)
			_racer.global_position = _race_rival_pos
			hero.put(world.start_pos, world.start_yaw)
			if lbl:
				lbl.text = "Too slow! Press X for rematch!"
			milestone_message.emit("Rival won! Rematch from the top!")


# ---- 4. EIGHT RED ----
func _init_eight_red() -> void:
	for k in world.anchors.reds.size():
		var gpos: Vector3 = world.anchors.reds[k]
		var loc: Vector3 = gpos - world.origin
		var gem := Items.gem(world, loc, {"name": lex.red, "color": Color("ff2838"), "treat": true, "tall": 0.72, "then": func(_by):
			_red_got += 1
			Look.burst("shine", gpos + Vector3(0, 0.5, 0), {"color": Color("ff4050"), "size": 0.9})
			if _hud:
				_hud.pop("%d / 8 %s" % [_red_got, lex.reds], gpos + Vector3(0, 1.2, 0), Color("ff6060"))
			if _red_got >= 8:
				Yard.did("find hidden")
				_spawn_star(world.anchors.shrine_pos)
				milestone_message.emit("8/8 found! Claim the %s!" % lex.star)})
		Look.ring(gem, Color("ff3848"), 0.55)
		_red_nodes.append(gem)


# ---- 5. SLIDE ----
func _init_slide() -> void:
	for rp in world.anchors.rings:
		if _seen:
			var rn := Node3D.new()
			rn.position = rp - world.origin
			var m := Make.new()
			m.color = Make.COLORS.gold
			m.ring("gold", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3.ZERO), 1.75, 0.1, 20)
			rn.add_child(m.node())
			world.add_child(rn)
			_slide_rings.append(rn)
	_spawn_star(world.anchors.slide_end + Vector3(0, 0.45, 0))


func _step_slide(_d: float) -> void:
	if not is_instance_valid(Yard.me) or star_taken:
		return
	var hero := Yard.me
	# Falling off the high slide hurts gently and teleports cleanly back to the slide launch terrace!
	if hero.global_position.y < world.anchors.slide_min_y:
		hero.take_hit(lerpf(0.12, 0.22, hard), world, "fell off the slide", 0.0)
		if hero.mode != "dead":
			hero.put(world.anchors.slide_start, world.start_yaw)
			milestone_message.emit("Fell off the slide! Try again!")


# ---- 6. LOST LITTLE ONE ----
func _init_lost_one(r: RandomNumberGenerator) -> void:
	var mdef: Dictionary = Catalog.MOTHERS[r.randi() % Catalog.MOTHERS.size()]
	var mpos: Vector3 = world.anchors.mother_pos
	_mother_node = Node3D.new()
	_mother_node.name = mdef.name.validate_node_name()
	_mother_node.position = mpos - world.origin
	world.add_child(_mother_node)
	var mvis := Lib.make(mdef.model, mdef.mother_tall)
	if mvis:
		_mother_node.add_child(mvis)
		_mother_node.set_meta("vis", mvis)
	if _seen:
		var lbl := Label3D.new()
		lbl.text = "%s\n\"Please bring my little one home!\"" % mdef.name
		lbl.position.y = mdef.mother_tall + 0.55
		lbl.font_size = 38
		lbl.outline_size = 12
		lbl.pixel_size = 0.0052
		lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lbl.modulate = Color("fff0b0")
		_mother_node.add_child(lbl)
		_mother_node.set_meta("lbl", lbl)
		Look.ring(_mother_node, Color("ffe070"), 2.2)
	Yard.thing(_mother_node, mdef.name, {"good": true, "use": true, "size": Vector3(1.0, mdef.mother_tall, 1.0)})

	# Carryable chirping Lost Little One (real RigidBody3D in group "carry"!)
	var bpos: Vector3 = world.anchors.baby_pos
	_baby_body = RigidBody3D.new()
	_baby_body.name = mdef.baby_name.validate_node_name()
	_baby_body.mass = 8.0
	_baby_body.collision_layer = 8
	_baby_body.collision_mask = 1 | 2 | 4 | 8
	_baby_body.add_to_group("carry")
	_baby_body.position = bpos - world.origin
	var bvis := Lib.make(mdef.model, mdef.baby_tall)
	if bvis:
		_baby_body.add_child(bvis)
	var bcol := CollisionShape3D.new()
	var bs := SphereShape3D.new()
	bs.radius = maxf(0.28, mdef.baby_tall * 0.45)
	bcol.shape = bs
	bcol.position.y = bs.radius
	_baby_body.add_child(bcol)
	if _seen:
		var blbl := Label3D.new()
		blbl.text = "%s (X to carry)" % mdef.baby_name
		blbl.position.y = mdef.baby_tall + 0.45
		blbl.font_size = 36
		blbl.outline_size = 10
		blbl.pixel_size = 0.005
		blbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		blbl.modulate = Color("90f8ff")
		_baby_body.add_child(blbl)
		Look.beacon(_baby_body, Color("80f0ff"), 6.5, 0.5)
	world.add_child(_baby_body)
	Yard.thing(_baby_body, mdef.baby_name, {"good": true, "use": true, "size": Vector3(0.5, mdef.baby_tall, 0.5)})


func _step_lost_one(_d: float) -> void:
	if _baby_delivered or not is_instance_valid(_baby_body) or not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	var mpos: Vector3 = world.anchors.mother_pos
	# Keep baby safe if accidentally dropped below world
	if _baby_body.global_position.y < world.origin.y - 12.0:
		_baby_body.global_position = world.anchors.baby_pos
		_baby_body.linear_velocity = Vector3.ZERO
	if _baby_body.global_position.distance_to(mpos) < 3.0:
		_baby_delivered = true
		if hero.hands.holds == _baby_body:
			hero.hands._put()
		_baby_body.freeze = true
		_baby_body.remove_from_group("carry")
		_baby_body.global_position = mpos + Vector3(0.95, 0.05, 0.4)
		Yard.did("helped")
		Yard.did("come back with it")
		Yard.treat("baby reunited")
		if _mother_node.has_meta("lbl"):
			_mother_node.get_meta("lbl").text = "Thank you!! Take this %s!" % lex.star
		Look.burst("confetti", mpos + Vector3(0, 1.4, 0), {"size": 1.3})
		_spawn_star(mpos + Vector3(-1.5, 0.55, 1.4))
		milestone_message.emit("Reunited! Claim the %s!" % lex.star)


# ---- 7. BEHIND THE WATERFALL ----
func _init_waterfall() -> void:
	var gpos: Vector3 = world.anchors.grotto_pos
	Items.sign(world, world.anchors.shore_sign_pos - world.origin, "Legends tell of a glowing grotto hidden directly behind the roaring waterfall.", {"short": "Falls"})
	_grotto_chest = Items.chest(world, gpos - world.origin, {"name": "Grotto Chest", "holds": [["coin", 3]], "then": func(_by):
		if _grotto_opened:
			return
		_grotto_opened = true
		Yard.did("chest")
		Yard.did("hidden way")
		Yard.did("find hidden")
		Yard.treat("grotto chest")
		_spawn_star(gpos + Vector3(0, 0.65, 2.2))
		milestone_message.emit("Grotto opened! Claim the %s!" % lex.star)})
	Look.lamp("crystal", _grotto_chest, Vector3(0, 1.2, 0), {"color": Color("68f0ff"), "power": 1.8, "reach": 7.0})


# ---- 8. CANNON ISLAND (Kitchen/Craft: open chest -> carry powder keg -> load cannon -> fire!) ----
func _init_cannon(_r: RandomNumberGenerator) -> void:
	var ch_pos: Vector3 = world.anchors.chest_pos
	var can_pos: Vector3 = world.anchors.cannon_pos

	# Store Chest holding the Powder Charge (opens with X to reveal carryable RigidBody3D Powder Keg!)
	_cannon_chest = Items.chest(world, ch_pos - world.origin, {"name": "Powder Chest", "then": func(_by):
		if is_instance_valid(_powder_body):
			return
		Yard.did("chest")
		Yard.did("open")
		Yard.treat("found powder")
		_spawn_powder_keg(ch_pos + Vector3(1.5, 0.35, -0.4))
		milestone_message.emit("Got Powder! Carry (X) to Cannon!")})

	# Deterministic Brass Cannon aimed at the distant island (avoids Items.cannon's blind-guarded particle desync!)
	_cannon_node = Node3D.new()
	_cannon_node.name = "IslandCannon"
	_cannon_node.position = can_pos - world.origin
	world.add_child(_cannon_node)
	var cvis := Lib.make("pirate_kit/prop_cannon", 1.55)
	if cvis == null:
		var m := Make.new()
		m.color = Color("343844")
		m.tube("metal", Vector3(0, 0.6, 0.5), Vector3(0, 1.35, -0.7), 0.34, 14)
		cvis = m.node()
	_cannon_node.add_child(cvis)
	if _seen:
		_cannon_lbl = Label3D.new()
		_cannon_lbl.text = "Cannon (Empty)\nBring Powder Charge from Chest!"
		_cannon_lbl.position.y = 2.25
		_cannon_lbl.font_size = 36
		_cannon_lbl.outline_size = 11
		_cannon_lbl.pixel_size = 0.005
		_cannon_lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		_cannon_lbl.modulate = Color("ffb870")
		_cannon_node.add_child(_cannon_lbl)
		Look.ring(_cannon_node, Color("ff9838"), 1.35)
	Yard.thing(_cannon_node, "Island Cannon", {"good": true, "use": true, "size": Vector3(1.5, 1.6, 1.8)})

	# Island Star waits proudly on the far island!
	_spawn_star(world.anchors.island_star)


func _spawn_powder_keg(global_at: Vector3) -> void:
	_powder_body = RigidBody3D.new()
	_powder_body.name = "PowderCharge"
	_powder_body.mass = 12.0
	_powder_body.collision_layer = 8
	_powder_body.collision_mask = 1 | 2 | 4 | 8
	_powder_body.add_to_group("carry")
	_powder_body.position = global_at - world.origin
	var m := Make.new()
	m.color = Color("282c36")
	m.ball("shiny", Vector3(0, 0.34, 0), 0.34)
	m.color = Color("ff6020")
	m.ring("glow", Vector3(0, 0.34, 0), 0.36, 0.05, 16)
	_powder_body.add_child(m.node())
	var col := CollisionShape3D.new()
	var sp := SphereShape3D.new()
	sp.radius = 0.34
	col.shape = sp
	col.position.y = 0.34
	_powder_body.add_child(col)
	if _seen:
		Look.ring(_powder_body, Color("ff7830"), 0.55)
	world.add_child(_powder_body)
	Yard.thing(_powder_body, "Powder Charge", {"good": true, "use": true, "size": Vector3(0.7, 0.7, 0.7)})


func _step_cannon(_d: float) -> void:
	if not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	var can_pos: Vector3 = world.anchors.cannon_pos
	if not _cannon_loaded and is_instance_valid(_powder_body):
		if _powder_body.global_position.distance_to(can_pos) < 2.6:
			_cannon_loaded = true
			if hero.hands.holds == _powder_body:
				hero.hands._put()
			_powder_body.queue_free()
			Yard.did("prepare")
			Yard.did("put down")
			Yard.treat("cannon loaded")
			Yard.road(world.anchors.cannon_spot_a, world.anchors.cannon_spot_b, "ride", func(): return _cannon_loaded, false)
			Look.burst("sparks", can_pos + Vector3(0, 1.0, 0), {"color": Color("ffaa30"), "size": 1.2})
			if is_instance_valid(_cannon_lbl):
				_cannon_lbl.text = "Cannon LOADED!\nPress X to Fire!"
				_cannon_lbl.modulate = Color("90ff98")
			milestone_message.emit("Loaded! Press X to fire to isle!")
	elif _cannon_loaded and hero.global_position.distance_to(can_pos) < 2.5 and Input.is_action_just_pressed("x"):
		var start_p := can_pos + Vector3(0, 1.5, -0.8)
		var isl_t: Vector3 = world.anchors.island_target
		var g: float = hero.s.gravity
		var peak_y := maxf(start_p.y, isl_t.y) + 7.5
		var vy := sqrt(2.0 * g * (peak_y - start_p.y))
		var flight_t := vy / g + sqrt(2.0 * (peak_y - isl_t.y) / g)
		var vel := Vector3((isl_t.x - start_p.x) / flight_t, vy, (isl_t.z - start_p.z) / flight_t)
		hero.put(start_p, 0.0)
		hero.launch(vel)
		_cannon_fired = true
		Look.burst("explosion", start_p, {"size": 1.4, "color": Color("ff9830")})
		Look.shake(0.32, 0.3)
		Yard.did("ride")
		Yard.treat("cannon flight")
		milestone_message.emit("BOOM! Grab the %s on the isle!" % lex.star)


# ---- 9. RAISE WATER (Kitchen/Craft: carry brass cog -> mend pump -> turn valve -> swim up!) ----
func _init_raise_water() -> void:
	var cpos: Vector3 = world.anchors.cog_pos
	var ppos: Vector3 = world.anchors.pump_pos
	# Carryable Brass Cog (RigidBody3D!)
	_cog_body = RigidBody3D.new()
	_cog_body.name = "BrassCog"
	_cog_body.mass = 12.0
	_cog_body.collision_layer = 8
	_cog_body.collision_mask = 1 | 2 | 4 | 8
	_cog_body.add_to_group("carry")
	_cog_body.position = cpos - world.origin
	var gvis := Lib.make("gear/simple_gear_48c52f2e", 0.72)
	if gvis == null:
		var m := Make.new()
		m.color = Make.COLORS.gold
		m.ring("gold", Vector3(0, 0.35, 0), 0.35, 0.1, 12)
		gvis = m.node()
	_cog_body.add_child(gvis)
	var col := CollisionShape3D.new()
	var cy := CylinderShape3D.new()
	cy.radius = 0.36
	cy.height = 0.45
	col.shape = cy
	col.position.y = 0.25
	_cog_body.add_child(col)
	if _seen:
		Look.ring(_cog_body, Color("ffe050"), 0.65)
	world.add_child(_cog_body)
	Yard.thing(_cog_body, "Brass Cog", {"good": true, "use": true, "size": Vector3(0.7, 0.7, 0.3)})

	# Sluice Pump & Valve housing
	_pump_node = Node3D.new()
	_pump_node.name = "SluicePump"
	_pump_node.position = ppos - world.origin
	if _seen:
		var m := Make.new()
		m.color = Color("525c68")
		m.box("metal", Vector3(0, 0.65, 0), Vector3(1.4, 1.3, 1.1), 0.06)
		m.color = Color("d84838")
		m.ring("shiny", Transform3D(Basis(Vector3.RIGHT, PI * 0.5), Vector3(0, 1.1, -0.62)), 0.42, 0.06, 16)
		_pump_node.add_child(m.node())
		_pump_lbl = Label3D.new()
		_pump_lbl.text = "Broken Sluice Pump\nBring Brass Cog (X)"
		_pump_lbl.position.y = 2.15
		_pump_lbl.font_size = 36
		_pump_lbl.outline_size = 11
		_pump_lbl.pixel_size = 0.005
		_pump_lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		_pump_lbl.modulate = Color("ffd070")
		_pump_node.add_child(_pump_lbl)
	world.add_child(_pump_node)
	Yard.thing(_pump_node, "Sluice Pump", {"good": true, "use": true, "size": Vector3(1.5, 1.4, 1.2)})

	# Wire dynamic swim roads that open once the cistern floods!
	var sr: Array = world.anchors.swim_road
	Yard.road(sr[0], sr[1], "swim", func(): return _water_raised, true)
	Yard.road(sr[1], sr[2], "swim", func(): return _water_raised, true)

	_spawn_star(world.anchors.high_star_pos)


func _step_raise_water(d: float) -> void:
	if not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	var ppos: Vector3 = world.anchors.pump_pos
	if not _pump_mended and is_instance_valid(_cog_body):
		if _cog_body.global_position.distance_to(ppos) < 2.6:
			_pump_mended = true
			if hero.hands.holds == _cog_body:
				hero.hands._put()
			_cog_body.freeze = true
			_cog_body.remove_from_group("carry")
			_cog_body.global_position = ppos + Vector3(0, 0.9, -0.5)
			Yard.did("prepare")
			Yard.did("put down")
			Yard.treat("pump mended")
			Look.burst("sparks", ppos + Vector3(0, 1.0, 0), {"color": Color("68e8ff"), "size": 1.2})
			if is_instance_valid(_pump_lbl):
				_pump_lbl.text = "Pump Mended!\nPress X to Turn Flood Valve!"
				_pump_lbl.modulate = Color("88f8ff")
			milestone_message.emit("Mended! Press X to turn valve!")
	elif _pump_mended and not _water_rising:
		if hero.global_position.distance_to(ppos) < 2.8 and Input.is_action_just_pressed("x"):
			_water_rising = true
			_water_t = 0.0
			Yard.did("turn knob")
			Yard.did("lever")
			Yard.did("raise water")
			Yard.treat("water rising")
			if is_instance_valid(_pump_lbl):
				_pump_lbl.text = "FLOODING! Swim up to the ledge!"
				_pump_lbl.modulate = Color("90ff98")
			milestone_message.emit("Water rising! Swim up to the ledge!")
	if _water_rising and not _water_raised:
		_water_t = minf(1.0, _water_t + d * 0.45)
		var wr: Node3D = world.anchors.water_root
		var wz: Area3D = world.anchors.water_zone
		var wy := lerpf(float(world.anchors.water_low_y), float(world.anchors.water_high_y), smoothstep(0.0, 1.0, _water_t))
		wr.position.y = wy
		wz.set_meta("top", world.origin.y + wy)
		wz.set_meta("surface", world.origin.y + wy)
		if is_instance_valid(_cog_body):
			_cog_body.rotation.z += 5.0 * d
		if _water_t >= 1.0:
			_water_raised = true
			Look.burst("splash", world.origin + Vector3(0, wy, -2.0), {"size": 2.0})


# ---- 10. BEAT THE CLOCK (Clean repeatable Hourglass Switch!) ----
func _init_clock() -> void:
	_clock_max = lerpf(34.0, 20.0, hard)
	var spos: Vector3 = world.anchors.switch_pos
	_clock_switch = Node3D.new()
	_clock_switch.name = "HourglassSwitch"
	_clock_switch.position = spos - world.origin
	if _seen:
		var m := Make.new()
		m.color = Color("464c5a")
		m.turned("stone", Vector3.ZERO, [[0.85, 0.0], [0.75, 0.28], [0.0, 0.28]], 14)
		m.color = Color("40d8ff")
		m.turned("glow", Vector3(0, 0.28, 0), [[0.58, 0.0], [0.58, 0.16], [0.0, 0.16]], 14)
		_clock_switch.add_child(m.node())
		var lbl := Label3D.new()
		lbl.text = "Hourglass Switch\nStep on or press X!"
		lbl.position.y = 1.65
		lbl.font_size = 38
		lbl.outline_size = 11
		lbl.pixel_size = 0.0052
		lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		lbl.modulate = Color("80f4ff")
		_clock_switch.add_child(lbl)
		Look.ring(_clock_switch, Color("40d8ff"), 1.15)
	world.add_child(_clock_switch)
	Yard.thing(_clock_switch, "Hourglass Switch", {"good": true, "use": true, "size": Vector3(1.5, 0.6, 1.5)})


func _start_clock() -> void:
	_clock_active = true
	_clock_left = _clock_max
	Yard.did("timed switch")
	Yard.treat("timer started")
	Look.burst("sparks", world.anchors.switch_pos + Vector3(0, 0.5, 0), {"color": Color("40e8ff"), "size": 1.1})
	if not star_spawned:
		_spawn_star(world.anchors.timed_star_pos)
	elif is_instance_valid(star_node):
		star_node.visible = true
	if _hud:
		_hud.time(_clock_left)
	milestone_message.emit("GO! Grab the %s in %.0fs!" % [lex.star, _clock_max])


func _step_clock(d: float) -> void:
	if star_taken or not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	var spos: Vector3 = world.anchors.switch_pos
	# Rescue smoothly back to start plateau if hero tumbles into the lake/lava below the gauntlet!
	if hero.global_position.y < world.anchors.clock_min_y:
		hero.take_hit(lerpf(0.10, 0.22, hard), world, "fell off the clock gauntlet", 0.0)
		if hero.mode != "dead":
			hero.put(spos + Vector3(0, 0.25, 2.4), 0.0)
	if not _clock_active:
		var dd := hero.global_position.distance_to(spos)
		if dd < 1.35 or (dd < 2.2 and Input.is_action_just_pressed("x")):
			_start_clock()
		return
	_clock_left -= d
	if _hud:
		_hud.time(maxf(0.0, _clock_left))
	if _clock_left <= 0.0:
		_clock_active = false
		if is_instance_valid(star_node):
			star_node.visible = false
		if _hud:
			_hud.time(-1.0)
		milestone_message.emit("Time up! Hit Hourglass again!")


# ---- 11. POUND THE POSTS ----
func _init_posts() -> void:
	var pts: Array = world.anchors.post_pts
	_posts_left = pts.size()
	for k in pts.size():
		var gpos: Vector3 = pts[k]
		var pnode := Node3D.new()
		pnode.name = "PoundPost_%d" % k
		pnode.position = gpos - world.origin
		var stem := StaticBody3D.new()
		stem.collision_layer = 1
		var col := CollisionShape3D.new()
		var cy := CylinderShape3D.new()
		cy.radius = 0.52
		cy.height = 0.92
		col.shape = cy
		col.position.y = 0.46
		stem.add_child(col)
		if _seen:
			var m := Make.new()
			m.color = Color("966236")
			m.turned("wood", Vector3.ZERO, [[0.52, 0.0], [0.5, 0.88], [0.46, 0.92], [0.0, 0.92]], 14)
			m.color = Make.COLORS.gold
			m.ring("gold", Vector3(0, 0.78, 0), 0.52, 0.055, 14)
			m.ring("gold", Vector3(0, 0.25, 0), 0.53, 0.045, 14)
			m.color = Color("ff9030")
			m.ball("glow", Vector3(0, 0.94, 0), 0.16)
			stem.add_child(m.node())
		pnode.add_child(stem)
		var ring := Look.ring(pnode, Color("ffaa30"), 1.05)
		world.add_child(pnode)
		Yard.thing(pnode, "Timber Post", {"good": true, "use": true, "size": Vector3(1.1, 1.0, 1.1)})
		_posts.append({"node": pnode, "stem": stem, "pos": gpos, "pounded": false, "ring": ring})

	# Visual cage + hovering golden preview Star over the Vault until all posts are driven flush
	if _seen:
		_vault_cage = Node3D.new()
		_vault_cage.position = world.anchors.vault_pos - world.origin
		var cm := Make.new()
		cm.color = Color("3a3e48")
		for k in 8:
			var a := TAU * k / 8.0
			cm.tube("metal", Vector3(sin(a) * 1.4, 0, cos(a) * 1.4), Vector3(sin(a) * 1.4, 2.3, cos(a) * 1.4), 0.05, 6)
		cm.ring("metal", Vector3(0, 2.3, 0), 1.42, 0.07, 16)
		cm.color = Make.COLORS.gold
		cm.cut("gold", Vector3(0, 1.15, 0), Make.star(0.45, 0.5), 0.16, 0.04)
		_vault_cage.add_child(cm.node())
		world.add_child(_vault_cage)


func _step_posts(_d: float) -> void:
	if _posts_left <= 0 or not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	var pounding_now: bool = hero.mode == "pound"
	var just_pounded: bool = _was_pounding and hero.mode != "pound" and hero.is_on_floor()
	var active_slam := pounding_now or just_pounded
	_was_pounding = pounding_now
	if not active_slam:
		return
	for p in _posts:
		if p.pounded:
			continue
		var d_flat := Vector2(hero.global_position.x - p.pos.x, hero.global_position.z - p.pos.z).length()
		if d_flat < 1.35 and hero.global_position.y < p.pos.y + 1.55:
			p.pounded = true
			p.stem.position.y = -0.82
			if is_instance_valid(p.ring):
				p.ring.visible = false
			_posts_left -= 1
			Look.burst("dust", p.pos + Vector3(0, 0.3, 0), {"size": 1.3})
			Look.burst("sparks", p.pos + Vector3(0, 0.5, 0), {"color": Color("ffd850"), "size": 1.0})
			Look.shake(0.25, 0.22)
			Yard.did("stomp")
			Yard.treat("post pounded")
			if _hud:
				_hud.pop("POST DRIVEN! (%d left)" % _posts_left, p.pos + Vector3(0, 1.4, 0), Color("ffe050"))
			if _posts_left <= 0:
				if is_instance_valid(_vault_cage):
					_vault_cage.visible = false
				Yard.did("open")
				_spawn_star(world.anchors.vault_pos + Vector3(0, 0.45, 0))
				milestone_message.emit("All posts pounded! Vault open!")
			break


# ---- 12. TIPTOE ----
func _init_tiptoe(r: RandomNumberGenerator) -> void:
	var kdef: Dictionary = Catalog.KEEPERS[r.randi() % Catalog.KEEPERS.size()]
	var route: Array = world.anchors.keeper_route
	_keeper_pos = route[0]
	_keeper_node = Node3D.new()
	_keeper_node.name = kdef.name.validate_node_name()
	_keeper_node.position = _keeper_pos - world.origin
	world.add_child(_keeper_node)
	_keeper_vis = Lib.make(kdef.model, 1.72)
	if _keeper_vis:
		_keeper_node.add_child(_keeper_vis)
	if _seen:
		Look.lamp("lantern", _keeper_node, Vector3(0.4, 1.1, -0.4), {"power": 1.4, "reach": 7.0})
		_keeper_alert_lbl = Label3D.new()
		_keeper_alert_lbl.text = "Creep quietly behind (hold ZL)!"
		_keeper_alert_lbl.position.y = 2.3
		_keeper_alert_lbl.font_size = 38
		_keeper_alert_lbl.outline_size = 11
		_keeper_alert_lbl.pixel_size = 0.005
		_keeper_alert_lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		_keeper_alert_lbl.modulate = Color("d8f0ff")
		_keeper_node.add_child(_keeper_alert_lbl)
	Yard.thing(_keeper_node, kdef.name, {"good": true, "size": Vector3(0.8, 1.75, 0.8)})

	_vault_door = Items.gate(world, world.anchors.vault_door_pos - world.origin, {"name": "Hidden Vault Gate", "wide": 2.4, "high": 3.0, "shut": true})
	var vs: Array = world.anchors.vault_spots
	Yard.road(vs[0], vs[1], "walk", func(): return _vault_open, true)


func _step_tiptoe(d: float) -> void:
	if _vault_open or not is_instance_valid(Yard.me):
		return
	var hero := Yard.me
	var route: Array = world.anchors.keeper_route
	var to_h := hero.global_position - _keeper_pos
	var flat_d := Vector2(to_h.x, to_h.z).length()
	var h_speed := Vector2(hero.velocity.x, hero.velocity.z).length()
	var quiet: bool = hero.low or h_speed < 2.2
	var k_fwd := Vector3(-sin(_keeper_face), 0, -cos(_keeper_face))
	var in_front: bool = flat_d > 0.3 and Vector3(to_h.x, 0, to_h.z).normalized().dot(k_fwd) > 0.35

	_keeper_t += d
	match _keeper_state:
		"walk":
			# Advance when player is within trailing zone (1.4..11m) and quiet!
			if flat_d < 11.0:
				if not quiet and flat_d < 5.0:
					_spook_keeper(hero)
					return
				var nxt_i := mini(_keeper_wp + 1, route.size() - 1)
				var tgt: Vector3 = route[nxt_i]
				var to_t := tgt - _keeper_pos
				var spd := lerpf(2.7, 2.2, hard)
				if to_t.length() < 0.8:
					_keeper_wp = nxt_i
					if _keeper_wp >= route.size() - 1:
						_unlock_hidden_vault()
						return
					# Pause briefly at waypoints to glance around!
					if _keeper_wp % 2 == 1:
						_keeper_state = "look"
						_keeper_t = 0.0
				else:
					var dir := to_t.normalized()
					_keeper_pos += dir * spd * d
					_keeper_face = rotate_toward(_keeper_face, atan2(-dir.x, -dir.z), 4.5 * d)
					if _keeper_vis:
						Lib.play(_keeper_vis, "walk", 0.15, spd / 1.4)
			else:
				if _keeper_vis:
					Lib.play(_keeper_vis, "idle")
		"look":
			if _keeper_vis:
				Lib.play(_keeper_vis, "idle")
			if is_instance_valid(_keeper_alert_lbl):
				_keeper_alert_lbl.text = "? Looking around — crouch (ZL)!"
				_keeper_alert_lbl.modulate = Color("ffe050")
			# Looking back slightly — if player is running loudly or standing right in front, spook!
			if not quiet and flat_d < 6.0 and _keeper_t > 0.45:
				_spook_keeper(hero)
				return
			if _keeper_t > lerpf(1.2, 1.8, hard):
				_keeper_state = "walk"
				_keeper_t = 0.0
				Yard.did("hide")
				if is_instance_valid(_keeper_alert_lbl):
					_keeper_alert_lbl.text = "Follow quietly behind..."
					_keeper_alert_lbl.modulate = Color("d8f0ff")
		"alert":
			if _keeper_t > 1.3:
				_keeper_state = "walk"
				_keeper_t = 0.0
				if is_instance_valid(_keeper_alert_lbl):
					_keeper_alert_lbl.text = "Creep quietly behind (hold ZL)!"
					_keeper_alert_lbl.modulate = Color("d8f0ff")

	if is_instance_valid(_keeper_node):
		_keeper_node.global_position = _keeper_pos
		_keeper_node.rotation.y = _keeper_face


func _spook_keeper(hero: Node3D) -> void:
	_keeper_state = "alert"
	_keeper_t = 0.0
	if is_instance_valid(_keeper_alert_lbl):
		_keeper_alert_lbl.text = "! Hey! Too loud! Crouch with ZL!"
		_keeper_alert_lbl.modulate = Color("ff5848")
	Look.burst("sparks", _keeper_pos + Vector3(0, 2.0, 0), {"color": Color("ff5040"), "size": 0.9})
	hero.take_hit(lerpf(0.08, 0.18, hard), _keeper_node, "spotted by the keeper", 5.5)


func _unlock_hidden_vault() -> void:
	_vault_open = true
	_keeper_state = "done"
	if is_instance_valid(_vault_door):
		_vault_door.open()
	if is_instance_valid(_keeper_alert_lbl):
		_keeper_alert_lbl.text = "The Vault is open!"
		_keeper_alert_lbl.modulate = Color("90ff98")
	Yard.did("sneak")
	Yard.did("hidden way")
	Yard.did("open")
	Yard.treat("vault opened")
	_spawn_star(world.anchors.vault_star_pos)
	milestone_message.emit("Vault open! Grab the %s inside!" % lex.star)


func _physics_process(d: float) -> void:
	_t += d
	match deed_id:
		"sleeper":
			_step_sleeper(d)
		"race":
			_step_race(d)
		"slide":
			_step_slide(d)
		"lost_one":
			_step_lost_one(d)
		"cannon":
			_step_cannon(d)
		"raise_water":
			_step_raise_water(d)
		"clock":
			_step_clock(d)
		"posts":
			_step_posts(d)
		"tiptoe":
			_step_tiptoe(d)


func on_exit_world() -> void:
	if deed_id == "clock" and _hud:
		_hud.time(-1.0)


func want() -> Dictionary:
	var hero := Yard.me
	if star_taken:
		return {"what": "return to hub", "verb": "enter", "at": world.return_pos, "radius": 1.1}
	if star_spawned and is_instance_valid(star_node) and not star_node.done and star_node.visible:
		if deed_id != "cannon" or _cannon_fired or hero.global_position.distance_to(world.anchors.island_star) < 12.0:
			if deed_id != "raise_water" or _water_raised:
				return {"what": "take %s %d" % [lex.star, world_idx], "verb": "take", "at": star_node, "radius": 0.6}

	match deed_id:
		"summit", "slide":
			return {"what": "reach %s %d" % [lex.star, world_idx], "verb": "take", "at": star_node, "radius": 0.6}

		"sleeper":
			if _sleeper_mode == "held":
				var py: Vector3 = world.anchors.pylons[0]
				var best_d := 1e9
				for p in world.anchors.pylons:
					var dd := hero.global_position.distance_to(p)
					if dd < best_d:
						best_d = dd
						py = p
				var w := {"what": "throw sleeper", "verb": "throw", "at": py, "radius": 2.4, "far": func(): return hero.global_position.distance_to(py) + 14.0 * float(_sleeper_throws)}
				if hero.global_position.distance_to(py) < 6.5:
					w["press"] = "b"
				return w
			if _sleeper_mode == "dizzy":
				var w := {"what": "grab sleeper", "verb": "grab", "at": _sleeper_pos, "radius": 2.0, "far": func(): return hero.global_position.distance_to(_sleeper_pos) + 14.0 * float(_sleeper_throws) + 8.0}
				if hero.global_position.distance_to(_sleeper_pos) < 3.0:
					w["press"] = "x"
				return w
			if _sleeper_mode == "wind":
				var away := (hero.global_position - _sleeper_pos)
				away.y = 0.0
				var dodge := _sleeper_pos + (away.normalized() if away.length() > 0.2 else Vector3.RIGHT) * 5.0
				return {"what": "dodge sleeper", "verb": "dodge", "at": dodge, "radius": 1.2, "far": func(): return hero.global_position.distance_to(dodge) + 14.0 * float(_sleeper_throws) + 10.5}
			return {"what": "wake sleeper", "verb": "fight", "at": _sleeper_pos, "radius": 2.2, "far": func(): return hero.global_position.distance_to(_sleeper_pos) + 14.0 * float(_sleeper_throws) + 11.0}

		"race":
			if _race_state == "idle":
				var w := {"what": "start race", "verb": "talk", "at": _race_rival_pos, "radius": 1.8}
				if hero.global_position.distance_to(_race_rival_pos) < 3.2:
					w["press"] = "x"
				return w
			var pts: Array = world.anchors.race_pts
			var tgt: Vector3 = pts[mini(_race_wp, pts.size() - 1)]
			var rem := 0.0
			for i in range(_race_wp, pts.size() - 1):
				rem += pts[i].distance_to(pts[i + 1])
			return {"what": "win race", "verb": "race", "at": tgt, "radius": 2.5, "far": func(): return hero.global_position.distance_to(tgt) + rem}

		"eight_red":
			if _red_target_i < 0 or _red_target_i >= _red_nodes.size() or not is_instance_valid(_red_nodes[_red_target_i]) or _red_nodes[_red_target_i].done:
				_red_target_i = -1
				var best_d := 1e9
				for k in _red_nodes.size():
					var n: Node3D = _red_nodes[k]
					if is_instance_valid(n) and not n.done:
						var dd := hero.global_position.distance_to(n.global_position)
						if dd < best_d:
							best_d = dd
							_red_target_i = k
			if _red_target_i >= 0:
				var tn: Node3D = _red_nodes[_red_target_i]
				var rem_c := 8 - _red_got
				return {"what": "red %d_%d" % [world_idx, _red_target_i], "verb": "take", "at": tn, "radius": 0.6, "far": func(): return hero.global_position.distance_to(tn.global_position) + 12.0 * float(rem_c)}
			return {}

		"lost_one":
			var mpos: Vector3 = world.anchors.mother_pos
			if hero.hands.holds == _baby_body:
				return {"what": "carry baby home", "verb": "bring", "at": mpos, "radius": 2.4, "far": func(): return hero.global_position.distance_to(mpos)}
			var w := {"what": "fetch lost baby", "verb": "take", "at": _baby_body, "radius": 1.4, "far": func(): return hero.global_position.distance_to(_baby_body.global_position) + _baby_body.global_position.distance_to(mpos) + 4.0}
			if hero.global_position.distance_to(_baby_body.global_position) < 2.0:
				w["press"] = "x"
			return w

		"waterfall":
			if not _grotto_opened and is_instance_valid(_grotto_chest):
				var w := {"what": "open grotto chest", "verb": "open", "at": _grotto_chest, "radius": 1.6}
				if hero.global_position.distance_to(_grotto_chest.global_position) < 2.2:
					w["press"] = "x"
				return w
			return {}

		"cannon":
			var can_pos: Vector3 = world.anchors.cannon_pos
			if not _cannon_loaded:
				if not is_instance_valid(_powder_body):
					var w := {"what": "open powder chest", "verb": "open", "at": _cannon_chest, "radius": 1.6, "far": func(): return hero.global_position.distance_to(_cannon_chest.global_position) + 28.0}
					if hero.global_position.distance_to(_cannon_chest.global_position) < 2.2:
						w["press"] = "x"
					return w
				if hero.hands.holds == _powder_body:
					return {"what": "load cannon", "verb": "bring", "at": can_pos, "radius": 2.2, "far": func(): return hero.global_position.distance_to(can_pos) + 14.0}
				var w2 := {"what": "take powder charge", "verb": "take", "at": _powder_body, "radius": 1.4, "far": func(): return hero.global_position.distance_to(_powder_body.global_position) + _powder_body.global_position.distance_to(can_pos) + 18.0}
				if hero.global_position.distance_to(_powder_body.global_position) < 2.0:
					w2["press"] = "x"
				return w2
			var w3 := {"what": "fire cannon", "verb": "use", "at": can_pos, "radius": 1.6, "far": func(): return hero.global_position.distance_to(can_pos) + 8.0}
			if hero.global_position.distance_to(can_pos) < 2.2:
				w3["press"] = "x"
			return w3

		"raise_water":
			var ppos: Vector3 = world.anchors.pump_pos
			if not _pump_mended:
				if hero.hands.holds == _cog_body:
					return {"what": "mend sluice pump", "verb": "bring", "at": ppos, "radius": 2.2, "far": func(): return hero.global_position.distance_to(ppos) + 16.0}
				var w := {"what": "take brass cog", "verb": "take", "at": _cog_body, "radius": 1.4, "far": func(): return hero.global_position.distance_to(_cog_body.global_position) + _cog_body.global_position.distance_to(ppos) + 20.0}
				if hero.global_position.distance_to(_cog_body.global_position) < 2.0:
					w["press"] = "x"
				return w
			if not _water_rising:
				var w2 := {"what": "turn flood valve", "verb": "use", "at": ppos, "radius": 2.2, "far": func(): return hero.global_position.distance_to(ppos) + 12.0}
				if hero.global_position.distance_to(ppos) < 2.6:
					w2["press"] = "x"
				return w2
			return {"what": "swim to high star", "verb": "swim", "at": world.anchors.high_star_pos, "radius": 0.8, "far": func(): return hero.global_position.distance_to(world.anchors.high_star_pos) + (1.0 - _water_t) * 10.0}

		"clock":
			if not _clock_active:
				var w := {"what": "press hourglass", "verb": "use", "at": _clock_switch, "radius": 1.5, "far": func(): return hero.global_position.distance_to(_clock_switch.global_position) + 38.0}
				if hero.global_position.distance_to(_clock_switch.global_position) < 2.0:
					w["press"] = "x"
				return w
			return {"what": "beat clock star", "verb": "take", "at": world.anchors.timed_star_pos, "radius": 0.7}

		"posts":
			var best_p := {}
			var best_d := 1e9
			for p in _posts:
				if not p.pounded:
					var dd := hero.global_position.distance_to(p.pos)
					if dd < best_d:
						best_d = dd
						best_p = p
			if not best_p.is_empty():
				var top_p: Vector3 = best_p.pos + Vector3(0, 0.95, 0)
				var w := {
					"what": "pound post",
					"verb": "pound",
					"at": top_p,
					"radius": 0.5,
					"far": func():
						var d2 := Vector2(hero.global_position.x - top_p.x, hero.global_position.z - top_p.z).length()
						var bonus := 0.0
						if d2 < 1.1 and hero.global_position.y > best_p.pos.y + 0.65:
							bonus = 1.6
						if hero.mode == "pound" and d2 < 1.25:
							bonus = 3.2
						return d2 + 14.0 * float(_posts_left) + 3.5 - bonus,
				}
				var flat_d := Vector2(hero.global_position.x - top_p.x, hero.global_position.z - top_p.z).length()
				if flat_d < 1.15:
					if hero.is_on_floor():
						w["press"] = "a"
					elif hero.global_position.y > best_p.pos.y + 0.75:
						w["press"] = "zl"
				return w
			return {}

		"tiptoe":
			var route: Array = world.anchors.keeper_route
			var end_p: Vector3 = route[-1]
			var behind := _keeper_pos + Vector3(sin(_keeper_face), 0, cos(_keeper_face)) * 3.4
			var w := {
				"what": "follow keeper",
				"verb": "sneak",
				"at": behind,
				"radius": 1.6,
				"far": func(): return hero.global_position.distance_to(behind) + 2.4 * _keeper_pos.distance_to(end_p),
			}
			if hero.global_position.distance_to(_keeper_pos) < 8.5:
				w["press"] = "zl"
			return w

	return {}
