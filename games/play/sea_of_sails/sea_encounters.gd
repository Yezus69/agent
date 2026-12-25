extends Node3D
## Open-Sea Encounters: Rival Pirate Sloop ("The Red Harpy"), Silver Leviathan Whale,
## Brass Buoy Regatta Race, Flying Cannonballs, and the Three-Phase Sea Serpent ("Virel, Coil of the Trench").

const Marks := preload("res://kit/marks.gd")
const Foe := preload("res://kit/foe.gd")

signal pirate_defeated(pos: Vector3)
signal whale_cache_claimed(gold: int, planks: int)
signal race_started()
signal race_finished(gold: int, planks: int)
signal serpent_phase_broken(phase_num: int)
signal serpent_defeated()

var seen := DisplayServer.get_name() != "headless"
var _rng := RandomNumberGenerator.new()
var _vis_rng := RandomNumberGenerator.new()
var _hard := 0.5
var _sim_t := 0.0

# Flying cannonballs & brine bolts
var shots := []  # [{"pos": Vector3, "vel": Vector3, "side": "me"|"foe", "dmg": float, "life": float, "node": Node3D}]

# 1. Rival Pirate Sloop ("The Red Harpy")
var pirate := {}

# 2. Silver Leviathan Whale + Drifting Sea-Cache
var whale := {}

# 3. Brass Buoy Regatta (5 buoys)
var race := {}

# 4. Three-Phase Sea Serpent ("Virel, Coil of the Trench")
var serpent := {}


func setup_encounters(r: RandomNumberGenerator, hard: float, islands: Array, atoll_pos: Vector3, trader_pos: Vector3) -> void:
	_rng.seed = r.randi()
	_vis_rng.seed = _rng.randi()
	_hard = hard
	_build_pirate_sloop(r, islands, trader_pos)
	_build_whale(r, islands)
	_build_buoy_race(r, islands, trader_pos)
	_build_sea_serpent(atoll_pos)


func _clear_sea_pt(p: Vector3, islands: Array, margin := 14.0) -> Vector3:
	var out := Vector3(p.x, 0.0, p.z)
	for isl in islands:
		var away := Vector2(out.x - isl.pos.x, out.z - isl.pos.z)
		var req: float = isl.hull_radius + margin
		if away.length() < req:
			var n2 := away.normalized() if away.length() > 0.1 else Vector2(1.0, 0.0)
			out.x = isl.pos.x + n2.x * req
			out.z = isl.pos.z + n2.y * req
	return out


# ==============================================================================================
# 1. RIVAL PIRATE SLOOP ("THE RED HARPY") — Shoot Lame with Cannons/Ram OR Board & Duel!
# ==============================================================================================
func _build_pirate_sloop(r: RandomNumberGenerator, islands: Array, trader_pos: Vector3) -> void:
	var wps := []
	var base_a := atan2(trader_pos.z, trader_pos.x) + 1.2
	for i in 6:
		var a := base_a + TAU * float(i) / 6.0
		var rad := 62.0 if i % 2 == 0 else 86.0
		wps.append(_clear_sea_pt(Vector3(cos(a) * rad, 0.0, sin(a) * rad), islands, 15.0))

	var root := Node3D.new()
	root.name = "PirateSloop"
	root.position = wps[0]
	add_child(root)

	# Walkable pirate deck collider so player can jump/board right onto The Red Harpy!
	var deck := AnimatableBody3D.new()
	deck.sync_to_physics = false
	deck.collision_layer = 1
	deck.collision_mask = 0
	deck.add_to_group("clear")
	var dc := CollisionShape3D.new()
	var db := BoxShape3D.new()
	db.size = Vector3(4.2, 0.4, 12.0)
	dc.shape = db
	dc.position = Vector3(0.0, 2.0, 0.0)
	deck.add_child(dc)
	root.add_child(deck)

	var ship_vis: Node3D = null
	var sail_banner: MeshInstance3D = null
	var hp_lbl: Label3D = null
	if seen:
		ship_vis = Lib.make("ship/ship_b62e67c3", 12.8)
		ship_vis.position = Vector3(0.0, -0.4, 0.0)
		root.add_child(ship_vis)
		# Bold crimson pirate pennant so you recognize The Red Harpy from across the sea!
		sail_banner = MeshInstance3D.new()
		var q := BoxMesh.new()
		q.size = Vector3(0.14, 1.4, 3.6)
		sail_banner.mesh = q
		sail_banner.position = Vector3(0.0, 11.4, 0.0)
		var bmat := StandardMaterial3D.new()
		bmat.albedo_color = Color(0.82, 0.12, 0.12)
		bmat.emission_enabled = true
		bmat.emission = Color(0.55, 0.08, 0.08)
		sail_banner.material_override = bmat
		root.add_child(sail_banner)
		# Captain Redtooth standing on the pirate deck!
		var cap := Lib.make("pirate_kit/characters_captain_barbarossa", 1.85)
		cap.position = Vector3(0.0, 2.2, 2.2)
		root.add_child(cap)
		hp_lbl = Label3D.new()
		hp_lbl.text = "RED HARPY — SHOOT OR BOARD!"
		hp_lbl.position = Vector3(0.0, 13.6, 0.0)
		hp_lbl.pixel_size = 0.018
		hp_lbl.font_size = 42
		hp_lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		hp_lbl.modulate = Color(1.0, 0.42, 0.30)
		hp_lbl.outline_size = 10
		hp_lbl.outline_modulate = Color(0.08, 0.02, 0.02)
		root.add_child(hp_lbl)

	var max_hp := 3.0 if _hard < 0.35 else (4.0 if _hard < 0.75 else 5.0)
	pirate = {
		"node": root,
		"pos": wps[0],
		"heading": 0.0,
		"wps": wps,
		"wp_i": 1,
		"hp": max_hp,
		"max_hp": max_hp,
		"lame": false,
		"claimed": false,
		"fire_cd": 3.0,
		"hit_cd": 0.0,
		"board_t": 0.0,
		"vis": ship_vis,
		"banner": sail_banner,
		"label": hp_lbl,
		"prev_xf": Transform3D(Basis.IDENTITY, wps[0]),
	}
	Yard.thing(root, "pirate ship", {"hurts": true, "good": true, "size": Vector3(5.5, 11.0, 15.0)})


# ==============================================================================================
# 2. SILVER LEVIATHAN WHALE — Follow its Wake to a Floating Sea-Cache!
# ==============================================================================================
func _build_whale(r: RandomNumberGenerator, islands: Array) -> void:
	var a0 := r.randf_range(0.0, TAU)
	var pts := []
	for i in 5:
		var a := a0 + float(i) * 0.72
		var dist := 52.0 + float(i % 2) * 28.0
		pts.append(_clear_sea_pt(Vector3(cos(a) * dist, 0.0, sin(a) * dist), islands, 14.0))

	var root := Node3D.new()
	root.name = "SilverWhale"
	root.position = pts[0]
	add_child(root)
	if seen:
		var wmod := Lib.make("whale/whale_683cbf72", 4.6)
		root.add_child(wmod)
		Lib.play(wmod, "swim")
		var glow := MeshInstance3D.new()
		var t := TorusMesh.new()
		t.inner_radius = 4.2
		t.outer_radius = 5.0
		glow.mesh = t
		glow.position.y = 0.25
		var gmat := StandardMaterial3D.new()
		gmat.albedo_color = Color(0.35, 0.92, 1.0, 0.45)
		gmat.emission_enabled = true
		gmat.emission = Color(0.25, 0.85, 1.0)
		gmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		glow.material_override = gmat
		root.add_child(glow)

	# Drifting Sea-Cache raft at the end of the whale's loop!
	var cache_pos: Vector3 = pts[pts.size() - 1]
	var cache_node := Node3D.new()
	cache_node.name = "WhaleSeaCache"
	cache_node.position = cache_pos
	add_child(cache_node)
	if seen:
		var raft := MeshInstance3D.new()
		var rb := BoxMesh.new()
		rb.size = Vector3(2.8, 0.4, 2.8)
		raft.mesh = rb
		raft.material_override = Lib.surface("wood planks", _vis_rng, 2.0)
		cache_node.add_child(raft)
		var ch := Lib.make("treasure_chest/chest_586ca136", 0.9)
		ch.position.y = 0.22
		cache_node.add_child(ch)
		var l := Label3D.new()
		l.text = "WHALE CACHE (+10g, +2 PLANKS)"
		l.position = Vector3(0.0, 2.4, 0.0)
		l.pixel_size = 0.013
		l.font_size = 36
		l.billboard = BaseMaterial3D.BILLBOARD_ENABLED
		l.modulate = Color(0.45, 0.96, 1.0)
		l.outline_size = 8
		cache_node.add_child(l)
	Yard.thing(root, "silver whale", {"good": true, "size": Vector3(5.0, 3.8, 12.0)})
	Yard.thing(cache_node, "drifting cache", {"good": true, "size": Vector3(3.0, 1.5, 3.0)})

	whale = {
		"node": root,
		"pos": pts[0],
		"pts": pts,
		"idx": 1,
		"cache_node": cache_node,
		"cache_pos": cache_pos,
		"followed": false,
		"claimed": false,
		"spout_t": 0.0,
	}


# ==============================================================================================
# 3. BRASS BUOY REGATTA — Timed 5-Buoy Sailing Race!
# ==============================================================================================
func _build_buoy_race(r: RandomNumberGenerator, islands: Array, trader_pos: Vector3) -> void:
	var dir := (-trader_pos).normalized()
	var side := Vector3(-dir.z, 0.0, dir.x)
	var center := dir * 18.0 + side * r.randf_range(-24.0, 24.0)
	var buoys := []
	for i in 5:
		var a := TAU * float(i) / 5.0 + r.randf_range(-0.18, 0.18)
		var bp := _clear_sea_pt(center + Vector3(cos(a) * 34.0, 0.0, sin(a) * 34.0), islands, 12.0)
		var bn := Node3D.new()
		bn.name = "RaceBuoy_%d" % (i + 1)
		bn.position = bp
		add_child(bn)
		var ring: MeshInstance3D = null
		var lbl: Label3D = null
		if seen:
			var bm := Lib.make("vehicles_transport/ocean_buoy", 4.2)
			bm.position.y = -0.5
			bn.add_child(bm)
			ring = MeshInstance3D.new()
			var t := TorusMesh.new()
			t.inner_radius = 4.6
			t.outer_radius = 5.4
			ring.mesh = t
			ring.position.y = 0.6
			var rmat := StandardMaterial3D.new()
			rmat.albedo_color = Color(1.0, 0.85, 0.25, 0.82)
			rmat.emission_enabled = true
			rmat.emission = Color(1.0, 0.78, 0.18)
			rmat.emission_energy_multiplier = 2.0
			rmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			ring.material_override = rmat
			ring.visible = (i == 0)
			bn.add_child(ring)
			lbl = Label3D.new()
			lbl.text = "RACE BUOY %d/5" % (i + 1) if i == 0 else "%d" % (i + 1)
			lbl.position = Vector3(0.0, 5.2, 0.0)
			lbl.pixel_size = 0.015
			lbl.font_size = 38
			lbl.billboard = BaseMaterial3D.BILLBOARD_ENABLED
			lbl.modulate = Color(1.0, 0.90, 0.35)
			lbl.outline_size = 8
			bn.add_child(lbl)
		Yard.thing(bn, "race buoy", {"good": true, "size": Vector3(2.2, 4.4, 2.2)})
		buoys.append({"node": bn, "pos": bp, "ring": ring, "lbl": lbl})

	race = {
		"buoys": buoys,
		"active": false,
		"done": false,
		"next_i": 0,
		"timer": 0.0,
		"limit": lerpf(62.0, 44.0, _hard),
	}


# ==============================================================================================
# 4. THREE-PHASE SEA SERPENT ("VIREL, COIL OF THE TRENCH")
# ==============================================================================================
func _build_sea_serpent(atoll_pos: Vector3) -> void:
	var root := Node3D.new()
	root.name = "VirelSeaSerpent"
	root.position = atoll_pos + Vector3(0.0, -18.0, 0.0)
	root.visible = false
	add_child(root)

	var segs := []
	var head_node := Node3D.new()
	head_node.name = "SerpentHead"
	root.add_child(head_node)
	var crest_mat: StandardMaterial3D = null
	var body_mat: StandardMaterial3D = null
	if seen:
		body_mat = StandardMaterial3D.new()
		body_mat.albedo_color = Color(0.09, 0.36, 0.34)
		body_mat.roughness = 0.35
		body_mat.metallic = 0.25
		crest_mat = StandardMaterial3D.new()
		crest_mat.albedo_color = Color(0.95, 0.78, 0.22)
		crest_mat.emission_enabled = true
		crest_mat.emission = Color(0.95, 0.65, 0.14)
		crest_mat.emission_energy_multiplier = 2.2
		# Horned sculpted sea-serpent head + glowing jaws + towering golden dorsal frill!
		var skull := MeshInstance3D.new()
		var sb := BoxMesh.new()
		sb.size = Vector3(3.6, 3.0, 5.2)
		skull.mesh = sb
		skull.material_override = body_mat
		head_node.add_child(skull)
		var snout := MeshInstance3D.new()
		var snb := BoxMesh.new()
		snb.size = Vector3(2.5, 1.8, 4.0)
		snb.subdivide_width = 1
		snout.mesh = snb
		snout.position = Vector3(0.0, -0.3, -4.0)
		snout.material_override = body_mat
		head_node.add_child(snout)
		var frill := MeshInstance3D.new()
		var fb := BoxMesh.new()
		fb.size = Vector3(0.45, 3.2, 4.6)
		frill.mesh = fb
		frill.position = Vector3(0.0, 2.3, 0.4)
		frill.material_override = crest_mat
		head_node.add_child(frill)
		for sx in [-1.45, 1.45]:
			var eye := MeshInstance3D.new()
			var es := SphereMesh.new()
			es.radius = 0.55
			eye.mesh = es
			eye.position = Vector3(sx, 0.6, -2.0)
			eye.material_override = crest_mat
			head_node.add_child(eye)
			var horn := MeshInstance3D.new()
			var hc := CylinderMesh.new()
			hc.top_radius = 0.10
			hc.bottom_radius = 0.46
			hc.height = 3.8
			horn.mesh = hc
			horn.position = Vector3(sx * 1.1, 2.2, 1.6)
			horn.rotation = Vector3(0.55, 0.0, -sx * 0.35)
			horn.material_override = crest_mat
			head_node.add_child(horn)

		# 10 trailing articulated body coils arching high through the waves!
		for si in 10:
			var sn := Node3D.new()
			var k := 1.0 - float(si) / 11.0
			var sm := MeshInstance3D.new()
			var ss := SphereMesh.new()
			ss.radius = 2.0 * (0.48 + 0.52 * k)
			sm.mesh = ss
			sm.scale = Vector3(1.0, 0.96, 1.5)
			sm.material_override = body_mat
			sn.add_child(sm)
			if si % 2 == 0:
				var fin := MeshInstance3D.new()
				var fc := BoxMesh.new()
				fc.size = Vector3(0.32, 2.6 * k, 2.0 * k)
				fin.mesh = fc
				fin.position.y = 2.0 * k
				fin.material_override = crest_mat
				sn.add_child(fin)
			root.add_child(sn)
			segs.append(sn)

	# 3 Abyssal Tentacles (erupt in Phase 2 & Phase 3!)
	var tentacles := []
	for ti in 3:
		var tn := Node3D.new()
		tn.name = "SerpentTentacle_%d" % ti
		tn.visible = false
		add_child(tn)
		if seen:
			var tm := Lib.make("pirate_kit/characters_tentacle", 7.8)
			tn.add_child(tm)
			Lib.play(tm, "attack1")
		tentacles.append({"node": tn, "angle": TAU * float(ti) / 3.0, "hit_cd": 0.0})

	var max_hp := 9.0 if _hard < 0.35 else (12.0 if _hard < 0.75 else 15.0)
	serpent = {
		"node": root,
		"head": head_node,
		"segs": segs,
		"crest_mat": crest_mat,
		"body_mat": body_mat,
		"tentacles": tentacles,
		"anchor": atoll_pos,
		"pos": atoll_pos + Vector3(26.0, -10.0, 0.0),
		"awake": false,
		"dead": false,
		"phase": 1,  # 1, 2, 3
		"hp": max_hp,
		"max_hp": max_hp,
		"orbit_a": 0.0,
		"orbit_r": 23.0,
		"attack_cd": 3.0,
		"lunge_t": 0.0,
		"lunge_dir": Vector3.FORWARD,
		"hit_cd": 0.0,
		"hist": [],
	}
	Yard.thing(root, "sea serpent", {"hurts": true, "size": Vector3(6.0, 6.0, 14.0)})


func awake_serpent() -> void:
	if serpent.awake or serpent.dead:
		return
	serpent.awake = true
	serpent.node.visible = true
	serpent.pos = serpent.anchor + Vector3(27.0, 1.5, 0.0)
	serpent.node.position = Vector3.ZERO
	serpent.head.position = serpent.pos
	serpent.hist.clear()
	for i in 40:
		serpent.hist.append(serpent.pos)
	if seen:
		Marks.burst(self, serpent.pos + Vector3.UP * 2.0, "splash", 3.0)
		Marks.wave(self, serpent.pos, 18.0, 1.1, Color(0.25, 0.95, 0.85), 1.8)


# ==============================================================================================
# SPAWN CANNONBALL / BRINE BOLT
# ==============================================================================================
func spawn_shot(origin: Vector3, vel: Vector3, side: String, dmg: float, col := Color(0.18, 0.18, 0.20)) -> void:
	var n: Node3D = null
	if seen:
		n = MeshInstance3D.new()
		var s := SphereMesh.new()
		s.radius = 0.38 if side == "me" else 0.45
		n.mesh = s
		var m := StandardMaterial3D.new()
		m.albedo_color = col
		if side == "foe":
			m.emission_enabled = true
			m.emission = col
			m.emission_energy_multiplier = 2.0
		n.material_override = m
		n.position = origin
		add_child(n)
	shots.append({"pos": origin, "vel": vel, "side": side, "dmg": dmg, "life": 4.2, "node": n})


func damage_pirate(amount: float, by_ram := false) -> bool:
	if pirate.lame or pirate.claimed:
		return false
	pirate.hp = maxf(0.0, pirate.hp - amount)
	Yard.did("moving target")
	if by_ram:
		Yard.did("heavy strike")
	if seen:
		Marks.burst(self, pirate.pos + Vector3.UP * 3.0, "sparks", 1.8)
		Marks.burst(self, pirate.pos + Vector3.UP * 3.5, "smoke", 1.6)
	if pirate.hp <= 0.0:
		pirate.lame = true
		Yard.did("down a foe")
		if seen and pirate.label:
			pirate.label.text = "LAME! SAIL CLOSE FOR CHART PIECE!"
			pirate.label.modulate = Color(0.45, 1.0, 0.55)
		if seen and pirate.banner:
			pirate.banner.visible = false
	return true


func damage_serpent(amount: float, by_ram := false) -> bool:
	if not serpent.awake or serpent.dead:
		return false
	serpent.hp = maxf(0.0, serpent.hp - amount)
	Yard.did("moving target")
	if by_ram:
		Yard.did("heavy strike")
	if seen:
		Marks.burst(self, serpent.pos + Vector3.UP * 2.0, "sparks", 2.0, Color(1.0, 0.85, 0.25))
		Marks.burst(self, serpent.pos + Vector3.UP * 2.5, "splash", 1.8)
	var ratio: float = serpent.hp / maxf(serpent.max_hp, 1.0)
	if serpent.phase == 1 and ratio <= 0.67:
		serpent.phase = 2
		Yard.did("boss phase")
		for t in serpent.tentacles:
			t.node.visible = true
		if seen and serpent.crest_mat:
			serpent.crest_mat.albedo_color = Color(0.35, 0.95, 1.0)
			serpent.crest_mat.emission = Color(0.20, 0.80, 1.0)
		serpent_phase_broken.emit(1)
	if serpent.phase == 2 and ratio <= 0.34:
		serpent.phase = 3
		Yard.did("boss phase")
		if seen and serpent.crest_mat:
			serpent.crest_mat.albedo_color = Color(1.0, 0.32, 0.18)
			serpent.crest_mat.emission = Color(1.0, 0.22, 0.10)
		serpent_phase_broken.emit(2)
	if serpent.hp <= 0.0:
		serpent.dead = true
		serpent.awake = false
		serpent.node.visible = false
		for t in serpent.tentacles:
			t.node.visible = false
		Yard.did("down a foe")
		if seen:
			Marks.burst(self, serpent.pos + Vector3.UP * 3.0, "splash", 3.5)
			Marks.wave(self, serpent.pos, 22.0, 1.2, Color(1.0, 0.85, 0.25), 2.0)
		serpent_phase_broken.emit(3)
		serpent_defeated.emit()
	return true


func active_broadside_target(ship_pos: Vector3):
	# Returns Vector3 of nearest living sea foe within 85 m for cannon broadside aim!
	var best = null
	var best_d := 88.0
	if not pirate.lame and not pirate.claimed:
		var d := ship_pos.distance_to(pirate.pos)
		if d < best_d:
			best_d = d
			best = pirate.pos + Vector3.UP * 3.2
	if serpent.awake and not serpent.dead:
		var d := ship_pos.distance_to(serpent.pos)
		if d < best_d:
			best_d = d
			best = serpent.pos + Vector3.UP * 2.2
	return best


# ==============================================================================================
# PER-TICK ENCOUNTER SIMULATION
# ==============================================================================================
func step_encounters(d: float, ocean: Node3D, ship: Node3D, hero: CharacterBody3D, islands: Array) -> Dictionary:
	_sim_t += d
	var force_storm := 0.0
	var events := {"pirate_hit_player": false, "serpent_hit_player": false}

	# 1. Step Pirate Sloop ("The Red Harpy")
	_step_pirate(d, ocean, ship, hero, islands)

	# 2. Step Silver Leviathan Whale
	_step_whale(d, ocean, ship)

	# 3. Step Brass Buoy Regatta
	_step_race(d, ocean, ship)

	# 4. Step Three-Phase Sea Serpent
	if serpent.awake and not serpent.dead:
		if serpent.phase == 3:
			force_storm = 0.85
		_step_serpent(d, ocean, ship, hero)

	# 5. Step all flying cannonballs & brine bolts
	_step_shots(d, ocean, ship, hero, events)

	events["force_storm"] = force_storm
	return events


func _step_pirate(d: float, ocean: Node3D, ship: Node3D, hero: CharacterBody3D, islands: Array) -> void:
	if pirate.claimed:
		return
	pirate.hit_cd = maxf(0.0, pirate.hit_cd - d)
	var ppos: Vector3 = pirate.pos
	var dist_ship := Vector2(ppos.x - ship.position.x, ppos.z - ship.position.z).length()

	if not pirate.lame:
		var target_wp: Vector3 = pirate.wps[pirate.wp_i]
		# If player ship is nearby (< 58 m), circle/engage them!
		if dist_ship < 58.0 and dist_ship > 18.0:
			var to_p := Vector3(ship.position.x - ppos.x, 0.0, ship.position.z - ppos.z)
			var perp := Vector3(-to_p.z, 0.0, to_p.x).normalized()
			target_wp = ship.position + perp * 22.0
		var to := Vector3(target_wp.x - ppos.x, 0.0, target_wp.z - ppos.z)
		if to.length() < 12.0:
			pirate.wp_i = (pirate.wp_i + 1) % pirate.wps.size()
		else:
			var want_yaw := atan2(-to.x, -to.z)
			pirate.heading = lerp_angle(pirate.heading, want_yaw, clampf(d * 1.15, 0.0, 1.0))
		var fwd := Vector3(-sin(pirate.heading), 0.0, -cos(pirate.heading))
		var spd := lerpf(5.8, 8.6, _hard)
		ppos += fwd * spd * d
		ppos = _clear_sea_pt(ppos, islands, 10.0)
		pirate.pos = ppos

		# Fire pirate cannonball broadside when within 52 m!
		pirate.fire_cd -= d
		if dist_ship < 52.0 and pirate.fire_cd <= 0.0:
			pirate.fire_cd = lerpf(4.8, 2.8, _hard)
			var orig := ppos + Vector3.UP * 3.2
			var aim_to: Vector3 = ship.position + Vector3.UP * 2.0 + ship.velocity * 0.45
			var diff := aim_to - orig
			var tf := clampf(Vector2(diff.x, diff.z).length() / 26.0, 0.5, 2.2)
			var vy := (diff.y + 0.5 * 14.0 * tf * tf) / tf
			spawn_shot(orig, Vector3(diff.x / tf, clampf(vy, 2.5, 16.0), diff.z / tf), "foe", lerpf(0.11, 0.18, _hard), Color(1.0, 0.42, 0.14))
			if seen:
				Marks.burst(self, orig, "smoke", 1.2)

		# Ramming The Red Harpy with our ship's bow!
		if dist_ship < 11.2 and ship.speed > 5.5 and pirate.hit_cd <= 0.0:
			pirate.hit_cd = 2.4
			var ram_dmg := 2.2 if ship.has_iron_ram else 1.15
			damage_pirate(ram_dmg, true)
			ship.speed *= 0.45

		# Direct Boarding! If hero jumps/walks onto the pirate deck (within 8 m, not at helm) and swings cutlass!
		if is_instance_valid(hero) and not ship.at_helm:
			var hd := Vector2(hero.global_position.x - ppos.x, hero.global_position.z - ppos.z).length()
			if hd < 6.8 and hero.global_position.y > 0.6:
				# Carry hero on pirate deck too!
				var new_pxf := Transform3D(Basis(Vector3.UP, pirate.heading), Vector3(ppos.x, ocean.wave_height(ppos.x, ppos.z), ppos.z))
				hero.global_position = (new_pxf * pirate.prev_xf.affine_inverse()) * hero.global_position
				if Input.is_action_just_pressed("b") or Input.is_action_just_pressed("zr") or Input.is_action_just_pressed("x"):
					if pirate.hit_cd <= 0.0:
						pirate.hit_cd = 0.55
						damage_pirate(1.5, false)
						Yard.did("hit")
	else:
		# Pirate ship is shot LAME! Sail within 15 m or walk aboard to claim Chart Piece #1!
		if dist_ship < 15.5 or (is_instance_valid(hero) and hero.global_position.distance_to(ppos) < 9.0):
			pirate.claimed = true
			if seen and pirate.label:
				pirate.label.text = "CAPTURED!"
			pirate_defeated.emit(ppos)

	var py: float = ocean.wave_height(ppos.x, ppos.z) - (0.95 if pirate.lame else 0.0)
	pirate.node.position = Vector3(ppos.x, py, ppos.z)
	pirate.node.rotation = Vector3(0.0, pirate.heading, 0.24 if pirate.lame else sin(_sim_t * 1.4) * 0.08)
	pirate.prev_xf = Transform3D(Basis(Vector3.UP, pirate.heading), Vector3(ppos.x, py, ppos.z))


func _step_whale(d: float, ocean: Node3D, ship: Node3D) -> void:
	var target: Vector3 = whale.pts[whale.idx]
	var to := Vector3(target.x - whale.pos.x, 0.0, target.z - whale.pos.z)
	if to.length() < 8.0:
		whale.idx = (whale.idx + 1) % whale.pts.size()
	else:
		var dir := to.normalized()
		whale.pos += dir * 6.5 * d
		whale.node.rotation.y = lerp_angle(whale.node.rotation.y, atan2(-dir.x, -dir.z), clampf(d * 2.0, 0.0, 1.0))
	var breach := sin(_sim_t * 1.05) * 1.4 - 0.65
	whale.node.position = Vector3(whale.pos.x, ocean.wave_height(whale.pos.x, whale.pos.z) + breach, whale.pos.z)
	whale.spout_t += d
	if seen and whale.spout_t > 3.2:
		whale.spout_t = 0.0
		Marks.burst(self, whale.node.position + Vector3.UP * 2.2, "splash", 1.8)

	if not whale.claimed:
		var ds := Vector2(ship.position.x - whale.pos.x, ship.position.z - whale.pos.z).length()
		if ds < 22.0 and not whale.followed:
			whale.followed = true
			Yard.did("guide")
		whale.cache_node.position.y = ocean.wave_height(whale.cache_pos.x, whale.cache_pos.z) + 0.05
		var dc := Vector2(ship.position.x - whale.cache_pos.x, ship.position.z - whale.cache_pos.z).length()
		if dc < 13.5:
			whale.claimed = true
			whale.cache_node.visible = false
			Yard.did("guide")
			Yard.treat("whale cache")
			if seen:
				Marks.burst(self, whale.cache_pos + Vector3.UP * 1.2, "stars", 1.8)
			whale_cache_claimed.emit(10, 2)


func _step_race(d: float, ocean: Node3D, ship: Node3D) -> void:
	for i in race.buoys.size():
		var b: Dictionary = race.buoys[i]
		b.node.position.y = ocean.wave_height(b.pos.x, b.pos.z)
		if seen:
			b.node.rotation.z = sin(_sim_t * 2.0 + float(i)) * 0.14
			if b.ring:
				b.ring.visible = not race.done and (i == race.next_i)
	if race.done:
		return
	var nb: Dictionary = race.buoys[race.next_i]
	var dist := Vector2(ship.position.x - nb.pos.x, ship.position.z - nb.pos.z).length()
	if dist < 12.5:
		if not race.active:
			race.active = true
			race.timer = race.limit
			race_started.emit()
		race.next_i += 1
		if seen:
			Marks.burst(self, nb.pos + Vector3.UP * 2.0, "stars", 1.5)
		if race.next_i >= race.buoys.size():
			race.active = false
			race.done = true
			Yard.did("race")
			Yard.did("in time")
			Yard.treat("regatta trophy")
			race_finished.emit(14, 2)
	elif race.active:
		race.timer -= d
		if race.timer <= 0.0:
			race.active = false
			race.next_i = 0


func _step_serpent(d: float, ocean: Node3D, ship: Node3D, hero: CharacterBody3D) -> void:
	serpent.hit_cd = maxf(0.0, serpent.hit_cd - d)
	serpent.attack_cd -= d
	var p_spd := 0.52 + float(serpent.phase - 1) * 0.22
	var target_center: Vector3 = serpent.anchor.lerp(ship.position, 0.35)
	serpent.orbit_a = wrapf(serpent.orbit_a + p_spd * d, -PI, PI)

	if serpent.lunge_t > 0.0:
		serpent.lunge_t -= d
		serpent.pos += serpent.lunge_dir * (16.0 + float(serpent.phase) * 3.0) * d
		serpent.pos.y = ocean.wave_height(serpent.pos.x, serpent.pos.z) + 2.2
		if Vector2(serpent.pos.x - ship.position.x, serpent.pos.z - ship.position.z).length() < 9.5 and serpent.hit_cd <= 0.0:
			serpent.hit_cd = 2.6
			if ship.speed > 7.5 and ship.has_iron_ram:
				# Iron Ram counters the lunge!
				damage_serpent(2.5, true)
			else:
				if is_instance_valid(hero):
					hero.take_hit(lerpf(0.14, 0.22, _hard), serpent.pos, "rammed by Virel the Sea Serpent", 4.0)
				ship.spring_leak()
	else:
		var desired: Vector3 = target_center + Vector3(cos(serpent.orbit_a) * serpent.orbit_r, 0.0, sin(serpent.orbit_a) * serpent.orbit_r)
		desired.y = float(ocean.wave_height(desired.x, desired.z)) + 2.8 + sin(_sim_t * 2.4) * 1.8
		var step_v: Vector3 = desired - serpent.pos
		serpent.pos += step_v * clampf(d * 2.6, 0.0, 1.0)
		if step_v.length() > 0.2:
			serpent.head.rotation.y = lerp_angle(serpent.head.rotation.y, atan2(-step_v.x, -step_v.z), clampf(d * 4.5, 0.0, 1.0))

	# Serpent attacks!
	var d_ship := Vector2(serpent.pos.x - ship.position.x, serpent.pos.z - ship.position.z).length()
	if serpent.attack_cd <= 0.0 and d_ship < 72.0:
		serpent.attack_cd = lerpf(4.4, 2.5, _hard) - float(serpent.phase - 1) * 0.45
		if serpent.phase == 3 and d_ship < 38.0:
			# Storm Fury Charge!
			serpent.lunge_t = 1.15
			serpent.lunge_dir = Vector3(ship.position.x - serpent.pos.x, 0.0, ship.position.z - serpent.pos.z).normalized()
			if seen:
				Marks.wave(self, serpent.pos, 12.0, 0.7, Color(1.0, 0.3, 0.15), 1.4)
		else:
			# Spit glowing Brine Bolts!
			var bolts := 1 if serpent.phase == 1 else (2 if serpent.phase == 2 else 3)
			for bi in bolts:
				var spread := (float(bi) - float(bolts - 1) * 0.5) * 0.22
				var orig: Vector3 = serpent.pos + Vector3.UP * 2.4
				var diff: Vector3 = (ship.position + Vector3.UP * 2.0) - orig
				var tf := clampf(Vector2(diff.x, diff.z).length() / 24.0, 0.5, 2.4)
				var v_flat := Vector3(diff.x / tf, 0.0, diff.z / tf).rotated(Vector3.UP, spread)
				var vy: float = (diff.y + 0.5 * 14.0 * tf * tf) / tf
				spawn_shot(orig, Vector3(v_flat.x, clampf(vy, 2.5, 16.0), v_flat.z), "foe", lerpf(0.10, 0.16, _hard), Color(0.25, 0.95, 0.85))

	# Player ramming Virel with ship prow!
	if d_ship < 10.5 and ship.speed > 5.0 and serpent.hit_cd <= 0.0 and serpent.lunge_t <= 0.0:
		serpent.hit_cd = 1.8
		damage_serpent(2.6 if ship.has_iron_ram else 1.35, true)
		ship.speed *= 0.55

	# Update head & articulated trailing coils!
	serpent.head.position = serpent.pos
	serpent.hist.push_front(serpent.pos)
	if serpent.hist.size() > 48:
		serpent.hist.pop_back()
	if seen:
		for si in serpent.segs.size():
			var hi := mini((si + 1) * 4, serpent.hist.size() - 1)
			var sp: Vector3 = serpent.hist[hi]
			var wave_y := sin(_sim_t * 3.6 - float(si) * 0.65) * 1.8
			serpent.segs[si].position = Vector3(sp.x, ocean.wave_height(sp.x, sp.z) + 1.2 + wave_y, sp.z)
			if hi > 0:
				var ahead: Vector3 = serpent.hist[hi - 1]
				var dv := ahead - sp
				if Vector2(dv.x, dv.z).length() > 0.05:
					serpent.segs[si].rotation.y = atan2(-dv.x, -dv.z)

	# Update Phase 2/3 Abyssal Tentacles around Sovereign's Atoll channel
	if serpent.phase >= 2:
		for t in serpent.tentacles:
			t.angle = wrapf(t.angle - 0.35 * d, -PI, PI)
			t.hit_cd = maxf(0.0, t.hit_cd - d)
			var tp: Vector3 = serpent.anchor + Vector3(cos(t.angle) * 23.0, 0.0, sin(t.angle) * 23.0)
			tp.y = ocean.wave_height(tp.x, tp.z) - 0.4 + sin(_sim_t * 2.5 + t.angle) * 0.7
			t.node.position = tp
			t.node.rotation.y = t.angle + PI
			if Vector2(tp.x - ship.position.x, tp.z - ship.position.z).length() < 5.5 and t.hit_cd <= 0.0:
				t.hit_cd = 3.0
				if is_instance_valid(hero):
					hero.take_hit(lerpf(0.10, 0.16, _hard), tp, "lashed by an abyssal tentacle", 3.5)


func _step_shots(d: float, ocean: Node3D, ship: Node3D, hero: CharacterBody3D, events: Dictionary) -> void:
	var keep := []
	for sh in shots:
		sh.life -= d
		sh.vel.y -= 14.0 * d
		sh.pos += sh.vel * d
		var hit := false
		if sh.side == "me":
			if not pirate.lame and not pirate.claimed and sh.pos.distance_to(pirate.pos + Vector3.UP * 2.5) < 7.5:
				damage_pirate(sh.dmg, false)
				hit = true
			elif serpent.awake and not serpent.dead:
				if sh.pos.distance_to(serpent.pos + Vector3.UP * 1.5) < 7.8:
					damage_serpent(sh.dmg, false)
					hit = true
				else:
					# Can also hit serpent coils!
					for si in mini(5, serpent.hist.size() / 4):
						var cp: Vector3 = serpent.hist[(si + 1) * 4]
						if sh.pos.distance_to(cp) < 5.2:
							damage_serpent(sh.dmg * 0.85, false)
							hit = true
							break
		else:
			if sh.pos.distance_to(ship.position + Vector3.UP * 2.2) < 5.2:
				hit = true
				events.pirate_hit_player = true
				if is_instance_valid(hero):
					hero.take_hit(sh.dmg, sh.pos, "struck by enemy fire", 3.5)
				if _rng.randf() < lerpf(0.30, 0.65, _hard):
					ship.spring_leak()
				if seen:
					Marks.burst(self, sh.pos, "smoke", 1.5)
					Marks.burst(self, sh.pos, "sparks", 1.2)

		var wy: float = ocean.wave_height(sh.pos.x, sh.pos.z)
		if hit or sh.pos.y <= wy or sh.life <= 0.0:
			if not hit and sh.pos.y <= wy and seen:
				Marks.burst(self, Vector3(sh.pos.x, wy + 0.2, sh.pos.z), "splash", 1.4)
			if is_instance_valid(sh.node):
				sh.node.queue_free()
		else:
			if is_instance_valid(sh.node):
				sh.node.position = sh.pos
			keep.append(sh)
	shots = keep
