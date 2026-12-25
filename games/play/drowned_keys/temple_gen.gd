extends RefCounted
## Procedural 3-level sunken temple generator for Drowned Keys.
## Produces 14-25 non-overlapping rooms across floors 0, 1, 2 around a central
## multi-story Water Atrium, plus the circular Round Water Hall, with a
## mathematically verified progression chain across water levels, keys, and tools.

const CELL := 4.0
const FLOOR_H := 5.0
const SLAB := 0.4
const WALL_T := 0.5

const WATER_Y := [-0.55, 4.65, 9.65]  # LOW, MID, HIGH

const ALL_TOOLS := ["bombs", "grappling_hook", "lantern", "iron_boots", "boomerang"]
const ALL_PUZZLES := ["crate_plate", "brazier_order", "mirror_beam", "turn_statue", "rhythm_tiles"]
const TACTICAL_FOES := ["rear_guard", "shell_foe", "pit_lure"]

const THEMES := [
	{
		"name": "Mossy Jade Cistern",
		"style": "real",
		"light": "crystals",
		"weather": "spores",
		"wall": "stone_wall/mossy_stone_wall_diff",
		"floor": "blue_floor_tiles_01/blue_floor_tiles_01_diff",
		"ceil": "rock_cliff/dark_rock_diff",
		"trim": "marble/marble_01_diff",
		"stairs": "cobblestones/volcanic_herringbone_01_diff",
		"boss_floor": "mosaic_tiles/old_mosaic_floor_diff",
		"water_deep": Color(0.02, 0.19, 0.22),
		"water_shallow": Color(0.11, 0.56, 0.52),
		"torch_color": Color(1.0, 0.72, 0.34),
		"accent_color": Color(0.28, 0.95, 0.82),
		"banner": "dungeon_remastered/banner_green",
	},
	{
		"name": "Sunken Sandstone Sanctum",
		"style": "real",
		"light": "evening",
		"weather": "motes",
		"wall": "castle_wall/castle_wall_varriation_diff",
		"floor": "blue_floor_tiles_01/blue_floor_tiles_01_diff",
		"ceil": "rock_cliff/dark_rock_diff",
		"trim": "marble/marble_01_diff",
		"stairs": "paving/patterned_brick_floor_03_diff",
		"boss_floor": "mosaic_tiles/old_mosaic_floor_diff",
		"water_deep": Color(0.02, 0.21, 0.32),
		"water_shallow": Color(0.14, 0.62, 0.68),
		"torch_color": Color(1.0, 0.70, 0.30),
		"accent_color": Color(0.32, 0.90, 1.0),
		"banner": "dungeon_remastered/banner_yellow",
	},
	{
		"name": "Abyssal Basalt Crypt",
		"style": "real",
		"light": "moonlit",
		"weather": "mist",
		"wall": "stone_wall/volcanic_rock_tiles_diff",
		"floor": "marble/marble_tiles_diff",
		"ceil": "rock_cliff/dark_rock_diff",
		"trim": "castle_wall/castle_brick_01_diff",
		"stairs": "stone_wall/volcanic_rock_tiles_diff",
		"boss_floor": "mosaic_tiles/old_mosaic_floor_diff",
		"water_deep": Color(0.02, 0.11, 0.28),
		"water_shallow": Color(0.12, 0.42, 0.72),
		"torch_color": Color(1.0, 0.64, 0.26),
		"accent_color": Color(0.45, 0.84, 1.0),
		"banner": "dungeon_remastered/banner_blue",
	},
	{
		"name": "Drowned Marble Baths",
		"style": "real",
		"light": "daylight",
		"weather": "motes",
		"wall": "brick_wall/mossy_brick_diff",
		"floor": "mosaic_tiles/old_mosaic_floor_diff",
		"ceil": "plaster/cracked_concrete_wall_diff",
		"trim": "marble/marble_tiles_diff",
		"stairs": "marble/marble_tiles_diff",
		"boss_floor": "blue_floor_tiles_01/blue_floor_tiles_01_diff",
		"water_deep": Color(0.03, 0.24, 0.34),
		"water_shallow": Color(0.16, 0.68, 0.74),
		"torch_color": Color(1.0, 0.78, 0.45),
		"accent_color": Color(0.32, 0.90, 0.98),
		"banner": "dungeon_remastered/banner_red",
	},
]

const DIRS := [Vector2i(0, -1), Vector2i(1, 0), Vector2i(0, 1), Vector2i(-1, 0)]

var r: RandomNumberGenerator
var hard := 0.5
var rot := 0  # 0..3 quarter turns
var mirror_x := false

var theme := {}
var tool1 := "bombs"
var tool2 := "grappling_hook"
var hero_model := "adventurers_2.0/knight"

var rooms := []  # Array of Dicts
var links := []  # Array of Dicts
var grid := [{}, {}, {}]  # per floor: Vector2i -> room_id
var reserved := {}  # Vector2i -> true (boss hall exclusion on all floors)

var atrium_id := 0
var entry_id := -1
var map_room_id := -1
var drain_lever_room_id := -1
var key1_room_id := -1
var tool1_room_id := -1
var tool1_barrier_room_id := -1
var key2_room_id := -1
var high_lever_room_id := -1
var tool2_room_id := -1
var tool2_barrier_room_id := -1
var big_key_room_id := -1
var boss_ante_id := -1
var boss_hall_id := -1
var stair_hall_id := -1
var wing_c_side_sign := 1
var wing_b_dir := Vector2i(0, -1)
var boss_ante_x := 0
var entry_door_x := 0

var boss_center := Vector3.ZERO
var boss_door_pos := Vector3.ZERO
var boss_door_dir := Vector3(0, 0, 1)
var boss_radius := 13.5

var puzzle_assignments := []  # [{room_id, kind, reward, seed_val}]
var foe_assignments := []  # [{room_id, kind, count}]


func generate(rng: RandomNumberGenerator, difficulty: float) -> Dictionary:
	r = rng
	hard = clampf(difficulty, 0.0, 1.0)
	rot = r.randi_range(0, 3)
	mirror_x = r.randi_range(0, 1) == 1
	theme = THEMES[r.randi_range(0, THEMES.size() - 1)].duplicate(true)

	var heroes := ["adventurers_2.0/knight", "adventurers_2.0/ranger", "adventurers_2.0/rogue", "ultimatemodularwomen/hooded_adventurer"]
	hero_model = heroes[r.randi() % heroes.size()]

	# Draw 2 distinct tools from the 5
	var tpool := ALL_TOOLS.duplicate()
	_shuffle(tpool)
	tool1 = tpool[0]
	tool2 = tpool[1]

	# Reserve Round Water Hall footprint on +Z side (canonical)
	for gz in range(4, 16):
		for gx in range(-4, 5):
			reserved[Vector2i(gx, gz)] = true

	# 1. Central 3-story Water Atrium: canonical x in [-2..1], z in [-2..1]
	atrium_id = _add_room("atrium", "Central Atrium", 0, Rect2i(-2, -2, 4, 4), 3, "hub")

	# 2. Entry Vestibule on Level 1, canonical -Z side (varies width & offset across seeds)
	var ew := 2 if r.randf() < 0.5 else 3
	entry_door_x = -1 if r.randf() < 0.5 else 0
	var ex := -1 if ew == 3 else (entry_door_x if entry_door_x == -1 else -1)
	entry_id = _add_room("entry", "Entry Vestibule", 1, Rect2i(ex, -4, ew, 2), 1, "entry")
	_link(atrium_id, entry_id, "arch", 1, Vector2i(entry_door_x, -2), Vector2i(0, -1))

	# 3. Boss Antechamber & Round Water Hall on Level 1, canonical +Z side (varies length, shift & radius!)
	var ante_len := r.randi_range(2, 4)
	boss_ante_x = -1 if r.randf() < 0.5 else 0
	boss_radius = [12.5, 13.5, 14.5][r.randi() % 3]
	boss_ante_id = _add_room("boss_ante", "Master's Threshold", 1, Rect2i(boss_ante_x, 2, 2, ante_len), 1, "boss")
	_link(atrium_id, boss_ante_id, "arch", 1, Vector2i(boss_ante_x, 1), Vector2i(0, 1))
	boss_hall_id = _add_room("boss_hall", "Round Water Hall", 1, Rect2i(-3, 2 + ante_len, 6, 7), 3, "boss", true)
	var ml := _link(boss_ante_id, boss_hall_id, "boss_door", 1, Vector2i(boss_ante_x, 1 + ante_len), Vector2i(0, 1))
	ml.lock = "big_key"

	# 4. Wing A (Level 1 Early Wing, canonical -X side) + Wing E (Tool-2 Barrier -> Big Key)
	var a_flip := 1 if r.randf() < 0.5 else -1
	var a_hub := _add_room("cloister", "Sunken Cloister", 1, Rect2i(-5, -1, 3, 2), 1, "wing_a")
	_link(atrium_id, a_hub, "arch", 1, Vector2i(-2, 0), Vector2i(-1, 0))

	# Map Alcove off A_hub (on side a_flip)
	var map_z := 1 if a_flip > 0 else -3
	map_room_id = _add_room("map_alcove", "Cartographer's Shrine", 1, Rect2i(-5, map_z, 2, 2), 1, "wing_a")
	_link(a_hub, map_room_id, "arch", 1, Vector2i(-4, 0 if a_flip > 0 else -1), Vector2i(0, a_flip))

	# Puzzle 1 Room (Small Key 1) West of A_hub
	var p1_z := -1 if a_flip > 0 else -2
	key1_room_id = _add_room("puzzle", "Hall of Echoes", 1, Rect2i(-8, p1_z, 3, 3), 1, "wing_a")
	_link(a_hub, key1_room_id, "door", 1, Vector2i(-5, 0), Vector2i(-1, 0))

	# Drain Sluice Chamber (LOW Water Lever) attached to key1_room or a_hub
	var drain_rect := Rect2i(-8, 2, 3, 2) if a_flip > 0 else Rect2i(-8, -4, 3, 2)
	drain_lever_room_id = _add_room("sluice_low", "Lower Sluice Chamber", 1, drain_rect, 1, "wing_a")
	_link(key1_room_id, drain_lever_room_id, "arch", 1, Vector2i(-7, 1 if a_flip > 0 else -2), Vector2i(0, a_flip))

	# Wing E (Tool-2 Barrier -> Big Key Vault) directly visible off A_hub on opposite side (-a_flip)!
	var e_dir := -a_flip
	var e1_rect := Rect2i(-5, 1, 2, 3) if e_dir > 0 else Rect2i(-5, -4, 2, 3)
	tool2_barrier_room_id = _add_room("tool2_barrier", "Sealed Conduit", 1, e1_rect, 1, "wing_e")
	_link(a_hub, tool2_barrier_room_id, "arch", 1, Vector2i(-4, 0 if e_dir > 0 else -1), Vector2i(0, e_dir))
	rooms[tool2_barrier_room_id].barrier_dir = Vector2i(0, e_dir)
	rooms[tool2_barrier_room_id].barrier_tool = tool2

	var e2_rect := Rect2i(-5, 4, 3, 2) if e_dir > 0 else Rect2i(-5, -6, 3, 2)
	if not _clear(1, e2_rect):
		e2_rect = Rect2i(-6, 4, 2, 2) if e_dir > 0 else Rect2i(-6, -6, 2, 2)
	big_key_room_id = _add_room("vault", "Sanctum of the Big Key", 1, e2_rect, 1, "wing_e")
	_link(tool2_barrier_room_id, big_key_room_id, "tool2_gate", 1, Vector2i(-5, 3 if e_dir > 0 else -4), Vector2i(0, e_dir))

	# 5. Wing C (Level 1 Tool-1 Barrier -> Puzzle 3 / Key 2 -> Stairs -> Level 2 High-Tide Sluice, canonical +X side)
	wing_c_side_sign = 1 if r.randf() < 0.5 else -1
	tool1_barrier_room_id = _add_room("tool1_barrier", "Ancient Lockway", 1, Rect2i(2, -1, 3, 2), 1, "wing_c")
	_link(atrium_id, tool1_barrier_room_id, "arch", 1, Vector2i(1, 0), Vector2i(1, 0))
	rooms[tool1_barrier_room_id].barrier_dir = Vector2i(1, 0)
	rooms[tool1_barrier_room_id].barrier_tool = tool1

	var c2_z := -1 if wing_c_side_sign > 0 else -2
	key2_room_id = _add_room("puzzle", "Tidekeeper's Hall", 1, Rect2i(5, c2_z, 3, 3), 1, "wing_c")
	_link(tool1_barrier_room_id, key2_room_id, "tool1_gate", 1, Vector2i(4, 0), Vector2i(1, 0))

	# Grand Stair Hall climbing West (-X) from C2 (L1) back toward Atrium (L2)
	var st_z := 1 if wing_c_side_sign > 0 else -3
	stair_hall_id = _add_room("stairs", "Ascending Stair", 1, Rect2i(2, st_z, 3, 2), 2, "wing_c")
	rooms[stair_hall_id].stair_dir = Vector2i(-1, 0)
	_link(key2_room_id, stair_hall_id, "arch", 1, Vector2i(5, 1 if wing_c_side_sign > 0 else -2), Vector2i(-1, 0))

	high_lever_room_id = _add_room("sluice_high", "Upper Sluice Gallery", 2, Rect2i(2, -1, 2, 2), 1, "wing_c")
	_link(stair_hall_id, high_lever_room_id, "arch", 2, Vector2i(2, 1 if wing_c_side_sign > 0 else -2), Vector2i(0, -wing_c_side_sign))
	_link(high_lever_room_id, atrium_id, "arch", 2, Vector2i(2, 0), Vector2i(-1, 0))

	# 6. Wing B (Level 0 Drowned Depths — dry only at LOW water!)
	var b_choices := [Vector2i(0, -1), Vector2i(-1, 0), Vector2i(1, 0)]
	wing_b_dir = b_choices[r.randi() % b_choices.size()]
	_build_wing_b()

	# 7. Wing D (Level 2 High-Tide Gallery — opposite Wing C on -X side, reached by swimming at HIGH water!)
	var d_flip := 1 if r.randf() < 0.5 else -1
	var d1 := _add_room("hightide_landing", "Aqueduct Landing", 2, Rect2i(-4, -1, 2, 2), 1, "wing_d")
	_link(atrium_id, d1, "arch", 2, Vector2i(-2, 0), Vector2i(-1, 0))

	var d2_z := -1 if d_flip > 0 else -2
	var d2 := _add_room("crypt", "Flooded Nave", 2, Rect2i(-7, d2_z, 3, 3), 1, "wing_d")
	var k2_link := _link(d1, d2, "key_door", 2, Vector2i(-4, 0), Vector2i(-1, 0))
	k2_link.lock = "small_key_2"

	var d3_opts := [
		[Rect2i(-10, d2_z, 3, 3), Vector2i(-7, 0), Vector2i(-1, 0)],
		[Rect2i(-7, 2 if d_flip > 0 else -5, 3, 3), Vector2i(-6, 1 if d_flip > 0 else -2), Vector2i(0, d_flip)],
		[Rect2i(-7, -4 if d_flip > 0 else 1, 3, 3), Vector2i(-6, -1 if d_flip > 0 else 0), Vector2i(0, -d_flip)],
	]
	_shuffle(d3_opts)
	for opt in d3_opts:
		if _clear(2, opt[0]):
			tool2_room_id = _add_room("tool2_sanctuary", "Reliquary of the Tide", 2, opt[0], 1, "wing_d")
			var t2_l := _link(d2, tool2_room_id, "door", 2, opt[1], opt[2])
			if hard >= 0.35:
				t2_l.lock = "seal_tool2"
			break

	# 8. Add optional side chambers / loops to hit target room count (14..25 based on Yard.hard!)
	var target_rooms := clampi(roundi(lerpf(16.0, 24.0, hard)) + r.randi_range(-1, 1), 14, 25)
	_grow_extra_rooms(target_rooms)

	# 9. Assign puzzles (3 to 5 distinct puzzle types from ALL_PUZZLES)
	_assign_puzzles(d2)

	# 10. Assign tactical foes & patrolling dungeon foes
	_assign_foes(a_hub, d2)

	# 11. Compute transformed world centers & boss hall world position
	_finalize_world_coords()

	return {
		"rooms": rooms,
		"links": links,
		"theme": theme,
		"tool1": tool1,
		"tool2": tool2,
		"hero_model": hero_model,
		"puzzles": puzzle_assignments,
		"foes": foe_assignments,
		"ids": {
			"atrium": atrium_id,
			"entry": entry_id,
			"map": map_room_id,
			"drain": drain_lever_room_id,
			"key1": key1_room_id,
			"tool1": tool1_room_id,
			"tool1_barrier": tool1_barrier_room_id,
			"key2": key2_room_id,
			"high": high_lever_room_id,
			"tool2": tool2_room_id,
			"tool2_barrier": tool2_barrier_room_id,
			"big_key": big_key_room_id,
			"boss_ante": boss_ante_id,
			"boss_hall": boss_hall_id,
			"stairs": stair_hall_id,
		},
		"boss_center": boss_center,
		"boss_door_pos": boss_door_pos,
		"boss_door_dir": boss_door_dir,
		"boss_radius": boss_radius,
		"rot": rot,
		"mirror_x": mirror_x,
		"wing_c_side_sign": wing_c_side_sign,
	}


func _build_wing_b() -> void:
	# Grow Wing B on floor 0 outward in wing_b_dir: B1 (Cistern) -> [Small Key 1 Door] -> B2 (Puzzle 2) -> B3 (Tool-1 Sanctuary)
	var d := wing_b_dir
	var side := Vector2i(-d.y, d.x)
	var flip := 1 if r.randf() < 0.5 else -1

	# Anchor cell on Atrium edge facing d
	var anchor := Vector2i(0, -2) if d.y < 0 else (Vector2i(-2, 0) if d.x < 0 else Vector2i(1, 0))
	var b1_rect := _rect_from_edge(anchor + d, d, side * flip, 2, 2)
	var b1 := _add_room("cistern", "Drowned Cistern", 0, b1_rect, 1, "wing_b")
	_link(atrium_id, b1, "arch", 0, anchor, d)

	# B2: Puzzle 2 / Crypt behind Small Key 1 Door
	var b2_start := anchor + d * 3
	var b2_rect := _rect_from_edge(b2_start, d, side * flip, 3, 3)
	var b2 := _add_room("puzzle", "Sunken Vault", 0, b2_rect, 1, "wing_b")
	var k1_link := _link(b1, b2, "key_door", 0, anchor + d * 2, d)
	k1_link.lock = "small_key_1"

	# B3: Tool-1 Sanctuary branching either straight or sideways off B2
	var bend := r.randf() < 0.55
	var b3_dir := side * flip if bend else d
	var b3_rect := Rect2i()
	var b3_cell := Vector2i.ZERO
	if bend:
		var edge_c := _edge_cell(b2_rect, b3_dir)
		b3_rect = _rect_from_edge(edge_c + b3_dir, b3_dir, d, 3, 3)
		b3_cell = edge_c
	else:
		var edge_c := _edge_cell(b2_rect, d)
		b3_rect = _rect_from_edge(edge_c + d, d, side * flip, 3, 3)
		b3_cell = edge_c
	if not _clear(0, b3_rect):
		var edge_c := _edge_cell(b2_rect, d)
		b3_dir = d
		b3_cell = edge_c
		b3_rect = _rect_from_edge(edge_c + d, d, side * flip, 3, 2)
	tool1_room_id = _add_room("tool1_sanctuary", "Shrine of the Depths", 0, b3_rect, 1, "wing_b")
	var t1_l := _link(b2, tool1_room_id, "door", 0, b3_cell, b3_dir)
	t1_l.lock = "seal_tool1"


func _grow_extra_rooms(target: int) -> void:
	var side_uses := [
		["treasury", "Sunken Treasury"],
		["crypt", "Flooded Crypt"],
		["shrine", "Mossy Shrine"],
		["cistern", "Drainage Basin"],
		["armoury", "Drowned Armoury"],
		["gallery", "Broken Aqueduct"],
		["guardroom", "Sentinel Watch"],
	]
	_shuffle(side_uses)
	var idx := 0
	var attempts := 0
	while rooms.size() < target and attempts < 90:
		attempts += 1
		var cand := rooms.filter(func(m): return m.kind not in ["atrium", "boss_hall", "boss_ante", "stairs", "tool1_barrier", "tool2_barrier", "tool1_sanctuary", "tool2_sanctuary", "vault"])
		if cand.is_empty():
			break
		var base: Dictionary = cand[r.randi() % cand.size()]
		var f: int = base.floor
		var d: Vector2i = DIRS[r.randi() % 4]
		var edge := _edge_cell(base.rect, d)
		var side := Vector2i(-d.y, d.x)
		var len_ := 2 if r.randf() < 0.6 else 3
		var wid := 2 if r.randf() < 0.7 else 3
		var rect := _rect_from_edge(edge + d, d, side * (1 if r.randf() < 0.5 else -1), len_, wid)
		if not _clear(f, rect):
			continue
		var su: Array = side_uses[idx % side_uses.size()]
		idx += 1
		var rid := _add_room(su[0], su[1], f, rect, 1, base.wing)
		rooms[rid].optional = true
		_link(base.id, rid, "arch" if r.randf() < 0.5 else "door", f, edge, d)
		# Occasionally form a loop with an adjacent same-wing room on the same floor
		for other in rooms:
			if other.id == rid or other.id == base.id or other.floor != f or other.wing != base.wing:
				continue
			if other.kind in ["stairs", "tool1_barrier", "tool2_barrier", "boss_hall", "boss_ante", "vault"]:
				continue
			var sh := _shared_edge(rid, other.id, f)
			if sh.size() > 0 and r.randf() < 0.45:
				_link(rid, other.id, "arch", f, sh[0][0], sh[0][1])
				break


func _assign_puzzles(d2_id: int) -> void:
	# Shuffle all 5 puzzle types so every life features different puzzles!
	var pool := ALL_PUZZLES.duplicate()
	_shuffle(pool)

	# Room 1: Wing A Key 1 Room (required -> yields Small Key 1)
	var b2_id := -1
	for m in rooms:
		if m.wing == "wing_b" and m.kind == "puzzle":
			b2_id = m.id
			break

	# Required puzzles:
	# P1 in key1_room_id -> spawns/unlocks Small Key 1
	puzzle_assignments.append({"room_id": key1_room_id, "kind": pool[0], "reward": "small_key_1", "seed_val": r.randi()})
	# P2 in Wing B Vault (b2_id) -> unseals door to Tool-1 Sanctuary
	if b2_id >= 0:
		puzzle_assignments.append({"room_id": b2_id, "kind": pool[1], "reward": "open_tool1_door", "seed_val": r.randi()})
	# P3 in key2_room_id -> spawns/unlocks Small Key 2
	puzzle_assignments.append({"room_id": key2_room_id, "kind": pool[2], "reward": "small_key_2", "seed_val": r.randi()})
	# P4 in Wing D (d2_id) on medium/hard -> unseals Tool-2 Sanctuary door (or bonus treasure on easy!)
	if hard >= 0.35:
		puzzle_assignments.append({"room_id": d2_id, "kind": pool[3], "reward": "open_tool2_door", "seed_val": r.randi()})
	# Optional 5th puzzle in an optional side room -> bonus treasure chest!
	var opt_rooms := rooms.filter(func(m): return m.get("optional", false) and m.rect.size.x >= 2 and m.rect.size.y >= 2)
	if opt_rooms.size() > 0:
		var pick: Dictionary = opt_rooms[r.randi() % opt_rooms.size()]
		pick.kind = "puzzle_bonus"
		puzzle_assignments.append({"room_id": pick.id, "kind": pool[4], "reward": "treasure", "seed_val": r.randi()})


func _assign_foes(a_hub: int, d2_id: int) -> void:
	# Place all 3 tactical foe archetypes in distinct rooms!
	var tact := TACTICAL_FOES.duplicate()
	_shuffle(tact)

	# Candidate rooms for tactical foes (spacious, non-puzzle-crowded or guardrooms):
	# 1. Tool-1 Sanctuary guardian (protects Tool 1 chest!)
	# 2. Tool-2 Sanctuary guardian (protects Tool 2 chest!)
	# 3. Wing A / Wing D / Wing B / Optional room!
	var b1_id := -1
	for m in rooms:
		if m.wing == "wing_b" and m.kind == "cistern":
			b1_id = m.id
			break
	var big_opt := rooms.filter(func(m): return m.get("optional", false) and m.kind != "puzzle_bonus")

	var slots := [tool1_room_id, tool2_room_id]
	if big_opt.size() > 0:
		slots.append(big_opt[0].id)
	elif b1_id >= 0:
		slots.append(b1_id)
	else:
		slots.append(a_hub)

	# Ensure pit_lure gets a 3x3 or >=3x2 room so the pit has generous dodging room!
	var pit_idx := tact.find("pit_lure")
	if pit_idx >= 0:
		# Tool1 or Tool2 sanctuary or d2 is 3x3 — swap pit_lure into slot 0 or 1!
		var swap_to := 0 if rooms[slots[0]].rect.size.x >= 3 and rooms[slots[0]].rect.size.y >= 3 else 1
		var tmp: String = tact[swap_to]
		tact[swap_to] = "pit_lure"
		tact[pit_idx] = tmp

	for i in mini(3, slots.size()):
		if slots[i] >= 0:
			foe_assignments.append({"room_id": slots[i], "kind": tact[i], "count": 1})
			if tact[i] == "pit_lure":
				rooms[slots[i]].has_pit = true

	# Add patrolling skeletons / crypt mages scaled with Yard.hard (always guard Atrium walkway & Sunken Cloister!)
	foe_assignments.append({"room_id": atrium_id, "kind": "skeleton", "count": 1})
	foe_assignments.append({"room_id": a_hub, "kind": "skeleton", "count": 2 if hard >= 0.6 else 1})
	var skel_rooms := [drain_lever_room_id, d2_id, big_key_room_id]
	for m in rooms:
		if m.get("optional", false) and m.id not in slots:
			skel_rooms.append(m.id)
	_shuffle(skel_rooms)
	var extra_groups := clampi(roundi(lerpf(2.0, 5.0, hard)), 2, skel_rooms.size())
	for i in extra_groups:
		var rid: int = skel_rooms[i]
		if rid < 0:
			continue
		var kind := "skeleton_mage" if (i % 2 == 1 and hard >= 0.35) else "skeleton"
		var cnt := 1 if hard < 0.6 else 2
		foe_assignments.append({"room_id": rid, "kind": kind, "count": cnt})


func _finalize_world_coords() -> void:
	# Convert canonical room rects & links into world-transformed coordinates!
	for m in rooms:
		m.world_cells = []
		var mn := Vector2i(9999, 9999)
		var mx := Vector2i(-9999, -9999)
		for gx in range(m.rect.position.x, m.rect.end.x):
			for gz in range(m.rect.position.y, m.rect.end.y):
				var wc := xform_cell(Vector2i(gx, gz))
				m.world_cells.append(wc)
				mn = Vector2i(mini(mn.x, wc.x), mini(mn.y, wc.y))
				mx = Vector2i(maxi(mx.x, wc.x), maxi(mx.y, wc.y))
		m.world_rect = Rect2i(mn, mx - mn + Vector2i.ONE)
		var c2 := (Vector2(m.world_rect.position) + Vector2(m.world_rect.size) * 0.5) * CELL
		m.center = Vector3(c2.x, m.floor * FLOOR_H, c2.y)
		if m.has("barrier_dir"):
			m.world_barrier_dir = xform_dir(m.barrier_dir)
		if m.has("stair_dir"):
			m.world_stair_dir = xform_dir(m.stair_dir)

	for l in links:
		var ra_m: Dictionary = rooms[l.a]
		var rb_m: Dictionary = rooms[l.b]
		if not ra_m.rect.has_point(l.cell):
			push_error("drowned_keys: link %d cell %s outside room a (%s %s)" % [l.id, l.cell, ra_m.kind, ra_m.rect])
		if rb_m.kind != "boss_hall" and not rb_m.rect.has_point(l.cell + l.dir):
			push_error("drowned_keys: link %d next %s outside room b (%s %s)" % [l.id, l.cell + l.dir, rb_m.kind, rb_m.rect])
		var wc := xform_cell(l.cell)
		var wd := xform_dir(l.dir)
		l.world_cell = wc
		l.world_dir = wd
		var base := Vector3((wc.x + 0.5) * CELL, l.floor * FLOOR_H, (wc.y + 0.5) * CELL)
		l.world_pos = base + Vector3(wd.x, 0, wd.y) * (CELL * 0.5)
		l.world_yaw = atan2(-wd.x, -wd.y)

	# Boss door & Round Water Hall world coordinates
	var ante: Dictionary = rooms[boss_ante_id]
	var bd := xform_dir(Vector2i(0, 1))
	boss_door_dir = Vector3(bd.x, 0, bd.y)
	# Exact outer wall face of boss_ante facing boss_door_dir
	var bl: Dictionary = links.filter(func(x): return x.how == "boss_door")[0]
	boss_door_pos = bl.world_pos
	boss_center = boss_door_pos + boss_door_dir * (boss_radius + 1.2)
	boss_center.y = FLOOR_H  # Level 1 elevation
	rooms[boss_hall_id].center = boss_center


## Transform a canonical grid cell (gx, gz) using seed's mirror_x + rot.
func xform_cell(c: Vector2i) -> Vector2i:
	# Rotate around center (-0.5, -0.5) so Atrium [-2..1, -2..1] maps onto itself!
	var x := c.x
	var z := c.y
	if mirror_x:
		x = -1 - x
	for i in rot:
		var nx := -1 - z
		var nz := x
		x = nx
		z = nz
	return Vector2i(x, z)


func xform_dir(d: Vector2i) -> Vector2i:
	var x := d.x
	var z := d.y
	if mirror_x:
		x = -x
	for i in rot:
		var nx := -z
		var nz := x
		x = nx
		z = nz
	return Vector2i(x, z)


func xform_point(p: Vector3) -> Vector3:
	var x := p.x
	var z := p.z
	if mirror_x:
		x = -x
	for i in rot:
		var nx := -z
		var nz := x
		x = nx
		z = nz
	return Vector3(x, p.y, z)


func _clear(f: int, rect: Rect2i, levels := 1) -> bool:
	for lv in levels:
		var fl := f + lv
		if fl < 0 or fl >= grid.size():
			return false
		for gx in range(rect.position.x, rect.end.x):
			for gz in range(rect.position.y, rect.end.y):
				var c := Vector2i(gx, gz)
				if reserved.has(c) or grid[fl].has(c):
					return false
	return true


func _add_room(kind: String, title: String, f: int, rect: Rect2i, levels := 1, wing := "", skip_grid := false) -> int:
	var id := rooms.size()
	var m := {
		"id": id,
		"kind": kind,
		"title": title,
		"floor": f,
		"rect": rect,
		"levels": levels,
		"wing": wing,
		"links": [],
		"optional": false,
		"has_pit": false,
	}
	rooms.append(m)
	if not skip_grid:
		for lv in levels:
			for gx in range(rect.position.x, rect.end.x):
				for gz in range(rect.position.y, rect.end.y):
					grid[f + lv][Vector2i(gx, gz)] = id
	return id


func _link(a: int, b: int, how: String, f: int, cell: Vector2i, dir: Vector2i) -> Dictionary:
	var l := {
		"id": links.size(),
		"a": a,
		"b": b,
		"how": how,
		"floor": f,
		"cell": cell,
		"dir": dir,
		"lock": "",
	}
	links.append(l)
	rooms[a].links.append(l.id)
	rooms[b].links.append(l.id)
	return l


func _rect_from_edge(start: Vector2i, d: Vector2i, side: Vector2i, length: int, width: int) -> Rect2i:
	var p0 := start
	var p1 := start + d * (length - 1) + side * (width - 1)
	var mn := Vector2i(mini(p0.x, p1.x), mini(p0.y, p1.y))
	var mx := Vector2i(maxi(p0.x, p1.x), maxi(p0.y, p1.y))
	return Rect2i(mn, mx - mn + Vector2i.ONE)


func _edge_cell(rect: Rect2i, d: Vector2i) -> Vector2i:
	var cx := rect.position.x + rect.size.x / 2
	var cz := rect.position.y + rect.size.y / 2
	if d.x > 0:
		return Vector2i(rect.end.x - 1, cz)
	if d.x < 0:
		return Vector2i(rect.position.x, cz)
	if d.y > 0:
		return Vector2i(cx, rect.end.y - 1)
	return Vector2i(cx, rect.position.y)


func _shared_edge(a: int, b: int, f: int) -> Array:
	var out := []
	var ra: Rect2i = rooms[a].rect
	for gx in range(ra.position.x, ra.end.x):
		for gz in range(ra.position.y, ra.end.y):
			var c := Vector2i(gx, gz)
			for d in DIRS:
				if grid[f].get(c + d, -1) == b:
					out.append([c, d])
	return out


func _shuffle(arr: Array) -> void:
	for i in range(arr.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var tmp = arr[i]
		arr[i] = arr[j]
		arr[j] = tmp
