extends "res://yard/game.gd"
## DROWNED KEYS — A three-level sunken temple adventure with dynamic water levels,
## two randomly drawn tools, five puzzle types, tactical foes, and the Drowned Master.

const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Look := preload("res://kit/look.gd")
const Gen := preload("res://play/drowned_keys/temple_gen.gd")
const Builder := preload("res://play/drowned_keys/temple_build.gd")
const Tools := preload("res://play/drowned_keys/tools.gd")
const Puzzles := preload("res://play/drowned_keys/puzzles.gd")
const TacticalFoe := preload("res://play/drowned_keys/foes.gd")
const Boss := preload("res://play/drowned_keys/boss.gd")
const Hud := preload("res://play/drowned_keys/hud.gd")

var hard := 0.5
var max_lives := 3
var gen: RefCounted
var plan := {}
var builder: Node3D
var hero: CharacterBody3D
var cam: Camera3D
var tool_mgr: Node3D
var hud: CanvasLayer
var boss: CharacterBody3D

# Progression state
var water_level := 1  # 0=LOW, 1=MID, 2=HIGH (starts at MID!)
var has_map := false
var small_keys := 0
var has_big_key := false
var has_tool1 := false
var has_tool2 := false
var iron_boots_on := false
var visited_rooms := {}

# Interactive entities
var doors := []
var key_door_1: Node3D
var key_door_2: Node3D
var seal_tool1_door: Node3D
var seal_tool2_door: Node3D
var boss_door: Node3D

var drain_lever: Node3D
var high_lever: Node3D
var barriers := []
var tool1_barrier: Node3D
var tool2_barrier: Node3D

var map_pickup: Node3D
var key1_pickup: Node3D
var key2_pickup: Node3D
var tool1_chest: Node3D
var tool2_chest: Node3D
var big_key_chest: Node3D

var puzzles := []
var puzzle_by_reward := {}  # "small_key_1", "open_tool1_door", "small_key_2", "open_tool2_door" -> puzzle
var foes := []
var room_guardians := {}  # room_id -> Array of foes
var bomb_pods := {}  # room_id -> BombPod
var pit_rooms := []  # Cached pit rooms for cheap 60Hz checks
var _room_tick := 0

# Normalized gain table so all required milestones sum cleanly to 1.0
var gain_weights := {}
var gain_total := 1.0
var paid_gains := {}
var won_timer := -1.0


func about() -> Dictionary:
	return {
		"title": "Drowned Keys",
		"manual": "Explore a three-level sunken temple whose layout, tools, and puzzles change every life. Pull great sluice levers to raise or lower the temple water—draining lower cisterns or flooding the central atrium so you can swim to upper galleries. Find the Temple Map, solve room puzzles for Small Keys, uncover two ancient tools (Bombs, Grappling Hook, Lantern, Iron Boots, or Boomerang) that open ways seen earlier, defeat clever foes, claim the Big Key, and open the Drowned Master's weak spot with your second tool in the Round Water Hall.",
		"buttons": {
			"a": "jump or swim up",
			"b": "swing sword (hold for spin attack)",
			"x": "use levers, doors, chests, statues, mirrors, braziers",
			"y": "use first dungeon tool",
			"zr": "use second dungeon tool",
			"zl": "raise shield to block or parry",
			"r": "tap to roll, hold to sprint",
			"l": "lock on to a foe",
		},
		"steer": "camera",
		"skills": [1, 2, 3, 4, 5, 6, 7, 8, 9],
		"minutes": 7,
	}


func build(r: RandomNumberGenerator) -> void:
	process_physics_priority = -2
	hard = Yard.hard
	max_lives = 4 if hard < 0.4 else 3
	water_level = 1
	has_map = false
	small_keys = 0
	has_big_key = false
	has_tool1 = false
	has_tool2 = false
	iron_boots_on = false
	visited_rooms = {}
	paid_gains = {}
	won_timer = -1.0

	# 1. Generate unique 3-level sunken temple plan (14..25 rooms)
	gen = Gen.new()
	plan = gen.generate(r, hard)

	# 2. Build 3D temple geometry, water, Round Water Hall, and Yard spots/roads
	builder = Builder.new()
	add_child(builder)
	builder.build_temple(self, gen, plan, r)

	# 3. Spawn player hero in Entry Vestibule facing the Central Atrium!
	var entry_m: Dictionary = plan.rooms[plan.ids.entry]
	var atr_m: Dictionary = plan.rooms[plan.ids.atrium]
	var to_atr := Vector3(atr_m.center.x - entry_m.center.x, 0, atr_m.center.z - entry_m.center.z)
	var start_yaw := atan2(-to_atr.x, -to_atr.z)
	hero = Hero.new("adventurer", {
		"model": plan.hero_model,
		"run": 7.2,
		"sprint": 9.0,
		"jump": 1.45,
		"swim": 4.5,
		"breath": 18.0,
		"fall_safe": 11.5,
		"glide": 0.0,
		"heavy": 0.0,
		"lives": max_lives,
		"buttons": {
			"jump": "a", "strike": "b", "use": "x", "throw": "b",
			"heavy": "", "dodge": "r", "sprint": "r", "lock": "l", "block": "zl",
			"crouch": "", "aim": "", "shoot": "", "reload": "", "left": "", "right": "",
		},
	})
	hero.position = entry_m.center + Vector3(0, 0.05, 0)
	hero.rotation.y = start_yaw
	hero.checkpoint = hero.position
	hero.checkpoint_face = start_yaw
	add_child(hero)
	hero.died.connect(_on_hero_died)
	hero.hurt.connect(func(_s, _w): Look.edge(Color(0.95, 0.14, 0.10)))

	cam = Cam.new(hero, {"kind": "behind", "distance": 3.9, "height": 0.30, "tilt": -0.18, "fov": 68.0})
	add_child(cam)

	tool_mgr = Tools.ToolManager.new()
	add_child(tool_mgr)
	tool_mgr.setup(self, hero)

	# 4. Populate doors, sluice levers, tool barriers, chests, map, puzzles, foes, and Boss!
	_populate_world(r)

	# 5. Setup normalized milestone gain table (sums strictly to 1.0!)
	_setup_gains()

	# 6. Attach HUD
	hud = Hud.new()
	add_child(hud)
	hud.setup(self)
	hud.show_toast("Goal: Find 2 Tools & Big Key, defeat the Drowned Master!", 4.5)


func _populate_world(r: RandomNumberGenerator) -> void:
	# -- Doors --
	for l in plan.links:
		if l.how in ["key_door", "boss_door"]:
			var d := Tools.TempleDoor.new()
			var lk := "big_key" if l.how == "boss_door" else "small_key"
			var w := 3.0 if lk == "big_key" else 2.4
			var h := 3.6 if lk == "big_key" else 3.0
			d.setup(self, lk, l.world_pos, l.world_yaw, l.a, l.b, w, h)
			add_child(d)
			doors.append(d)
			builder.door_nodes[l.id] = d
			if l.lock == "small_key_1":
				key_door_1 = d
				d.unlocked.connect(func(_dn): _award("key_door_1", "unlocked the Sunken Vault door"))
			elif l.lock == "small_key_2":
				key_door_2 = d
				d.unlocked.connect(func(_dn): _award("key_door_2", "unlocked the Flooded Nave door"))
			elif l.lock == "big_key":
				boss_door = d
				d.unlocked.connect(func(_dn):
					_award("boss_door", "unlocked the Master's Door")
					_set_checkpoint(plan.rooms[plan.ids.boss_ante].center)
					notify("The Round Water Hall lies open!"))
		elif l.lock in ["seal_tool1", "seal_tool2"]:
			var sd := Tools.TempleDoor.new()
			sd.setup(self, "seal", l.world_pos, l.world_yaw, l.a, l.b, 2.4, 3.0)
			add_child(sd)
			builder.door_nodes[l.id] = sd
			if l.lock == "seal_tool1":
				seal_tool1_door = sd
			else:
				seal_tool2_door = sd

	# -- Great Sluice Levers (LOW <-> MID on Level 1, HIGH <-> MID on Level 2) --
	var drain_m: Dictionary = plan.rooms[plan.ids.drain]
	drain_lever = Tools.SluiceLever.new()
	drain_lever.setup(self, "Drain Sluice", drain_m.center, 0.0, 0, 1)
	add_child(drain_lever)
	drain_lever.pulled.connect(_on_sluice_pulled)

	var high_m: Dictionary = plan.rooms[plan.ids.high]
	high_lever = Tools.SluiceLever.new()
	high_lever.setup(self, "High-Tide Sluice", high_m.center, 0.0, 2, 1)
	add_child(high_lever)
	high_lever.pulled.connect(_on_sluice_pulled)

	# -- Tool Barriers (seen early on Level 1, returned to once each tool is found!) --
	var b1_m: Dictionary = plan.rooms[plan.ids.tool1_barrier]
	var b1_dir := Vector3(b1_m.world_barrier_dir.x, 0, b1_m.world_barrier_dir.y)
	tool1_barrier = Tools.ToolBarrier.new()
	tool1_barrier.setup(self, plan.tool1, b1_m.center, b1_dir)
	add_child(tool1_barrier)
	barriers.append(tool1_barrier)
	builder.barrier_nodes[b1_m.id] = tool1_barrier
	tool1_barrier.opened.connect(func(_b):
		Yard.did("tool on obstacle")
		Yard.did("come back with it")
		_award("tool1_barrier", "breached the %s" % tool1_barrier._title())
		notify("Way opened with %s!" % Hud.TOOL_LABELS[plan.tool1][0]))

	var b2_m: Dictionary = plan.rooms[plan.ids.tool2_barrier]
	var b2_dir := Vector3(b2_m.world_barrier_dir.x, 0, b2_m.world_barrier_dir.y)
	tool2_barrier = Tools.ToolBarrier.new()
	tool2_barrier.setup(self, plan.tool2, b2_m.center, b2_dir)
	add_child(tool2_barrier)
	barriers.append(tool2_barrier)
	builder.barrier_nodes[b2_m.id] = tool2_barrier
	tool2_barrier.opened.connect(func(_b):
		Yard.did("tool on obstacle")
		Yard.did("come back with it")
		_award("tool2_barrier", "breached the %s" % tool2_barrier._title())
		notify("Grand Vault opened with %s!" % Hud.TOOL_LABELS[plan.tool2][0]))

	# -- Temple Map Pickup --
	var map_m: Dictionary = plan.rooms[plan.ids.map]
	map_pickup = Tools.TemplePickup.new()
	map_pickup.setup("map", "Temple Map", map_m.center, map_m.id, Color("f7d048"))
	add_child(map_pickup)
	map_pickup.collected.connect(func(_p):
		has_map = true
		Yard.did("map")
		Yard.did("take")
		_award("map", "found the Temple Map")
		notify("Temple Map found! All rooms revealed."))

	# -- Tool-1 Chest, Tool-2 Chest, Big Key Chest --
	var t1_m: Dictionary = plan.rooms[plan.ids.tool1]
	var t1_pos := _safe_chest_pos(t1_m)
	tool1_chest = Tools.TempleChest.new()
	tool1_chest.setup("tool1", Hud.TOOL_LABELS[plan.tool1][0] + " Chest", t1_pos, 0.0, t1_m.id, true)
	add_child(tool1_chest)
	tool1_chest.opened.connect(func(_c):
		has_tool1 = true
		_award("tool_1", "acquired " + Hud.TOOL_LABELS[plan.tool1][0])
		_set_checkpoint(t1_pos)
		Look.flash(Color(1.0, 0.90, 0.50, 0.16))
		notify("Got %s! Press [Y] to use." % Hud.TOOL_LABELS[plan.tool1][0]))

	var t2_m: Dictionary = plan.rooms[plan.ids.tool2]
	var t2_pos := _safe_chest_pos(t2_m)
	tool2_chest = Tools.TempleChest.new()
	tool2_chest.setup("tool2", Hud.TOOL_LABELS[plan.tool2][0] + " Chest", t2_pos, 0.0, t2_m.id, true)
	add_child(tool2_chest)
	tool2_chest.opened.connect(func(_c):
		has_tool2 = true
		_award("tool_2", "acquired " + Hud.TOOL_LABELS[plan.tool2][0])
		_set_checkpoint(t2_pos)
		Look.flash(Color(1.0, 0.90, 0.50, 0.16))
		notify("Got %s! Press [ZR] to use." % Hud.TOOL_LABELS[plan.tool2][0]))

	var bk_m: Dictionary = plan.rooms[plan.ids.big_key]
	big_key_chest = Tools.TempleChest.new()
	big_key_chest.setup("big_key", "Big Key Chest", bk_m.center, 0.0, bk_m.id, true)
	add_child(big_key_chest)
	big_key_chest.opened.connect(func(_c):
		has_big_key = true
		_award("big_key", "claimed the Big Key")
		_set_checkpoint(bk_m.center)
		Look.flash(Color(0.45, 0.92, 1.0, 0.2))
		notify("Got the BIG KEY! Unlock the Master's Door."))

	# -- Puzzles (3 to 5 distinct puzzle rooms!) --
	for pa in plan.puzzles:
		var rm: Dictionary = plan.rooms[pa.room_id]
		var pz: Node3D = Puzzles.make_puzzle(pa.kind, self, self, rm, pa.reward, pa.seed_val)
		puzzles.append(pz)
		puzzle_by_reward[pa.reward] = pz
		pz.solved_puzzle.connect(_on_puzzle_solved)

	# -- Tactical Foes & Patrolling Guardians --
	for fa in plan.foes:
		var rm: Dictionary = plan.rooms[fa.room_id]
		room_guardians[rm.id] = room_guardians.get(rm.id, [])
		for i in fa.count:
			var spawn := _foe_spawn_pos(rm, i, fa.kind)
			var f := TacticalFoe.new(fa.kind, {"level": hard})
			f.room_id = rm.id
			if fa.kind == "pit_lure" and rm.has("pit_center"):
				f.pit_center = rm.pit_center
				f.pit_half = rm.pit_half
				var wr: Rect2i = rm.world_rect
				f.room_bounds = Rect2(wr.position.x * Gen.CELL + 1.0, wr.position.y * Gen.CELL + 1.0, wr.size.x * Gen.CELL - 2.0, wr.size.y * Gen.CELL - 2.0)
			f.position = spawn
			add_child(f)
			foes.append(f)
			room_guardians[rm.id].append(f)
			f.died.connect(_on_foe_died.bind(rm.id))
		# Always provide a Bomb Pod in Carapace Stalker rooms so the player can blow up the shell even without the Bomb tool!
		if fa.kind == "shell_foe":
			var pod := Tools.BombPod.new()
			pod.setup(self, _corner_pos(rm, 0))
			add_child(pod)
			bomb_pods[rm.id] = pod

	# Lock Tool-1 / Tool-2 chests until their sanctuary guardian is defeated!
	if room_guardians.get(plan.ids.tool1, []).size() > 0:
		tool1_chest.set_locked(true)
	if room_guardians.get(plan.ids.tool2, []).size() > 0:
		tool2_chest.set_locked(true)

	# Optional bonus pickups (coins & hearts in side rooms and Atrium!)
	pit_rooms.clear()
	for m in plan.rooms:
		if m.get("has_pit", false) and m.has("pit_center"):
			pit_rooms.append(m)
		if m.get("optional", false) and m.kind != "puzzle_bonus":
			var pk := Tools.TemplePickup.new()
			var is_h := r.randf() < 0.45
			pk.setup("heart" if is_h else "coin", "Temple Heart" if is_h else "Gold Coin", m.center + Vector3(0.8, 0, 0), m.id, Color("ff4448") if is_h else Color("f7c531"))
			add_child(pk)
			pk.collected.connect(func(p):
				Yard.did("take")
				if p.kind == "heart":
					if Yard.health < 0.7:
						Yard.did("heal in danger")
					hero.heal(0.35)
				Yard.treat(p.label_name))

	# -- The Drowned Master Boss in the Round Water Hall! --
	boss = Boss.new()
	add_child(boss)
	boss.setup(self, plan.boss_center, plan.tool2, hard)
	boss.phase_two_reached.connect(func():
		_award("boss_p2", "broke the Drowned Master into Phase 2")
		notify("The Drowned Master grows furious!"))
	boss.boss_defeated.connect(_on_boss_defeated)


func _setup_gains() -> void:
	gain_weights = {
		"map": 0.9,
		"puzzle_1": 1.0,
		"key_1": 0.8,
		"water_low": 1.0,
		"key_door_1": 0.8,
		"puzzle_2": 1.0,
		"tool_1": 1.8,
		"tool1_barrier": 1.0,
		"puzzle_3": 1.0,
		"key_2": 0.8,
		"water_high": 1.0,
		"key_door_2": 0.8,
		"tool_2": 1.8,
		"tool2_barrier": 1.0,
		"big_key": 1.5,
		"boss_door": 1.0,
		"boss_p2": 1.5,
		"boss_kill": 2.3,
	}
	if puzzle_by_reward.has("open_tool2_door"):
		gain_weights["puzzle_4"] = 1.0
	gain_total = 0.0
	for k in gain_weights:
		gain_total += gain_weights[k]


func _award(id: String, why: String) -> void:
	if paid_gains.has(id):
		return
	paid_gains[id] = true
	var w: float = gain_weights.get(id, 0.0)
	if w > 0.0:
		Yard.gain(w / gain_total, why)


func _on_sluice_pulled(_lever: Node3D, nxt: int) -> void:
	water_level = nxt
	Yard.did("raise water")
	builder.set_water_level(water_level)
	if is_instance_valid(cam):
		cam.shake(0.35)
	var names := ["LOW — Depths drained!", "MID — Atrium flooded!", "HIGH — Upper Galleries reachable!"]
	notify("Water Level: " + names[water_level])
	if water_level == 0:
		_award("water_low", "drained the temple water to LOW")
		_set_checkpoint(plan.rooms[plan.ids.drain].center)
	elif water_level == 2:
		_award("water_high", "flooded the temple water to HIGH")
		_set_checkpoint(plan.rooms[plan.ids.high].center)


func _on_puzzle_solved(pz: Node3D) -> void:
	var rm: Dictionary = plan.rooms[pz.room_id]
	Yard.did("riddle")
	if pz.kind == "rhythm_tiles":
		Yard.did("timed switch")
	match pz.reward:
		"small_key_1":
			_award("puzzle_1", "solved the %s puzzle" % pz.kind)
			key1_pickup = Tools.TemplePickup.new()
			key1_pickup.setup("small_key", "Small Key 1", rm.center + Vector3(0, 0, 1.2), rm.id, Color("f7c531"))
			add_child(key1_pickup)
			key1_pickup.collected.connect(func(_p):
				small_keys += 1
				Yard.did("take")
				_award("key_1", "collected Small Key 1")
				notify("Got a Small Key!"))
			notify("Puzzle solved! A Small Key appeared.")
		"open_tool1_door":
			_award("puzzle_2", "solved the %s puzzle" % pz.kind)
			if is_instance_valid(seal_tool1_door):
				seal_tool1_door.open_door()
			notify("The Shrine of the Depths unsealed!")
		"small_key_2":
			_award("puzzle_3", "solved the %s puzzle" % pz.kind)
			key2_pickup = Tools.TemplePickup.new()
			key2_pickup.setup("small_key", "Small Key 2", rm.center + Vector3(0, 0, 1.2), rm.id, Color("f7c531"))
			add_child(key2_pickup)
			key2_pickup.collected.connect(func(_p):
				small_keys += 1
				Yard.did("take")
				_award("key_2", "collected Small Key 2")
				notify("Got a Small Key!"))
			notify("Puzzle solved! A Small Key appeared.")
		"open_tool2_door":
			_award("puzzle_4", "solved the %s puzzle" % pz.kind)
			if is_instance_valid(seal_tool2_door):
				seal_tool2_door.open_door()
			notify("The Reliquary of the Tide unsealed!")
		"treasure":
			Yard.treat("bonus puzzle")
			var hp_pk := Tools.TemplePickup.new()
			hp_pk.setup("heart", "Bonus Heart", rm.center, rm.id, Color("ff4448"))
			add_child(hp_pk)
			hp_pk.collected.connect(func(_p): hero.heal(0.5); Yard.treat("bonus heart"))
			notify("Bonus chamber unlocked!")


func _on_foe_died(_foe: Node, rid: int) -> void:
	Yard.treat("defeated guardian")
	var alive := _alive_guardians(rid)
	if alive.is_empty():
		if rid == plan.ids.tool1 and is_instance_valid(tool1_chest) and tool1_chest.locked:
			tool1_chest.set_locked(false)
			notify("The chest seal shattered!")
		elif rid == plan.ids.tool2 and is_instance_valid(tool2_chest) and tool2_chest.locked:
			tool2_chest.set_locked(false)
			notify("The reliquary seal shattered!")


func _on_boss_defeated() -> void:
	var rem := maxf(0.0, 1.0 - Yard.progress)
	if rem > 0.0001:
		Yard.gain(rem, "defeated the Drowned Master")
	notify("VICTORY! The Drowned Master is defeated!")
	won_timer = 0.8


func _on_hero_died(_why: String) -> void:
	# Make sure respawn checkpoint is always above current water level!
	if water_level == 2 and hero.checkpoint.y < 9.5:
		hero.checkpoint = plan.rooms[plan.ids.high].center + Vector3(0, 0.05, 0)
	elif water_level == 1 and hero.checkpoint.y < 4.5:
		hero.checkpoint = plan.rooms[plan.ids.entry].center + Vector3(0, 0.05, 0)
	if iron_boots_on:
		tool_mgr._toggle_iron_boots()


func _physics_process(d: float) -> void:
	if won_timer >= 0.0:
		won_timer -= d
		if won_timer <= 0.0:
			Yard.over(true, "conquered the sunken temple")
			won_timer = -1.0
		return
	if not is_instance_valid(hero):
		return

	# Track visited rooms for minimap at 4 Hz (keeps 60Hz tick light!)
	_room_tick += 1
	if _room_tick >= 15:
		_room_tick = 0
		var rid := current_room_id()
		if rid >= 0:
			visited_rooms[rid] = true

	# Catch hero falling into an abyss pit room -> hazard hurt + safe ledge return!
	# Trigger at -0.85m so even a Level 2 pit flooded at HIGH water (Y=9.65) rescues immediately instead of trapping hero swimming!
	for m in pit_rooms:
		var pc: Vector3 = m.pit_center
		var hp: float = m.pit_half
		if Vector2(hero.global_position.x - pc.x, hero.global_position.z - pc.z).length() < hp + 0.25 and hero.global_position.y < pc.y - 0.85:
			hero.take_hit(lerpf(0.12, 0.28, hard), pc, "fell into an abyss pit", 0.0)
			if hero.mode != "dead":
				hero.put(pc + Vector3(0, 0.1, -(hp + 1.3)), hero.face)
	# Guard against kit/hero.gd ground_normal == Vector3.ZERO division-by-zero NaN (reported in notes/kit.md)
	if hero.ground_normal.y < 0.2:
		hero.ground_normal = Vector3.UP


func _set_checkpoint(pos: Vector3) -> void:
	if is_instance_valid(hero):
		hero.checkpoint = pos + Vector3(0, 0.05, 0)
		Yard.did("checkpoint")


func notify(msg: String) -> void:
	if is_instance_valid(hud):
		hud.show_toast(msg)


func has_tool(tname: String) -> bool:
	return (has_tool1 and plan.tool1 == tname) or (has_tool2 and plan.tool2 == tname)


func tool_button(tname: String) -> String:
	if plan.tool1 == tname:
		return "y"
	if plan.tool2 == tname:
		return "zr"
	return "y"


func current_floor() -> int:
	if not is_instance_valid(hero):
		return 1
	var y := hero.global_position.y
	if y < 3.6:
		return 0
	if y < 8.6:
		return 1
	return 2


func current_room_id() -> int:
	if not is_instance_valid(hero) or plan.is_empty():
		return -1
	var p := hero.global_position
	if p.distance_to(plan.boss_center) < plan.boss_radius + 1.0:
		return plan.ids.boss_hall
	var fl := current_floor()
	var c := Vector2i(floori(p.x / Gen.CELL), floori(p.z / Gen.CELL))
	for m in plan.rooms:
		if m.kind == "boss_hall":
			continue
		if fl >= m.floor and fl < m.floor + m.levels and m.world_rect.has_point(c):
			return m.id
	return -1


func current_room_title() -> String:
	var rid := current_room_id()
	return plan.rooms[rid].title if rid >= 0 else "Sunken Temple"


func current_goal_text() -> String:
	if not has_map:
		return "Explore Level 1 to find the Temple Map"
	if not paid_gains.has("key_1"):
		return "Solve the Hall of Echoes for a Small Key"
	if not has_tool1:
		if water_level != 0:
			return "Pull the Drain Sluice to drain Level 0"
		return "Descend to Level 0 for the First Tool"
	if not tool1_barrier.is_open:
		return "Use %s [Y] on the Ancient Lockway" % Hud.TOOL_LABELS[plan.tool1][0]
	if not paid_gains.has("key_2"):
		return "Explore the Lockway Wing for Small Key 2"
	if not has_tool2:
		if water_level != 2:
			return "Climb to Level 2 & raise water to HIGH"
		return "Swim across the Atrium for the Second Tool"
	if not tool2_barrier.is_open:
		if water_level == 2:
			return "Lower the water to return to Level 1"
		return "Use %s [ZR] on the Sealed Conduit" % Hud.TOOL_LABELS[plan.tool2][0]
	if not has_big_key:
		return "Claim the Big Key from the Grand Vault"
	if not boss_door.is_open:
		return "Unlock the Master's Door with the Big Key"
	return "Defeat the Drowned Master with %s [ZR]!" % Hud.TOOL_LABELS[plan.tool2][0]


func nearest_prompt() -> String:
	if not is_instance_valid(hero):
		return ""
	var best_txt := ""
	var best_d := 2.45
	for n in get_tree().get_nodes_in_group("use"):
		if not is_instance_valid(n) or not n.has_method("hint"):
			continue
		var h: String = n.hint()
		if h == "":
			continue
		var d: float = hero.global_position.distance_to(n.global_position)
		if d < best_d:
			best_d = d
			best_txt = h
	return best_txt


func _alive_guardians(rid: int) -> Array:
	return room_guardians.get(rid, []).filter(func(f): return is_instance_valid(f) and not f.dead)


func _safe_chest_pos(m: Dictionary) -> Vector3:
	if m.get("has_pit", false):
		# Place chest in (+Z, -X) outer corner so stand() (-Z) faces cleanly inward, away from all 4 pit ledges!
		var wr: Rect2i = m.world_rect
		var hw := minf(3.8, maxf(2.4, wr.size.x * Gen.CELL * 0.5 - 2.1))
		var hd := minf(3.8, maxf(2.4, wr.size.y * Gen.CELL * 0.5 - 2.1))
		return m.center + Vector3(-hw, 0, hd)
	return m.center


func _foe_spawn_pos(m: Dictionary, idx: int, kind: String) -> Vector3:
	if m.kind == "atrium":
		return gen.xform_point(Vector3(-4.2, Gen.FLOOR_H, -6.65))
	if m.get("has_pit", false):
		return m.center + Vector3(0, 0, m.pit_half + 1.4)
	if kind in ["rear_guard", "shell_foe"]:
		return m.center + Vector3(1.5, 0, 1.0)
	return m.center + Vector3((idx - 0.5) * 2.2, 0, -1.2)


func _corner_pos(m: Dictionary, which: int) -> Vector3:
	var r: Rect2i = m.world_rect
	var hw := maxf(1.2, r.size.x * Gen.CELL * 0.5 - 2.2)
	var hd := maxf(1.2, r.size.y * Gen.CELL * 0.5 - 2.2)
	var offs := [Vector3(-hw, 0, -hd), Vector3(hw, 0, -hd), Vector3(-hw, 0, hd), Vector3(hw, 0, hd)]
	return m.center + offs[which % 4]


# ---- WANTS() — Truthful, non-oscillating progression guidance for the teacher ----------------------------------------
func wants() -> Array:
	if not is_instance_valid(hero) or Yard.ended:
		return []

	var res := _next_want()
	if res.is_empty():
		return []

	# Fold Iron Boots unequip directly into the active want (keeping `what` unchanged so teacher gets immediate progress!)
	var need_boots_now := false
	if has_tool("iron_boots"):
		if not tool1_barrier.is_open and plan.tool1 == "iron_boots" and has_tool1 and hero.global_position.distance_to(tool1_barrier.near_stand) < 4.5:
			need_boots_now = true
		if not tool2_barrier.is_open and plan.tool2 == "iron_boots" and has_tool2 and hero.global_position.distance_to(tool2_barrier.near_stand) < 4.5:
			need_boots_now = true
		if is_instance_valid(boss) and boss.awake and not boss.dead and boss.shield_up and plan.tool2 == "iron_boots":
			need_boots_now = true
	if iron_boots_on and not need_boots_now:
		res = res.duplicate()
		res.press = tool_button("iron_boots")
		var old_far: Callable = res.get("far", Callable())
		var at_ref = res.get("at", hero)
		res.far = func():
			var base: float = old_far.call() if old_far.is_valid() else (hero.global_position.distance_to(at_ref.global_position if (at_ref is Node3D and is_instance_valid(at_ref)) else (at_ref if at_ref is Vector3 else hero.global_position)))
			return base + (5.0 if iron_boots_on else 0.0)
	return [res]


func _next_want() -> Dictionary:
	# 1. Temple Map (Level 1)
	if not has_map and is_instance_valid(map_pickup):
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_map")
		return {"what": "temple_map", "verb": "take", "at": map_pickup, "radius": 0.9}

	# 2. Small Key 1 (Level 1 Puzzle 1)
	if not paid_gains.has("key_1"):
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_k1")
		var p1: Node3D = puzzle_by_reward.get("small_key_1")
		if is_instance_valid(p1) and not p1.solved:
			return p1.get_want()
		if is_instance_valid(key1_pickup):
			return {"what": "small_key_1", "verb": "take", "at": key1_pickup, "radius": 0.9}

	# 3. Drain Water -> LOW & Acquire Tool 1 (Level 0 Wing B)
	if not has_tool1:
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_for_drain")
		if water_level != 0:
			return _want_lever(drain_lever, "drain_water_low")
		if is_instance_valid(key_door_1) and not key_door_1.is_open:
			return _want_door(key_door_1, "unlock_door_1")
		var p2: Node3D = puzzle_by_reward.get("open_tool1_door")
		if is_instance_valid(p2) and not p2.solved:
			return p2.get_want()
		var g1 := _alive_guardians(plan.ids.tool1)
		if g1.size() > 0:
			return g1[0].tactical_want(self, bomb_pods.get(plan.ids.tool1))
		return _want_chest(tool1_chest, "open_tool1_chest")

	# 4. Backtrack to Tool-1 Barrier & Open It (Level 1)
	if not tool1_barrier.is_open:
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_b1")
		return _want_barrier(tool1_barrier, "y", "open_barrier_1")

	# 5. Wing C Puzzle 3 -> Small Key 2 (Level 1)
	if not paid_gains.has("key_2"):
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_k2")
		var p3: Node3D = puzzle_by_reward.get("small_key_2")
		if is_instance_valid(p3) and not p3.solved:
			return p3.get_want()
		if is_instance_valid(key2_pickup):
			return {"what": "small_key_2", "verb": "take", "at": key2_pickup, "radius": 0.9}

	# 6. Raise Water -> HIGH & Swim Across Atrium -> Acquire Tool 2 (Level 2 Wing D)
	if not has_tool2:
		if water_level != 2:
			return _want_lever(high_lever, "raise_water_high")
		if is_instance_valid(key_door_2) and not key_door_2.is_open:
			return _want_door(key_door_2, "unlock_door_2")
		var p4: Node3D = puzzle_by_reward.get("open_tool2_door")
		if is_instance_valid(p4) and not p4.solved:
			return p4.get_want()
		var g2 := _alive_guardians(plan.ids.tool2)
		if g2.size() > 0:
			return g2[0].tactical_want(self, bomb_pods.get(plan.ids.tool2))
		return _want_chest(tool2_chest, "open_tool2_chest")

	# 7. Lower Water back from HIGH -> Open Tool-2 Barrier (Level 1) -> Claim Big Key!
	if not tool2_barrier.is_open:
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_b2")
		return _want_barrier(tool2_barrier, "zr", "open_barrier_2")

	if not has_big_key:
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_bk")
		return _want_chest(big_key_chest, "open_big_key_chest")

	# 8. Unlock Master's Door & Defeat the Drowned Master!
	if is_instance_valid(boss_door) and not boss_door.is_open:
		if water_level == 2:
			return _want_lever(high_lever, "lower_water_boss")
		return _want_door(boss_door, "unlock_boss_door")

	if is_instance_valid(boss) and not boss.dead:
		return boss.get_want()

	return {}


func _want_lever(lev: Node3D, tag: String) -> Dictionary:
	var w := {"what": tag, "verb": "pull", "at": lev.stand(), "radius": 1.3}
	if hero.global_position.distance_to(lev.global_position) < 2.3:
		w.press = "x"
	return w


func _want_door(d: Node3D, tag: String) -> Dictionary:
	var w := {"what": tag, "verb": "unlock", "at": d, "radius": 1.6}
	if hero.global_position.distance_to(d.global_position) < 2.35:
		w.press = "x"
	return w


func _want_chest(ch: Node3D, tag: String) -> Dictionary:
	var w := {"what": tag, "verb": "open", "at": ch.stand(), "radius": 1.25}
	if hero.global_position.distance_to(ch.global_position) < 2.05:
		w.press = "x"
	return w


func _want_barrier(bar: Node3D, btn: String, tag: String) -> Dictionary:
	if bar.tool_kind == "iron_boots":
		var w := {
			"what": tag, "verb": "weigh", "at": bar.near_stand, "radius": 0.7,
			"far": func(): return hero.global_position.distance_to(bar.near_stand) + (2.0 if not iron_boots_on else 0.0),
		}
		if not iron_boots_on and hero.global_position.distance_to(bar.near_stand) < 3.8:
			w.press = btn
		return w
	var w := {
		"what": tag, "verb": "open", "at": bar.near_stand, "radius": 1.1,
		"far": func(): return hero.global_position.distance_to(bar.near_stand) + 2.5,
	}
	if hero.global_position.distance_to(bar.near_stand) < 1.8:
		w.press = btn
	return w
