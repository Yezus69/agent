extends "res://kit/foe.gd"
## BOSSES: a foe (kit/foe.gd, everything said there holds here) with a name and a big health bar, phases that change what it does, an arena that
## closes behind you, an entrance and an end.
##
##     const Boss := preload("res://kit/boss.gd")
##     var b := Boss.new("ogre", {"title": "Gruntash the Hungry", "arena": 13.0, "gates": [[door_at, door_yaw, 3.0]]})
##     b.position = middle_of_the_hall
##     add_child(b)
##     b.died.connect(func(_b): Yard.gain(0.4, "beat the boss"); Yard.over(true))
##
## KINDS   ogre    combo whose third blow comes late; leaps and lands with a shock wave (jump over it); throws rocks (hit them and they fly back)
##         bull    charges: let it run into a wall, then it is dizzy and open; stamps; later it charges twice
##         lich    keeps away, balls of magic (hit them back: only that opens it), spikes under your feet, calls skeletons
##         golem   sweeping beam, slam, falling rocks; only its glowing back can be hurt
##         captain a duel: shield, quick combo, lunge, a red blow that cannot be blocked, later a whirl
##         slimeking leaps after you, wave on landing, falls apart into small ones
##         mech    bolts, beam, rocks from above          dragon  flies, fans of fire, dives, burning ground
## SETTINGS besides those of foe.gd
##     title    the name over the bar            arena   how near (metres) you come before it wakes, the gates shut and the bar appears
##     gates    [[Vector3, yaw, width], ...]     doorways it shuts with a wall of mist while it lives (3.2 m high)
##     phases   [{"below": 0.5, ...}, ...]       when only that share of its hearts is left: any settings of foe.gd to change, attacks (a new list),
##              "more" (attacks to add), "calls_in": ["skeleton", 2], "falls_apart": true, "do": func(boss)
##     armour   the share of a hit that counts normally (0: none at all)    weak   "back" "head" or "": where hits count in full
##              dizzy (mode "open") it has no armour: a wall after a charge, its own shot sent back, a parry when it is light enough
##     heals    true: whole again when the player died and comes back      letters  words for Lib.font, the letters of its name
## BLOWS   besides those of foe.gd: "do": "summon" (what: ["skeleton", 2], most: 4), "rain" (count marked places, rocks fall on them), "warp" (vanishes, stands elsewhere)
##         and shot "beam" for "do": "shoot".
## SIGNALS opened(boss) the fight begins, phase(boss, number), died(boss), went_home(boss) the player died and it is whole again
## NOT TRIED YET   weak "head", heals false, "do": func(boss) in a phase, two bosses at once (their bars would lie over each other).

signal opened(boss)
signal phase(boss, number: int)
signal went_home(boss)

const BOSSES := {
	"ogre": {"look": ["ultimate_monsters/orc_skull", "ultimate_monsters/orc", "ultimate_monsters/bluedemon"], "title": "Gruntash the Hungry", "tall": 3.6, "wide": 1.0, "hearts": 20.0, "weight": 9.0, "poise": 7.0, "walk": 1.7, "run": 3.6, "turn": 3.2, "gap": 1.1,
		"attacks": [
			{"name": "one", "clip": "attack1", "wind": 0.8, "reach": 2.9, "arc": 140.0, "hurts": 0.15, "rest": 0.12, "then": "two", "push": 5.0, "dash": 3.0},
			{"name": "two", "clip": "attack2", "wind": 0.5, "reach": 2.9, "arc": 140.0, "hurts": 0.15, "rest": 0.12, "then": "three", "push": 5.0, "odds": 0.0, "dash": 3.0},
			{"name": "three", "clip": "heavy", "wind": 1.15, "late": 0.35, "reach": 3.2, "arc": 120.0, "hurts": 0.24, "rest": 1.7, "push": 9.0, "odds": 0.0, "red": true, "mark": true},
			{"name": "leap", "do": "leap", "clip": "heavy", "wind": 0.9, "air": 0.85, "near": 4.0, "far": 14.0, "reach": 2.6, "wave": 9.0, "hurts": 0.22, "rest": 1.4, "mark": true, "red": true, "wait": 4.0, "push": 8.0},
			{"name": "rock", "do": "shoot", "shot": "rock", "clip": "throw", "wind": 0.9, "near": 5.5, "far": 20.0, "hurts": 0.16, "rest": 0.7, "wait": 2.0, "with": {"tall": 1.1, "wide": 0.55}}],
		"phases": [{"below": 0.5, "run": 4.4, "gap": 0.7, "tint": Color(1.0, 0.35, 0.25), "more": [{"name": "rain", "do": "rain", "clip": "cheer", "wind": 1.0, "far": 20.0, "count": 6, "rest": 1.0, "wait": 9.0, "hurts": 0.14}]}]},
	"bull": {"look": ["ultimate_animated_animals/bull"], "title": "Old Thunderhoof", "tall": 2.7, "wide": 1.0, "hearts": 14.0, "weight": 8.0, "poise": 99.0, "walk": 1.8, "run": 4.6, "turn": 3.4, "gap": 1.0, "press": false, "armour": 0.35,
		"attacks": [
			{"name": "charge", "do": "charge", "wind": 1.1, "dash": 11.5, "long": 26.0, "near": 3.5, "far": 26.0, "reach": 1.4, "hurts": 0.24, "push": 11.0, "open": 3.2, "rest": 0.8, "mark": true, "red": true, "odds": 2.0},
			{"name": "butt", "wind": 0.6, "reach": 2.6, "arc": 100.0, "hurts": 0.14, "push": 8.0, "rest": 0.7},
			{"name": "stamp", "do": "slam", "clip": "attack2", "wind": 0.95, "reach": 2.6, "wave": 8.0, "hurts": 0.16, "rest": 1.0, "mark": true, "wait": 5.0, "push": 7.0}],
		"phases": [{"below": 0.5, "gap": 0.6, "tint": Color(1.0, 0.3, 0.2), "more": [{"name": "charge twice", "do": "charge", "wind": 0.8, "dash": 12.5, "long": 26.0, "near": 3.5, "far": 26.0, "reach": 1.4, "hurts": 0.22, "push": 11.0, "open": 2.6, "rest": 0.15, "then": "charge", "mark": true, "red": true, "odds": 2.0}]}]},
	"lich": {"look": ["skeletons_1.0/skeleton_mage"], "title": "Morvane the Pale", "tall": 2.5, "wide": 0.6, "hearts": 13.0, "weight": 3.0, "poise": 99.0, "walk": 1.6, "run": 3.2, "keep": 8.0, "gap": 1.1, "armour": 0.25, "bleeds": "magic", "holds": {"right": "skeletons_1.0/skeleton_staff"},
		"attacks": [
			{"name": "ball", "do": "shoot", "shot": "magic", "clip": "cast", "wind": 0.9, "far": 22.0, "hurts": 0.15, "rest": 0.6, "with": {"wide": 0.4, "orb": 0.4, "speed": 9.0}, "odds": 2.0},
			{"name": "spikes", "do": "shoot", "shot": "spikes", "clip": "cast", "wind": 0.8, "far": 20.0, "count": 5, "spread": 34.0, "hurts": 0.16, "rest": 0.8, "wait": 4.0},
			{"name": "warp", "do": "warp", "clip": "cheer", "wind": 0.45, "hit": 0.35, "far": 3.6, "rest": 0.3, "wait": 3.0, "odds": 3.0},
			{"name": "call", "do": "summon", "clip": "cheer", "wind": 1.0, "far": 24.0, "what": ["bones", 2], "most": 3, "rest": 1.0, "wait": 14.0}],
		"phases": [{"below": 0.5, "gap": 0.7, "tint": Color(0.7, 0.3, 1.0), "calls_in": ["skeleton", 1], "more": [{"name": "fan", "do": "shoot", "shot": "magic", "clip": "cast", "wind": 1.0, "far": 20.0, "count": 5, "spread": 70.0, "hurts": 0.12, "rest": 0.9, "wait": 5.0, "with": {"home": 0.0}}]}]},
	"golem": {"look": ["animated_mech/george", "animated_mech/leela", "animated_mech/mike"], "title": "The Iron Warden", "tall": 3.8, "wide": 1.1, "hearts": 13.0, "weight": 20.0, "poise": 99.0, "walk": 1.4, "run": 2.6, "turn": 1.5, "gap": 1.3, "armour": 0.0, "weak": "back", "burns": false,
		"attacks": [
			{"name": "beam", "do": "shoot", "shot": "beam", "clip": "shoot", "wind": 0.6, "hit": 2.3, "near": 2.5, "far": 18.0, "hurts": 0.18, "rest": 1.5, "wait": 5.0, "odds": 2.0, "red": true},
			{"name": "slam", "do": "slam", "clip": "heavy", "wind": 1.1, "reach": 3.4, "wave": 7.0, "hurts": 0.2, "rest": 2.0, "mark": true, "push": 8.0},
			{"name": "swing", "clip": "attack1", "wind": 0.8, "reach": 3.0, "arc": 150.0, "hurts": 0.16, "rest": 1.0, "push": 7.0}],
		"phases": [{"below": 0.45, "turn": 1.9, "gap": 0.9, "tint": Color(1.0, 0.45, 0.2), "more": [{"name": "rain", "do": "rain", "clip": "cheer", "wind": 1.0, "far": 24.0, "count": 7, "rest": 1.4, "wait": 8.0, "hurts": 0.14}]}]},
	"captain": {"look": ["adventurers_1.0/knight", "ultimate_animated_characters/knight_golden_male"], "title": "Captain Aldred", "tall": 2.3, "wide": 0.55, "hearts": 15.0, "weight": 3.0, "poise": 3.5, "walk": 1.8, "run": 4.4, "guard": 1.0, "gap": 0.9,
		"holds": {"right": "adventurers_1.0/sword_2handed_color", "left": "adventurers_1.0/shield_spikes_color"},
		"attacks": [
			{"name": "one", "clip": "attack2", "wind": 0.55, "reach": 2.2, "hurts": 0.13, "rest": 0.1, "then": "two", "dash": 4.0},
			{"name": "two", "clip": "attack1", "wind": 0.45, "reach": 2.2, "arc": 170.0, "hurts": 0.13, "rest": 0.9, "odds": 0.0, "dash": 4.0},
			{"name": "lunge", "do": "lunge", "clip": "attack3", "wind": 0.75, "hit": 0.35, "near": 2.5, "far": 6.0, "reach": 1.3, "dash": 11.0, "hurts": 0.18, "rest": 1.1, "wait": 3.0, "mark": true},
			{"name": "red", "clip": "slam", "wind": 1.1, "reach": 2.6, "hurts": 0.28, "rest": 1.5, "red": true, "mark": true, "wait": 5.0, "push": 9.0}],
		"phases": [{"below": 0.5, "guard": 0.4, "run": 5.2, "gap": 0.6, "tint": Color(1.0, 0.5, 0.2), "more": [{"name": "whirl", "do": "spin", "clip": "slam", "wind": 0.9, "hit": 1.6, "reach": 2.3, "dash": 4.2, "far": 6.0, "hurts": 0.14, "rest": 1.8, "red": true, "mark": true, "wait": 6.0}]}]},
	"slimeking": {"look": ["slime/slime_3f97fc43", "ultimate_monsters/pinkblob"], "title": "King Gloop", "tall": 3.0, "wide": 1.3, "hearts": 16.0, "weight": 7.0, "poise": 99.0, "walk": 2.0, "run": 3.0, "hops": 0.8, "soft": true, "touch": 0.1, "press": true, "gap": 1.2, "bleeds": "splash",
		"attacks": [
			{"name": "leap", "do": "leap", "wind": 0.9, "air": 0.9, "near": 1.0, "far": 13.0, "reach": 2.4, "wave": 7.0, "hurts": 0.18, "rest": 1.5, "mark": true, "push": 8.0},
			{"name": "spit", "do": "shoot", "shot": "fire", "wind": 0.8, "near": 4.0, "far": 14.0, "count": 4, "spread": 40.0, "hurts": 0.06, "rest": 0.8, "wait": 6.0, "with": {"colour": Color(0.5, 1.0, 0.3)}}],
		"phases": [{"below": 0.66, "calls_in": ["slime", 2], "gap": 1.0}, {"below": 0.33, "calls_in": ["slime", 3], "gap": 0.7, "tint": Color(1.0, 0.3, 0.4)}]},
	"mech": {"look": ["ultimatespacekit/mech_finnthefrog", "ultimatespacekit/mech_raetheredpanda", "ultimatespacekit/mech_barbarathebee"], "title": "Unit 9", "tall": 3.8, "wide": 1.1, "hearts": 18.0, "weight": 20.0, "poise": 8.0, "walk": 1.8, "run": 3.0, "keep": 7.0, "gap": 1.0, "burns": false,
		"attacks": [
			{"name": "bolts", "do": "shoot", "shot": "bolt", "clip": "shoot", "wind": 0.7, "far": 24.0, "count": 6, "each": 0.13, "hurts": 0.06, "rest": 0.9, "odds": 2.0},
			{"name": "beam", "do": "shoot", "shot": "beam", "clip": "shoot", "wind": 0.6, "hit": 2.3, "far": 18.0, "hurts": 0.18, "rest": 1.3, "wait": 6.0, "red": true},
			{"name": "stamp", "do": "slam", "clip": "kick", "wind": 0.8, "reach": 3.0, "hurts": 0.18, "rest": 1.2, "mark": true, "push": 10.0}],
		"phases": [{"below": 0.5, "gap": 0.6, "tint": Color(1.0, 0.3, 0.1), "more": [{"name": "rain", "do": "rain", "clip": "cheer", "wind": 0.9, "far": 24.0, "count": 8, "rest": 1.2, "wait": 7.0, "hurts": 0.14}]}]},
	"dragon": {"look": ["ultimate_monsters/dragon_evolved", "ultimate_monsters/dragon"], "title": "Vharok, Ember of the Mountain", "tall": 3.4, "wide": 1.2, "hearts": 16.0, "weight": 9.0, "poise": 99.0, "flies": 1.0, "walk": 2.4, "run": 4.4, "keep": 6.0, "gap": 1.0, "bleeds": "sparks", "burns": false,
		"attacks": [
			{"name": "fan", "do": "shoot", "shot": "fireball", "clip": "attack1", "wind": 0.9, "far": 22.0, "count": 5, "spread": 60.0, "hurts": 0.12, "rest": 0.8, "odds": 2.0},
			{"name": "dive", "do": "lunge", "clip": "attack2", "wind": 1.0, "hit": 0.75, "near": 3.0, "far": 12.0, "reach": 1.4, "dash": 13.0, "hurts": 0.2, "push": 9.0, "rest": 2.2, "mark": true, "red": true, "wait": 4.0},
			{"name": "burn", "do": "shoot", "shot": "fire", "clip": "attack1", "wind": 0.9, "far": 20.0, "count": 5, "spread": 40.0, "hurts": 0.07, "rest": 1.0, "wait": 7.0},
			{"name": "bite", "clip": "attack2", "wind": 0.6, "reach": 2.6, "hurts": 0.15, "rest": 0.9, "push": 7.0}],
		"phases": [{"below": 0.5, "gap": 0.6, "run": 5.4, "tint": Color(1.0, 0.4, 0.1), "more": [{"name": "rain", "do": "rain", "clip": "cheer", "wind": 1.0, "far": 24.0, "count": 8, "rest": 1.2, "wait": 8.0, "hurts": 0.14}]}]},
}

var title := ""
var arena := 12.0
var gates := []
var phases := []
var armour := 1.0
var weak := ""
var heals := true
var letters := "lilita one"  ## the letters of its name, words for Lib.font

var at_phase := 0
var fighting := false
var helpers := []
var middle := Vector3.ZERO
var _whole := {}  # its settings before any phase changed them
var _shut := []
var _screen: CanvasLayer
var _gem: Node3D


func _init(kind_ := "ogre", change := {}) -> void:
	var all: Dictionary = BOSSES.get(kind_, {}).duplicate(true)
	all.merge(change, true)
	if not all.has("calls"):
		all.calls = 0.0
	if not all.has("leash"):
		all.leash = 200.0
	if not all.has("nerve"):
		all.nerve = 60.0
	super(kind_, all)
	if names == kind_ and title:
		names = title


func _ready() -> void:
	does = "stand"
	super()
	middle = global_position
	if weak and Marks.seen:
		_show_weak()


# ---- the fight as a whole ------------------------------------------------------------------------------------------------------
func _physics_process(d: float) -> void:
	super(d)
	if dead or not is_instance_valid(Yard.me):
		return
	if mode == "roar":
		wish = Vector3.ZERO
		watch = Yard.me.global_position
		if time > 1.7:
			cool = 0.4
			_go("chase")
	elif not fighting and mode == "calm" and clock % 6 == 0 and _alert >= 0.0:
		var to := Yard.me.global_position - middle
		if Vector2(to.x, to.z).length() < arena and absf(to.y) < 5.0 and _fine(Yard.me):
			open_fight()


## Shut the arena, show the name, roar, go. Called by itself when you come within arena metres of its place.
func open_fight() -> void:
	if fighting or dead:
		return
	fighting = true
	target = Yard.me
	known = Yard.me.global_position
	lost = 0.0
	_deaths = Yard.deaths
	if _whole.is_empty():
		for k in ["attacks", "run", "walk", "gap", "turn", "tint", "guard", "armour", "weak", "keep", "press"]:
			_whole[k] = get(k).duplicate(true) if get(k) is Array else get(k)
	for g in gates:
		_shut.append(_mist(g[0], g[1], g[2] if g.size() > 2 else 3.0))
	safe = 1.7
	_go("roar")
	_roar(1.0)
	if Marks.seen and _screen == null:
		_screen = CanvasLayer.new()
		_screen.layer = 5
		var b := Bar.new()
		b.boss = self
		_screen.add_child(b)
		add_child(_screen)
	opened.emit(self)
	noticed.emit(self)


## What foe.gd does when it notices somebody: a boss opens its fight instead.
func wake(who: Node3D, by_friend := false) -> void:
	if who == Yard.me and not fighting:
		open_fight()
	elif fighting:
		super(who, by_friend)


func _notice() -> void:
	_alert = minf(0.0, _alert + 0.1)


func _go(to: String) -> void:
	if to in ["home", "search", "calm"] and fighting:
		if target == null or not _fine(target):
			_give_up()
			to = "home"
		else:
			to = "chase"
			lost = 0.0
			_stuck = 0.0
	super(to)


## The player is dead: all as it was before.
func _give_up() -> void:
	fighting = false
	target = null
	_alert = -1.5
	_open_gates()
	for h in helpers:
		if is_instance_valid(h):
			Marks.burst(get_parent(), h.global_position, "smoke", 1.0)
			Yard.forget(h)
			h.queue_free()
	helpers.clear()
	if _screen:
		_screen.queue_free()
		_screen = null
	if heals:
		hearts = hearts_max
		at_phase = 0
		for k in _whole:
			set(k, _whole[k].duplicate(true) if _whole[k] is Array else _whole[k])
		Marks.glow(body, tint, 0.0)
	went_home.emit(self)


func _open_gates() -> void:
	for g in _shut:
		if is_instance_valid(g):
			g.queue_free()
	_shut.clear()


func _die(why: String, push: Vector3) -> void:
	super(why, push)
	_open_gates()
	for h in helpers:
		if is_instance_valid(h) and not h.dead:
			h.hearts = 0.0
			h._die("its master is gone", Vector3.ZERO)
	for i in 3:
		Marks.wave(get_parent(), global_position, 4.0 + 3.0 * i, 0.7 + 0.25 * i, Color(1.0, 0.85, 0.4))
	Marks.burst(get_parent(), global_position + Vector3(0, 0.5 * tall, 0), "stars", 3.0)


func _roar(strength: float) -> void:
	Marks.wave(self, global_position, 7.0 * strength, 0.7, Color(1.0, 0.8, 0.5), 0.5)
	Marks.burst(self, global_position, "dust", 2.5 * strength)


func take_hit(amount = 0.25, from = null, why := "", push := 3.0) -> bool:
	if mode == "roar":
		return false
	var got: bool = super(amount, from, why, push)
	if got and not dead and at_phase < phases.size() and hearts <= phases[at_phase].below * hearts_max:
		_next_phase()
	return got


func _show_bar() -> void:
	pass  # it has the big one


func _next_phase() -> void:
	var p: Dictionary = phases[at_phase]
	at_phase += 1
	_unmark()
	safe = 1.7
	_go("roar")
	_roar(1.4)
	for k in p:
		if k == "attacks" or k == "more":
			attacks = (p[k] if k == "attacks" else attacks + p[k]).duplicate(true)
			_tune()
		elif k == "calls_in":
			_call_in(p[k], 99)
		elif k == "do":
			p[k].call(self)
		elif k != "below":
			set(k, p[k])
	for who in _enemies():  # it throws you back
		var off := _flat(who.global_position - global_position)
		if off.length() < wide + 2.5:
			if who.has_method("launch"):
				who.launch(off.normalized() * 8.0 + Vector3(0, 4.0, 0))
			elif "velocity" in who:
				who.velocity = off.normalized() * 8.0 + Vector3(0, 4.0, 0)
	phase.emit(self, at_phase)


func _call_in(what: Array, most: int) -> void:
	helpers = helpers.filter(func(h): return is_instance_valid(h) and not h.dead)
	for i in what[1]:
		if helpers.size() >= most:
			return
		var a := randf() * TAU
		var p := global_position + Vector3(cos(a), 0, sin(a)) * (wide + randf_range(2.0, 3.5))
		_ray.from = p + Vector3(0, 2.0, 0)
		_ray.to = p - Vector3(0, 4.0, 0)
		var hit := _space.intersect_ray(_ray)
		if hit.is_empty() or not _open_to(hit.position):
			p = global_position + forward() * 0.1
		else:
			p = hit.position
		var h: CharacterBody3D = load("res://kit/foe.gd").new(what[0], {"does": "stand", "side": side, "level": _k.level, "nerve": 60.0, "leash": 200.0, "calls": 0.0})
		h.position = p + Vector3(0, 0.05, 0)
		get_parent().add_child(h)
		Marks.burst(get_parent(), p + Vector3(0, 0.5, 0), "smoke", 1.2)
		h.wake(target)
		helpers.append(h)


# ---- where it can be hurt ----------------------------------------------------------------------------------------------------------
func _worth(lose: float, at: Vector3) -> float:
	if mode == "open":
		return 1.4 * lose
	if weak == "back" and forward().dot(_flat(at - global_position).normalized()) < -0.2:
		return 1.3 * lose
	if weak == "head" and at.y - global_position.y > 0.6 * tall:
		return 1.3 * lose
	return lose * armour


func _show_weak() -> void:
	_gem = Node3D.new()
	add_child(_gem)
	_gem.position = Vector3(0, 0.62 * tall, 0.8 * wide) if weak == "back" else Vector3(0, 1.02 * tall, 0)
	for i in 5:
		var m := MeshInstance3D.new()
		var p := PrismMesh.new()
		p.size = Vector3(0.16, 0.5 + 0.12 * (i % 3), 0.16) * tall * 0.28
		m.mesh = p
		var c := StandardMaterial3D.new()
		c.albedo_color = Color(0.2, 0.85, 1.0)
		c.emission_enabled = true
		c.emission = Color(0.15, 0.75, 1.0)
		c.emission_energy_multiplier = 2.2
		c.roughness = 0.2
		m.material_override = c
		m.rotation = Vector3(0.9 if weak == "back" else 0.0, 0, 0) + Vector3(0.5 * sin(i * 1.9), i * 1.3, 0.5 * cos(i * 2.3))
		m.position = Vector3(0.16 * tall * 0.3 * sin(i * 2.4), 0.12 * tall * 0.3 * cos(i * 2.4), 0)
		_gem.add_child(m)
	var l := OmniLight3D.new()
	l.light_color = Color(0.3, 0.85, 1.0)
	l.light_energy = 1.5
	l.omni_range = 4.0
	_gem.add_child(l)


# ---- its own blows ----------------------------------------------------------------------------------------------------------------------
func _strike_now() -> void:
	match now.do:
		"summon":
			_call_in(now.what, now.get("most", 4))
		"rain":
			for i in now.count:
				var a := randf() * TAU
				var p := middle + Vector3(cos(a), 0, sin(a)) * arena * 0.85 * sqrt(randf())
				if i == 0 and _fine(target):
					p = target.global_position
				Shots.fire("falling", get_parent(), p, p, {"by": self, "side": side, "hurts": now.hurts, "wait": 0.9 + 0.13 * i, "why": "hit by a falling rock"})
		"warp":
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5 * tall, 0), "magic", 2.0)
			var best := global_position
			var most := -1.0
			for i in 6:
				var a := randf() * TAU
				var p := middle + Vector3(cos(a), 0, sin(a)) * arena * randf_range(0.3, 0.75)
				_ray.from = p + Vector3(0, 2.5, 0)
				_ray.to = p - Vector3(0, 3.0, 0)
				var hit := _space.intersect_ray(_ray)
				var far_ := p.distance_to(target.global_position) if _fine(target) else 0.0
				if hit and absf(hit.position.y - middle.y) < 1.0 and far_ > most:
					most = far_
					best = hit.position
			global_position = best
			Marks.burst(get_parent(), global_position + Vector3(0, 0.5 * tall, 0), "magic", 2.0)
		_:
			super()


func _choose(to: Vector3) -> Dictionary:
	var a := super(to)
	if a and a.do == "summon":
		helpers = helpers.filter(func(h): return is_instance_valid(h) and not h.dead)
		if helpers.size() >= a.get("most", 4):
			return {}
	return a


# a shot of its own came back
func returned(_by) -> void:
	stun(3.0)


# ---- for wants() -------------------------------------------------------------------------------------------------------------------------
func to_go(reach: float, per_heart: float) -> float:
	var out: float = left(reach, per_heart)
	if weak == "back" and mode != "open" and is_instance_valid(Yard.me):
		out += 1.5 * (1.0 + forward().dot(_flat(Yard.me.global_position - global_position).normalized()))
	return out


func want(reach := 1.7, per_heart := 4.0) -> Dictionary:
	return {"what": "beat %s" % names, "verb": "beat", "at": self, "radius": reach + wide, "far": func(): return to_go(reach, per_heart)}


# ---- how it looks -------------------------------------------------------------------------------------------------------------------------
func _process(d: float) -> void:
	super(d)
	if body and mode == "roar" and not dead:
		_clip("cheer", 1.0)
		body.scale = Vector3.ONE * (1.0 + 0.05 * sin(minf(time * 3.0, PI)))
	elif body and not soft:
		body.scale = Vector3.ONE
	if _gem:
		_gem.scale = Vector3.ONE * (1.0 + 0.12 * sin(_age * 5.0))
		_gem.visible = not dead


## A wall of mist in a doorway: solid, seen from both sides, gone when the fight is over.
func _mist(at: Vector3, yaw: float, wide_: float) -> Node3D:
	var b := StaticBody3D.new()
	var c := CollisionShape3D.new()
	c.shape = BoxShape3D.new()
	c.shape.size = Vector3(wide_, 3.2, 0.4)
	c.position.y = 1.6
	b.add_child(c)
	b.position = at
	b.rotation.y = yaw
	get_parent().add_child(b)
	if Marks.seen:
		var m := MeshInstance3D.new()
		m.mesh = QuadMesh.new()
		m.mesh.size = Vector2(wide_, 3.2)
		m.position.y = 1.6
		m.material_override = Marks._paint("mist", MIST)
		m.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		b.add_child(m)
	return b


const MIST := """
shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never;
float h(vec2 p) { return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5); }
float n(vec2 p) {
	vec2 i = floor(p);
	vec2 f = smoothstep(0.0, 1.0, fract(p));
	return mix(mix(h(i), h(i + vec2(1, 0)), f.x), mix(h(i + vec2(0, 1)), h(i + vec2(1, 1)), f.x), f.y);
}
void fragment() {
	vec2 p = UV * vec2(4.0, 5.0);
	float a = n(p + vec2(TIME * 0.3, TIME * 0.9)) * 0.6 + n(p * 2.3 - vec2(TIME * 0.5, -TIME * 1.3)) * 0.4;
	float edge = smoothstep(0.0, 0.12, UV.x) * smoothstep(0.0, 0.12, 1.0 - UV.x);
	ALBEDO = mix(vec3(0.75, 0.82, 0.9), vec3(1.0, 0.85, 0.55), a * a) * (0.7 + 0.6 * a);
	ALPHA = clamp(0.45 + 0.6 * a, 0.0, 1.0) * mix(0.75, 1.0, edge);
}
"""


## Name and health across the bottom of the screen.
class Bar extends Control:
	var boss
	var shown := 0.0
	var was := 1.0
	var letters: Font

	func _ready() -> void:
		set_anchors_preset(Control.PRESET_FULL_RECT)
		mouse_filter = Control.MOUSE_FILTER_IGNORE
		letters = Lib.font(boss.letters)

	func _process(d: float) -> void:
		shown = minf(1.0, shown + d * 1.2)
		var k: float = boss.hearts / boss.hearts_max
		was = maxf(k, move_toward(was, k, d * 0.25))
		if boss.dead and boss.time > 1.6:
			modulate.a = maxf(0.0, modulate.a - d * 3.0)
		queue_redraw()

	func _draw() -> void:
		var s := get_viewport_rect().size
		var w := s.x * 0.66
		var high := maxf(12.0, s.y * 0.03)
		var at := Vector2((s.x - w) / 2.0, s.y * 0.92)
		var big := int(s.y * 0.05)
		draw_string_outline(letters, at - Vector2(0, high * 0.55), boss.title, HORIZONTAL_ALIGNMENT_CENTER, w, big, int(big * 0.35), Color(0.05, 0.02, 0.02))
		draw_string(letters, at - Vector2(0, high * 0.55), boss.title, HORIZONTAL_ALIGNMENT_CENTER, w, big, Color(1.0, 0.92, 0.75))
		draw_rect(Rect2(at - Vector2(3, 3), Vector2(w + 6, high + 6)), Color(0.05, 0.03, 0.03, 0.9))
		draw_rect(Rect2(at, Vector2(w, high)), Color(0.25, 0.08, 0.08))
		draw_rect(Rect2(at, Vector2(w * was * shown, high)), Color(1.0, 0.85, 0.5))
		var k: float = boss.hearts / boss.hearts_max * shown
		draw_rect(Rect2(at, Vector2(w * k, high)), Color(0.8, 0.12, 0.1))
		draw_rect(Rect2(at, Vector2(w * k, high * 0.4)), Color(1.0, 0.4, 0.3, 0.55))
		for p in boss.phases:
			draw_rect(Rect2(at + Vector2(w * p.below - 1.0, 0), Vector2(2, high)), Color(0.05, 0.03, 0.03))
		draw_rect(Rect2(at - Vector2(3, 3), Vector2(w + 6, high + 6)), Color(0.85, 0.7, 0.4), false, 2.0)
