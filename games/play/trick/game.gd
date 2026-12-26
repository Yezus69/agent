extends "res://play/duel/game.gd"
## TRICK. A duel against a foe that can be hurt in one way only (see foe.gd). Which one, only trying and thinking can tell.
## Foes from APART on have pairs of conditions that no other foe has.

const Tricky := preload("res://play/trick/foe.gd")
const WHEN := ["after", "wind", "dizzy"]
const WHERE := ["back", "left", "right"]
const WHAT := ["heavy", "jump", "third"]
const NEVER := [["back", "jump"], ["left", "heavy"], ["right", "third"], ["after", "jump"], ["wind", "heavy"], ["back", "after"], ["left", "wind"], ["dizzy", "third"]]


static func trick_of(id: int) -> Dictionary:
	var c := RandomNumberGenerator.new()
	c.seed = id * 104729 + 5
	var parts := []
	if id >= APART:
		parts = NEVER[c.randi() % NEVER.size()]
	else:
		var dice := c.randf()
		if dice < 0.15:
			return {}
		while true:
			var groups := [WHEN, WHERE, WHAT]
			groups.remove_at(c.randi() % 3)
			parts = [groups[0][c.randi() % 3], groups[1][c.randi() % 3]]
			if dice < 0.6:
				parts = [parts[c.randi() % 2]]
			if parts.size() == 1 or not NEVER.any(func(p): return parts[0] in p and parts[1] in p):
				break
	var t := {}
	for p in parts:
		t["when" if p in WHEN else "where" if p in WHERE else "what"] = p
	return t


static func habits_of(id: int, hard: float) -> Dictionary:
	var h: Dictionary = super(id, hard)
	var c := RandomNumberGenerator.new()
	c.seed = id * 31 + 7
	h.secret = ""
	h.erase("weak")
	h.turn = c.randf_range(3.5, 7.0)
	h.trick = trick_of(id)
	h.hearts = lerpf(5.0, 30.0, hard) * c.randf_range(0.8, 1.2) * (1.0 if h.trick.is_empty() else 0.55 if h.trick.size() == 1 else 0.35)
	for a in h.attacks:
		if h.trick.get("when") == "dizzy":
			a.red = false
		elif h.trick:
			a.rest += 0.4
	if h.trick.get("where"):
		h.turn = c.randf_range(1.6, 2.6)
	return h


func _habits() -> Dictionary:
	return habits_of(Yard.number / 64, Yard.hard)


func _foe() -> CharacterBody3D:
	return Tricky.new("", habits)


func lore() -> String:
	return " ".join(["when", "where", "what"].map(func(k): return habits.trick.get(k, "")).filter(func(w): return w != ""))


func counsel() -> String:
	if foe.dead or hero.mode == "dead":
		return ""
	var wave := ring_in()
	if wave >= 0.0 and wave < 0.25:
		return "jump"
	var t := harm_in()
	if t >= 0.0:
		return "" if t > 0.22 else "raise the shield" if foe.trick.get("when") == "dizzy" else "roll"
	return ""


func facts() -> PackedFloat32Array:
	var o := super()
	o[27] = (WHEN.find(foe.trick.get("when", "")) + 1) + 4 * (WHERE.find(foe.trick.get("where", "")) + 1) + 16 * (WHAT.find(foe.trick.get("what", "")) + 1)
	return o
