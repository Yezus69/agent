extends RefCounted
## WHAT ONE HAS: goods that are used up, tools that stay, and what can be made of them.

const Look := preload("res://kit/look.gd")
const Things := preload("res://play/wreck_island/things.gd")
const GOODS := ["wood", "stone", "fibre", "rope", "tar", "raw", "meat", "berries", "coconut"]
const ICONS := {"wood": "log", "stone": "stone-block", "fibre": "wheat", "rope": "rope-coil", "tar": "gooey-daemon", "raw": "meat", "meat": "chicken-leg", "berries": "cherry", "coconut": "fruit-tree",
	"axe": "wood-axe", "spear": "spear-hook", "torch": "torch", "flint": "small-fire", "pot": "cauldron", "skin": "water-drop", "fire": "campfire", "bed": "sleepy", "sail": "sailboat"}
const TINTS := {"wood": Color("c98d52"), "stone": Color("b8bec6"), "fibre": Color("b9c95a"), "rope": Color("d9b878"), "tar": Color("7f7790"), "raw": Color("e2685a"), "meat": Color("d98a4a"), "berries": Color("d2476e"), "coconut": Color("8fbf62"),
	"axe": Color("dfe5ea"), "spear": Color("dfe5ea"), "torch": Color("ffb347"), "flint": Color("ffd27a"), "pot": Color("aab4c2"), "skin": Color("6fc3f0"), "fire": Color("ff9a48"), "bed": Color("9fd07a"), "sail": Color("f1e4c4")}
const NAMES := {"wood": "wood", "stone": "stone", "fibre": "fibre", "rope": "rope", "tar": "tar", "raw": "raw meat", "meat": "roast meat", "berries": "berries", "coconut": "coconut"}
const RECIPES := [
	{"id": "axe", "name": "Stone axe", "needs": {"wood": 1, "stone": 1, "fibre": 1}, "say": "Fells trees and keeps wolves away."},
	{"id": "rope", "name": "Rope", "needs": {"fibre": 3}, "say": "Lashes the logs of a raft."},
	{"id": "fire", "name": "Camp fire", "needs": {"stone": 2, "wood": 2}, "say": "Warmth, roast meat, no wolves."},
	{"id": "torch", "name": "Torch", "needs": {"wood": 1, "fibre": 1}, "say": "Light in the cave. Beasts fear it."},
	{"id": "spear", "name": "Spear", "needs": {"wood": 2, "stone": 1, "fibre": 1}, "say": "Reaches far and stings."},
	{"id": "bed", "name": "Bed of leaves", "needs": {"wood": 1, "fibre": 2}, "say": "Sleep through the night. Wake here."},
]

var g: Node3D
var goods := {}
var axe := false
var spear := false
var flint := false
var pot := false
var skin := -1  # swigs of water, -1: no skin
var torch := 0.0  # seconds it still burns
var burning := false
var _lamp: Node3D
var _flame_on := false
var _worn := ""
var _told := 0.0


func _init(game: Node3D) -> void:
	g = game
	for k in GOODS:
		goods[k] = 0


func has(what: String, n := 1) -> bool:
	return goods[what] >= n


func add(what: String, n := 1) -> void:
	goods[what] += n
	g.screen.got(what, n)


func spend_one(what: String) -> bool:
	if goods[what] < 1:
		return false
	goods[what] -= 1
	return true


func torch_lit() -> bool:
	return burning and torch > 0.0


func needs(id: String) -> Dictionary:
	for q in RECIPES:
		if q.id == id:
			var o: Dictionary = q.needs.duplicate()
			if Yard.hard > 0.5:  # a hard island asks for more
				for k in {"rope": ["fibre"], "fire": ["stone"], "axe": ["fibre"]}.get(id, []):
					o[k] += 1
			return o
	return {}


func can(id: String) -> bool:
	var q := needs(id)
	return q.keys().all(func(k): return goods[k] >= q[k]) and not (id == "axe" and axe or id == "spear" and spear)


## The first thing that is missing for it: [what, how many], or [].
func lacks(id: String) -> Array:
	var q := needs(id)
	for k in q:
		if goods[k] < q[k]:
			return [k, q[k] - goods[k]]
	return []


func make(id: String) -> bool:
	if not can(id):
		g.screen.say("You already have it." if id == "axe" and axe or id == "spear" and spear else "Something is missing.", "cancel")
		return false
	if id in ["fire", "bed"] and not g.room_for(id):
		return false
	var q := needs(id)
	for k in q:
		goods[k] -= q[k]
	Yard.did("craft")
	Look.burst("shine", g.hero.global_position + Vector3(0, 1.2, 0))
	match id:
		"axe":
			axe = true
			show_tools()
		"spear":
			spear = true
			show_tools()
		"rope":
			add("rope")
		"torch":
			torch = minf(torch + lerpf(150.0, 80.0, Yard.hard), 240.0)
			if flint or g.near_fire(4.0):
				burning = true
				Yard.did("light")
			else:
				g.screen.say("Light it at a fire, or with a flint.", "torch")
			show_tools()
		"fire", "bed":
			g.set_up(id)
	g.made(id)
	return true


## What the hands hold: the axe or the spear, and a burning torch in the other one.
func show_tools(prefer := "") -> void:
	var h = g.hero
	var right := "spear" if spear and prefer != "axe" else "axe" if axe else ""
	if right != _worn:
		_worn = right
		h.wear("sword" if right else "fists", {"axe": "survival/axe", "spear": "spear/spear_f3f8ae18"}.get(right, ""))
		h.s.power = 0.36 if right == "spear" else 0.25 if right == "axe" else 0.13
		h.s.reach = 2.1 if right == "spear" else 1.55
		_flame_on = false
	if torch_lit() != _flame_on:
		_flame_on = torch_lit()
		h.look.hold("left", "survival/woodentorch" if _flame_on else "")
		if _lamp == null and _flame_on:
			_lamp = Look.lamp("torch", g, Vector3.ZERO, {"model": false, "reach": 12.0, "power": 1.3, "color": Color("ffc78e")})
		if _lamp:
			_lamp.on = _flame_on


func tick(d: float) -> void:
	if burning:
		torch -= d * (1.0 + 2.0 * g.sky.storm * float(not g.in_cave()))
		if torch <= 0.0:
			torch = 0.0
			burning = false
			g.screen.say("Your torch has burnt down.", "torch")
			show_tools()


## Where the flame sits: at the tip of the torch in the hand.
func follow() -> void:
	if _lamp == null or not _flame_on:
		return
	var held = g.hero.look._held.get("left")
	var at: Vector3 = g.hero.global_position + Vector3(0, 1.4, 0) + g.hero.forward() * 0.35
	if is_instance_valid(held) and held.visible and held.get_child_count() and held.get_child(0).get_child_count():
		var t: Node3D = held.get_child(0).get_child(0)
		at = t.global_transform * Vector3(0, 0.66 / maxf(t.scale.y, 0.01), 0)
	if g.hero.look.hidden:  # the camera is where the head is: the flame burns beside the view, not in it
		at = g.cam.global_transform * Vector3(-0.3, -0.6, -0.3)
	_lamp.global_position = at


## The best thing to eat or drink right now, "" for none. The water and the meals for the voyage are only touched in real need.
func best_food() -> String:
	var keep: bool = not g.raft.stores
	var sip: bool = skin > 0 and g.water < (0.3 if keep else 0.8)
	if sip and g.water <= g.food:
		return "skin"
	if g.water < 0.75 and has("coconut") and g.water <= g.food:
		return "coconut"
	if g.food < 0.96:
		if has("meat") and (not keep or goods.meat > g.raft.meals):
			return "meat"
		for k in ["berries", "coconut"]:
			if has(k):
				return k
		if has("meat") and g.food < 0.3:
			return "meat"
	if g.water < 0.9 and has("coconut"):
		return "coconut"
	return "skin" if sip else ""


func eat() -> void:
	var k := best_food()
	if k == "":
		if g.screen.clock_() < _told:
			return
		_told = g.screen.clock_() + 9.0
		g.screen.say("You are not hungry." if g.food > 0.9 else "The roast meat is for the voyage. Pick berries." if has("meat") else "Nothing to eat. Hunt, or pick berries.", "chicken-leg")
		return
	if k == "skin":
		skin -= 1
		g.water = minf(1.0, g.water + 0.4)
	else:
		goods[k] -= 1
		g.food = minf(1.0, g.food + {"meat": 0.5, "berries": 0.22, "coconut": 0.12}[k])
		g.water = minf(1.0, g.water + {"meat": 0.0, "berries": 0.08, "coconut": 0.35}[k])
		if k == "meat":
			g.hero.heal(0.15, "a good meal")
	g.hero.look.act("eat", 0.7)
	Look.burst("heal", g.hero.global_position + Vector3(0, 1.0, 0), {"size": 0.7})


## All that is loose goes into a bundle; tools and what lies in the chest stay.
func lose_all() -> Dictionary:
	var out := {}
	for k in GOODS:
		if goods[k] > 0:
			out[k] = goods[k]
			goods[k] = 0
	return out


func take_back(all: Dictionary) -> void:
	for k in all:
		goods[k] += all[k]
	g.screen.say("You have your things back.", "knapsack")
