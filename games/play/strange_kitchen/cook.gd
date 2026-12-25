extends RefCounted
## What can be done to what, and what warmth does to it. Bowls, pans, pots, plates and cups carry what is in them as numbers (thing.food).

const UP := Vector3.UP
const DISHES := {
	"omelette": {"title": "a French omelette with butter and herbs", "short": "omelette", "eggs": 3, "needs": ["pan", "bowl", "eggs", "salt", "whisk", "butter", "spatula", "plate", "herbs"]},
	"scramble": {"title": "scrambled eggs on toast", "short": "scrambled eggs", "eggs": 3, "needs": ["pan", "bowl", "eggs", "salt", "whisk", "butter", "spatula", "plate", "bread"]},
	"pancake": {"title": "a pancake with honey", "short": "pancake", "eggs": 2, "needs": ["pan", "bowl", "eggs", "flour", "milk", "whisk", "butter", "spatula", "plate", "honey"]},
	"boiled": {"title": "two boiled eggs with toast and salt", "short": "boiled eggs", "eggs": 2, "needs": ["pot", "eggs", "spoon", "plate", "bread", "salt"]},
}

var g  # game
var stove
var dish := "omelette"
var eggs := 3
var easy := 1.0
var tap := {}  # the sink: at
var toast := 0.0


func setup(game, dish_: String, easy_: float) -> void:
	g = game
	dish = dish_
	eggs = DISHES[dish].eggs
	easy = easy_
	stove = game.kitchen.stove


# ---- what a tool can do here ---------------------------------------------------------------------------------------------
func can(t, v) -> Dictionary:
	var f: Dictionary = v.food if "food" in v else {}
	match t.kind:
		"eggs":
			if v.kind == "bowl" and dish != "boiled" and f.eggs < eggs and t.food.n > 0 and f.beat <= 0.0 and f.left >= 1.0:
				return {"verb": "crack", "say": "crack an egg", "secs": 0.3}
			if v.kind == "pot" and dish == "boiled" and f.eggs < eggs and t.food.n > 0 and f.water > 0.5:
				return {"verb": "put in", "say": "put an egg in", "secs": 0.25}
		"salt":
			if v.kind == "bowl" and f.eggs > 0 and f.salt == 0 and f.left >= 1.0:
				return {"verb": "salt", "say": "salt it", "secs": 0.6, "later": f.eggs < eggs}
			if v.kind == "plate" and dish == "boiled" and f.dish != "" and not f.get("salt", 0):
				return {"verb": "salt", "say": "salt it", "secs": 0.6}
		"flour":
			if v.kind == "bowl" and dish == "pancake" and not f.flour and f.left >= 1.0:
				return {"verb": "pour flour in", "say": "add flour", "secs": 0.9, "later": f.eggs < eggs}
		"milk":
			if v.kind == "bowl" and dish == "pancake" and not f.milk and f.left >= 1.0:
				return {"verb": "pour the milk", "say": "add milk", "secs": 0.9, "later": f.eggs < eggs or not f.flour}
		"whisk":
			if v.kind == "bowl" and f.beat < 1.0 and f.left >= 1.0 and mixed(f):
				return {"verb": "beat", "say": "beat (hold)", "secs": 0.5, "hold": true}
		"butter":
			if v.kind == "pan" and f.get("butter", 0.0) <= 0.0 and f.get("egg", 0.0) <= 0.0:
				return {"verb": "butter", "say": "add butter", "secs": 0.3}
		"bowl":
			if v.kind == "pan" and t.food.beat >= 1.0 and f.get("egg", 0.0) < 1.0 and (f.get("egg", 0.0) > 0.0 or f.get("melt", 0.0) >= 0.9 and stove.burner_of(v) >= 0):
				return {"verb": "pour", "say": "pour it in", "secs": 0.9}
			if v.kind == "bin" and t.holds_food():
				return {"verb": "tip out", "say": "throw it away", "secs": 0.6}
		"spatula", "spoon":
			if v.kind == "pan" and f.get("egg", 0.0) >= 0.9:
				if dish == "pancake":
					if f.set >= 0.5 and not f.get("turned", false):
						return {"verb": "flip", "say": "flip it", "secs": 0.8}
				elif dish == "omelette" and (f.set >= 0.55 and f.stir >= 0.5 or f.set >= 0.98):
					if f.get("fold", 0.0) < 1.0:
						return {"verb": "fold", "say": "fold it", "secs": 0.9}
				elif f.set < 0.98:
					return {"verb": "stir", "say": "stir (hold)", "secs": 0.5, "hold": true}
			if v.kind == "pot" and t.kind == "spoon" and f.eggs > 0 and f.get("cook", 0.0) > 0.35:
				return {"verb": "lift out", "say": "lift the eggs out", "secs": 0.7}
		"pan":
			if v.kind == "plate" and t.food.get("egg", 0.0) >= 0.9 and ready(t) and f.dish in ["", "toast"]:
				return {"verb": "slide onto the plate", "say": "slide it onto the plate", "secs": 0.8}
			if v.kind == "bin" and (t.holds_food() or t.food.get("butter", 0.0) > 0.0):
				return {"verb": "tip out", "say": "throw it away", "secs": 0.6}
		"plate":
			if v.kind == "bin" and t.holds_food():
				return {"verb": "tip out", "say": "throw it away", "secs": 0.6}
		"pot":
			if v.kind == "sink" and t.food.water < 1.0:
				return {"verb": "fill", "say": "fill it (hold)", "secs": 0.5, "hold": true}
		"herbs":
			if v.kind == "plate" and dish == "omelette" and f.dish == "omelette" and f.get("herbs", 0.0) <= 0.0:
				return {"verb": "sprinkle", "say": "sprinkle herbs", "secs": 0.7}
		"honey":
			if v.kind == "plate" and f.dish == "pancake" and not f.get("honey", 0):
				return {"verb": "pour", "say": "pour honey over", "secs": 0.8}
		"bread":
			if v.kind == "plate" and dish in ["scramble", "boiled"] and t.food.toast >= 1.0 and not f.get("toast", 0):
				return {"verb": "lay", "say": "lay it on the plate", "secs": 0.3}
		"catfood":
			if v.kind == "cat bowl" and not v.full:
				return {"verb": "tip out", "say": "feed the cat", "secs": 0.7}
		"cloth":
			if v.kind == "puddle":
				return {"verb": "wipe", "say": "wipe it up (hold)", "secs": 0.5, "hold": true}
	if v.kind == "person":
		if g.wish and g.wish.state == "on" and v == g.wish.who and t == g.wish.thing and (g.wish.kind != "coffee" or g.cup_ready(t)):
			return {"verb": "give", "say": "give it to " + v.label, "secs": 0.3}
	return {}


func mixed(f: Dictionary) -> bool:
	if f.eggs < eggs:
		return false
	return (f.flour and f.milk) if dish == "pancake" else f.salt > 0


func ready(pan) -> bool:  # may leave the pan
	var f: Dictionary = pan.food
	match dish:
		"omelette": return f.get("fold", 0.0) >= 1.0
		"pancake": return f.get("turned", false) and f.get("gold", 0.0) >= 0.5
	return f.set >= 0.72


func begin(_t, _v, _w: Dictionary) -> void:
	pass


## One step of it; false when it is done.
func work(t, v, w: Dictionary, d: float) -> bool:
	if not is_instance_valid(v) or not is_instance_valid(t):
		return false
	var f: Dictionary = v.food if "food" in v else {}
	w.t = w.get("t", 0.0) + d
	var over: bool = w.t >= w.secs
	match w.verb:
		"crack":
			if over and not w.get("done", false):
				w.done = true
				t.food.n -= 1
				f.eggs += 1
				g.maker.count_eggs(t)
				g.did("crack")
				g.burst(v.point() if v.has_method("point") else v.middle(), "splash", 0.12, Color(1.0, 0.85, 0.4))
				v.show_food()
			return not over
		"put in":
			if over and not w.get("done", false):
				w.done = true
				t.food.n -= 1
				f.eggs += 1
				f.cook = minf(f.get("cook", 0.0), 0.0) if f.eggs == 1 else f.cook * 0.5
				g.maker.count_eggs(t)
				v.show_food()
			return not over
		"salt":
			if over:
				f.salt = 1
				g.salted(v)
			return not over
		"pour flour in":
			if over:
				f.flour = 1
				g.did("pour")
				v.show_food()
			return not over
		"pour the milk":
			if over:
				f.milk = 1
				g.did("pour")
				v.show_food()
			return not over
		"beat":
			f.beat = minf(1.0, f.beat + d / 2.0)
			f.swirl = f.get("swirl", 0.0) + d * 0.9
			v.show_food()
			if f.beat >= 1.0:
				g.beaten(v)
				return false
			return true
		"butter":
			if over:
				f.butter = 1.0
				f.melt = 0.0
				f.brown = 0.0
				v.show_food()
			return not over
		"pour":
			if v.kind == "plate":
				if over:
					f.honey = 1
					g.did("pour")
					v.show_food()
				return not over
			var part: float = d / w.secs
			t.food.left = maxf(0.0, t.food.left - part)
			f.egg = minf(1.0, f.get("egg", 0.0) + part)
			f.still = 0.0
			if not f.has("set"):
				f.set = 0.0
				f.stir = 0.0
				f.fold = 0.0
				f.dish = dish
				f.dry = f.get("melt", 0.0) < 0.9  # no butter under it
				f.dark = f.get("brown", 0.0) > 1.0
			t.show_food()
			v.show_food()
			if over or t.food.left <= 0.0:
				t.food = {"eggs": 0, "salt": 0, "beat": 0.0, "left": 1.0, "flour": 0, "milk": 0, "used": true}
				f.egg = 1.0
				f.butter = 0.0
				t.show_food()
				g.did("pour")
				g.poured(v)
				return false
			return true
		"stir":
			f.stir = minf(1.5, f.stir + d / 2.4)
			f.swirl = f.get("swirl", 0.0) + d * 0.7
			v.show_food()
			if f.stir > 0.4 and not w.get("done", false):
				w.done = true
				g.did("stir")
			if dish == "omelette" and f.set >= 0.55 and f.stir >= 0.5 or f.set >= 0.98:
				if dish == "scramble":
					g.cooked(v)
				return false
			return true
		"fold":
			f.fold = minf(1.0, w.t / w.secs)
			v.show_food()
			if over:
				f.fold = 1.0
				g.did("fold")
				g.cooked(v)
			return not over
		"flip":
			if over:
				f.turned = true
				f.under = f.set
				f.gold = 0.5
				g.did("flip")
				g.cooked(v)
				v.show_food()
			return not over
		"slide onto the plate":
			if over:
				var o: Dictionary = t.food
				v.food = {"dish": o.get("dish", dish), "set": o.set, "warm": 1.0, "dry": o.get("dry", false), "dark": o.get("dark", false), "toast": f.get("toast", 0), "herbs": 0.0, "n": 1}
				t.food = {"warm": o.warm}
				t.show_food()
				v.show_food()
				g.plated(v)
			return not over
		"lift out":
			if over:
				var plate = g.near_kind(v, "plate", 1.6)
				if plate:
					plate.food.dish = "boiled"
					plate.food.set = clampf(f.cook, 0.0, 2.0)
					plate.food.warm = 1.0
					f.eggs = 0
					f.cook = 0.0
					plate.show_food()
					v.show_food()
					g.plated(plate)
				else:
					g.tell("Put a plate beside the pot first")
			return not over
		"tip out":
			if over:
				if v.kind == "cat bowl":
					v.fill()
				else:
					match t.kind:
						"pan": t.food = {"warm": t.food.get("warm", 0.0)}
						"plate": t.food = {"dish": ""}
						"bowl": t.food = {"eggs": 0, "salt": 0, "beat": 0.0, "left": 1.0, "flour": 0, "milk": 0}
					t.show_food()
			return not over
		"fill":
			t.food.water = minf(1.0, t.food.water + d / 1.5)
			t.show_food()
			if t.food.water >= 1.0:
				g.filled(t)
				return false
			return true
		"sprinkle":
			if over:
				f.herbs = 1.0
				g.did("spread")
				v.show_food()
			return not over
		"lay":
			if over:
				f.toast = 1
				if f.dish == "":
					f.dish = "toast"
				v.show_food()
				g.lost(t)
			return false if over else true
		"wipe":
			if not v.wipe(d):
				g.wiped(v)
				return false
			return true
		"give":
			if over:
				g.given(v, t)
			return not over
	return false


# ---- warmth ------------------------------------------------------------------------------------------------------------------
func step(d: float) -> void:
	for t in g.vessels:
		if not is_instance_valid(t):
			continue
		match t.kind:
			"pan": _pan(t, d)
			"pot": _pot(t, d)
			"plate":
				if t.food.get("dish", "") != "":
					t.food.warm = maxf(0.0, t.food.get("warm", 0.0) - d / lerpf(80.0, 130.0, easy))
			"cup":
				if t.food.get("full", 0.0) > 0.0:
					t.food.warm = maxf(0.0, t.food.get("warm", 0.0) - d / 140.0)
	for i in 4:
		var u: Dictionary = stove.burners[i]
		if u.power > 0 and (u.place.holds == null or not is_instance_valid(u.place.holds)):
			u.idle += d
			if u.idle > lerpf(6.0, 12.0, easy):
				u.idle -= 2.0
				g.lose(0.04, "gas on for nothing")
				g.tell("The gas is burning for nothing!")
		elif u.power > 0:
			u.idle = maxf(0.0, u.idle - d)
			var h = u.place.holds
			var empty: bool = h.kind == "pan" and h.food.get("egg", 0.0) <= 0.0 and h.food.get("butter", 0.0) <= 0.0 or h.kind == "pot" and h.food.water < 0.1
			if empty:
				u.dry = u.get("dry", 0.0) + d
				if u.dry > lerpf(16.0, 30.0, easy):
					u.dry -= 4.0
					g.lose(0.04, "an empty pan on the gas")
					g.tell("The empty pan is getting far too hot!")
			else:
				u.dry = 0.0
		else:
			u.idle = 0.0


func _heat(t, d: float) -> float:
	var i: int = stove.burner_of(t)
	var to: float = 0.0 if i < 0 else [0.0, 0.42, 0.76, 1.3][stove.burners[i].power]
	var h: float = t.food.get("warm", 0.0)
	h += (to - h) * (1.0 - exp(-d / (3.4 if to > h else 8.0)))
	t.food.warm = h
	return h


func _pan(t, d: float) -> void:
	var f: Dictionary = t.food
	var h := _heat(t, d)
	var smoke := 0.0
	if f.get("butter", 0.0) > 0.0:
		f.t = f.get("t", 0.0) + d
		f.melt = minf(1.0, f.melt + maxf(0.0, h - 0.22) * 0.36 * d)
		if f.melt >= 1.0:
			f.brown += maxf(0.0, h - 0.5) * lerpf(0.52, 0.24, easy) * d
		f.foam = smoothstep(0.85, 1.0, f.melt) * (1.0 - smoothstep(0.75, 1.1, f.brown))
		if f.brown > 1.0:
			smoke = clampf((f.brown - 1.0) * 1.2, 0.0, 1.0)
			if f.brown > 1.6 and not f.get("told", false):
				f.told = true
				g.lose(0.07, "burnt the butter")
				g.did("burn")
				g.tell("The butter is burnt! Off with it.")
			if f.brown > 2.6:
				f.butter = 0.0
				f.erase("told")
				t.show_food()
	if f.get("egg", 0.0) > 0.0 and f.egg < 1.0:  # nobody pours any more: what is there runs out over the pan
		f.still = f.get("still", 0.0) + d
		if f.still > 0.6:
			f.egg = minf(1.0, f.egg + 0.4 * d)
			if f.egg >= 1.0:
				f.butter = 0.0
				g.poured(t)
			t.show_food()
	if f.get("egg", 0.0) > 0.0:
		f.t = f.get("t", 0.0) + d
		if f.egg >= 1.0:
			var speed := maxf(0.0, h - 0.24) * lerpf(0.175, 0.115, easy)
			f.set += speed * d
			if f.get("turned", false):
				f.gold = minf(1.0, f.get("gold", 0.5) + speed * d * 1.6)
			if f.set > 1.3:
				smoke = clampf((f.set - 1.3) * 1.6, 0.0, 1.0)
			if f.set > 1.75 and not f.get("told", false):
				f.told = true
				g.lose(0.12, "burnt the breakfast")
				g.did("burn")
				g.burnt(t)
	f.smoke = lerpf(f.get("smoke", 0.0), smoke, 1.0 - exp(-2.0 * d))
	if f.smoke > 0.6 and h > 0.9 and f.get("told", false):
		f.fire = f.get("fire", 0.0) + d
		if f.fire > lerpf(3.0, 7.0, easy):
			if not f.get("burning", false):
				f.burning = true
				g.fire(t, true)
	elif f.get("burning", false) and h < 0.75:
		f.burning = false
		f.fire = 0.0
		g.fire(t, false)
	if f.get("burning", false):
		g.lose(0.035 * d, "a fire in the pan", true)


func _pot(t, d: float) -> void:
	var f: Dictionary = t.food
	var h := _heat(t, d)
	f.t = f.get("t", 0.0) + d
	if f.water > 0.1:
		f.boil = clampf(f.get("boil", 0.0) + ((h - 0.62) * 0.3) * d, 0.0, 1.0)
		if f.eggs > 0 and f.boil > 0.3:
			f.cook = f.get("cook", 0.0) + f.boil * d / lerpf(11.0, 15.0, easy)
			if f.cook > 2.2 and not f.get("told", false):
				f.told = true
				g.lose(0.05, "eggs as hard as stones")
				g.tell("Those eggs are as hard as stones by now")
