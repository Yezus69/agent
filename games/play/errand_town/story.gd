extends RefCounted
## Who lives here, what they have, what they want: three chains of errands, drawn anew for every town.

const F := "fantasy_props_megakit/"
const WOMEN := ["Marta", "Edda", "Tilda", "Runa", "Fenna", "Sanna", "Oda", "Lotte", "Ylva", "Greta", "Nela", "Hanne", "Ilka", "Mirre", "Bodil", "Zita"]
const MEN := ["Bram", "Olek", "Jory", "Nils", "Corin", "Wim", "Hanno", "Tam", "Anselm", "Rurik", "Veit", "Emil", "Joost", "Kaspar", "Lutz", "Piet"]

const ITEMS := {
	"oil": {"name": "lamp oil", "icon": "jug", "model": "lantern/oil_lamp_3df2a8d0"},
	"lens": {"name": "the glass lens", "icon": "magnifying glass", "model": "crystal_ball/crystal_ball_807fae63"},
	"wick": {"name": "a new wick", "icon": "torch", "model": F + "candle_2"},
	"rope": {"name": "a coil of rope", "icon": "rope coil", "model": F + "rope_1", "why": "My old rope snapped this morning. I need a good new one."},
	"bread": {"name": "a loaf of bread", "icon": "bread", "model": "bread/pan_de_muerto_5ae21280", "why": "I have not eaten since dawn. I want a loaf of bread."},
	"fish": {"name": "a fresh fish", "icon": "fish cooked", "model": F + "bucket_wooden_1", "why": "My cat sits on my tools. She will only move for a fish."},
	"hammer": {"name": "a hammer", "icon": "claw hammer", "model": F + "pickaxe_bronze", "why": "My hammer fell into the harbour. I need another one."},
	"boots": {"name": "a pair of boots", "icon": "boots", "model": "modular_character_outfits_fantasy/male_ranger_feet_boots", "why": "Look at my feet, more holes than leather. I need boots."},
	"book": {"name": "a good book", "icon": "book cover", "model": F + "book_5", "why": "The evenings are so long. I would love a book."},
	"honey": {"name": "a pot of honey", "icon": "honeypot", "model": F + "vase_4", "why": "My throat is as dry as salt. Honey would help."},
	"herbs": {"name": "a bunch of herbs", "icon": "oak leaf", "model": F + "vase_4", "why": "Oh, my back. Only the right herbs can cure it."},
	"map": {"name": "a map of the coast", "icon": "treasure map", "model": F + "scroll_1", "why": "I promised my niece a map of the coast."},
	"lantern": {"name": "a lantern", "icon": "lantern flame", "model": "lantern/oil_lamp_3df2a8d0", "why": "My cellar is black as tar. I need a lantern."},
	"cape": {"name": "a warm cape", "icon": "cape", "model": F + "bag", "why": "The wind goes right through my shirt. I want a cape."},
	"cheese": {"name": "a piece of cheese", "icon": "cheese wedge", "model": "cheese/swiss_cheese_57e95013", "why": "There are mice in my shop. The trap needs cheese."},
	"apple": {"name": "an apple", "icon": "shiny apple", "model": F + "farmcrate_apple", "why": "My donkey will not walk one step without an apple."},
	"bell": {"name": "a little bell", "icon": "ringing bell", "model": F + "chalice", "why": "My goat runs away every day. She needs a bell."},
	"coins": {"name": "coins", "icon": "coin", "model": F + "coin_pile"},
}

## as: how one is called. sex: 0 man, 1 woman, 2 either. has: what one can give. scene: things around, [id, x, y, z, yaw] with the street at -z.
const TRADES := {
	"chandler": {"sex": 2, "has": ["oil"], "scene": [[F + "barrel_holder", 0.75, 0, 0.2, 0], [F + "barrel", -1.2, 0, 0.3, 0], [F + "bottle_1", -1.2, 0.93, 0.25, 0]]},
	"miller": {"sex": 0, "has": ["oil", "bread"], "scene": [[F + "bag", 0.45, 0, 0.25, 0.3], [F + "bag", 1.1, 0, 0.3, -0.4], [F + "bag", 0.8, 0.0, -0.3, 1.2], [F + "crate_wooden", -1.2, 0, 0.3, 0.1]]},
	"glazier": {"sex": 0, "has": ["lens"], "scene": [[F + "cabinet", 0.8, 0, 0.3, 0], [F + "smallbottles_1", 0.45, 1.0, 0.3, 0], [F + "vase_4", 1.15, 1.0, 0.3, 0], [F + "bottle_1", 0.8, 1.0, 0.3, 0]]},
	"captain": {"sex": 0, "has": ["lens", "map"], "scene": [["telescope/telescope_fd6863dd", 0.6, 0, -0.1, 0.6], [F + "barrel", 1.2, 0, 0.3, 0], [F + "rope_2", -1.1, 0, 0.2, 0]]},
	"clockmaker": {"sex": 2, "has": ["lens", "bell"], "scene": [[F + "workbench", 0.95, 0, 0.15, 0], [F + "candlestick_triple", 0.5, 0.92, 0.15, 0], [F + "chalice", 1.3, 0.92, 0.1, 0]]},
	"weaver": {"sex": 1, "has": ["wick", "cape"], "scene": [[F + "stall_empty", 0.85, 0, 0.1, 0], [F + "bag", -1.2, 0, 0.3, 0.4], [F + "stool", -1.1, 0, -0.35, 0]]},
	"candle maker": {"sex": 1, "has": ["wick", "honey"], "scene": [[F + "cabinet", 0.8, 0, 0.3, 0], [F + "candlestick_triple", 0.5, 1.0, 0.3, 0], [F + "candle_2", 0.9, 1.0, 0.25, 0], [F + "candle_1", 1.1, 1.0, 0.3, 0], [F + "candle_2", 1.3, 1.0, 0.32, 0]]},
	"rope maker": {"sex": 0, "has": ["wick", "rope"], "scene": [[F + "rope_3", 0.8, 0, -0.1, 0.4], [F + "rope_1", 0.8, 0.1, 0.0, 1.4], [F + "barrel", -1.2, 0, 0.3, 0]]},
	"baker": {"sex": 2, "has": ["bread"], "scene": [[F + "stall_empty", 0.85, 0, 0.1, 0], ["bread/pan_de_muerto_5ae21280", 0.45, 0.98, 0.0, 0.3], ["bread/pan_de_muerto_5ae21280", 0.85, 0.98, 0.0, 1.0], ["bread/pan_de_muerto_5ae21280", 1.2, 0.98, 0.0, 2.0], [F + "bag", -1.2, 0, 0.3, 0.4]]},
	"fisher": {"sex": 2, "has": ["fish"], "scene": [["pirate_kit/prop_bucket_fishes", 0.5, 0, 0.0, 0.4], [F + "barrel", 1.1, 0, 0.25, 0], ["fishing_rod/fishing_rod_2cf6b1c0", 1.5, 0, 0.4, 0], [F + "rope_2", -1.1, 0, 0.2, 0]]},
	"smith": {"sex": 0, "has": ["hammer", "bell"], "scene": [[F + "anvil_log", 0.6, 0, -0.1, 0.2], [F + "bucket_metal", 1.3, 0, 0.2, 0], [F + "weaponstand", -1.5, 0, 0.35, 0]]},
	"cobbler": {"sex": 2, "has": ["boots"], "scene": [[F + "workbench", 0.95, 0, 0.15, 0], ["modular_character_outfits_fantasy/male_ranger_feet_boots", 0.5, 0.92, 0.05, 0.4], ["modular_character_outfits_fantasy/male_ranger_feet_boots", 1.1, 0.92, 0.1, -0.5], [F + "stool", -1.2, 0, 0.2, 0]]},
	"gardener": {"sex": 2, "has": ["herbs", "apple"], "scene": [[F + "farmcrate_apple", 0.5, 0, 0.0, 0.1], [F + "farmcrate_carrot", 1.25, 0, 0.0, -0.1], [F + "vase_2", 0.9, 0, 0.45, 0], [F + "vase_4", -1.2, 0, 0.3, 0]]},
	"teacher": {"sex": 2, "has": ["book", "map"], "scene": [[F + "bookstand", 0.6, 0, -0.1, 0.3], [F + "book_stack_1", 1.2, 0.55, 0.2, 0.5], [F + "stool", 1.2, 0, 0.2, 0], [F + "chair_1", -1.2, 0, 0.3, 0]]},
	"beekeeper": {"sex": 2, "has": ["honey", "herbs"], "scene": [["bee_hive/beehive_first_try_3d9c7866", 0.7, 0.55, 0.2, 0], [F + "stool", 0.7, 0, 0.2, 0], [F + "vase_4", 1.2, 0, 0.1, 0], [F + "crate_wooden", -1.2, 0, 0.3, 0]]},
	"tinker": {"sex": 0, "has": ["lantern", "hammer"], "scene": [[F + "crate_wooden", 0.7, 0, 0.2, 0.2], ["lantern/oil_lamp_3df2a8d0", 0.7, 0.9, 0.15, 0], [F + "chain_coil", 1.4, 0, -0.1, 0], [F + "bucket_metal", -1.2, 0, 0.3, 0]]},
	"dairymaid": {"sex": 1, "has": ["cheese"], "scene": [[F + "crate_wooden", 0.6, 0, 0.2, 0.1], ["cheese/swiss_cheese_57e95013", 0.6, 0.9, 0.1, 0.4], [F + "barrel", 1.3, 0, 0.2, 0], [F + "bucket_wooden_1", -1.1, 0, 0.2, 0]]},
	"tailor": {"sex": 2, "has": ["cape"], "scene": [[F + "dummy", 0.6, 0, 0.0, 0.2], [F + "cabinet", 1.3, 0, 0.35, 0], [F + "stool", -1.1, 0, 0.2, 0]]},
	"postmaster": {"sex": 2, "has": ["coins"], "scene": [[F + "cabinet", 0.8, 0, 0.3, 0], [F + "scroll_1", 0.5, 1.0, 0.25, 0.4], [F + "scroll_2", 0.9, 1.0, 0.3, 1.1], [F + "bag", -1.2, 0, 0.3, 0.4], [F + "pouch_large", 1.25, 1.0, 0.25, 0]]},
}
const AGILE := ["dog", "roof", "swim"]
const HEAVY := ["load", "wheel"]
const CAREFUL := ["cook", "letters", "garden"]

static var force := []  # for trying things out

var r: RandomNumberGenerator
var women: Array
var men: Array


func _init(chance: RandomNumberGenerator) -> void:
	r = chance
	women = mix(WOMEN.duplicate())
	men = mix(MEN.duplicate())


func mix(a: Array) -> Array:
	for i in range(a.size() - 1, 0, -1):
		var j := r.randi() % (i + 1)
		var t = a[i]
		a[i] = a[j]
		a[j] = t
	return a


func somebody(sex := 2) -> Dictionary:
	var w := sex == 1 or sex == 2 and r.randf() < 0.5
	var l: Array = women if w else men
	if l.is_empty():
		l = men if w else women
		w = not w
	return {"name": l.pop_back(), "woman": w}


## Three chains: each a list of people, the first one with a job, the last one with a part of the lamp.
func chains(long: Array) -> Array:
	var jobs := mix([AGILE[r.randi() % 3], HEAVY[r.randi() % 2], CAREFUL[r.randi() % 3]])
	if force:
		jobs = force
	for t in 200:
		var used := {"postmaster": true}
		var out := []
		for i in 3:
			var c := _chain(["oil", "lens", "wick"][i], long[i], jobs[i], used)
			if c.is_empty():
				break
			out.append(c)
		if out.size() == 3:
			return out
	push_error("story: no chains found")
	return []


func _chain(part: String, long: int, job: String, used: Dictionary) -> Array:
	var got := _who_has(part, used)
	if got == "":
		return []
	used[got] = true
	var out := [{"trade": got, "gives": part, "needs": ""}]
	for i in long - 1:
		var last: bool = i == long - 2
		if job == "letters" and last:
			out[0].needs = "coins"
			out.push_front({"trade": "postmaster", "gives": "coins", "needs": ""})
			break
		var some := mix(ITEMS.keys().filter(func(k): return ITEMS[k].has("why") and not used.has("item " + k) and _who_has(k, used) != "" and k not in TRADES[out[0].trade].has))
		if some.is_empty():
			return []
		var item: String = some[0]
		var who := _who_has(item, used)
		used[who] = true
		used["item " + item] = true  # nothing is wanted by two people
		out[0].needs = item
		out.push_front({"trade": who, "gives": item, "needs": ""})
	out[0].job = job
	return out


func _who_has(item: String, used: Dictionary) -> String:
	var some := TRADES.keys().filter(func(k): return item in TRADES[k].has and not used.has(k))
	return "" if some.is_empty() else some[r.randi() % some.size()]
