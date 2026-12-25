extends RefCounted
## Themes, ingredients, recipes, and nightly equipment upgrades for Orders Up!

const INGREDIENTS := {
	"lettuce": {
		"label": "Lettuce", "short": "Let", "icon": "oak-leaf", "color": Color("64c852"),
		"crate": "restaurant_bits/crate_lettuce",
		"models": {"raw": "restaurant_bits/food_ingredient_lettuce", "chopped": "restaurant_bits/food_ingredient_lettuce_chopped", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.24, "chopped": 0.16, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"tomato": {
		"label": "Tomato", "short": "Tom", "icon": "shiny-apple", "color": Color("eb4d3d"),
		"crate": "restaurant_bits/crate_tomatoes",
		"models": {"raw": "restaurant_bits/food_ingredient_tomato", "chopped": "restaurant_bits/food_ingredient_tomato_slices", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.18, "chopped": 0.12, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"bun": {
		"label": "Bun", "short": "Bun", "icon": "bread", "color": Color("e3a857"),
		"crate": "restaurant_bits/crate_buns",
		"models": {"raw": "restaurant_bits/food_ingredient_bun", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.18, "burnt": 0.10},
		"needs_chop": false, "cook_mode": "", "reserve": false,
	},
	"patty": {
		"label": "Patty", "short": "Pat", "icon": "meat", "color": Color("c94c4c"),
		"crate": "restaurant_bits/crate_steak",
		"models": {"raw": "restaurant_bits/food_ingredient_burger_uncooked", "cooked": "restaurant_bits/food_ingredient_burger_cooked", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.11, "cooked": 0.11, "burnt": 0.11},
		"needs_chop": false, "cook_mode": "fry", "reserve": false,
	},
	"steak": {
		"label": "Steak", "short": "Stk", "icon": "meat", "color": Color("d94f56"),
		"crate": "restaurant_bits/crate_steak",
		"models": {"raw": "restaurant_bits/food_ingredient_steak", "cooked": "ultimatefood/steak", "burnt": "ultimatefood/steak_burned"},
		"tall": {"raw": 0.13, "cooked": 0.12, "burnt": 0.12},
		"needs_chop": false, "cook_mode": "fry", "reserve": false,
	},
	"carrot": {
		"label": "Carrot", "short": "Car", "icon": "carrot", "color": Color("f28b30"),
		"crate": "restaurant_bits/crate_carrots",
		"models": {"raw": "restaurant_bits/food_ingredient_carrot", "chopped": "restaurant_bits/food_ingredient_carrot_chopped", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.28, "chopped": 0.15, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"onion": {
		"label": "Onion", "short": "Oni", "icon": "mushroom", "color": Color("e8d2a6"),
		"crate": "restaurant_bits/crate_onions",
		"models": {"raw": "restaurant_bits/food_ingredient_onion", "chopped": "restaurant_bits/food_ingredient_onion_chopped", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.18, "chopped": 0.14, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"potato": {
		"label": "Potato", "short": "Pot", "icon": "wheat", "color": Color("d1a55e"),
		"crate": "restaurant_bits/crate_potatoes",
		"models": {"raw": "restaurant_bits/food_ingredient_potato", "chopped": "restaurant_bits/food_ingredient_potato_chopped", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.19, "chopped": 0.14, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"cheese": {
		"label": "Cheese", "short": "Chz", "icon": "cheese-wedge", "color": Color("f7cd3e"),
		"crate": "restaurant_bits/crate_cheese",
		"models": {"raw": "restaurant_bits/food_ingredient_cheese", "chopped": "restaurant_bits/food_ingredient_cheese_chopped", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.18, "chopped": 0.15, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"salmon": {
		"label": "Salmon", "short": "Sal", "icon": "fish-cooked", "color": Color("fa8566"),
		"crate": "restaurant_bits/crate_ham",
		"models": {"raw": "sushirestaurantkit/salmon", "chopped": "ultimatefood/sashimi_salmon", "cooked": "sushirestaurantkit/fish_fillet", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.22, "chopped": 0.12, "cooked": 0.18, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"rice": {
		"label": "Rice", "short": "Ric", "icon": "bread", "color": Color("f2efe6"),
		"crate": "restaurant_bits/crate_buns",
		"models": {"raw": "sushirestaurantkit/rice_ball", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.16, "burnt": 0.10},
		"needs_chop": false, "cook_mode": "", "reserve": false,
	},
	"cucumber": {
		"label": "Cucumber", "short": "Cuc", "icon": "oak-leaf", "color": Color("54b848"),
		"crate": "restaurant_bits/crate_lettuce",
		"models": {"raw": "sushirestaurantkit/cucumber", "chopped": "sushirestaurantkit/sliced_cucumber", "burnt": "restaurant_bits/food_ingredient_burger_trash"},
		"tall": {"raw": 0.12, "chopped": 0.09, "burnt": 0.10},
		"needs_chop": true, "cook_mode": "", "reserve": false,
	},
	"reserve_ham": {
		"label": "Truffle Ham", "short": "Ham", "icon": "crown", "color": Color("f08da0"),
		"crate": "restaurant_bits/crate_ham",
		"models": {"raw": "restaurant_bits/food_ingredient_ham", "cooked": "restaurant_bits/food_ingredient_ham_cooked", "burnt": "restaurant_bits/food_ingredient_ham_trash"},
		"tall": {"raw": 0.26, "cooked": 0.26, "burnt": 0.24},
		"needs_chop": false, "cook_mode": "bake", "reserve": true,
	},
	"reserve_cheese": {
		"label": "Aged Cheese", "short": "Age", "icon": "crown", "color": Color("ffd24a"),
		"crate": "restaurant_bits/crate_cheese",
		"models": {"raw": "restaurant_bits/food_ingredient_cheese", "cooked": "ultimatefood/pizza", "burnt": "ultimatefood/pizza_burned"},
		"tall": {"raw": 0.22, "cooked": 0.12, "burnt": 0.12},
		"needs_chop": false, "cook_mode": "bake", "reserve": true,
	},
	"reserve_fish": {
		"label": "Royal Catch", "short": "Roy", "icon": "crown", "color": Color("ff9e5e"),
		"crate": "restaurant_bits/crate_steak",
		"models": {"raw": "sushirestaurantkit/fish_fillet", "cooked": "sushirestaurantkit/udon", "burnt": "restaurant_bits/food_ingredient_ham_trash"},
		"tall": {"raw": 0.22, "cooked": 0.22, "burnt": 0.20},
		"needs_chop": false, "cook_mode": "bake", "reserve": true,
	},
}

## Dish kinds:
## - "plate": combine required tokens on a clean plate (e.g., ["lettuce:chopped", "tomato:chopped"] or ["bun:raw", "patty:cooked"])
## - "boil": combine required tokens in a boiling pot -> boils into cooked soup -> scoop onto clean plate
## - "bake": combine required tokens in the oven -> bakes into cooked dish -> scoop onto clean plate
const THEMES := [
	{
		"id": "bistro", "name": "Copper Bistro",
		"style": "toon", "hud": "cartoon",
		"lights": ["evening", "daylight", "candles"],
		"floor_kitchen": "tiles #a69888", "floor_dining": "wood floor #8c5c34", "floor_pantry": "stone tiles #7c766e", "floor_alley": "cobblestones #6e6a64",
		"wall_kitchen": "tiles #b4beb6", "wall_dining": "plaster #c9ad8a", "wall_trim": "wood #5a341c", "wall_outside": "brick wall #944636",
		"counter": "restaurant_bits/kitchencounter_straight_a",
		"counter_alt": "restaurant_bits/kitchencounter_straight_b",
		"counter_dec": "restaurant_bits/kitchencounter_straight_a_decorated",
		"sink": "restaurant_bits/kitchencounter_sink",
		"stove": "restaurant_bits/stove_single",
		"oven": "restaurant_bits/oven",
		"fridge": "restaurant_bits/fridge_a_decorated",
		"table": "restaurant_bits/table_round_a_small",
		"chair": "restaurant_bits/chair_a",
		"board": "restaurant_bits/cuttingboard",
		"accent": Color("e87834"), "lamp_color": Color("ffd296"),
		"crates": ["lettuce", "tomato", "bun", "patty", "carrot", "onion", "potato"],
		"reserve": "reserve_ham",
		"recipes": [
			{"id": "salad", "name": "Garden Salad", "short": "SALAD", "icon": "oak-leaf", "mode": "plate", "needs": ["lettuce:chopped", "tomato:chopped"], "price": 20, "patience": 56.0, "dish_model": "salad", "color": Color("5ec44f")},
			{"id": "burger", "name": "Bistro Burger", "short": "BURGER", "icon": "hamburger", "mode": "plate", "needs": ["bun:raw", "patty:cooked"], "price": 26, "patience": 64.0, "dish_model": "restaurant_bits/food_burger", "color": Color("e88635")},
			{"id": "stew", "name": "Hearty Stew", "short": "STEW", "icon": "cauldron", "mode": "boil", "needs": ["carrot:chopped", "onion:chopped"], "price": 30, "patience": 70.0, "dish_model": "restaurant_bits/food_stew", "color": Color("d96a2b")},
			{"id": "roast", "name": "Truffle Roast", "short": "ROAST", "icon": "meat", "mode": "bake", "needs": ["reserve_ham:raw", "potato:chopped"], "price": 45, "patience": 82.0, "dish_model": "restaurant_bits/food_dinner", "color": Color("f0b429"), "critic": true},
		],
	},
	{
		"id": "izakaya", "name": "Lantern Izakaya",
		"style": "toon", "hud": "hearts",
		"lights": ["evening", "candles", "torches"],
		"floor_kitchen": "stone tiles #6f7378", "floor_dining": "wood floor #7e522c", "floor_pantry": "stone tiles #5c6066", "floor_alley": "cobblestones #5a5856",
		"wall_kitchen": "plaster #cdc4b4", "wall_dining": "plaster #bfa486", "wall_trim": "wood #422516", "wall_outside": "wood #4e3020",
		"counter": "sushirestaurantkit/counter_doors",
		"counter_alt": "sushirestaurantkit/counter_drawers",
		"counter_dec": "sushirestaurantkit/counter_straight_3877",
		"sink": "sushirestaurantkit/counter_sink",
		"stove": "restaurant_bits/stove_single",
		"oven": "sushirestaurantkit/oven",
		"fridge": "sushirestaurantkit/fridge",
		"table": "sushirestaurantkit/table",
		"chair": "sushirestaurantkit/chair",
		"board": "sushirestaurantkit/chopping_board",
		"accent": Color("d9382e"), "lamp_color": Color("ffbe78"),
		"crates": ["salmon", "rice", "cucumber", "steak", "carrot", "onion"],
		"reserve": "reserve_fish",
		"recipes": [
			{"id": "sushi", "name": "Salmon Sushi", "short": "SUSHI", "icon": "fish-cooked", "mode": "plate", "needs": ["salmon:chopped", "rice:raw"], "price": 22, "patience": 56.0, "dish_model": "sushi", "color": Color("fa7858")},
			{"id": "teriyaki", "name": "Seared Steak", "short": "STEAK", "icon": "meat", "mode": "plate", "needs": ["steak:cooked", "cucumber:chopped"], "price": 28, "patience": 64.0, "dish_model": "steak_plate", "color": Color("cf4b3c")},
			{"id": "ramen", "name": "Hot Ramen", "short": "RAMEN", "icon": "cauldron", "mode": "boil", "needs": ["carrot:chopped", "salmon:chopped"], "price": 30, "patience": 70.0, "dish_model": "sushirestaurantkit/ramen", "color": Color("e07b2a")},
			{"id": "imperial_udon", "name": "Imperial Bake", "short": "IMPERIAL", "icon": "crown", "mode": "bake", "needs": ["reserve_fish:raw", "onion:chopped"], "price": 45, "patience": 82.0, "dish_model": "sushirestaurantkit/udon", "color": Color("f0b429"), "critic": true},
		],
	},
	{
		"id": "trattoria", "name": "Brick Trattoria",
		"style": "toon", "hud": "paper",
		"lights": ["daylight", "evening", "candles"],
		"floor_kitchen": "tiles #c8b69e", "floor_dining": "tiles #b0825c", "floor_pantry": "stone tiles #807568", "floor_alley": "paving #6c665e",
		"wall_kitchen": "plaster #d6c8b0", "wall_dining": "brick wall #a4563c", "wall_trim": "wood #54301c", "wall_outside": "brick wall #8a4430",
		"counter": "restaurant_bits/kitchencounter_straight_b",
		"counter_alt": "restaurant_bits/kitchencounter_straight_a",
		"counter_dec": "restaurant_bits/kitchencounter_straight_decorated",
		"sink": "restaurant_bits/kitchencounter_sink",
		"stove": "restaurant_bits/stove_multi",
		"oven": "restaurant_bits/oven",
		"fridge": "restaurant_bits/fridge_b",
		"table": "ultimatehomeinterior/table_roundsmall2",
		"chair": "restaurant_bits/chair_b",
		"board": "restaurant_bits/cuttingboard",
		"accent": Color("489c52"), "lamp_color": Color("ffcf8c"),
		"crates": ["bun", "tomato", "cheese", "steak", "onion", "potato"],
		"reserve": "reserve_cheese",
		"recipes": [
			{"id": "bruschetta", "name": "Bruschetta", "short": "BRUSCH", "icon": "bread", "mode": "plate", "needs": ["bun:raw", "tomato:chopped"], "price": 20, "patience": 56.0, "dish_model": "bruschetta", "color": Color("e36544")},
			{"id": "bistecca", "name": "Pan Steak", "short": "STEAK", "icon": "meat", "mode": "plate", "needs": ["steak:cooked", "onion:chopped"], "price": 28, "patience": 64.0, "dish_model": "steak_plate", "color": Color("bf483b")},
			{"id": "tuscan_soup", "name": "Tuscan Soup", "short": "SOUP", "icon": "cauldron", "mode": "boil", "needs": ["tomato:chopped", "potato:chopped"], "price": 30, "patience": 70.0, "dish_model": "restaurant_bits/food_stew", "color": Color("d9532b")},
			{"id": "wood_pizza", "name": "Brick Pizza", "short": "PIZZA", "icon": "pizza-slice", "mode": "bake", "needs": ["reserve_cheese:raw", "tomato:chopped"], "price": 45, "patience": 82.0, "dish_model": "pizza_plate", "color": Color("f0b429"), "critic": true},
		],
	},
	{
		"id": "diner", "name": "Sunset Grill",
		"style": "toon", "hud": "cartoon",
		"lights": ["evening", "daylight", "candles"],
		"floor_kitchen": "tiles #aebcc4", "floor_dining": "wood floor #74543a", "floor_pantry": "concrete #7a8288", "floor_alley": "paving #62666c",
		"wall_kitchen": "tiles #b2c6cf", "wall_dining": "plaster #cbb8a2", "wall_trim": "metal #465460", "wall_outside": "brick wall #7c4038",
		"counter": "restaurant_bits/kitchencounter_straight_a",
		"counter_alt": "restaurant_bits/kitchencounter_straight_b",
		"counter_dec": "restaurant_bits/kitchencounter_straight_a_decorated",
		"sink": "restaurant_bits/kitchencounter_sink",
		"stove": "restaurant_bits/stove_single",
		"oven": "restaurant_bits/oven",
		"fridge": "restaurant_bits/fridge_a",
		"table": "restaurant_bits/table_round_a_small",
		"chair": "restaurant_bits/chair_a",
		"board": "restaurant_bits/cuttingboard",
		"accent": Color("e04a42"), "lamp_color": Color("ffe4b5"),
		"crates": ["bun", "cheese", "lettuce", "patty", "potato", "onion", "tomato"],
		"reserve": "reserve_ham",
		"recipes": [
			{"id": "melt", "name": "Cheese Melt", "short": "MELT", "icon": "cheese-wedge", "mode": "plate", "needs": ["bun:raw", "cheese:chopped"], "price": 20, "patience": 56.0, "dish_model": "melt", "color": Color("f2be35")},
			{"id": "cheeseburger", "name": "Grill Burger", "short": "BURGER", "icon": "hamburger", "mode": "plate", "needs": ["bun:raw", "patty:cooked"], "price": 26, "patience": 64.0, "dish_model": "ultimatefood/cheeseburger", "color": Color("e87830")},
			{"id": "chowder", "name": "Potato Soup", "short": "SOUP", "icon": "cauldron", "mode": "boil", "needs": ["potato:chopped", "onion:chopped"], "price": 30, "patience": 70.0, "dish_model": "restaurant_bits/food_stew", "color": Color("d49635")},
			{"id": "prime_roast", "name": "Prime Roast", "short": "ROAST", "icon": "meat", "mode": "bake", "needs": ["reserve_ham:raw", "tomato:chopped"], "price": 45, "patience": 82.0, "dish_model": "restaurant_bits/food_dinner", "color": Color("f0b429"), "critic": true},
		],
	},
]

const UPGRADES := [
	{"id": "shoes", "name": "Turbo Kitchen Shoes", "desc": "Faster run & dash", "cost": 25, "icon": "sprint"},
	{"id": "knives", "name": "Copper Pans & Knives", "desc": "40% faster chop & cook", "cost": 30, "icon": "curvy-knife"},
	{"id": "washer", "name": "Turbo Scrubber", "desc": "Fast wash & extra plate", "cost": 20, "icon": "water-drop"},
	{"id": "safety", "name": "Fire & Pest Guard", "desc": "Slower fires & foam boost", "cost": 20, "icon": "shield"},
]


static func ingredient_info(ing_id: String) -> Dictionary:
	return INGREDIENTS.get(ing_id, INGREDIENTS["tomato"])


static func token_of(ing_id: String, state: String) -> String:
	return "%s:%s" % [ing_id, state]


static func split_token(tok: String) -> Array:
	var p := tok.split(":")
	return [p[0], p[1] if p.size() > 1 else "raw"]


## Which recipes in the theme accept this token at this mode ("plate" / "boil" / "bake") given existing tokens.
static func matching_recipes(theme: Dictionary, mode: String, existing: Array, extra_tok := "") -> Array:
	var all: Array = existing.duplicate()
	if extra_tok != "":
		all.append(extra_tok)
	var out := []
	for rec in theme.recipes:
		if rec.mode != mode:
			continue
		var need: Array = rec.needs.duplicate()
		var ok := true
		for t in all:
			if t in need:
				need.erase(t)
			else:
				ok = false
				break
		if ok:
			out.append({"recipe": rec, "missing": need})
	return out


## Exact finished recipe match for a list of tokens in a given mode.
static func completed_recipe(theme: Dictionary, mode: String, tokens: Array) -> Dictionary:
	for rec in theme.recipes:
		if rec.mode != mode or rec.needs.size() != tokens.size():
			continue
		var need: Array = rec.needs.duplicate()
		var ok := true
		for t in tokens:
			if t in need:
				need.erase(t)
			else:
				ok = false
				break
		if ok and need.is_empty():
			return rec
	return {}


## Build a visual Node3D for any plated dish (either a direct catalog model or a neat plated composite).
static func build_dish_visual(dish_model: String) -> Node3D:
	var root := Node3D.new()
	if "/" in dish_model:
		var m := Lib.make(dish_model, 0.22 if "burger" not in dish_model else 0.18)
		if "burger" in dish_model and "restaurant_bits" not in dish_model:
			var p := Lib.make("restaurant_bits/plate", 0.04)
			root.add_child(p)
			m.position.y = 0.035
		root.add_child(m)
		return root
	# Composite plated dishes on a crisp restaurant plate
	var plate := Lib.make("restaurant_bits/plate", 0.04)
	root.add_child(plate)
	match dish_model:
		"salad":
			var l := Lib.make("restaurant_bits/food_ingredient_lettuce_chopped", 0.12)
			l.position = Vector3(-0.04, 0.03, 0.02)
			var t := Lib.make("restaurant_bits/food_ingredient_tomato_slices", 0.08)
			t.position = Vector3(0.05, 0.04, -0.02)
			root.add_child(l)
			root.add_child(t)
		"sushi":
			for i in 2:
				var s := Lib.make("sushirestaurantkit/salmon_nigiri", 0.09)
				s.position = Vector3((i - 0.5) * 0.12, 0.035, 0.0)
				root.add_child(s)
		"steak_plate":
			var st := Lib.make("ultimatefood/steak", 0.09)
			st.position = Vector3(-0.02, 0.035, 0.0)
			var g := Lib.make("restaurant_bits/food_ingredient_onion_chopped", 0.07)
			g.position = Vector3(0.07, 0.04, 0.05)
			root.add_child(st)
			root.add_child(g)
		"bruschetta":
			var b := Lib.make("restaurant_bits/food_ingredient_bun", 0.11)
			b.position = Vector3(-0.03, 0.035, 0.0)
			var t := Lib.make("restaurant_bits/food_ingredient_tomato_slices", 0.07)
			t.position = Vector3(0.04, 0.09, 0.0)
			root.add_child(b)
			root.add_child(t)
		"pizza_plate":
			var pz := Lib.make("ultimatefood/pizza", 0.05)
			pz.scale = Vector3(1.1, 1.4, 1.1)
			pz.position.y = 0.035
			root.add_child(pz)
		"melt":
			var b := Lib.make("restaurant_bits/food_ingredient_bun", 0.12)
			b.position.y = 0.035
			var ch := Lib.make("restaurant_bits/food_ingredient_cheese_chopped", 0.08)
			ch.position = Vector3(0.0, 0.10, 0.0)
			root.add_child(b)
			root.add_child(ch)
		_:
			var d := Lib.make("restaurant_bits/food_dinner", 0.22)
			d.position.y = 0.03
			root.add_child(d)
	return root
