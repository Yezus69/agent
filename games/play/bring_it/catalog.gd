extends RefCounted
## Curated data for Shift of Hands (bring_it): 24 workplaces, 10 heroes, 8 visual looks,
## camera profiles, HUD styles, and natural-language synonym phrasing banks.

# ---- 10 DISTINCT HEROES (varied height, width, speed, weight, jump, gravity, 1P arm style) ----
const HEROES := [
	{
		"id": "pip", "name": "Pip", "title": "Nimble Apprentice",
		"model": "ultimate_modular_ruins/character_animated", "hands": "human",
		"tall": 1.24, "wide": 0.28, "walk": 3.2, "run": 6.4, "sprint": 7.8,
		"jump": 2.0, "jumps": 2, "gravity": 23.0, "gain": 28.0, "brake": 28.0, "turn": 14.0,
		"heavy_mult": 0.65, "tray_steady": 0.9,
	},
	{
		"id": "bram", "name": "Bram", "title": "Heavy Dockhand",
		"model": "ultimatemodularcharacters/worker", "hands": "human",
		"tall": 1.86, "wide": 0.36, "walk": 2.6, "run": 5.2, "sprint": 6.6,
		"jump": 1.35, "jumps": 1, "gravity": 27.0, "gain": 16.0, "brake": 16.0, "turn": 9.0,
		"heavy_mult": 0.92, "tray_steady": 1.05,
	},
	{
		"id": "mina", "name": "Mina", "title": "Swift Courier",
		"model": "ultimatemodularwomen/worker", "hands": "human",
		"tall": 1.64, "wide": 0.30, "walk": 3.4, "run": 7.1, "sprint": 8.6,
		"jump": 1.8, "jumps": 2, "gravity": 24.0, "gain": 30.0, "brake": 29.0, "turn": 14.5,
		"heavy_mult": 0.72, "tray_steady": 0.85,
	},
	{
		"id": "bolt", "name": "Bolt-7", "title": "Servo Attendant",
		"model": "animated_robot/robot", "hands": "robot",
		"tall": 1.56, "wide": 0.33, "walk": 2.4, "run": 4.8, "sprint": 6.0,
		"jump": 1.3, "jumps": 1, "gravity": 25.0, "gain": 20.0, "brake": 26.0, "turn": 8.0,
		"heavy_mult": 0.88, "tray_steady": 1.35,
	},
	{
		"id": "george", "name": "Gantry-9", "title": "Heavy Loader Mech",
		"model": "animated_mech/george", "hands": "robot",
		"tall": 2.02, "wide": 0.40, "walk": 2.2, "run": 4.5, "sprint": 5.6,
		"jump": 1.2, "jumps": 1, "gravity": 29.0, "gain": 13.0, "brake": 14.0, "turn": 6.8,
		"heavy_mult": 1.0, "tray_steady": 1.2,
	},
	{
		"id": "marcel", "name": "Marcel", "title": "Bistro Runner",
		"model": "ultimate_animated_characters/chef_hat", "hands": "human",
		"tall": 1.54, "wide": 0.32, "walk": 2.9, "run": 5.9, "sprint": 7.4,
		"jump": 1.65, "jumps": 1, "gravity": 23.0, "gain": 24.0, "brake": 24.0, "turn": 12.0,
		"heavy_mult": 0.78, "tray_steady": 1.25,
	},
	{
		"id": "rae", "name": "Astro-Rae", "title": "Low-G Specialist",
		"model": "ultimatespacekit/astronaut_raetheredpanda", "hands": "robot",
		"tall": 1.66, "wide": 0.34, "walk": 2.8, "run": 5.6, "sprint": 7.0,
		"jump": 2.05, "jumps": 2, "gravity": 17.5, "gain": 18.0, "brake": 16.0, "turn": 10.5,
		"heavy_mult": 0.82, "tray_steady": 1.1,
	},
	{
		"id": "toby", "name": "Toby", "title": "Stout Helper Bear",
		"model": "mini_game_variety/bear", "hands": "human",
		"tall": 1.34, "wide": 0.36, "walk": 2.6, "run": 5.4, "sprint": 6.8,
		"jump": 1.55, "jumps": 1, "gravity": 25.0, "gain": 18.0, "brake": 17.0, "turn": 9.5,
		"heavy_mult": 0.9, "tray_steady": 1.0,
	},
	{
		"id": "vera", "name": "Vera", "title": "Ward Orderly",
		"model": "ultimate_animated_characters/doctor_female_young", "hands": "human",
		"tall": 1.72, "wide": 0.31, "walk": 3.1, "run": 6.2, "sprint": 7.6,
		"jump": 1.48, "jumps": 1, "gravity": 24.0, "gain": 25.0, "brake": 25.0, "turn": 12.5,
		"heavy_mult": 0.76, "tray_steady": 1.2,
	},
	{
		"id": "alder", "name": "Alder", "title": "Field Quartermaster",
		"model": "people/ranger_man", "hands": "human",
		"tall": 1.84, "wide": 0.34, "walk": 3.2, "run": 6.5, "sprint": 8.0,
		"jump": 1.75, "jumps": 1, "gravity": 24.5, "gain": 22.0, "brake": 22.0, "turn": 11.5,
		"heavy_mult": 0.85, "tray_steady": 1.0,
	},
]

# ---- 8 DISTINCT LOOKS (cycled anew at every part) ----
const LOOKS := [
	{"id": "toy", "name": "Bright Toy", "style": "cel", "lib": "toon", "room_light": "bright", "out_light": "candy", "weather": "clear", "lamp_tone": Color("#fff2cc")},
	{"id": "clay", "name": "Miniature Clay", "style": "clay", "lib": "toon", "room_light": "daylight", "out_light": "morning", "weather": "clear", "lamp_tone": Color("#ffe8b8")},
	{"id": "painted", "name": "Painted Canvas", "style": "painted", "lib": "painted", "room_light": "evening", "out_light": "afternoon", "weather": "leaves", "lamp_tone": Color("#ffd088")},
	{"id": "real", "name": "Crisp Studio", "style": "real", "lib": "real", "room_light": "daylight", "out_light": "noon", "weather": "clear", "lamp_tone": Color("#fff5e6")},
	{"id": "console", "name": "Old Console", "style": "console", "lib": "retro", "room_light": "daylight", "out_light": "morning", "weather": "clear", "lamp_tone": Color("#ffe4a0")},
	{"id": "night", "name": "Night Lamps", "style": "dark", "lib": "painted", "room_light": "torches", "out_light": "night", "weather": "fireflies", "lamp_tone": Color("#ff9c48"), "night": true},
	{"id": "snow", "name": "Winter Frost", "style": "real", "lib": "real", "room_light": "ice", "out_light": "winter", "weather": "snow", "lamp_tone": Color("#c8ecff")},
	{"id": "desert", "name": "Desert Sun", "style": "lowpoly", "lib": "painted", "room_light": "furnace", "out_light": "desert", "weather": "dust", "lamp_tone": Color("#ffbe70")},
	{"id": "jungle", "name": "Jungle Sun", "style": "painted", "lib": "toon", "room_light": "daylight", "out_light": "dawn", "weather": "leaves", "lamp_tone": Color("#e8f4b8")},
]

# ---- CAMERA PROFILES (half 1P, half 3P) ----
const CAMS_1P := [
	{"id": "fp_crisp", "kind": "first", "fov": 78.0, "speed": 2.9, "bob": 0.35, "sway": 0.0, "tilt": -0.14},
	{"id": "fp_wide", "kind": "first", "fov": 84.0, "speed": 3.2, "bob": 0.55, "sway": 0.12, "tilt": -0.18},
	{"id": "fp_servo", "kind": "robot", "fov": 73.0, "speed": 2.2, "bob": 0.45, "sway": 0.55, "tilt": -0.20},
]
const CAMS_3P := [
	{"id": "tp_close", "kind": "behind", "distance": 2.8, "height": 0.12, "tilt": -0.18, "lag": 0.05, "fov": 72.0, "drift": 1.1},
	{"id": "tp_classic", "kind": "behind", "distance": 3.8, "height": 0.42, "tilt": -0.28, "lag": 0.11, "fov": 66.0, "drift": 0.85},
	{"id": "tp_far_high", "kind": "behind", "distance": 4.7, "height": 0.95, "tilt": -0.44, "lag": 0.16, "fov": 60.0, "drift": 0.55},
	{"id": "tp_shoulder", "kind": "shoulder", "distance": 2.4, "height": 0.08, "side": 0.48, "tilt": -0.12, "lag": 0.05, "fov": 69.0, "drift": 0.0},
	{"id": "tp_lakitu", "kind": "lakitu", "distance": 4.3, "height": 0.78, "tilt": -0.32, "lag": 0.24, "fov": 60.0, "drift": 0.0},
	{"id": "tp_high_lazy", "kind": "behind", "distance": 4.3, "height": 0.90, "tilt": -0.39, "lag": 0.21, "fov": 58.0, "drift": 0.35},
]

# ---- HUD STYLES & GOAL CORNERS ----
const HUD_STYLES := ["hearts", "bars", "cartoon", "modern", "fantasy", "pixel", "robot", "paper"]
const GOAL_CORNERS := ["tl", "tc", "tr", "cl", "bl", "br"]

# ---- WALL-HUNG ART & DECOR PER WORKPLACE ----
const WALL_HANGS := {
	"kitchen": ["kitchen_objects/utensilrack002", "decor_art/wall_clock"],
	"bakery": ["decor_art/wall_clock", "painting/painting_0957cbba"],
	"garage": ["decor_art/wall_clock", "lighting/industrial_caged_sconce"],
	"hospital": ["decor_art/wall_clock", "ultimatehomeinterior/bathroom_mirror1"],
	"laundry": ["ultimatehomeinterior/bathroom_mirror1", "decor_art/wall_clock"],
	"greenhouse": ["tools_equipment/garden_hose_wall_mounted_01", "decor_art/wall_clock"],
	"post_room": ["decor_art/wall_clock", "furniture_bits/pictureframe_large_a"],
	"stage": ["ultimatehomeinterior/curtains_double", "dungeon_remastered/banner_blue"],
	"galley": ["vehicles_transport/lifebuoy", "dungeon_remastered/banner_blue"],
	"toy_shop": ["painting/painting_0957cbba", "decor_art/wall_clock"],
	"stable": ["fantasy_props_megakit/peg_rack", "dungeon_remastered/banner_blue"],
	"laboratory": ["decor_art/wall_clock", "lighting/industrial_caged_sconce"],
	"building_site": ["lighting/industrial_caged_sconce"],
	"library": ["painting/painting_0957cbba", "furniture_bits/pictureframe_large_a"],
	"forge": ["dungeon_remastered/sword_shield", "fantasy_props_megakit/peg_rack"],
	"apothecary": ["painting/painting_0957cbba", "fantasy_props_megakit/peg_rack"],
	"dock_quay": ["vehicles_transport/lifebuoy"],
	"clock_attic": ["decor_art/wall_clock", "decor_art/vintage_telephone_wall_clock"],
	"music_studio": ["painting/painting_0957cbba", "furniture_bits/pictureframe_large_a"],
	"tailor": ["ultimatehomeinterior/bathroom_mirror1", "painting/painting_0957cbba"],
	"ski_lodge": ["painting/painting_0957cbba", "dungeon_remastered/sword_shield"],
	"caravan": ["dungeon_remastered/banner_blue", "painting/painting_0957cbba"],
	"cellar": ["fantasy_props_megakit/peg_rack", "dungeon_remastered/banner_blue"],
	"cargo_bay": ["lighting/industrial_caged_sconce", "cyberpunkgamekit/cyberpunk_signs"],
}

# ---- CURATED OBJECT ARCHETYPES (all visually verified IDs from catalog.json) ----
# props: model, tall, color_tag, color_hex, size_tag, kind_tag, weight_kg, roll, fragile, hot, hangable, names[]
const OBJECTS := {
	"red_mug": {"model": "food_and_utensils/mug_13", "tall": 0.22, "color": "red", "hex": "#d93838", "size": "small", "kind": "dish", "kg": 1, "fragile": true, "hang": true, "names": ["red mug", "crimson cup", "scarlet mug"]},
	"blue_mug": {"model": "food_and_utensils/mug_15", "tall": 0.22, "color": "blue", "hex": "#3488e0", "size": "small", "kind": "dish", "kg": 1, "fragile": true, "hang": true, "names": ["blue mug", "azure cup", "cobalt mug"]},
	"yellow_mug": {"model": "food_and_utensils/mug_11", "tall": 0.22, "color": "gold", "hex": "#f2c629", "size": "small", "kind": "dish", "kg": 1, "fragile": true, "hang": true, "names": ["yellow mug", "gold cup", "sunny mug"]},
	"green_mug": {"model": "food_and_utensils/mug_17", "tall": 0.22, "color": "green", "hex": "#44bf6e", "size": "small", "kind": "dish", "kg": 1, "fragile": true, "hang": true, "names": ["green mug", "mint cup", "jade mug"]},
	"plate": {"model": "dungeon_remastered/plate", "tall": 0.10, "color": "white", "hex": "#e8e4da", "size": "small", "kind": "dish", "kg": 1, "fragile": true, "names": ["ceramic plate", "dinner dish", "porcelain plate"]},
	"bowl": {"model": "restaurant_bits/bowl", "tall": 0.18, "color": "white", "hex": "#e6d8be", "size": "small", "kind": "dish", "kg": 1, "fragile": true, "names": ["soup bowl", "mixing bowl", "clay bowl"]},
	"pot": {"model": "restaurant_bits/pot_a", "tall": 0.34, "color": "metal", "hex": "#8c96a4", "size": "big", "kind": "dish", "kg": 3, "hot": true, "names": ["copper pot", "stew pot", "stockpot"]},
	"pan": {"model": "restaurant_bits/pan_006", "tall": 0.14, "color": "metal", "hex": "#585e68", "size": "small", "kind": "dish", "kg": 2, "hot": true, "hang": true, "names": ["frying pan", "skillet", "iron pan"]},
	"teapot": {"model": "food_and_utensils/teapot_0", "tall": 0.26, "color": "white", "hex": "#ddd6cc", "size": "small", "kind": "dish", "kg": 2, "fragile": true, "names": ["teapot", "tea kettle", "brewing pot"]},
	"pitcher": {"model": "kitchen_objects/pitcher001", "tall": 0.34, "color": "blue", "hex": "#6cb8e6", "size": "small", "kind": "bottle", "kg": 2, "pour": true, "names": ["water pitcher", "pouring jug", "carafe"]},
	"watering_can": {"model": "tools_equipment/watering_can_metal_01", "tall": 0.34, "color": "metal", "hex": "#8b98a6", "size": "big", "kind": "tool", "kg": 2, "pour": true, "names": ["watering can", "tin sprinkler", "garden can"]},
	"green_can": {"model": "watering_can/water_can_feadfb9d", "tall": 0.36, "color": "green", "hex": "#3d8c52", "size": "big", "kind": "tool", "kg": 2, "pour": true, "names": ["green watering can", "garden pitcher", "spout can"]},
	"oil_can": {"model": "containers_storage/small_oil_can_01", "tall": 0.32, "color": "red", "hex": "#cc3b2e", "size": "small", "kind": "tool", "kg": 2, "pour": true, "names": ["oil can", "grease oiler", "lubricant can"]},
	"jerrycan": {"model": "containers_storage/metal_jerrycan", "tall": 0.46, "color": "red", "hex": "#c43028", "size": "big", "kind": "tool", "kg": 4, "heavy": true, "pour": true, "names": ["fuel can", "heavy jerrycan", "petrol tin"]},
	"bread": {"model": "ultimatefood/bread", "tall": 0.26, "color": "gold", "hex": "#d99d4a", "size": "small", "kind": "food", "kg": 1, "names": ["bread loaf", "warm loaf", "baked bread"]},
	"cake": {"model": "junkfood/cake", "tall": 0.28, "color": "red", "hex": "#f294a8", "size": "big", "kind": "food", "kg": 2, "fragile": true, "names": ["frosted cake", "layer cake", "pastry cake"]},
	"donut": {"model": "junkfood/donut2", "tall": 0.14, "color": "gold", "hex": "#e892a8", "size": "small", "kind": "food", "kg": 1, "roll": true, "names": ["glazed donut", "ring pastry", "sweet donut"]},
	"croissant": {"model": "ultimatefood/croissant", "tall": 0.16, "color": "gold", "hex": "#e0a642", "size": "small", "kind": "food", "kg": 1, "names": ["croissant", "flaky roll", "butter pastry"]},
	"apple": {"model": "ultimatecrops/apple_crop", "tall": 0.22, "color": "red", "hex": "#d93030", "size": "small", "kind": "food", "kg": 1, "roll": true, "names": ["red apple", "crisp apple", "orchard apple"]},
	"cheese": {"model": "restaurant_bits/food_ingredient_cheese", "tall": 0.20, "color": "gold", "hex": "#f5cb38", "size": "small", "kind": "food", "kg": 2, "names": ["cheese wedge", "cheddar block", "yellow cheese"]},
	"tomato": {"model": "restaurant_bits/food_ingredient_tomato", "tall": 0.20, "color": "red", "hex": "#e03228", "size": "small", "kind": "food", "kg": 1, "roll": true, "names": ["ripe tomato", "red tomato", "garden tomato"]},
	"carrot": {"model": "restaurant_bits/food_ingredient_carrot", "tall": 0.28, "color": "gold", "hex": "#f07c24", "size": "small", "kind": "food", "kg": 1, "names": ["fresh carrot", "orange carrot", "crisp carrot"]},
	"fish": {"model": "fish/cartoon_fish_2ce6e525", "tall": 0.26, "color": "blue", "hex": "#4c96d8", "size": "small", "kind": "food", "kg": 2, "slippery": true, "names": ["fresh fish", "market fish", "silver catch"]},
	"wrench": {"model": "rpg_tools_bits/wrench_a", "tall": 0.36, "color": "metal", "hex": "#9aa6b5", "size": "small", "kind": "tool", "kg": 2, "hang": true, "names": ["steel wrench", "spanner", "silver wrench"]},
	"pipe_wrench": {"model": "tools_equipment/pipe_wrench", "tall": 0.42, "color": "red", "hex": "#c4382c", "size": "big", "kind": "tool", "kg": 3, "hang": true, "names": ["pipe wrench", "red wrench", "heavy spanner"]},
	"hammer": {"model": "hammer/cartoon_hammer_4b3a4821", "tall": 0.42, "color": "gold", "hex": "#a87038", "size": "small", "kind": "tool", "kg": 2, "hang": true, "names": ["mallet", "claw hammer", "shop hammer"]},
	"toolbox": {"model": "toolbox/tool_box_9645cd0a", "tall": 0.34, "color": "red", "hex": "#e06224", "size": "big", "kind": "box", "kg": 4, "heavy": true, "stack": true, "names": ["toolbox", "orange tool case", "repair chest"]},
	"blue_toolbox": {"model": "toolbox/toolbox_d5c1517b", "tall": 0.34, "color": "blue", "hex": "#3b78b8", "size": "big", "kind": "box", "kg": 3, "stack": true, "names": ["tech case", "blue toolbox", "service kit"]},
	"green_potion": {"model": "fantasy_props_megakit/potion_1", "tall": 0.28, "color": "green", "hex": "#42c456", "size": "small", "kind": "bottle", "kg": 1, "fragile": true, "names": ["green flask", "emerald vial", "herb elixir"]},
	"red_potion": {"model": "fantasy_props_megakit/potion_2", "tall": 0.30, "color": "red", "hex": "#d93636", "size": "small", "kind": "bottle", "kg": 1, "fragile": true, "names": ["red flask", "ruby vial", "crimson tonic"]},
	"purple_potion": {"model": "fantasy_props_megakit/potion_4", "tall": 0.28, "color": "blue", "hex": "#7c4cd9", "size": "small", "kind": "bottle", "kg": 1, "fragile": true, "names": ["indigo flask", "violet vial", "tincture bottle"]},
	"blue_potion": {"model": "medieval_dungeon/potion", "tall": 0.30, "color": "blue", "hex": "#3878e8", "size": "small", "kind": "bottle", "kg": 1, "fragile": true, "names": ["blue flask", "cobalt bottle", "serum vial"]},
	"lantern": {"model": "halloween_bits/lantern_standing", "tall": 0.38, "color": "gold", "hex": "#f2b838", "size": "small", "kind": "tool", "kg": 2, "hang": true, "names": ["brass lantern", "lamp lantern", "oil lantern"]},
	"parcel_blue": {"model": "holiday_bits/present_a_blue", "tall": 0.36, "color": "blue", "hex": "#3474d8", "size": "big", "kind": "box", "kg": 2, "stack": true, "names": ["blue parcel", "blue package", "wrapped box"]},
	"parcel_red": {"model": "holiday_bits/present_a_red", "tall": 0.36, "color": "red", "hex": "#d93636", "size": "big", "kind": "box", "kg": 2, "stack": true, "names": ["red parcel", "red package", "crimson box"]},
	"parcel_green": {"model": "holiday_bits/present_a_green", "tall": 0.36, "color": "green", "hex": "#3aa856", "size": "big", "kind": "box", "kg": 3, "stack": true, "names": ["green parcel", "green package", "emerald box"]},
	"parcel_yellow": {"model": "holiday_bits/present_a_yellow", "tall": 0.36, "color": "gold", "hex": "#e8c028", "size": "big", "kind": "box", "kg": 1, "stack": true, "names": ["yellow parcel", "gold package", "amber box"]},
	"cardboard": {"model": "box/low_poly_stylized_cardboard_box_a1fdc869", "tall": 0.42, "color": "gold", "hex": "#c89b62", "size": "big", "kind": "box", "kg": 3, "stack": true, "names": ["cardboard box", "shipping carton", "mail parcel"]},
	"wood_crate": {"model": "restaurant_bits/crate", "tall": 0.44, "color": "gold", "hex": "#b07c44", "size": "big", "kind": "box", "kg": 4, "heavy": true, "stack": true, "names": ["wooden crate", "supply box", "cargo crate"]},
	"plastic_crate": {"model": "containers_storage/plastic_crate_02", "tall": 0.36, "color": "red", "hex": "#c83c34", "size": "big", "kind": "box", "kg": 2, "stack": true, "names": ["red crate", "storage bin", "plastic crate"]},
	"book": {"model": "book/low_poly_stylized_book_e8e50b16", "tall": 0.16, "color": "blue", "hex": "#3c68a8", "size": "small", "kind": "box", "kg": 1, "stack": true, "names": ["bound ledger", "archive book", "thick volume"]},
	"spellbook": {"model": "adventurers_1.0/spellbook_closed", "tall": 0.28, "color": "red", "hex": "#9e3030", "size": "small", "kind": "box", "kg": 2, "stack": true, "names": ["red folio", "heavy tome", "bound manual"]},
	"teddy": {"model": "teddy_bear/teddy_0ce76299", "tall": 0.38, "color": "gold", "hex": "#b87c4c", "size": "small", "kind": "toy", "kg": 1, "names": ["teddy bear", "plush bear", "stuffed bear"]},
	"duck": {"model": "rubber_duck/rubberduck_5b20ca71", "tall": 0.24, "color": "gold", "hex": "#f5d024", "size": "small", "kind": "toy", "kg": 1, "roll": true, "names": ["rubber duck", "yellow duck", "bath duck"]},
	"toy_car": {"model": "toy/toy_car_8225fc44", "tall": 0.26, "color": "red", "hex": "#e04438", "size": "small", "kind": "toy", "kg": 1, "roll": true, "names": ["toy car", "red racer", "wooden car"]},
	"ball": {"model": "holiday_bits/basketball", "tall": 0.36, "color": "red", "hex": "#e06c28", "size": "big", "kind": "toy", "kg": 1, "roll": true, "names": ["basketball", "bouncy ball", "orange ball"]},
	"medkit": {"model": "cyberpunkgamekit/pickup_health", "tall": 0.34, "color": "white", "hex": "#edf2f5", "size": "big", "kind": "box", "kg": 2, "stack": true, "names": ["medkit", "first-aid case", "ward pack"]},
	"bandage": {"model": "survival/bandages", "tall": 0.22, "color": "white", "hex": "#ecece8", "size": "small", "kind": "box", "kg": 1, "names": ["bandage roll", "gauze pack", "dressing roll"]},
	"pill_bottle": {"model": "pill_bottle/coq10", "tall": 0.22, "color": "gold", "hex": "#e0a830", "size": "small", "kind": "bottle", "kg": 1, "names": ["medicine bottle", "pill jar", "tonic bottle"]},
	"battery": {"model": "cyberpunkgamekit/pickup_tank", "tall": 0.32, "color": "green", "hex": "#42d87c", "size": "small", "kind": "tool", "kg": 3, "names": ["power cell", "energy core", "fuel cell"]},
	"cog": {"model": "resource_bits/parts_cog", "tall": 0.34, "color": "gold", "hex": "#c8a048", "size": "small", "kind": "tool", "kg": 3, "hang": true, "names": ["brass gear", "clock cog", "drive wheel"]},
	"brick": {"model": "resource_bits/stone_brick", "tall": 0.22, "color": "red", "hex": "#b0563c", "size": "small", "kind": "box", "kg": 4, "heavy": true, "stack": true, "names": ["masonry brick", "clay brick", "stone block"]},
	"ingot": {"model": "resource_bits/copper_bar", "tall": 0.20, "color": "gold", "hex": "#d48448", "size": "small", "kind": "box", "kg": 4, "heavy": true, "hot": true, "stack": true, "names": ["copper bar", "forged ingot", "metal bar"]},
	"cloth": {"model": "resource_bits/textiles_a", "tall": 0.26, "color": "blue", "hex": "#4a78c4", "size": "big", "kind": "cloth", "kg": 1, "stack": true, "names": ["folded cloth", "linen bundle", "fabric roll"]},
	"towel": {"model": "ultimatehomeinterior/bathroom_towel", "tall": 0.26, "color": "white", "hex": "#e8eff5", "size": "small", "kind": "cloth", "kg": 1, "hang": true, "names": ["clean towel", "bath towel", "folded linen"]},
	"potted_plant": {"model": "potted_plant/decorative_plant_pot_dd654e44", "tall": 0.44, "color": "green", "hex": "#4a9e48", "size": "big", "kind": "plant", "kg": 3, "fragile": true, "names": ["potted plant", "clay planter", "houseplant"]},
	"succulent": {"model": "kitchen_objects/plant003", "tall": 0.26, "color": "green", "hex": "#5eb868", "size": "small", "kind": "plant", "kg": 1, "fragile": true, "names": ["mini planter", "succulent pot", "small fern"]},
	"bucket": {"model": "rpg_tools_bits/bucket_metal", "tall": 0.34, "color": "metal", "hex": "#8c98a8", "size": "big", "kind": "tool", "kg": 2, "pour": true, "names": ["metal bucket", "water pail", "iron bucket"]},
	"clock": {"model": "electronics_appliances/alarm_clock_01", "tall": 0.26, "color": "gold", "hex": "#d4a444", "size": "small", "kind": "tool", "kg": 1, "fragile": true, "names": ["brass clock", "alarm clock", "desk timepiece"]},
	"helmet": {"model": "mixed_bag_1/mining_helmet", "tall": 0.28, "color": "gold", "hex": "#f0c428", "size": "small", "kind": "tool", "kg": 1, "hang": true, "names": ["hard hat", "safety helmet", "site helmet"]},
	"suitcase": {"model": "mini_game_variety/case", "tall": 0.42, "color": "red", "hex": "#9c4832", "size": "big", "kind": "box", "kg": 4, "heavy": true, "stack": true, "names": ["leather case", "travel trunk", "heavy suitcase"]},
	"wine_bottle": {"model": "food_and_utensils/wine_1", "tall": 0.32, "color": "green", "hex": "#346e42", "size": "small", "kind": "bottle", "kg": 1, "fragile": true, "roll": true, "names": ["glass bottle", "vintage bottle", "green bottle"]},
	"milk": {"model": "food_and_utensils/milk_0", "tall": 0.28, "color": "white", "hex": "#eff4f8", "size": "small", "kind": "bottle", "kg": 1, "pour": true, "names": ["milk carton", "dairy jug", "fresh milk"]},
	"drum": {"model": "drum/drum_9860c003", "tall": 0.38, "color": "red", "hex": "#c84038", "size": "big", "kind": "toy", "kg": 2, "roll": true, "names": ["hand drum", "stage drum", "snare drum"]},
	"trophy": {"model": "trophy/trophy_from_poly_by_google_1915ece9", "tall": 0.38, "color": "gold", "hex": "#f2c438", "size": "small", "kind": "dish", "kg": 2, "names": ["gold trophy", "brass cup", "prize goblet"]},
	"key": {"model": "dungeon_remastered/key", "tall": 0.24, "color": "gold", "hex": "#f4c21f", "size": "small", "kind": "tool", "kg": 1, "hang": true, "names": ["brass key", "iron key", "store key"]},
	"vase": {"model": "decor_art/antique_ceramic_vase_01", "tall": 0.40, "color": "blue", "hex": "#4c72a8", "size": "big", "kind": "dish", "kg": 2, "fragile": true, "names": ["ceramic vase", "painted urn", "tall vase"]},
}

# ---- 24 DISTINCT WORKPLACES ----
# Each workplace defines surfaces, architectural style, wall/corner furniture, NPCs, item pools, hazards, and suitable jobs.
const PLACES := [
	{
		"id": "kitchen", "name": "Hearth Kitchen", "outdoor": false, "puddle": true, "hot_hazard": true, "pest": "rat",
		"floor": "tiles #e4dfd2", "wall": "plaster #e8e2d0", "trim": "wood #6e4e34", "ceil": "plaster #f2eee6",
		"furniture": ["restaurant_bits/fridge_a", "restaurant_bits/stove_single", "ultimatehomeinterior/kitchen_sink", "restaurant_bits/kitchencabinet", "restaurant_bits/kitchentable_a"],
		"decor": ["restaurant_bits/dishrack", "kitchen_objects/utensilrack002", "restaurant_bits/pot_a"],
		"npcs": [["ultimate_animated_characters/chef_male", "Chef Bruno"], ["ultimate_animated_characters/chef_hat", "Cook Alma"]],
		"items": ["red_mug", "blue_mug", "yellow_mug", "plate", "bowl", "pot", "pan", "teapot", "apple", "tomato", "cheese"],
		"pour_tool": "pitcher", "cart": "furniture/tool_cart",
		"chain": "wash_dry_put", "preferred_jobs": ["place_exact", "deliver_to_person", "steady_tray", "lay_table", "multi_step_chain", "pour_to_mark", "hang_hook"],
	},
	{
		"id": "bakery", "name": "Sunrise Bakery", "outdoor": false, "puddle": false, "hot_hazard": true, "pest": "rat",
		"floor": "checkered floor #dfd6c4", "wall": "brick wall #d49678", "trim": "wood #7a5234", "ceil": "planks #8c6444",
		"furniture": ["restaurant_bits/oven", "restaurant_bits/stove_multi", "furniture/wooden_display_shelves_01", "restaurant_bits/kitchentable_a", "fantasy_props_megakit/barrel"],
		"decor": ["restaurant_bits/crate", "office_stationery/standing_chalkboard_01", "kitchen_objects/digitalscale001"],
		"npcs": [["ultimate_animated_characters/chef_hat", "Baker Otto"], ["people/villager_woman", "Baker Clara"]],
		"items": ["bread", "cake", "donut", "croissant", "milk", "bowl", "plate", "yellow_mug", "pan"],
		"pour_tool": "milk", "cart": "cart/cart_b5ac89e4",
		"chain": "cook_cool_serve", "preferred_jobs": ["balance_scale", "steady_tray", "multi_step_chain", "return_wrong", "stack_three", "deliver_to_person"],
	},
	{
		"id": "garage", "name": "Wrench & Bay Garage", "outdoor": false, "puddle": true, "hot_hazard": false, "pest": "robot",
		"floor": "concrete #8a8e94", "wall": "concrete block wall #9da4aa", "trim": "metal #464e58", "ceil": "corrugated metal #606870",
		"furniture": ["workbench/work_bench_87b0fa72", "tools_equipment/old_military_compressor", "tools_equipment/metal_tool_chest", "furniture/steel_frame_shelves_02", "vehicles_transport/old_tyre"],
		"decor": ["platformer/cone_blue", "containers_storage/wooden_crate_01", "dungeon_remastered/barrel_large"],
		"npcs": [["ultimatemodularcharacters/worker", "Mechanic Hal"], ["ultimate_animated_characters/worker_female", "Chief Nora"]],
		"items": ["wrench", "pipe_wrench", "hammer", "toolbox", "blue_toolbox", "oil_can", "jerrycan", "cog", "battery", "helmet"],
		"pour_tool": "oil_can", "cart": "furniture/tool_cart",
		"chain": "fill_stamp_send", "preferred_jobs": ["push_cart", "hang_hook", "pour_to_mark", "sort_bins", "insert_slot", "two_hands_pair"],
	},
	{
		"id": "hospital", "name": "St. Rowan Ward", "outdoor": false, "puddle": true, "hot_hazard": false, "pest": "robot",
		"floor": "linoleum #dce8e6", "wall": "plaster #e6f0ee", "trim": "tiles #8cb8c4", "ceil": "plaster #f4f8f8",
		"furniture": ["furniture_bits/bed_single_a", "apparel_personal_items/wheelchair_01", "ultimatehomeinterior/kitchen_sink", "furniture/steel_frame_shelves_02", "cyberpunkgamekit/computer"],
		"decor": ["furniture_bits/table_medium", "containers_storage/plastic_crate_02", "electronics_appliances/alarm_clock_01"],
		"npcs": [["ultimate_animated_characters/doctor_male_old", "Dr. Lind"], ["ultimate_animated_characters/doctor_female_young", "Nurse Vera"]],
		"items": ["medkit", "bandage", "pill_bottle", "blue_potion", "green_potion", "towel", "pitcher", "blue_mug", "plate"],
		"pour_tool": "pitcher", "cart": "furniture/industrial_storage_cart",
		"chain": "wash_dry_put", "preferred_jobs": ["deliver_to_person", "steady_tray", "sort_bins", "push_cart", "two_hands_pair", "multi_step_chain"],
	},
	{
		"id": "laundry", "name": "Suds & Steam Laundry", "outdoor": false, "puddle": true, "hot_hazard": true, "pest": "slime",
		"floor": "tiles #c8dce2", "wall": "tiles #e4eef0", "trim": "plaster #a8c4ce", "ceil": "plaster #eef4f6",
		"furniture": ["washing_machine/washing_machine_cb7b2c36", "ultimatehomeinterior/bathroom_washingmachine", "furniture/wooden_display_shelves_01", "furniture/wooden_table_02", "ultimatehomeinterior/kitchen_sink"],
		"decor": ["basket/clothes_basket_8a3f51d3", "containers_storage/wicker_basket_01", "containers_storage/plastic_crate_02"],
		"npcs": [["people/villager_woman", "Mina the Launderer"], ["ultimate_animated_characters/worker_female", "Clerk Tess"]],
		"items": ["towel", "cloth", "bucket", "red_mug", "blue_mug", "yellow_mug", "green_mug", "plastic_crate", "cardboard"],
		"pour_tool": "bucket", "cart": "furniture/industrial_storage_cart",
		"chain": "wash_dry_put", "preferred_jobs": ["multi_step_chain", "throw_basket", "sort_bins", "stack_three", "hang_hook", "two_hands_pair"],
	},
	{
		"id": "greenhouse", "name": "Glass Conservatory", "outdoor": true, "puddle": true, "hot_hazard": false, "pest": "spider",
		"floor": "stone paving #b6b49e", "wall": "brick wall #a66c56", "trim": "wood #5e7848", "ceil": "planks #6e5a44",
		"furniture": ["fantasy_props_megakit/workbench", "furniture/wooden_display_shelves_01", "wheelbarrow/wheelbarrow_c0dcebcb", "nature/potted_plant_01", "fantasy_props_megakit/barrel"],
		"decor": ["potted_plant/decorative_plant_pot_dd654e44", "kitchen_objects/plant003", "containers_storage/wicker_basket_01"],
		"npcs": [["ultimatemodularcharacters/farmer", "Botanist Fenn"], ["people/villager_woman", "Keeper Ivy"]],
		"items": ["potted_plant", "succulent", "watering_can", "green_can", "apple", "tomato", "carrot", "bucket", "vase"],
		"pour_tool": "green_can", "cart": "cart/wooden_cart_40077b9f",
		"chain": "fill_stamp_send", "preferred_jobs": ["pour_to_mark", "place_exact", "sort_bins", "deliver_to_person", "return_wrong", "two_hands_pair"],
	},
	{
		"id": "post_room", "name": "Sorting Post Room", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "rat",
		"floor": "wood floor #9c7e5a", "wall": "plaster #e0d4be", "trim": "wood #5c4430", "ceil": "plaster #ebe4d4",
		"furniture": ["furniture/steel_frame_shelves_02", "furniture/painted_wooden_shelves", "mailbox/home_us_mailbox_132c790a", "mailbox/week_9_5_mailbox_45204976", "furniture/dining_table"],
		"decor": ["box/low_poly_stylized_cardboard_box_a1fdc869", "kitchen_objects/digitalscale001", "office_stationery/standing_chalkboard_01"],
		"npcs": [["ultimatemodularcharacters/business_man", "Postmaster Eli"], ["ultimatemodularwomen/suit", "Clerk Mara"]],
		"items": ["parcel_blue", "parcel_red", "parcel_green", "parcel_yellow", "cardboard", "book", "spellbook", "suitcase", "wood_crate"],
		"pour_tool": "pitcher", "cart": "furniture/tool_cart",
		"chain": "fill_stamp_send", "preferred_jobs": ["sort_bins", "insert_slot", "balance_scale", "stack_three", "unpack_box", "throw_basket", "push_cart"],
	},
	{
		"id": "stage", "name": "Velvet Theatre Stage", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "spider",
		"floor": "wood floor #7c5032", "wall": "plaster #5e242c", "trim": "wood #44281c", "ceil": "planks #3a2a24",
		"furniture": ["piano/piano_6b74c059", "drum_kit/faceband_drum_a0e4a674", "ultimatehomeinterior/curtains_double", "furniture_bits/table_medium", "furniture_bits/lamp_standing"],
		"decor": ["mixed_bag_1/guitar_a", "fantasy_props_megakit/crate_wooden", "dungeon_remastered/chest"],
		"npcs": [["ultimatemodularwomen/suit", "Director Sylvia"], ["people/villager_man", "Stagehand Pip"]],
		"items": ["drum", "lantern", "trophy", "vase", "suitcase", "red_mug", "cloth", "book", "parcel_red", "parcel_blue"],
		"pour_tool": "pitcher", "cart": "cart/cart_b5ac89e4",
		"chain": "unlock_fetch", "preferred_jobs": ["place_exact", "lay_table", "pull_sledge", "deliver_to_person", "unpack_box", "hang_hook"],
	},
	{
		"id": "galley", "name": "Brigantine Galley", "outdoor": false, "puddle": true, "hot_hazard": true, "pest": "rat",
		"floor": "planks #7d5b3b", "wall": "planks #69492d", "trim": "wood #4a321e", "ceil": "planks #523a24",
		"furniture": ["mixed_bag_1/woodstove", "dungeon_remastered/barrel_large", "fantasy_props_megakit/table_large", "fantasy_props_megakit/shelf_simple", "containers_storage/wine_barrel_01"],
		"decor": ["pirate_kit/prop_anchor", "vehicles_transport/lifebuoy", "dungeon_remastered/chest"],
		"npcs": [["ultimate_animated_characters/pirate_male", "Cook Barnaby"], ["ultimate_animated_characters/chef_male", "Bosun Sal"]],
		"items": ["fish", "pot", "pan", "bread", "cheese", "wine_bottle", "lantern", "bucket", "apple", "wood_crate"],
		"pour_tool": "bucket", "cart": "cart/wooden_cart_40077b9f",
		"chain": "cook_cool_serve", "preferred_jobs": ["steady_tray", "multi_step_chain", "hang_hook", "balance_scale", "return_wrong", "pull_sledge"],
	},
	{
		"id": "toy_shop", "name": "Clockwork Toy Shop", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "slime",
		"floor": "wood floor #c89b64", "wall": "wallpaper #f2dfba", "trim": "wood #a64a38", "ceil": "plaster #fff5e0",
		"furniture": ["furniture/painted_wooden_shelves", "furniture/wooden_display_shelves_01", "electronics_appliances/cashregister_01", "furniture_bits/table_medium", "fantasy_props_megakit/chest_wood"],
		"decor": ["holiday_bits/present_a_blue", "holiday_bits/present_a_yellow", "basket/basket_a0b900d9"],
		"npcs": [["people/villager_man", "Toymaker Pippin"], ["people/villager_woman", "Keeper June"]],
		"items": ["teddy", "duck", "toy_car", "ball", "drum", "parcel_blue", "parcel_red", "parcel_yellow", "parcel_green", "clock"],
		"pour_tool": "watering_can", "cart": "cart/cart_b5ac89e4",
		"chain": "unlock_fetch", "preferred_jobs": ["throw_basket", "sort_bins", "unpack_box", "lay_table", "stack_three", "two_hands_pair", "return_wrong"],
	},
	{
		"id": "stable", "name": "Oakbeam Stable", "outdoor": true, "puddle": true, "hot_hazard": false, "pest": "spider",
		"floor": "dirt #8c7050", "wall": "log wall #7d5b3c", "trim": "wood #563e28", "ceil": "planks #644a30",
		"furniture": ["hay_bale/hay_bales_tianhaochen_1148b82e", "wheelbarrow/wheelbarrow_c0dcebcb", "fantasy_props_megakit/barrel", "fantasy_props_megakit/workbench", "ultimate_animated_animals/horse"],
		"decor": ["rpg_tools_bits/bucket_metal", "fantasy_props_megakit/crate_wooden", "halloween_bits/lantern_standing"],
		"npcs": [["ultimatemodularcharacters/farmer", "Groom Rowan"], ["people/villager_man", "Rider Hal"]],
		"items": ["carrot", "apple", "bucket", "lantern", "wood_crate", "watering_can", "hammer", "cloth", "key"],
		"pour_tool": "bucket", "cart": "cart/wooden_cart_40077b9f",
		"chain": "wash_dry_put", "preferred_jobs": ["pull_sledge", "pour_to_mark", "deliver_to_person", "push_cart", "throw_basket", "hang_hook"],
	},
	{
		"id": "laboratory", "name": "Prism Laboratory", "outdoor": false, "puddle": false, "hot_hazard": true, "pest": "robot",
		"floor": "tiles #d2dce2", "wall": "metal #c0cbd4", "trim": "metal #446888", "ceil": "corrugated metal #96a4b0",
		"furniture": ["electronics_appliances/industrial_microscope", "cyberpunkgamekit/computer", "ultimatemodularscifi/props_pod", "scifiessentialskit/prop_shelves_wideshort", "workbench/workbench_f6e8d34e"],
		"decor": ["containers_storage/plastic_crate_02", "kitchen_objects/digitalscale001", "cyberpunkgamekit/pickup_tank"],
		"npcs": [["ultimate_animated_characters/doctor_female_young", "Dr. Kestrel"], ["ultimate_animated_characters/doctor_male_old", "Prof. Orin"]],
		"items": ["green_potion", "red_potion", "purple_potion", "blue_potion", "battery", "medkit", "pitcher", "blue_toolbox", "pill_bottle"],
		"pour_tool": "pitcher", "cart": "furniture/industrial_storage_cart",
		"chain": "fill_stamp_send", "preferred_jobs": ["pour_to_mark", "balance_scale", "insert_slot", "steady_tray", "two_hands_pair", "multi_step_chain"],
	},
	{
		"id": "building_site", "name": "Skyline Building Site", "outdoor": true, "puddle": false, "hot_hazard": false, "pest": "robot", "open_edge": true,
		"floor": "concrete #989894", "wall": "concrete block wall #888682", "trim": "rusty metal #845a3c", "ceil": "corrugated metal #74787c",
		"furniture": ["workbench/work_bench_87b0fa72", "platformer/cone_blue", "containers_storage/wooden_crate_01", "tools_equipment/old_military_compressor", "wheelbarrow/wheelbarrow_c0dcebcb"],
		"decor": ["vehicles_transport/old_tyre", "dungeon_remastered/barrel_large", "tools_equipment/metal_tool_chest"],
		"npcs": [["ultimatemodularcharacters/worker", "Foreman Cole"], ["ultimate_animated_characters/worker_female", "Rigger Bea"]],
		"items": ["brick", "helmet", "hammer", "wrench", "pipe_wrench", "toolbox", "wood_crate", "jerrycan", "bucket"],
		"pour_tool": "bucket", "cart": "furniture/tool_cart",
		"chain": "fill_stamp_send", "preferred_jobs": ["stack_three", "pull_sledge", "push_cart", "balance_scale", "place_exact", "two_hands_pair"],
	},
	{
		"id": "library", "name": "Lantern Archive", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "spider",
		"floor": "wood floor #6c4a32", "wall": "plaster #cbb896", "trim": "wood #4c3220", "ceil": "planks #5c3e28",
		"furniture": ["fantasy_props_megakit/bookcase_2", "furniture/wooden_bookshelf_worn", "furniture/dining_table", "furniture_bits/armchair", "furniture_bits/lamp_standing"],
		"decor": ["dungeon_remastered/table_medium", "fantasy_props_megakit/chest_wood", "electronics_appliances/mantel_clock_01"],
		"npcs": [["ultimate_animated_characters/wizard", "Archivist Sol"], ["ultimatemodularwomen/suit", "Curator Wren"]],
		"items": ["book", "spellbook", "lantern", "clock", "vase", "trophy", "key", "teapot", "red_mug"],
		"pour_tool": "teapot", "cart": "cart/cart_b5ac89e4",
		"chain": "unlock_fetch", "preferred_jobs": ["insert_slot", "lay_table", "return_wrong", "stack_three", "deliver_to_person", "unpack_box"],
	},
	{
		"id": "forge", "name": "Anvil & Ember Forge", "outdoor": false, "puddle": false, "hot_hazard": true, "pest": "rat",
		"floor": "stone tiles #585654", "wall": "stone wall #6c6862", "trim": "rusty metal #5a4438", "ceil": "planks #48382c",
		"furniture": ["rpg_tools_bits/anvil", "rpg_tools_bits/grindstone", "mixed_bag_1/woodstove", "fantasy_props_megakit/workbench", "fantasy_props_megakit/barrel"],
		"decor": ["dungeon_remastered/crates_stacked", "fantasy_props_megakit/shelf_simple", "rpg_tools_bits/bucket_metal"],
		"npcs": [["ultimatemodularcharacters/worker", "Smith Garen"], ["people/villager_man", "Apprentice Kai"]],
		"items": ["ingot", "hammer", "wrench", "pipe_wrench", "cog", "bucket", "lantern", "helmet", "toolbox"],
		"pour_tool": "bucket", "cart": "cart/wooden_cart_40077b9f",
		"chain": "cook_cool_serve", "preferred_jobs": ["multi_step_chain", "balance_scale", "hang_hook", "pull_sledge", "place_exact", "two_hands_pair"],
	},
	{
		"id": "apothecary", "name": "Bramble Apothecary", "outdoor": false, "puddle": false, "hot_hazard": true, "pest": "spider",
		"floor": "stone tiles #6e6456", "wall": "plaster #b8a484", "trim": "wood #4a3424", "ceil": "planks #543e2a",
		"furniture": ["fantasy_props_megakit/cauldron", "fantasy_props_megakit/bookcase_2", "fantasy_props_megakit/shelf_simple", "fantasy_props_megakit/table_large", "fantasy_props_megakit/chest_wood"],
		"decor": ["fantasy_props_megakit/barrel", "potted_plant/decorative_plant_pot_dd654e44", "halloween_bits/lantern_standing"],
		"npcs": [["ultimate_animated_characters/wizard", "Herbalist Rue"], ["people/villager_woman", "Brewer Fern"]],
		"items": ["green_potion", "red_potion", "purple_potion", "blue_potion", "bowl", "potted_plant", "succulent", "spellbook", "lantern"],
		"pour_tool": "pitcher", "cart": "cart/cart_b5ac89e4",
		"chain": "cook_cool_serve", "preferred_jobs": ["sort_bins", "pour_to_mark", "balance_scale", "multi_step_chain", "lay_table", "return_wrong"],
	},
	{
		"id": "dock_quay", "name": "Saltwind Fish Quay", "outdoor": true, "puddle": true, "hot_hazard": false, "pest": "slime", "open_edge": true,
		"floor": "planks #826e58", "wall": "planks #685848", "trim": "wood #4e4236", "ceil": "planks #5c4e3e",
		"furniture": ["fantasy_props_megakit/stall_cart_empty", "pirate_kit/prop_anchor", "vehicles_transport/lifebuoy", "containers_storage/wine_barrel_01", "containers_storage/wooden_crate_01"],
		"decor": ["dungeon_remastered/barrel_large", "containers_storage/plastic_crate_02", "office_stationery/standing_chalkboard_01"],
		"npcs": [["ultimate_animated_characters/pirate_male", "Skipper Jonah"], ["ultimatemodularcharacters/farmer", "Fishmonger Mae"]],
		"items": ["fish", "bucket", "wood_crate", "plastic_crate", "lantern", "wine_bottle", "apple", "jerrycan"],
		"pour_tool": "bucket", "cart": "cart/wooden_cart_40077b9f",
		"chain": "wash_dry_put", "preferred_jobs": ["throw_basket", "pull_sledge", "stack_three", "sort_bins", "balance_scale", "deliver_to_person"],
	},
	{
		"id": "clock_attic", "name": "Clockmaker's Attic", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "spider",
		"floor": "wood floor #8c6a46", "wall": "planks #a4825c", "trim": "wood #584028", "ceil": "planks #6e5034",
		"furniture": ["workbench/workbench_f6e8d34e", "furniture/wooden_bookshelf_worn", "furniture_bits/table_medium", "furniture_bits/lamp_standing", "electronics_appliances/mantel_clock_01"],
		"decor": ["electronics_appliances/alarm_clock_01", "fantasy_props_megakit/chest_wood", "dungeon_remastered/table_medium"],
		"npcs": [["people/villager_man", "Master Horatio"], ["ultimatemodularwomen/suit", "Tinker Bea"]],
		"items": ["clock", "cog", "wrench", "oil_can", "lantern", "trophy", "book", "key", "blue_toolbox"],
		"pour_tool": "oil_can", "cart": "furniture/tool_cart",
		"chain": "unlock_fetch", "preferred_jobs": ["place_exact", "insert_slot", "lay_table", "hang_hook", "balance_scale", "return_wrong"],
	},
	{
		"id": "music_studio", "name": "Resonance Studio", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "rat",
		"floor": "wood floor #9a7450", "wall": "planks #8c6c52", "trim": "fabric #425068", "ceil": "plaster #3c4048",
		"furniture": ["piano/piano_6b74c059", "drum_kit/faceband_drum_a0e4a674", "mixed_bag_1/guitar_a", "furniture/wooden_table_02", "furniture_bits/armchair"],
		"decor": ["furniture_bits/lamp_standing", "cyberpunkgamekit/computer", "mini_game_variety/case"],
		"npcs": [["ultimatemodularcharacters/business_man", "Producer Leo"], ["ultimatemodularwomen/suit", "Sound Tech Mia"]],
		"items": ["drum", "suitcase", "red_mug", "blue_mug", "yellow_mug", "trophy", "clock", "book", "battery"],
		"pour_tool": "pitcher", "cart": "furniture/industrial_storage_cart",
		"chain": "unlock_fetch", "preferred_jobs": ["place_exact", "lay_table", "unpack_box", "steady_tray", "two_hands_pair", "deliver_to_person"],
	},
	{
		"id": "tailor", "name": "Silk & Needle Loft", "outdoor": false, "puddle": false, "hot_hazard": false, "pest": "rat",
		"floor": "wood floor #b4926c", "wall": "plaster #ecdcc6", "trim": "wood #7a583c", "ceil": "plaster #f6efe2",
		"furniture": ["furniture/dining_table", "furniture/painted_wooden_shelves", "wardrobe/wood_wardrobe_8d2a40bb", "furniture_bits/armchair", "furniture_bits/lamp_standing"],
		"decor": ["containers_storage/wicker_basket_01", "basket/clothes_basket_8a3f51d3", "furniture_bits/pillow_a"],
		"npcs": [["people/villager_woman", "Tailor Colette"], ["ultimatemodularwomen/suit", "Cutter Nadia"]],
		"items": ["cloth", "towel", "parcel_blue", "parcel_red", "parcel_green", "parcel_yellow", "suitcase", "teapot", "vase"],
		"pour_tool": "teapot", "cart": "cart/cart_b5ac89e4",
		"chain": "wash_dry_put", "preferred_jobs": ["sort_bins", "hang_hook", "throw_basket", "unpack_box", "lay_table", "return_wrong"],
	},
	{
		"id": "ski_lodge", "name": "Pinecrest Ski Depot", "outdoor": true, "puddle": true, "hot_hazard": true, "pest": "slime",
		"floor": "planks #967452", "wall": "log wall #7a5638", "trim": "stone wall #888c92", "ceil": "planks #68482e",
		"furniture": ["mixed_bag_1/woodstove", "furniture/wooden_table_02", "fantasy_props_megakit/barrel", "furniture/wooden_display_shelves_01", "furniture_bits/armchair"],
		"decor": ["containers_storage/wooden_crate_01", "halloween_bits/lantern_standing", "rpg_tools_bits/bucket_metal"],
		"npcs": [["ultimatemodularcharacters/worker", "Guide Sven"], ["people/villager_woman", "Hostess Astrid"]],
		"items": ["lantern", "red_mug", "yellow_mug", "wood_crate", "suitcase", "helmet", "cloth", "bread", "teapot"],
		"pour_tool": "teapot", "cart": "cart/wooden_cart_40077b9f",
		"chain": "cook_cool_serve", "preferred_jobs": ["pull_sledge", "steady_tray", "deliver_to_person", "stack_three", "multi_step_chain", "hang_hook"],
	},
	{
		"id": "caravan", "name": "Dune Caravan Depot", "outdoor": true, "puddle": false, "hot_hazard": false, "pest": "spider",
		"floor": "sand #d8bc8c", "wall": "plaster #dfb98a", "trim": "wood #825838", "ceil": "straw mat #c8a872",
		"furniture": ["fantasy_props_megakit/stall_cart_empty", "fantasy_props_megakit/barrel", "fantasy_props_megakit/table_large", "fantasy_props_megakit/chest_wood", "containers_storage/wooden_crate_01"],
		"decor": ["decor_art/antique_ceramic_vase_01", "containers_storage/wicker_basket_01", "fantasy_props_megakit/crate_wooden"],
		"npcs": [["people/villager_man", "Merchant Tariq"], ["people/villager_woman", "Factor Zara"]],
		"items": ["vase", "cloth", "lantern", "teapot", "bread", "apple", "wood_crate", "parcel_yellow", "trophy"],
		"pour_tool": "pitcher", "cart": "cart/wooden_cart_40077b9f",
		"chain": "unlock_fetch", "preferred_jobs": ["balance_scale", "unpack_box", "pull_sledge", "sort_bins", "place_exact", "return_wrong"],
	},
	{
		"id": "cellar", "name": "Harvest Produce Cellar", "outdoor": false, "puddle": true, "hot_hazard": false, "pest": "rat",
		"floor": "cobblestones #766e64", "wall": "brick wall #8e5846", "trim": "wood #5c422c", "ceil": "stone wall #68625a",
		"furniture": ["containers_storage/wine_barrel_01", "dungeon_remastered/barrel_large", "fantasy_props_megakit/shelf_simple", "restaurant_bits/kitchentable_a", "fantasy_props_megakit/crate_wooden"],
		"decor": ["kitchen_objects/digitalscale001", "containers_storage/wicker_basket_01", "office_stationery/standing_chalkboard_01"],
		"npcs": [["ultimatemodularcharacters/farmer", "Cellarer Bram"], ["people/villager_woman", "Grocer Hilda"]],
		"items": ["apple", "tomato", "carrot", "cheese", "wine_bottle", "bread", "wood_crate", "plastic_crate", "bucket"],
		"pour_tool": "bucket", "cart": "cart/wooden_cart_40077b9f",
		"chain": "wash_dry_put", "preferred_jobs": ["sort_bins", "balance_scale", "throw_basket", "stack_three", "push_cart", "two_hands_pair"],
	},
	{
		"id": "cargo_bay", "name": "Orbital Cargo Bay", "outdoor": false, "puddle": false, "hot_hazard": true, "pest": "robot",
		"floor": "metal grate #525c68", "wall": "metal #788898", "trim": "metal #d87a2c", "ceil": "corrugated metal #444e58",
		"furniture": ["space_base_bits/cargo_a", "ultimatemodularscifi/props_pod", "scifiessentialskit/prop_shelves_wideshort", "cyberpunkgamekit/computer", "workbench/workbench_f6e8d34e"],
		"decor": ["scifiessentialskit/prop_crate", "cyberpunkgamekit/pickup_tank", "platformer/cone_blue"],
		"npcs": [["ultimatemodularcharacters/worker", "Deck Officer Zane"], ["ultimate_animated_characters/worker_female", "Quartermaster Lin"]],
		"items": ["battery", "blue_toolbox", "toolbox", "medkit", "helmet", "jerrycan", "cog", "parcel_blue", "plastic_crate"],
		"pour_tool": "jerrycan", "cart": "furniture/industrial_storage_cart",
		"chain": "fill_stamp_send", "preferred_jobs": ["insert_slot", "push_cart", "stack_three", "two_hands_pair", "pour_to_mark", "multi_step_chain"],
	},
]

# ---- NATURAL LANGUAGE SYNONYM & PHRASING GENERATOR ----
const VERB_BRING := ["Bring", "Carry", "Fetch", "Move", "Haul", "Take"]
const VERB_PUT := ["set down", "place", "put", "rest", "park", "drop off"]
const VERB_HAND := ["Hand", "Give", "Pass", "Deliver", "Bring"]
const VERB_THROW := ["Toss", "Throw", "Lob", "Pitch", "Fling"]
const VERB_POUR := ["Pour", "Fill", "Top up", "Tip"]
const VERB_STACK := ["Stack", "Pile", "Build a tower of"]
const VERB_SORT := ["Sort", "Group", "Organise", "File"]
const VERB_HANG := ["Hang", "Hook", "Suspend", "Peg"]
const VERB_SLOT := ["Slide", "Slot", "Fit", "Insert"]
const VERB_BALANCE := ["Balance", "Level", "Match the weight on", "Even out"]
const VERB_PUSH := ["Push", "Wheel", "Roll", "Shove"]
const VERB_PULL := ["Pull", "Drag", "Haul", "Tow"]
const VERB_UNPACK := ["Unpack", "Open", "Unseal", "Empty"]
const VERB_LAY := ["Lay out", "Arrange", "Set up", "Dress"]

const COLOR_WORDS := {
	"red": ["red", "crimson", "scarlet", "ruby"],
	"blue": ["blue", "cobalt", "azure", "navy"],
	"green": ["green", "emerald", "jade", "leaf"],
	"gold": ["yellow", "gold", "amber", "ochre"],
	"white": ["white", "ivory", "pale"],
	"metal": ["steel", "silver", "iron"],
}


static func pick_one(a: Array, r: RandomNumberGenerator):
	return a[r.randi() % a.size()]


static func item_label(key: String, r: RandomNumberGenerator) -> String:
	var o: Dictionary = OBJECTS[key]
	var names: Array = o.names
	return names[r.randi() % names.size()]


static func color_word(tag: String, r: RandomNumberGenerator) -> String:
	var list: Array = COLOR_WORDS.get(tag, [tag])
	return list[r.randi() % list.size()]


static func phrase(job_kind: String, ctx: Dictionary, r: RandomNumberGenerator) -> String:
	match job_kind:
		"place_exact":
			return "%s %s and %s on the marked spot" % [pick_one(VERB_BRING, r), ctx.get("item_text", "each item"), pick_one(VERB_PUT, r)]
		"deliver_to_person":
			var patterns := [
				"%s the %s to %s" % [pick_one(VERB_HAND, r), ctx.get("item_text", "item"), ctx.get("npc", "them")],
				"%s asks for the %s — bring it over" % [ctx.get("npc", "Clerk"), ctx.get("item_text", "item")],
				"Find the %s and pass it to %s" % [ctx.get("item_text", "item"), ctx.get("npc", "them")],
			]
			return pick_one(patterns, r)
		"sort_bins":
			return "%s every item by %s into the right bin" % [pick_one(VERB_SORT, r), ctx.get("rule", "colour")]
		"stack_three":
			return "%s three %s on the pad without them toppling" % [pick_one(VERB_STACK, r), ctx.get("plural", "boxes")]
		"hang_hook":
			return "%s %s onto the wall hooks" % [pick_one(VERB_HANG, r), ctx.get("item_text", "the gear")]
		"insert_slot":
			return "%s each %s into its matching slot" % [pick_one(VERB_SLOT, r), ctx.get("item_text", "piece")]
		"balance_scale":
			return "%s the scale until the needle hits green (%d kg)" % [pick_one(VERB_BALANCE, r), ctx.get("target_kg", 5)]
		"throw_basket":
			return "%s %s into the basket over the rail" % [pick_one(VERB_THROW, r), ctx.get("item_text", "the items")]
		"pour_to_mark":
			return "%s from the %s until the level hits the green band" % [pick_one(VERB_POUR, r), ctx.get("can_name", "can")]
		"steady_tray":
			return "Carry the loaded tray gently to the %s — do not tilt or spill" % ctx.get("dest", "counter")
		"push_cart":
			return "Open the door and %s the cart into the marked bay" % pick_one(VERB_PUSH, r).to_lower()
		"pull_sledge":
			return "Grab the rope and %s the heavy sledge onto the mark" % pick_one(VERB_PULL, r).to_lower()
		"two_hands_pair":
			return "Hold BOTH the %s (ZL) and %s (ZR) at once and bring them together" % [ctx.get("left_item", "first"), ctx.get("right_item", "second")]
		"unpack_box":
			return "%s the delivery crate and put every item in its spot" % pick_one(VERB_UNPACK, r)
		"lay_table":
			return "%s the table to match the picture on the easel" % pick_one(VERB_LAY, r)
		"return_wrong":
			return "Take the wrong %s back to its bench, then bring the %s here" % [ctx.get("wrong_item", "item"), ctx.get("right_item", "right one")]
		"multi_step_chain":
			return ctx.get("chain_text", "Wash, dry, and shelve the item")
	return "Finish the job"
