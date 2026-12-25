extends RefCounted
## What this home is made of: every list was chosen by looking at the library's pictures. One line of chance gives one home.

const Build := preload("res://play/tidy_up/build.gd")

const FLOORS := [["wood/warm_wood_planks", 2.0], ["wood/light_wood_planks", 2.0], ["wood/dark_wood_planks", 2.0], ["wood_floor/herringbone_parquet_diff", 2.6], ["wood_floor/laminate_floor_02_diff", 2.0], ["wood/varnished_wood_planks", 2.0], ["wood/light_wood_parquet", 2.0], ["wood_floor/diagonal_parquet_diff", 2.4], ["wood_floor/wood_floor_diff", 1.8], ["wood/warm_wood_parquet", 2.0]]
const TILES := [["home/checkers", 1.6], ["home/white_square_tiles", 1.6], ["home/orange_square_tiles", 1.8], ["floor_tiles_08/floor_tiles_08_diff", 1.6], ["home/flower_ceramic", 1.2], ["terrazzo_tiles/terrazzo_tiles_diff", 2.0], ["home/black_square_tiles", 2.0], ["home/varied_marble_tiles", 2.0]]
const WALLS := ["#efe6d6", "#d9e2dc", "#cfdbe6", "#ecd9c6", "#e4dff0", "#c9d6bf", "#f0e2b8", "#e9cfc4", "#bccad6", "#dcd6cb", "#c4d8d4", "#e8c9a4"]
const SPLASH := ["home/white_square_tiles", "home/blue_ceramic", "home/diamond_white_tiles", "home/orange_tiles", "home/blue_dots", "home/white_tiles"]
const OUTSIDE := [["bricks/red_bricks", 2.0, "#ffffff"], ["bricks/white_bricks", 2.0, "#ffffff"], ["plaster/painted_plaster_wall_diff", 2.5, "#f2ead8"], ["brick_wall/red_brick_diff", 1.6, "#ffffff"], ["wood/wood_planks_wall", 2.0, "#c8d8d8"]]
const ROOFS := [["roof_tiles/clay_roof_tiles_02_diff", 2.5], ["roof_tiles/roof_slates_03_diff", 3.0], ["roof_tiles/roof_09_diff", 4.0]]
const CLOTHS := ["#c8574a", "#3f6f9c", "#d9a441", "#5b8a5a", "#e8e2d4", "#7c5a86", "#d98a6a", "#4f8a8b"]
const KITCHENS := {"blue": ["wood/light_wood_planks", "#b9c9d9"], "green": ["#3b423b", "#c3c7a6"], "oak": ["home/marble_tiles", "#c98f5a"], "white": ["home/marble_tiles", "#f2f2f0"]}

const SOFAS := [["sofa/sofa_80edec2d", 0.82], ["ultimatehomeinterior/couch_medium1", 0.85], ["ultimatehomeinterior/couch_medium2", 0.85], ["ultimatehomeinterior/couch_large1", 0.85], ["ultimatehomeinterior/couch_large2", 0.85], ["sofa/couch_b29b03e9", 0.85], ["sofa/arno_blush_velvet_sofa_hp_ef383296", 0.8], ["furniture/sofa_02", 0.75], ["ultimatefurniture/sofa", 0.85]]
const CHAIRS_SOFT := [["furniture/modern_arm_chair_01", 0.85], ["armchair/old_armchair_81ae47aa", 0.95], ["armchair/cardle_armchair_ad397ce4", 0.85], ["armchair/armchair_low_poly_f01f4881", 0.95], ["armchair/chair_f70a2f54", 0.85], ["furniture/mid_century_lounge_chair", 1.0], ["ultimatehomeinterior/couch_small1", 0.8]]
const LOW_TABLES := [["furniture/coffee_table_round_01", 0.42], ["furniture/modern_coffee_table_01", 0.4], ["furniture/modern_coffee_table_02", 0.37], ["furniture/chinese_tea_table", 0.42], ["table/table_46f89cbe", 0.44]]
const TABLES := [["table/table_132b635a", 0.76], ["table/table_46f89cbe", 0.76], ["table/table_08b62c75", 0.76], ["furniture/wooden_table_02", 0.76], ["furniture/painted_wooden_table", 0.76], ["ultimatefurniture/table", 0.76]]
const CHAIRS := [["chair/wooden_chair_1b78be3a", 0.92], ["chair/chair_0102b2c1", 0.88], ["chair/chair_7f10ef84", 0.95], ["chair/chair_7184585f", 0.85], ["furniture/painted_wooden_chair_01", 0.95], ["ultimatehomeinterior/chair_2", 0.95], ["ultimatehomeinterior/chair_3", 0.95]]
const LOWBOARDS := [["furniture/modern_wooden_cabinet", 0.6], ["ultimatehomeinterior/drawer_2", 0.62], ["drawers/pbcj00_a8c06fd4", 0.8], ["drawers/chest_of_drawers_9efe32e7", 0.8]]
const DRESSERS := [["ultimatehomeinterior/drawer_4", 0.85], ["drawers/dresser_1a0cb6ce", 1.0], ["drawers/pbcj00_a8c06fd4", 0.85], ["furniture/vintage_wooden_drawer_01", 0.85], ["drawers/chest_of_drawers_9efe32e7", 0.85]]
const NIGHT := [["ultimatefurniture/nightstand", 0.55], ["furniture/painted_wooden_nightstand", 0.55], ["ultimatehomeinterior/nightstand_3", 0.55]]
const WARDROBES := [["wardrobe/wardrobe_a977729f", 2.0], ["wardrobe/wardrobe_bc152297", 2.0], ["wardrobe/wardrobe_10e3fc7a", 2.0], ["ultimatefurniture/closet", 1.95]]
const DESKS := [["desk/office_desk_bf2f5c81", 0.74], ["desk/simple_desk_free_958136ef", 0.76], ["ultimatefurniture/desk", 0.75]]
const FRIDGES := ["kitchen_fixtures/refrigerator032", "kitchen_fixtures/refrigerator035", "kitchen_fixtures/refrigerator042", "kitchen_fixtures/refrigerator046", "kitchen_fixtures/refrigerator053", "kitchen_fixtures/refrigerator066", "kitchen_fixtures/refrigerator087", "kitchen_fixtures/refrigerator060"]
const STOVES := ["kitchen_fixtures/stove066", "kitchen_fixtures/stove076", "kitchen_fixtures/stove070", "kitchen_fixtures/stove073", "kitchen_fixtures/stove027", "kitchen_fixtures/stove055"]
const TOILETS := [["toilet/toilet_24d1b493", 0.78], ["toilet/wc_lowpoly_5e87752d", 0.8]]
const TUBS := [["bathtub/bath_674b6c07", 0.6], ["bathtub/classic_bathtub_7427e2c0", 0.62], ["ultimatehomeinterior/bathroom_bathtub", 0.58]]
const BASINS := [["sink/sink_90108491", 0.9], ["sink/sink_2f1f4a88", 0.86], ["sink/sink_f13f80f4", 0.92]]
const WASHERS := ["washing_machine/washing_machine_a7fc42a0", "washing_machine/washing_machine_cb7b2c36"]
const PLANTS := [["potted_plant/potted_plant_1_9c6eccd1", 1.0], ["potted_plant/potted_plant_2_ba0911be", 0.9], ["potted_plant/houseplant_ccdbfe7d", 1.1], ["nature/potted_plant_01", 1.1], ["nature/potted_plant_02", 0.8], ["potted_plant/potted_plant_83986836", 1.0], ["ultimatehomeinterior/houseplant_5", 0.9], ["ultimatehomeinterior/houseplant_7", 1.0]]
const SMALL_PLANTS := ["kitchen_objects/plant002", "kitchen_objects/plant004", "kitchen_objects/plant006", "kitchen_objects/plant010", "kitchen_objects/plant012", "kitchen_objects/plant016", "kitchen_objects/plant022", "kitchen_objects/plant024"]
const VASES := ["kitchen_objects/flowervase001", "kitchen_objects/flowervase003", "kitchen_objects/flowervase005", "kitchen_objects/flowervase007", "kitchen_objects/flowervase012", "kitchen_objects/flowervase015"]
const LAMPS := [["lamp/old_lamp_a59d1a9d", 1.6], ["ultimatehomeinterior/light_stand1", 1.6], ["ultimatehomeinterior/light_floor1", 1.6], ["furniture_bits/lamp_standing", 1.5]]
const TABLE_LAMPS := [["lamp/table_lamp_01_6c395859", 0.5], ["lamp/table_lamp_b0bce5ad", 0.4], ["lamp/lamp_retro_cc26151d", 0.45], ["ultimatehomeinterior/light_floor3", 0.5]]
const CEILING := [["lighting/modern_ceiling_lamp_01", 0.55], ["ultimatehomeinterior/light_ceilingsingle", 0.45], ["lighting/hanging_industrial_lamp", 0.5], ["ultimatehomeinterior/light_ceiling2", 0.5]]
const PICTURES := [["decor_art/fancy_picture_frame_01", 0.5], ["decor_art/fancy_picture_frame_02", 0.77], ["painting/painting_0957cbba", 0.56], ["painting/painting_0994863f", 0.8], ["decor_art/hanging_picture_frame_03", 0.5]]

const COUNTER := [["toaster", 0.2], ["coffee machine real", 0.36], ["knife block real", 0.24], ["paper towel real", 0.28], ["fruit bowl real", 0.2], ["kettle real", 0.24], ["utensil set real", 0.32], ["cutting board real", 0.3], ["microwave real", 0.28]]

const WASH := [["soap_dish/threshold_bamboo_ceramic_soap_dish", 0.06], ["towel/provence_bath_towel_royal_blue", 0.09], ["towel/home_fashions_washcloth_linen", 0.05], ["containers_storage/multi_cleaner_bottle", 0.2], ["kitchen_objects/plant002", 0.2], ["kitchen_objects/plant010", 0.2]]
const CLEAN := [["containers_storage/all_purpose_cleaner", 0.28], ["containers_storage/bleach_bottle", 0.27], ["containers_storage/drain_cleaner", 0.17], ["containers_storage/multi_cleaner_5_litre", 0.27], ["containers_storage/multi_cleaner_bottle", 0.23], ["towel/provence_bath_towel_royal_blue", 0.09]]
const JARS := [["kitchen_objects/plant002", 0.2], ["kitchen_objects/plant012", 0.22], ["kitchen_objects/flowervase003", 0.24], ["kitchen_objects/flowervase007", 0.2], ["kitchen_objects/plant016", 0.2], ["food_and_utensils/mug_15", 0.1], ["food_and_utensils/mug_4", 0.1]]
const BUCKETS := ["bucket/metal_bucket_ca65bbda", "bucket/bucket_lp_2005d15d", "bucket/cc0_bucket_3_cb484683", "containers_storage/wooden_bucket_01"]
const BOOTS := ["boot/martin_wedge_lace_boot", "boot/reef_bantu", "boot/rayna_bootiewp", "boot/ugg_bailey_bow_womens_clogs_black_7"]
const CAKES := ["cake/birthday_cake_0002c6ea", "cake/cake_3cbb8a7c", "junkfood/cake"]

const PLATES := ["food_and_utensils/plate_0", "food_and_utensils/plate_10", "food_and_utensils/plate_14", "food_and_utensils/plate_2", "food_and_utensils/plate_5", "food_and_utensils/plate_7", "food_and_utensils/plate_12", "plate/room_essentials_salad_plate_turquoise", "plate/threshold_bistro_ceramic_dinner_plate_ruby_ring", "plate/ecoforms_plate_s20avocado", "plate/dish_ffbc1f59"]
const CUPS := ["food_and_utensils/mug_11", "food_and_utensils/mug_13", "food_and_utensils/mug_14", "food_and_utensils/mug_15", "food_and_utensils/mug_17", "food_and_utensils/mug_18", "food_and_utensils/mug_4", "food_and_utensils/mug_12", "mug/cole_hardware_mug_classic_blue", "mug/room_essentials_mug_white_yellow"]
const BOWLS := ["food_and_utensils/bowl_0", "food_and_utensils/bowl_11", "food_and_utensils/bowl_3", "food_and_utensils/bowl_19", "food_and_utensils/bowl_6", "bowl/room_essentials_bowl_turquiose", "bowl/cole_hardware_bowl_scirocco_yellowblue", "food_and_utensils/bowl_16"]
const TOYS := ["toy_animal/bunny_racer", "toy_animal/chicken_racer", "toy_animal/fisher_price_classic_toys_buzzy_bee", "toy_animal/ladybug_bead", "toy_animal/my_first_rolling_lion", "toy_animal/stacking_bear", "toy_animal/chicken_nesting", "toy_animal/vtech_roll_learn_turtle", "stuffed_animal/dog", "stuffed_animal/elephant", "stuffed_animal/racoon", "stuffed_animal/shark", "stuffed_animal/sootheze_cold_therapy_elephant", "stuffed_animal/squirrel", "teddy_bear/plush_toy_304f8773", "teddy_bear/teddy_1d928e3d", "toy_train/sorting_train", "toy_fire_truck/fire_truck", "toy_fire_truck/mini_fire_engine", "stacking_cups/stacking_ring", "toy_boat/coast_guard_boat", "toy_airplane/turboprop_airplane_with_pilot", "sorting_toy/cone_sorting", "toy/toy_car_8225fc44", "toy_car/baby_car"]
const TOY_NAMES := {"toy_animal/fisher_price_classic_toys_buzzy_bee": "buzzy bee", "toy_animal/my_first_rolling_lion": "rolling lion", "toy_animal/vtech_roll_learn_turtle": "toy turtle", "toy_animal/chicken_nesting": "nesting hen", "toy_animal/ladybug_bead": "toy ladybug", "stuffed_animal/sootheze_cold_therapy_elephant": "elephant", "stuffed_animal/dog": "toy dog", "teddy_bear/plush_toy_304f8773": "plush toy", "teddy_bear/teddy_1d928e3d": "teddy", "toy_boat/coast_guard_boat": "toy boat", "toy_airplane/turboprop_airplane_with_pilot": "toy plane", "toy/toy_car_8225fc44": "toy car", "toy_car/baby_car": "baby car", "toy_train/sorting_train": "toy train", "sorting_toy/cone_sorting": "ring tower"}
const PAPER := ["box/box_7a555aa6", "city_builder_bits/box_b", "food_and_utensils/boxed_drink_3", "food_and_utensils/milk_5", "food_and_utensils/milk_0", "food_and_utensils/cup_4", "food_and_utensils/cup_3", "food_and_utensils/cup_2"]
const BOTTLES := ["food_and_utensils/beer_10", "food_and_utensils/beer_12", "food_and_utensils/beer_19", "food_and_utensils/can_16", "food_and_utensils/can_12", "food_and_utensils/can_13", "food_and_utensils/bottled_water_13", "food_and_utensils/bottled_water_14", "food_and_utensils/bottled_water_10"]
const SCRAPS := ["food_and_utensils/banana_2", "food_and_utensils/banana_18", "food_and_utensils/banana_12", "food_and_utensils/banana_23", "food_and_utensils/apple_21", "ultimatefood/pizza_slice", "junkfood/pizza", "food_and_utensils/cake_1", "food_and_utensils/cake_5"]
const TREES := [["ultimate_stylized_nature/normaltree_1", 5.5], ["ultimate_stylized_nature/normaltree_2", 6.0], ["ultimate_stylized_nature/normaltree_3", 6.0], ["ultimate_stylized_nature/normaltree_5", 5.5], ["ultimate_stylized_nature/birchtree_1", 6.5], ["ultimate_stylized_nature/birchtree_3", 6.0], ["ultimate_stylized_nature/mapletree_4", 5.5], ["ultimate_stylized_nature/mapletree_1", 5.5]]
const BUSHES := [["ultimate_stylized_nature/bush", 1.0], ["ultimate_stylized_nature/bush_flowers", 1.0], ["ultimate_stylized_nature/bush_large", 1.1], ["ultimate_stylized_nature/bush_large_flowers", 1.1], ["ultimate_stylized_nature/bush_small_flowers", 0.7]]
const DOGS := ["ultimate_animated_animals/shibainu", "ultimate_animated_animals/husky"]
const OWNERS := ["ultimatemodularcharacters/business_man", "ultimatemodularwomen/suit"]
const FOLK := ["ultimatemodularwomen/animated_woman", "ultimatemodularwomen/animated_woman_8236", "ultimatemodularcharacters/casual_character", "ultimatemodularcharacters/hoodie_character"]


static func pick(a: Array, r: RandomNumberGenerator):
	return a[r.randi() % a.size()]


## n different ones.
static func some(a: Array, n: int, r: RandomNumberGenerator) -> Array:
	var b := a.duplicate()
	var out := []
	while out.size() < n:
		if b.is_empty():
			b = a.duplicate()
		out.append(b.pop_at(r.randi() % b.size()))
	return out


## The look of one home for house.gd, and the furniture it owns.
static func home(r: RandomNumberGenerator) -> Dictionary:
	var fl: Array = pick(FLOORS, r)
	var tones := some(WALLS, 5, r)
	var kitchen: String = pick(KITCHENS.keys(), r)
	var splash: String = pick(SPLASH, r)
	var out: Array = pick(OUTSIDE, r)
	var roof: Array = pick(ROOFS, r)
	var cloth := some(CLOTHS, 3, r)
	var tile: Array = pick(TILES, r)
	var tile2: Array = pick(TILES, r)
	var trim: Color = pick([Color("#f4f1ea"), Color("#f4f1ea"), Color("#e8dcc4"), Color("#8a6a4a"), Color("#dfe4e4")], r)
	var stair: Array = pick([["wood/warm_wood_planks", 2.0], ["wood/dark_wood_planks", 2.0], ["wood/light_wood_planks", 2.0]], r)
	var rail: Color = pick([Color("#8c5a34"), Color("#5a3b26"), Color("#c89a68"), Color("#f0ece2")], r)
	var ink: String = pick(["#f3efe6", "#e6eef2", "#f4ead8"], r)
	var plaster := func(c: String) -> Material: return Build.mat("flat/plaster", 2.5, Color(c))
	var wet := Build.mat(splash, 1.6)
	return {
		"floor": Build.mat(fl[0], fl[1]), "ceil": Build.mat("flat/plaster", 3.0, Color("#f6f4ee")), "trim": Build.mat("#" + trim.to_html(false), 1.0, Color.WHITE, 0.45),
		"walls": tones.map(plaster), "outside": Build.mat(out[0], out[1], Color(out[2])), "roof": Build.mat(roof[0], roof[1]),
		"bars": Build.mat("#f6f4ef", 1.0, Color.WHITE, 0.4), "panes": r.randf() < 0.6, "curtain": Build.mat("fabric/cotton_jersey_diff", 0.4, Color(cloth[0]).lightened(0.25)),
		"steps": Build.mat(stair[0], stair[1]), "rail": Build.mat("wood_floor/kitchen_wood_diff", 0.8, rail), "lawn": Build.mat("grass/leafy_grass_diff", 2.2, Color("#c8e0a0")), "stone": Build.mat("home/concrete_tiles", 2.0),
		"uses": {
			"kitchen": {"wall": plaster.call(tones[3]), "floor": Build.mat(tile[0], tile[1])},
			"bath": {"wall": wet, "floor": Build.mat(tile2[0], tile2[1])}, "utility": {"wall": plaster.call(ink), "floor": Build.mat(tile2[0], tile2[1])},
			"kid": {"wall": plaster.call(pick(["#bfe0ea", "#f6d6a8", "#cfe8c4", "#f3c9cf", "#d6cdf0"], r)), "floor": Build.mat(fl[0], fl[1])},
			"nursery": {"wall": plaster.call(pick(["#f7dfe0", "#dcebf7", "#e6f2dc"], r)), "floor": Build.mat(fl[0], fl[1])},
		},
		"splash": wet, "kitchen": kitchen, "top": Build.mat(KITCHENS[kitchen][0], 1.2), "front": Build.mat(KITCHENS[kitchen][1], 1.0, Color.WHITE, 0.5),
		"wood": _wood(r),
		"cloth": cloth.map(func(c): return Build.mat("fabric/cotton_jersey_diff", 0.4, Color(c))), "cloths": cloth,
		"sofa": pick(SOFAS, r), "soft": pick(CHAIRS_SOFT, r), "low": pick(LOW_TABLES, r), "table": pick(TABLES, r), "chair": pick(CHAIRS, r), "board": pick(LOWBOARDS, r), "dresser": pick(DRESSERS, r),
		"night": pick(NIGHT, r), "wardrobe": pick(WARDROBES, r), "desk": pick(DESKS, r), "fridge": pick(FRIDGES, r), "stove": pick(STOVES, r), "toilet": pick(TOILETS, r), "tub": pick(TUBS, r), "basin": pick(BASINS, r), "washer": pick(WASHERS, r),
		"plants": some(PLANTS, 4, r), "small": some(SMALL_PLANTS + VASES, 6, r), "lamp": pick(LAMPS, r), "lamp2": pick(TABLE_LAMPS, r), "hang": pick(CEILING, r), "pictures": some(PICTURES, 5, r), "counter": some(COUNTER, 5, r),
		"trees": some(TREES, 4, r), "bushes": some(BUSHES, 3, r),
	}


static func _wood(r: RandomNumberGenerator) -> Material:  # what the cupboards are made of
	var k: Array = pick([["wood/light_wood_planks_long", "#ffffff"], ["wood/warm_wood_planks", "#ffffff"], ["wood/varnished_wood_planks", "#f4e4d0"], ["wood/warm_wood_planks", "#d8a078"], ["#ece6da", "#ffffff"], ["#5d7a80", "#ffffff"], ["#d8b98a", "#ffffff"]], r)
	return Build.mat(k[0], 1.4, Color(k[1]), 0.5 if k[0][0] == "#" else -1.0)
