extends RefCounted
## Curated data tables for Nine Doors: looks, heroes, cameras, HUD themes, lexicons, hubs, portals, 18 worlds, 12 deeds, and final bosses.

const LOOKS := [
	{"id": "bright_toy", "look_style": "clay", "lib_style": "toon", "hub_light": "noon", "sky_tint": Color("fff4e4")},
	{"id": "painted", "look_style": "painted", "lib_style": "painted", "hub_light": "afternoon", "sky_tint": Color("ffe6c4")},
	{"id": "real", "look_style": "real", "lib_style": "real", "hub_light": "morning", "sky_tint": Color("ffffff")},
	{"id": "old_console", "look_style": "console", "lib_style": "retro", "hub_light": "noon", "sky_tint": Color("f8f2ff")},
	{"id": "night_lamps", "look_style": "dark", "lib_style": "painted", "hub_light": "night", "sky_tint": Color("90b4f8")},
	{"id": "cel_comic", "look_style": "cel", "lib_style": "toon", "hub_light": "dawn", "sky_tint": Color("ffe8d8")},
	{"id": "blocky_retro", "look_style": "blocky", "lib_style": "retro", "hub_light": "afternoon", "sky_tint": Color("f4f8ff")},
	{"id": "lowpoly_sun", "look_style": "lowpoly", "lib_style": "toon", "hub_light": "sunset", "sky_tint": Color("ffd4b0")},
]

const HEROES := [
	{"name": "Sir Pip", "model": "adventurers_2.0/knight", "tall": 1.48, "wide": 0.34, "run": 6.6, "walk": 3.1, "sneak": 1.35, "gain": 20.0, "brake": 22.0, "gravity": 26.0, "jump": 1.95, "triple": 3.5, "high_jump": 3.1, "long_jump": 7.6, "slide": 6.5, "turn": 10.5, "throw": 10.8},
	{"name": "Vesper", "model": "ultimatemodularwomen/witch", "tall": 1.70, "wide": 0.30, "run": 7.3, "walk": 3.3, "sneak": 1.45, "gain": 19.0, "brake": 20.0, "gravity": 22.0, "jump": 2.15, "triple": 3.8, "high_jump": 3.3, "long_jump": 8.4, "slide": 5.5, "turn": 12.0, "throw": 9.8},
	{"name": "Capt. Brine", "model": "pirate_kit/characters_captain_barbarossa", "tall": 1.66, "wide": 0.36, "run": 6.8, "walk": 3.0, "sneak": 1.3, "gain": 17.5, "brake": 19.0, "gravity": 27.0, "jump": 1.9, "triple": 3.4, "high_jump": 3.0, "long_jump": 7.8, "slide": 5.8, "turn": 9.5, "throw": 11.8},
	{"name": "Kira-9", "model": "animated_robot/robot", "tall": 1.56, "wide": 0.33, "run": 7.1, "walk": 3.2, "sneak": 1.4, "gain": 24.0, "brake": 25.0, "gravity": 24.0, "jump": 2.1, "triple": 3.6, "high_jump": 3.2, "long_jump": 8.0, "slide": 6.0, "turn": 13.0, "throw": 10.5},
	{"name": "Bramble", "model": "ultimate_animated_characters/goblin_female", "tall": 1.22, "wide": 0.28, "run": 7.8, "walk": 3.5, "sneak": 1.55, "gain": 25.0, "brake": 26.0, "gravity": 25.0, "jump": 2.05, "triple": 3.7, "high_jump": 3.3, "long_jump": 8.6, "slide": 5.2, "turn": 14.0, "throw": 9.6},
	{"name": "Corwin", "model": "adventurers_2.0/ranger", "tall": 1.78, "wide": 0.33, "run": 7.5, "walk": 3.4, "sneak": 1.45, "gain": 21.0, "brake": 22.0, "gravity": 25.0, "jump": 2.0, "triple": 3.6, "high_jump": 3.2, "long_jump": 8.5, "slide": 5.8, "turn": 11.0, "throw": 11.0},
	{"name": "Sora", "model": "ultimate_animated_characters/ninja_female", "tall": 1.64, "wide": 0.30, "run": 8.0, "walk": 3.5, "sneak": 1.6, "gain": 24.0, "brake": 24.0, "gravity": 24.5, "jump": 2.15, "triple": 3.9, "high_jump": 3.4, "long_jump": 8.9, "slide": 5.0, "turn": 13.5, "throw": 10.2},
	{"name": "Cmdr. Red", "model": "ultimatespacekit/astronaut_raetheredpanda", "tall": 1.52, "wide": 0.35, "run": 6.7, "walk": 3.1, "sneak": 1.35, "gain": 18.5, "brake": 19.5, "gravity": 20.5, "jump": 2.25, "triple": 3.8, "high_jump": 3.3, "long_jump": 8.4, "slide": 5.5, "turn": 10.5, "throw": 10.6},
	{"name": "Thorn", "model": "rpg_characters/rogue", "tall": 1.66, "wide": 0.31, "run": 7.4, "walk": 3.3, "sneak": 1.5, "gain": 22.0, "brake": 23.0, "gravity": 24.5, "jump": 2.05, "triple": 3.6, "high_jump": 3.2, "long_jump": 8.3, "slide": 5.6, "turn": 12.5, "throw": 10.4},
	{"name": "Aldous", "model": "adventurers_2.0/mage", "tall": 1.54, "wide": 0.32, "run": 6.9, "walk": 3.1, "sneak": 1.4, "gain": 20.0, "brake": 21.0, "gravity": 22.5, "jump": 2.15, "triple": 3.7, "high_jump": 3.2, "long_jump": 8.1, "slide": 5.8, "turn": 11.5, "throw": 10.0},
]

const CAMERAS := [
	{"id": "classic", "kind": "behind", "distance": 5.2, "height": 0.45, "tilt": -0.24, "lag": 0.10, "drift": 0.85, "fov": 66.0, "speed": 2.8},
	{"id": "close", "kind": "behind", "distance": 3.5, "height": 0.20, "tilt": -0.15, "lag": 0.05, "drift": 1.15, "fov": 72.0, "speed": 3.2},
	{"id": "far", "kind": "behind", "distance": 7.5, "height": 1.25, "tilt": -0.34, "lag": 0.14, "drift": 0.65, "fov": 60.0, "speed": 2.4},
	{"id": "high", "kind": "behind", "distance": 6.3, "height": 1.75, "tilt": -0.44, "lag": 0.08, "drift": 0.90, "fov": 62.0, "speed": 2.6},
	{"id": "low", "kind": "behind", "distance": 4.3, "height": -0.05, "tilt": -0.11, "lag": 0.07, "drift": 1.0, "fov": 70.0, "speed": 3.0},
	{"id": "lazy", "kind": "lakitu", "distance": 6.2, "height": 1.05, "tilt": -0.26, "lag": 0.24, "drift": 0.0, "fov": 58.0, "speed": 2.2},
	{"id": "stiff", "kind": "shoulder", "distance": 2.9, "height": 0.18, "side": 0.42, "tilt": -0.12, "lag": 0.04, "drift": 0.5, "fov": 72.0, "speed": 3.1},
	{"id": "eyes", "kind": "first", "distance": 0.0, "height": 0.0, "tilt": -0.05, "lag": 0.02, "drift": 0.0, "fov": 80.0, "speed": 2.9},
]

const HUD_THEMES := [
	{"style": "hearts", "font": "fredoka", "at": {"health": "tl", "goal": "tc", "bag": "tr", "timer": "br", "map": "bl"}},
	{"style": "bars", "font": "cinzel", "at": {"health": "tl", "goal": "tr", "bag": "bl", "timer": "tc", "map": "br"}},
	{"style": "cartoon", "font": "lilitaone", "at": {"health": "tc", "goal": "bl", "bag": "tr", "timer": "tl", "map": "br"}},
	{"style": "modern", "font": "oswald", "at": {"health": "bl", "goal": "cl", "bag": "br", "timer": "tc", "map": "tr"}},
	{"style": "fantasy", "font": "almendra", "at": {"health": "bl", "goal": "tl", "bag": "bc", "timer": "tc", "map": "tr"}},
	{"style": "pixel", "font": "pressstart2p", "at": {"health": "tl", "goal": "bc", "bag": "tr", "timer": "tc", "map": "br"}},
	{"style": "robot", "font": "oxanium", "at": {"health": "tl", "goal": "bl", "bag": "tr", "timer": "br", "map": "bc"}},
	{"style": "paper", "font": "patrickhand", "at": {"health": "tr", "goal": "bc", "bag": "tl", "timer": "tc", "map": "bl"}},
]

const LEXICONS := [
	{"star": "Sun Star", "stars": "Sun Stars", "red": "Red Ruby", "reds": "Red Rubies", "hub_word": "Hall", "portal_verb": "Enter", "boss_verb": "Hurl", "crown": "Grand Sun Star"},
	{"star": "Crown Shard", "stars": "Crown Shards", "red": "Crimson Coin", "reds": "Crimson Coins", "hub_word": "Sanctuary", "portal_verb": "Enter", "boss_verb": "Throw", "crown": "Sovereign Crown"},
	{"star": "Sky Seal", "stars": "Sky Seals", "red": "Scarlet Ember", "reds": "Scarlet Embers", "hub_word": "Atrium", "portal_verb": "Visit", "boss_verb": "Fling", "crown": "High Sky Seal"},
	{"star": "Golden Sigil", "stars": "Golden Sigils", "red": "Garnet Token", "reds": "Garnet Tokens", "hub_word": "Court", "portal_verb": "Seek", "boss_verb": "Toss", "crown": "Master Sigil"},
	{"star": "Aether Gem", "stars": "Aether Gems", "red": "Ruby Lantern", "reds": "Ruby Lanterns", "hub_word": "Concourse", "portal_verb": "Enter", "boss_verb": "Heave", "crown": "Prime Aether Gem"},
	{"star": "Moon Relic", "stars": "Moon Relics", "red": "Blood Pearl", "reds": "Blood Pearls", "hub_word": "Vault", "portal_verb": "Explore", "boss_verb": "Cast", "crown": "Lunar Crown"},
	{"star": "Keystone", "stars": "Keystones", "red": "Vermilion Ring", "reds": "Vermilion Rings", "hub_word": "Rotunda", "portal_verb": "Open", "boss_verb": "Launch", "crown": "Apex Keystone"},
	{"star": "Star Crest", "stars": "Star Crests", "red": "Flame Shard", "reds": "Flame Shards", "hub_word": "Citadel", "portal_verb": "Visit", "boss_verb": "Hurl", "crown": "Eternal Crest"},
]

const PORTAL_FORMS := ["door", "well", "mirror", "picture"]

const HUBS := [
	{
		"id": "castle", "title": "Sunstone Castle", "light": "morning", "weather": "clear",
		"floor": "checkered floor *#e4dcc8", "wall": "castle wall *#c9bda8", "trim": "marble *#d8c28c",
		"pillar": "stone wall *#b8ad9b", "stairs": "stone tiles *#d0c6b4", "rail": "wood *#7a5436",
		"accent": Color("e2b042"), "lamp": "torch", "props": ["dungeon_remastered/banner_red", "dungeon_remastered/banner_blue", "ultimate_modular_ruins/statue_stag"],
		"loose": ["barrel", "crate"],
	},
	{
		"id": "tree", "title": "Hollow Great-Tree", "light": "dawn", "weather": "leaves",
		"floor": "wood floor *#a27c52", "wall": "tree bark *#74563a", "trim": "moss *#6e9650",
		"pillar": "log wall *#7d5a38", "stairs": "planks *#b08658", "rail": "wood *#5e4026",
		"accent": Color("88e060"), "lamp": "lantern", "props": ["stylized_nature_megakit/mushroom_common", "halloween_bits/lantern_standing", "ultimate_modular_ruins/statue_fox"],
		"loose": ["barrel", "crate"],
	},
	{
		"id": "station", "title": "Starlight Station", "light": "dusk", "weather": "clear",
		"floor": "metal grate *#8494a8", "wall": "metal *#5a6e86", "trim": "metal *#42d4f0",
		"pillar": "corrugated metal *#6a7e94", "stairs": "metal *#92a2b4", "rail": "metal *#e8a842",
		"accent": Color("48e0ff"), "lamp": "crystal", "props": ["cyberpunkgamekit/collectible_gear", "crystal/stylized_crystal_0a0c75da", "halloween_bits/post_lantern"],
		"loose": ["crate", "barrel"],
	},
	{
		"id": "ship", "title": "Sovereign Galleon", "light": "noon", "weather": "clear",
		"floor": "planks *#b88a58", "wall": "wood *#845a36", "trim": "planks *#dca852",
		"pillar": "log wall *#704c2c", "stairs": "wood floor *#a6784a", "rail": "wood *#604024",
		"accent": Color("f0be3e"), "lamp": "lantern", "props": ["pirate_kit/prop_cannon", "pirate_kit/prop_anchor", "dungeon_remastered/banner_blue"],
		"loose": ["barrel", "crate"],
	},
	{
		"id": "clockwork", "title": "Clockwork Palace", "light": "afternoon", "weather": "motes",
		"floor": "mosaic tiles *#dfd0ac", "wall": "plaster *#d0b084", "trim": "metal *#e0ac42",
		"pillar": "marble *#c8ba9e", "stairs": "stone tiles *#bca27c", "rail": "rusty metal *#c0903c",
		"accent": Color("f8c242"), "lamp": "candles", "props": ["gear/simple_gear_48c52f2e", "dungeon_remastered/column", "dungeon_remastered/banner_red"],
		"loose": ["crate", "barrel"],
	},
	{
		"id": "volcano", "title": "Sleeping Volcano", "light": "sunset", "weather": "embers",
		"floor": "rocky ground *#6e5e5a", "wall": "rock cliff *#584a48", "trim": "burned ground *#e66830",
		"pillar": "granite *#706260", "stairs": "cobblestones *#7c6862", "rail": "rusty metal *#8a5644",
		"accent": Color("ff7832"), "lamp": "fire", "props": ["cubeworldkit/big_crystal", "crystal/ruby_stack_4f0c04c7", "dungeon_remastered/column"],
		"loose": ["barrel", "crate"],
	},
]

const WORLDS := [
	{"id": "amber_terraces", "name": "Amber Terraces", "land": "autumn", "shape": "hills", "light": "afternoon", "water": "water", "sky_c": Color("dfa868"), "land_c": Color("c26a2c"), "trees": ["halloween_bits/tree_pine_orange_large", "halloween_bits/tree_pine_yellow_medium"], "props": ["forest_nature/rock_1_a_color1", "ultimate_stylized_nature/bush_flowers"], "foes": ["goblin", "wolf"], "arch": "stone wall *#d0ae84"},
	{"id": "frostglade_spire", "name": "Frostglade Spire", "land": "snow", "shape": "mountain", "light": "morning", "water": "water", "sky_c": Color("5aa8f0"), "land_c": Color("dceeff"), "trees": ["forest_nature/tree_2_a_color1", "forest_nature/tree_2_b_color1"], "props": ["crystal/blue_crystals_2a7c720e", "forest_nature/rock_1_d_color1"], "foes": ["slime", "wolf"], "arch": "wood *#8c6c52"},
	{"id": "saffron_dunes", "name": "Saffron Dunes", "land": "desert", "shape": "dunes", "light": "desert", "water": "water", "sky_c": Color("edd496"), "land_c": Color("dca856"), "trees": ["ultimate_stylized_nature/palmtree_1", "ultimatecrops/cactus_1"], "props": ["dungeon_remastered/column", "forest_nature/rock_1_c_color1"], "foes": ["skeleton", "spider"], "arch": "stone wall *#dcb678"},
	{"id": "emerald_cascade", "name": "Emerald Cascade", "land": "green", "shape": "hills", "light": "morning", "water": "water", "sky_c": Color("68c0f4"), "land_c": Color("3ea246"), "trees": ["forest_nature/tree_1_a_color1", "forest_nature/tree_1_b_color1"], "props": ["ultimate_stylized_nature/bush_flowers", "forest_nature/bush_1_a_color1"], "foes": ["slime", "goblin"], "arch": "stone wall *#82927c"},
	{"id": "lantern_marsh", "name": "Lantern Marsh", "land": "swamp", "shape": "meadow", "light": "dusk", "water": "water", "sky_c": Color("7a5e92"), "land_c": Color("46683e"), "trees": ["forest_nature/tree_bare_1_a_color1", "stylized_nature_megakit/mushroom_common"], "props": ["stylized_nature_megakit/mushroom_laetiporus", "forest_nature/bush_2_a_color1"], "foes": ["ghost", "spider"], "arch": "planks *#745840"},
	{"id": "cinder_caldera", "name": "Cinder Caldera", "land": "volcano", "shape": "mountain", "light": "ember", "water": "lava", "sky_c": Color("c86038"), "land_c": Color("584644"), "trees": ["forest_nature/tree_bare_1_b_color1", "crystal/ruby_stack_4f0c04c7"], "props": ["crystal/ruby_stack_4f0c04c7", "forest_nature/rock_1_d_color1"], "foes": ["skeleton", "orc"], "arch": "granite *#6a5450"},
	{"id": "cloudcrown_isles", "name": "Cloudcrown Isles", "land": "green", "shape": "island", "light": "dawn", "water": "water", "sky_c": Color("ffb890"), "land_c": Color("64b85e"), "trees": ["forest_nature/tree_1_b_color1", "forest_nature/tree_1_c_color1"], "props": ["ultimate_stylized_nature/bush_flowers", "forest_nature/rock_1_a_color1"], "foes": ["bat", "slime"], "arch": "marble *#f0eadc"},
	{"id": "cobalt_cove", "name": "Cobalt Cove", "land": "green", "shape": "island", "light": "noon", "water": "water", "sky_c": Color("54b6f8"), "land_c": Color("6ab860"), "trees": ["ultimate_stylized_nature/palmtree_2", "ultimate_stylized_nature/palmtree_3"], "props": ["forest_nature/rock_1_b_color1", "ultimate_stylized_nature/bush_flowers"], "foes": ["goblin", "spider"], "arch": "planks *#b08252"},
	{"id": "moonlit_crypts", "name": "Moonlit Crypts", "land": "cave", "shape": "hills", "light": "night", "water": "water", "sky_c": Color("32528e"), "land_c": Color("626c7e"), "trees": ["forest_nature/tree_bare_1_a_color1", "dungeon_remastered/column"], "props": ["crystal/blue_crystals_2a7c720e", "dungeon_remastered/rubble_large"], "foes": ["skeleton", "ghost"], "arch": "castle wall *#7c8496"},
	{"id": "brasswork_foundry", "name": "Brasswork Foundry", "land": "town", "shape": "hills", "light": "sunset", "water": "water", "sky_c": Color("f49e5a"), "land_c": Color("a48662"), "trees": ["halloween_bits/tree_pine_yellow_large", "dungeon_remastered/column"], "props": ["resource_bits/parts_cog", "forest_nature/rock_1_b_color1"], "foes": ["robot", "goblin"], "arch": "metal *#a48a62"},
	{"id": "sporehollow_glade", "name": "Sporehollow Glade", "land": "swamp", "shape": "canyon", "light": "poison", "water": "water", "sky_c": Color("90b86c"), "land_c": Color("4e7c48"), "trees": ["stylized_nature_megakit/mushroom_common", "forest_nature/tree_1_a_color1"], "props": ["crystal/blue_crystals_2a7c720e", "stylized_nature_megakit/mushroom_laetiporus"], "foes": ["slime", "bat"], "arch": "moss *#648854"},
	{"id": "redrock_canyon", "name": "Redrock Canyon", "land": "desert", "shape": "canyon", "light": "afternoon", "water": "water", "sky_c": Color("e8ae78"), "land_c": Color("ca7244"), "trees": ["ultimatecrops/cactus_1", "ultimatecrops/cactus_2"], "props": ["forest_nature/rock_1_c_color1", "forest_nature/bush_2_a_color1"], "foes": ["wolf", "goblin"], "arch": "brick wall *#c06e48"},
	{"id": "aurora_glacier", "name": "Aurora Glacier", "land": "snow", "shape": "hills", "light": "polar", "water": "water", "sky_c": Color("28728c"), "land_c": Color("c4e4f4"), "trees": ["forest_nature/tree_2_b_color1", "forest_nature/tree_2_c_color1"], "props": ["crystal/blue_crystals_2a7c720e", "cubeworldkit/big_crystal"], "foes": ["wolf", "ghost"], "arch": "stone tiles *#92c2dc"},
	{"id": "gilded_orchard", "name": "Gilded Orchard", "land": "green", "shape": "meadow", "light": "candy", "water": "water", "sky_c": Color("ffd4e4"), "land_c": Color("74c668"), "trees": ["forest_nature/tree_1_a_color1", "halloween_bits/tree_pine_yellow_medium"], "props": ["ultimate_stylized_nature/bush_flowers", "forest_nature/bush_1_b_color1"], "foes": ["slime", "bat"], "arch": "plaster *#f6ecdc"},
	{"id": "sunken_cistern", "name": "Sunken Cistern", "land": "swamp", "shape": "meadow", "light": "dawn", "water": "water", "sky_c": Color("7cc8dc"), "land_c": Color("589288"), "trees": ["dungeon_remastered/column", "forest_nature/tree_2_a_color1"], "props": ["crystal/blue_crystals_2a7c720e", "dungeon_remastered/rubble_large"], "foes": ["skeleton", "slime"], "arch": "stone tiles *#86aaa6"},
	{"id": "shattered_citadel", "name": "Shattered Citadel", "land": "cave", "shape": "mountain", "light": "storm", "water": "water", "sky_c": Color("6a7a8e"), "land_c": Color("74787c"), "trees": ["forest_nature/tree_bare_1_b_color1", "dungeon_remastered/column"], "props": ["dungeon_remastered/rubble_large", "crystal/stylized_crystal_0a0c75da"], "foes": ["skeleton", "orc"], "arch": "castle wall *#868c96"},
	{"id": "coral_atoll", "name": "Coral Atoll", "land": "desert", "shape": "island", "light": "morning", "water": "water", "sky_c": Color("70d4f8"), "land_c": Color("e6d298"), "trees": ["ultimate_stylized_nature/palmtree_1", "ultimate_stylized_nature/palmtree_2"], "props": ["forest_nature/bush_1_b_color1", "ultimate_stylized_nature/bush_flowers"], "foes": ["spider", "goblin"], "arch": "planks *#bc945c"},
	{"id": "starfall_crater", "name": "Starfall Crater", "land": "moon", "shape": "hills", "light": "alien", "water": "water", "sky_c": Color("42a8b4"), "land_c": Color("8682a0"), "trees": ["crystal/stylized_crystal_0a0c75da", "cubeworldkit/big_crystal"], "props": ["crystal/blue_crystals_2a7c720e", "forest_nature/rock_1_d_color1"], "foes": ["ghost", "robot"], "arch": "metal *#7874a0"},
]

const DEEDS := [
	{
		"id": "summit", "short": "The High Peak", "needs_water": false,
		"phrases": ["Reach the highest summit", "Climb to the very top", "Scale the peak to the crown", "Ascend to the topmost shrine"],
	},
	{
		"id": "sleeper", "short": "Sleeping Brute", "needs_water": false,
		"phrases": ["Wake the sleeper & throw it!", "Rouse the giant & hurl it down", "Topple the big sleeper by throw", "Wake the brute & toss it out"],
	},
	{
		"id": "race", "short": "Downhill Sprint", "needs_water": false,
		"phrases": ["Beat the proud rival downhill", "Win the downhill race to the arch", "Outrun the rival down the slope", "Race the sprinter to the finish"],
	},
	{
		"id": "eight_red", "short": "Eight Crimson", "needs_water": false,
		"phrases": ["Gather all 8 %s", "Find 8 %s over the land", "Collect 8 scattered %s", "Hunt down all 8 %s"],
	},
	{
		"id": "slide", "short": "The Long Slide", "needs_water": false,
		"phrases": ["Ride the long slide to the end", "Stay on the chute all the way", "Slide down the winding track", "Descend the slide without falling"],
	},
	{
		"id": "lost_one", "short": "Lost Little One", "needs_water": false,
		"phrases": ["Bring the lost baby to mother", "Carry the little one home", "Rescue the cub to its mother", "Return the lost baby safely"],
	},
	{
		"id": "waterfall", "short": "Behind the Falls", "needs_water": true,
		"phrases": ["Find what hides behind the falls", "Swim behind the roaring cascade", "Search the secret grotto behind", "Plunge behind the waterfall"],
	},
	{
		"id": "cannon", "short": "Cannon to Isle", "needs_water": true,
		"phrases": ["Load the cannon & fly to isle", "Prime the cannon & blast across", "Bring powder & fire to the isle", "Shoot from cannon to the island"],
	},
	{
		"id": "raise_water", "short": "Rising Tide", "needs_water": true,
		"phrases": ["Mend the pump & raise water", "Fit the cog & flood the basin", "Raise the water to swim high", "Turn the floodgate & swim up"],
	},
	{
		"id": "clock", "short": "Beat the Clock", "needs_water": false,
		"phrases": ["Hit the switch & beat the clock", "Race the timer across the gap", "Beat the ticking hourglass!", "Press hourglass & dash in time"],
	},
	{
		"id": "posts", "short": "Pound the Posts", "needs_water": false,
		"phrases": ["Ground-pound every post flush", "Stamp all tall posts with ZL", "Slam each glowing post down", "Pound all stakes into the earth"],
	},
	{
		"id": "tiptoe", "short": "On Tiptoe", "needs_water": false,
		"phrases": ["Follow the keeper on tiptoe", "Creep silently to the vault", "Shadow the keeper quietly (ZL)", "Sneak behind without being seen"],
	},
]

const BOSSES := [
	{"name": "Kragor the Unbroken", "model": "ultimate_monsters/bluedemon", "tall": 3.1, "tint": Color("68a8ff"), "rage_tint": Color("ff5840")},
	{"name": "Vorn Frost-Shoulder", "model": "ultimate_monsters/yeti", "tall": 3.2, "tint": Color("dceeff"), "rage_tint": Color("ff7050")},
	{"name": "Skull-Lord Morthak", "model": "ultimate_monsters/orc_skull", "tall": 3.0, "tint": Color("90d860"), "rage_tint": Color("ff4c38")},
	{"name": "Archon Basalt", "model": "golem/golem_t_pose_55583851", "tall": 3.2, "tint": Color("d8c498"), "rage_tint": Color("ff6c28")},
]

const SLEEPERS := [
	{"name": "Dozing Grumble", "model": "ultimate_monsters/yeti", "tall": 2.6},
	{"name": "Slumbering Grog", "model": "ultimate_monsters/orc_skull", "tall": 2.5},
	{"name": "Heavy Cobalt", "model": "ultimate_monsters/bluedemon", "tall": 2.6},
	{"name": "Crumble-Stone", "model": "golem/golem_t_pose_55583851", "tall": 2.6},
]

const MOTHERS := [
	{"name": "Mother Duck", "baby_name": "Lost Duckling", "model": "mini_game_variety/duck", "mother_tall": 1.25, "baby_tall": 0.55},
	{"name": "Mother Bear", "baby_name": "Lost Bear Cub", "model": "mini_game_variety/bear", "mother_tall": 1.85, "baby_tall": 0.68},
	{"name": "Mother Penguin", "baby_name": "Lost Chick", "model": "penguin/penguin_2c079bc4", "mother_tall": 1.35, "baby_tall": 0.58},
	{"name": "Mother Fox", "baby_name": "Lost Fox Kit", "model": "fox/fox_39f97fe5", "mother_tall": 1.15, "baby_tall": 0.52},
]

const RACERS := [
	{"name": "Sir Fleetfoot", "model": "adventurers_2.0/ranger"},
	{"name": "Baroness Swift", "model": "adventurers_2.0/rogue"},
	{"name": "Vex the Uncaught", "model": "ultimate_animated_characters/ninja_female"},
	{"name": "Captain Stride", "model": "adventurers_2.0/barbarian"},
]

const KEEPERS := [
	{"name": "Lantern Keeper", "model": "adventurers_2.0/mage"},
	{"name": "Vault Courier", "model": "rpg_characters/rogue"},
	{"name": "Night Watchman", "model": "ultimatemodularcharacters/adventurer"},
	{"name": "Clockwork Usher", "model": "animated_robot/robot"},
]


static func phrase(deed: Dictionary, lex: Dictionary, r: RandomNumberGenerator) -> String:
	var list: Array = deed.phrases
	var s: String = list[r.randi() % list.size()]
	return s % lex.reds if "%s" in s else s
