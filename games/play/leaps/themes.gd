extends RefCounted

const REALMS := [
	{
		"id": "sunlit_toybox", "name": "Sunlit Toybox",
		"look_style": "cel", "lights": ["candy", "noon"], "weathers": ["petals", "clear"],
		"lib_style": "toon", "theme": ["platformer", "medieval"],
		"floor": "checkered floor *#f6ead4", "wall": "plaster *#f0c96c", "trim": "wood *#de5a46",
		"accent": "tiles *#3ca8e2", "pillar": "plaster *#f5ecd6", "roof": "roof tiles *#e45844",
		"wood": "planks *#d89c4e", "hazard": "metal *#c83e36",
		"platform_look": "wood", "platform_color": "orange", "beacon_color": Color("ffd43b"),
		"vista_floor": "grass *#72c65c", "water_color": Color("32b4e8"), "is_night": false, "lamp_kind": "lantern",
		"landmarks": ["medieval_hexagon/building_windmill_red", "medieval_hexagon/building_tower_a_blue"],
		"trees": ["pine_tree/low_poly_pine_tree_3ca3558e", "pine_tree/spruce_tree_4a652944"],
		"arches": ["platformer/arch_blue", "platformer/arch_yellow"],
		"pillars": ["platformer/pillar_2x2x4"],
	},
	{
		"id": "watercolor_keep", "name": "Painted Highlands",
		"look_style": "painted", "lights": ["afternoon", "dawn"], "weathers": ["leaves", "clear"],
		"lib_style": "painted", "theme": ["medieval", "fantasy"],
		"floor": "cobblestones *#d8ccb8", "wall": "castle wall *#c6baa4", "trim": "stone tiles *#8f8576",
		"accent": "moss *#6e9454", "pillar": "stone wall *#aba08e", "roof": "roof tiles *#a84e38",
		"wood": "planks *#916038", "hazard": "rusty metal *#8c3b2c",
		"platform_look": "stone", "platform_color": "tan", "beacon_color": Color("f6c358"),
		"vista_floor": "grass *#608c4a", "water_color": Color("2f7d99"), "is_night": false, "lamp_kind": "torch",
		"landmarks": ["tower/tower_4106fe83", "windmill/windmill_2c54d1c7"],
		"trees": ["stylized_nature_megakit/pine_1", "stylized_nature_megakit/pine_4"],
		"arches": ["ultimate_modular_ruins/arch_round", "ultimate_modular_ruins/arch_gothic"],
		"pillars": ["pillar/handpainted_column_7e485e9c"],
	},
	{
		"id": "harbour_foundry", "name": "Harbour Foundry",
		"look_style": "real", "lights": ["overcast", "morning"], "weathers": ["drizzle", "clear"],
		"lib_style": "real", "theme": ["industrial", "city"],
		"floor": "concrete *#bcc2c8", "wall": "brick wall *#9e6554", "trim": "metal *#606a74",
		"accent": "metal grate *#727c86", "pillar": "concrete block wall *#868c92", "roof": "corrugated metal *#6e7880",
		"wood": "planks *#825f42", "hazard": "rusty metal *#a4452b",
		"platform_look": "metal", "platform_color": "blue", "beacon_color": Color("ffae34"),
		"vista_floor": "asphalt *#525960", "water_color": Color("265870"), "is_night": false, "lamp_kind": "street",
		"landmarks": ["tower/guard_tower_278f6bad", "windmill/windmill_2c54d1c7"],
		"trees": ["pine_tree/pine_tree_lowpoly_16477725", "stylized_nature_megakit/pine_1"],
		"arches": ["modular_dungeon/arch", "medieval_dungeon/entrance2"],
		"pillars": ["dungeon_remastered/pillar"],
	},
	{
		"id": "amber_console", "name": "Amber Console",
		"look_style": "console", "lights": ["sunset", "morning"], "weathers": ["clear", "dust"],
		"lib_style": "retro", "theme": ["retro", "ruins"],
		"floor": "paving *#e0c292", "wall": "stone wall *#c99768", "trim": "brick wall *#aa5b3f",
		"accent": "mosaic tiles *#52aba0", "pillar": "stone wall *#b88b62", "roof": "roof tiles *#c94e38",
		"wood": "wood floor *#a26c3e", "hazard": "burned ground *#a83226",
		"platform_look": "stone", "platform_color": "gold", "beacon_color": Color("ffe15c"),
		"vista_floor": "sand *#c89d66", "water_color": Color("2e80a8"), "is_night": false, "lamp_kind": "torch",
		"landmarks": ["tower/tower_89d56b0a", "tower/guard_tower_3fc5500f"],
		"trees": ["pine_tree/low_poly_pine_tree_c1d140fc", "ultimatenature/cactus_2"],
		"arches": ["ultimate_modular_ruins/arch_round_roundcolumn", "modular_dungeon/arch"],
		"pillars": ["pillar/column_3a6be787"],
	},
	{
		"id": "lantern_nocturne", "name": "Lantern Nocturne",
		"look_style": "dark", "lights": ["night", "dusk"], "weathers": ["fireflies", "mist"],
		"lib_style": "painted", "theme": ["dungeon", "medieval"],
		"floor": "stone tiles *#9aa4be", "wall": "castle wall *#7e88a4", "trim": "marble *#c4cce0",
		"accent": "tiles *#5c86d8", "pillar": "granite *#8c96ae", "roof": "roof tiles *#54628a",
		"wood": "planks *#7e5c44", "hazard": "burned ground *#c2482c",
		"platform_look": "stone", "platform_color": "purple", "beacon_color": Color("ffd470"),
		"vista_floor": "rocky ground *#3c4658", "water_color": Color("1e3c64"), "is_night": true, "lamp_kind": "lantern",
		"landmarks": ["tower/tower_726687bd", "house/fantasy_house_cd86d0aa"],
		"trees": ["stylized_nature_megakit/pine_4", "pine_tree/pine_tree_lowpoly_16477725"],
		"arches": ["halloween_bits/arch", "ultimate_modular_ruins/arch_gothic"],
		"pillars": ["halloween_bits/pillar"],
	},
	{
		"id": "frost_citadel", "name": "Frost Citadel",
		"look_style": "lowpoly", "lights": ["winter", "polar"], "weathers": ["snow", "white"],
		"lib_style": "painted", "theme": ["snow", "winter"],
		"floor": "snow *#eef5fc", "wall": "stone wall *#9eb6cc", "trim": "marble *#d6e8f8",
		"accent": "tiles *#72c4e8", "pillar": "granite *#8ea6bc", "roof": "roof tiles *#587c9e",
		"wood": "log wall *#7e6048", "hazard": "metal *#c04848",
		"platform_look": "stone", "platform_color": "cyan", "beacon_color": Color("8af0ff"),
		"vista_floor": "snow *#dce8f2", "water_color": Color("2a6f96"), "is_night": false, "lamp_kind": "lantern",
		"landmarks": ["medieval_hexagon/building_tower_a_blue", "tower/lost_tower_low_poly_93ef2dd4"],
		"trees": ["pine_tree/pine_tree_lowpoly_16477725", "pine_tree/low_poly_pine_107e3eab"],
		"arches": ["ultimate_modular_ruins/arch_gothic", "halloween_bits/arch"],
		"pillars": ["pillar/greek_column_45283d9f"],
	},
	{
		"id": "ochre_mesa", "name": "Ochre Mesa",
		"look_style": "clay", "lights": ["desert", "sunset"], "weathers": ["dust", "clear"],
		"lib_style": "toon", "theme": ["desert", "ruins"],
		"floor": "sand *#e2be8a", "wall": "rock cliff *#c2784e", "trim": "stone tiles *#d49b68",
		"accent": "mosaic tiles *#d46e3c", "pillar": "stone wall *#dbb284", "roof": "thatched roof *#c4985a",
		"wood": "planks *#9a663c", "hazard": "cracked ground *#b83a24",
		"platform_look": "stone", "platform_color": "orange", "beacon_color": Color("ffdf5d"),
		"vista_floor": "sand *#d2a066", "water_color": Color("2a98a8"), "is_night": false, "lamp_kind": "fire",
		"landmarks": ["tower/guard_tower_3fc5500f", "tower/tower_5817de8c"],
		"trees": ["ultimatenature/cactus_2", "pirate_kit/environment_palmtree_1"],
		"arches": ["modular_dungeon/arch", "ultimate_modular_ruins/arch_round"],
		"pillars": ["pillar/low_poly_pillar_1d4acf7b"],
	},
	{
		"id": "emerald_canopy", "name": "Emerald Canopy",
		"look_style": "painted", "lights": ["morning", "afternoon"], "weathers": ["spores", "leaves"],
		"lib_style": "painted", "theme": ["jungle", "ruins"],
		"floor": "moss *#88aa6a", "wall": "stone wall *#7e8e74", "trim": "bamboo *#a2ac5e",
		"accent": "stone tiles *#a4af88", "pillar": "rock cliff *#6e7e64", "roof": "thatched roof *#8a7e48",
		"wood": "bamboo *#8c7a44", "hazard": "mud *#6e482c",
		"platform_look": "wood", "platform_color": "green", "beacon_color": Color("a6ff68"),
		"vista_floor": "forest floor *#46683a", "water_color": Color("248c7c"), "is_night": false, "lamp_kind": "torch",
		"landmarks": ["tower/old_tower_22587d15", "tower/tower_5817de8c"],
		"trees": ["ultimate_stylized_nature/palmtree_1", "ultimate_stylized_nature/palmtree_2"],
		"arches": ["ultimate_modular_ruins/arch_round_roundcolumn", "ultimate_modular_ruins/arch_gothic"],
		"pillars": ["ultimate_modular_ruins/support_center"],
	},
	{
		"id": "blocky_bastion", "name": "Blocky Bastion",
		"look_style": "blocky", "lights": ["afternoon", "dusk"], "weathers": ["clear", "leaves"],
		"lib_style": "retro", "theme": ["retro", "castle"],
		"floor": "paving *#c6cfd8", "wall": "brick wall *#8c98a8", "trim": "stone tiles *#e0b858",
		"accent": "tiles *#5294cc", "pillar": "stone wall *#788494", "roof": "roof tiles *#4c6ea8",
		"wood": "wood *#94663e", "hazard": "metal *#cc4438",
		"platform_look": "stone", "platform_color": "blue", "beacon_color": Color("ffe048"),
		"vista_floor": "grass *#528e56", "water_color": Color("2a6ca8"), "is_night": false, "lamp_kind": "lantern",
		"landmarks": ["tower/tower_89d56b0a", "tower/lost_tower_low_poly_93ef2dd4"],
		"trees": ["pine_tree/low_poly_pine_tree_3ca3558e", "pine_tree/low_poly_pine_tree_c1d140fc"],
		"arches": ["medieval_dungeon/entrance", "platformer/arch_blue"],
		"pillars": ["platformer/pillar_2x2x4"],
	},
]

const HEROES := [
	{
		"name": "Sprig", "model": "ultimate_monsters/monkroose",
		"tall": 1.05, "wide": 0.28, "run": 6.5, "walk": 3.0, "sneak": 1.4,
		"jump": 2.1, "jumps": 2, "triple": 0.0, "long_jump": 7.0, "high_jump": 3.1,
		"gravity": 21.5, "gain": 25.0, "brake": 25.0, "turn": 13.0, "air": 0.88,
		"push": 90.0, "swim": 3.4, "glide": 2.6, "roll": 3.4,
	},
	{
		"name": "Kestrel", "model": "ultimatemodularwomen/hooded_adventurer",
		"tall": 1.72, "wide": 0.30, "run": 7.4, "walk": 3.3, "sneak": 1.5,
		"jump": 1.9, "jumps": 2, "triple": 3.5, "long_jump": 8.2, "high_jump": 3.2,
		"gravity": 25.5, "gain": 19.0, "brake": 20.0, "turn": 11.0, "air": 0.78,
		"push": 110.0, "swim": 3.3, "glide": 2.5, "roll": 3.8,
	},
	{
		"name": "Bolt", "model": "animated_robot/robot",
		"tall": 1.45, "wide": 0.32, "run": 6.3, "walk": 3.0, "sneak": 1.4,
		"jump": 2.2, "jumps": 2, "triple": 0.0, "long_jump": 7.2, "high_jump": 3.2,
		"gravity": 24.0, "gain": 30.0, "brake": 32.0, "turn": 14.0, "air": 0.85,
		"push": 140.0, "swim": 3.0, "glide": 0.0, "roll": 3.2,
	},
	{
		"name": "Basalt", "model": "golem/golem_t_pose_55583851",
		"tall": 2.15, "wide": 0.42, "run": 5.8, "walk": 2.8, "sneak": 1.3,
		"jump": 2.0, "jumps": 2, "triple": 0.0, "long_jump": 7.0, "high_jump": 3.0,
		"gravity": 29.0, "gain": 13.5, "brake": 14.5, "turn": 8.0, "air": 0.65,
		"push": 240.0, "swim": 2.9, "glide": 0.0, "roll": 3.0,
	},
	{
		"name": "Kiri", "model": "ultimate_animated_characters/ninja_female",
		"tall": 1.62, "wide": 0.29, "run": 7.7, "walk": 3.4, "sneak": 1.6,
		"jump": 2.0, "jumps": 2, "triple": 3.4, "long_jump": 8.4, "high_jump": 3.3,
		"gravity": 25.0, "gain": 25.0, "brake": 24.0, "turn": 13.5, "air": 0.85,
		"push": 100.0, "swim": 3.5, "glide": 0.0, "roll": 4.2,
	},
	{
		"name": "Pip", "model": "child/puppet_kid_b30af4c1",
		"tall": 1.22, "wide": 0.27, "run": 6.1, "walk": 2.9, "sneak": 1.3,
		"jump": 2.0, "jumps": 2, "triple": 0.0, "long_jump": 6.6, "high_jump": 3.0,
		"gravity": 20.0, "gain": 22.0, "brake": 21.0, "turn": 12.0, "air": 0.86,
		"push": 90.0, "swim": 3.2, "glide": 2.4, "roll": 3.2,
	},
	{
		"name": "Alden", "model": "knight/knight_for_game_project_old_8551c2af",
		"tall": 1.80, "wide": 0.34, "run": 5.7, "walk": 2.7, "sneak": 1.3,
		"jump": 1.85, "jumps": 2, "triple": 0.0, "long_jump": 6.8, "high_jump": 2.9,
		"gravity": 27.5, "gain": 14.5, "brake": 15.5, "turn": 8.5, "air": 0.68,
		"push": 180.0, "swim": 2.8, "glide": 0.0, "roll": 3.4,
	},
	{
		"name": "Orla", "model": "ultimatemodularcharacters/astronaut",
		"tall": 1.80, "wide": 0.31, "run": 6.4, "walk": 3.0, "sneak": 1.4,
		"jump": 2.45, "jumps": 2, "triple": 0.0, "long_jump": 8.0, "high_jump": 3.4,
		"gravity": 16.5, "gain": 16.5, "brake": 15.5, "turn": 10.0, "air": 0.90,
		"push": 120.0, "swim": 3.4, "glide": 2.2, "roll": 3.6,
	},
	{
		"name": "Bram", "model": "pirate_kit/characters_mako",
		"tall": 1.90, "wide": 0.37, "run": 6.8, "walk": 3.1, "sneak": 1.4,
		"jump": 1.95, "jumps": 2, "triple": 0.0, "long_jump": 7.5, "high_jump": 3.1,
		"gravity": 26.0, "gain": 17.5, "brake": 17.5, "turn": 9.5, "air": 0.72,
		"push": 190.0, "swim": 4.5, "glide": 0.0, "roll": 3.5,
	},
	{
		"name": "Toby", "model": "cubeworldkit/cube_guy_character",
		"tall": 1.32, "wide": 0.30, "run": 6.7, "walk": 3.1, "sneak": 1.4,
		"jump": 2.05, "jumps": 2, "triple": 3.4, "long_jump": 7.3, "high_jump": 3.1,
		"gravity": 24.5, "gain": 24.0, "brake": 24.0, "turn": 12.5, "air": 0.84,
		"push": 110.0, "swim": 3.3, "glide": 0.0, "roll": 3.5,
	},
]

const CAMERAS := [
	{"id": "close_crisp", "kind": "behind", "distance": 3.2, "height": 0.25, "tilt": -0.18, "fov": 68.0, "lag": 0.05, "drift": 1.1, "speed": 3.0},
	{"id": "wide_high", "kind": "behind", "distance": 7.0, "height": 1.30, "tilt": -0.38, "fov": 62.0, "lag": 0.14, "drift": 0.6, "speed": 2.5},
	{"id": "low_heroic", "kind": "behind", "distance": 4.2, "height": 0.0, "tilt": -0.09, "fov": 72.0, "lag": 0.08, "drift": 0.9, "speed": 2.8},
	{"id": "lazy_lakitu", "kind": "lakitu", "distance": 6.2, "height": 1.15, "tilt": -0.26, "fov": 58.0, "lag": 0.26, "drift": 0.0, "speed": 2.4},
	{"id": "stiff_chase", "kind": "behind", "distance": 5.0, "height": 0.55, "tilt": -0.24, "fov": 65.0, "lag": 0.03, "drift": 1.6, "speed": 3.2},
	{"id": "shoulder_cam", "kind": "shoulder", "distance": 2.7, "height": 0.18, "side": 0.50, "tilt": -0.10, "fov": 70.0, "lag": 0.05, "drift": 0.0, "speed": 2.9},
	{"id": "far_panoramic", "kind": "behind", "distance": 8.0, "height": 1.65, "tilt": -0.44, "fov": 56.0, "lag": 0.17, "drift": 0.4, "speed": 2.4},
	{"id": "first_person", "kind": "first", "fov": 80.0, "speed": 2.9, "bob": 0.5},
]

const HUD_STYLES := ["hearts", "bars", "cartoon", "modern", "fantasy", "pixel", "robot", "paper"]
const FONTS := [
	"fredoka", "cinzel", "lilitaone", "oswald", "almendra", "pressstart2p",
	"oxanium", "patrickhand", "medievalsharp", "pirataone", "silkscreen", "anton", "rubik", "vt323",
]

const GOAL_REACH := [
	"Reach the beacon", "Cross to the arch", "Claim the waystone",
	"Make the far post", "Step to the gate", "Touch the monument",
	"Win the far pier", "Reach the summit", "Cross the span",
	"Find the exit arch", "Gain the far terrace", "Reach the standard",
]

const SUB_PHRASES := {
	"key": ["Fetch key & unlock", "Get passkey, open gate", "Bring key to the arch"],
	"lift": ["Call & ride the lift", "Pull crank for hoist", "Summon the elevator"],
	"crate_stack": ["Stack crates & climb", "Build crate steps", "Pile boxes to scale"],
	"plate": ["Weigh down the plate", "Box on switch -> gate", "Press plate with crate"],
	"valve": ["Turn wheel & swim up", "Flood well via valve", "Spin sluice to rise"],
	"timed": ["Hit switch & sprint", "Race the timed gate", "Dash before it shuts"],
	"topple": ["Topple the obelisk", "Push pillar into span", "Tip slab across gap"],
	"torch": ["Light the far brazier", "Carry flame to pot", "Ignite signal fire"],
	"sort": ["Sort Sun & Moon", "Match both plinths", "Set tokens on stands"],
	"guardian": ["Past the wardens", "Clear bridge guards", "Cross past the foes"],
}


static func hero_settings(h: Dictionary) -> Dictionary:
	return {
		"model": h.model, "tall": h.tall, "wide": h.wide,
		"run": h.run, "walk": h.walk, "sneak": h.sneak,
		"jump": h.jump, "jumps": h.jumps, "triple": h.triple,
		"long_jump": h.long_jump, "high_jump": h.high_jump,
		"gravity": h.gravity, "gain": h.gain, "brake": h.brake,
		"turn": h.turn, "air": h.air, "push": h.push,
		"swim": h.swim, "glide": h.glide, "roll": h.roll,
		"slide": 6.5, "wall_slide": 2.4, "wall_jump": true, "ledge": true,
		"climb": 2.7, "crouch": true, "skid": true, "carry": true, "throw": 9.0,
		"pound": 24.0, "stomp": 1.0, "weapon": "fists",
		"step": 0.40, "slope": 47.0, "fall_safe": 14.0, "hard": 6.5,
		"bottom": -999.0, "lives": 0, "breath": 24.0,
	}


static func hero_leap(h: Dictionary, rise := 0.0) -> float:
	var g: float = h.gravity * Yard.feel.get("gravity", 1.0)
	var j: float = h.jump * Yard.feel.get("jump", 1.0)
	var run: float = h.run * Yard.feel.get("run", 1.0)
	var jumps: int = h.jumps
	var hh := j
	var t := sqrt(2.0 * hh / g)
	for _i in jumps - 1:
		hh += 0.8 * j
		t += sqrt(2.0 * 0.8 * j / g)
	if rise > hh - 0.15:
		return 0.0
	return 0.82 * run * (t + sqrt(2.0 * (hh - rise) / g))


static func hero_single_leap(h: Dictionary, rise := 0.0) -> float:
	var g: float = h.gravity * Yard.feel.get("gravity", 1.0)
	var j: float = h.jump * Yard.feel.get("jump", 1.0)
	var run: float = h.run * Yard.feel.get("run", 1.0)
	if rise > j - 0.1:
		return 0.0
	var t := sqrt(2.0 * j / g) + sqrt(2.0 * (j - rise) / g)
	return 0.80 * run * t


static func hero_reach(h: Dictionary) -> float:
	var j: float = h.jump * Yard.feel.get("jump", 1.0)
	return (j * (1.0 + 0.8 * (h.jumps - 1)) + 1.1 * h.tall) * 0.90


static func pick_hud(r: RandomNumberGenerator, prev_style: String) -> Dictionary:
	var choices := HUD_STYLES.filter(func(s): return s != prev_style)
	var style: String = choices[r.randi() % choices.size()]
	var font_name: String = FONTS[r.randi() % FONTS.size()]
	var goal_corners := ["tc", "tl", "tr", "bl", "br"]
	var g_at: String = goal_corners[r.randi() % goal_corners.size()]
	var h_choices := ["tl", "tr", "bl"].filter(func(x): return x != g_at)
	var h_at: String = h_choices[r.randi() % h_choices.size()]
	var b_choices := ["br", "bl", "tr", "tl"].filter(func(x): return x != g_at and x != h_at)
	var b_at: String = b_choices[r.randi() % b_choices.size()]
	var l_choices := ["tr", "tl", "br", "bl"].filter(func(x): return x != g_at and x != h_at and x != b_at)
	var l_at: String = l_choices[0] if l_choices.size() > 0 else b_at
	var accent := Color.from_hsv(r.randf(), 0.72, 0.98)
	return {
		"style": style,
		"changes": {
			"font": font_name,
			"accent": accent,
			"size": r.randf_range(0.90, 1.02),
			"bag": ["coin"],
			"keys": true,
			"pause": false,
			"at": {"goal": g_at, "health": h_at, "bag": b_at, "keys": b_at, "left": l_at},
		},
	}


static func phrase(r: RandomNumberGenerator, sub_key := "") -> String:
	if sub_key != "" and SUB_PHRASES.has(sub_key):
		var a: Array = SUB_PHRASES[sub_key]
		return a[r.randi() % a.size()]
	return GOAL_REACH[r.randi() % GOAL_REACH.size()]
