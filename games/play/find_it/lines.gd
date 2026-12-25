extends RefCounted

const A := "adventurers_2.0/"
const U := "ultimate_animated_characters/"
const CREW := [
	[A+"mage", 1.54, 5.7, 1.84, 20.0, 25.0],
	[A+"ranger", 1.68, 6.0, 1.6, 24.0, 27.0],
	[A+"knight", 1.78, 5.45, 1.36, 27.0, 20.0],
	[A+"rogue_hooded", 1.45, 6.45, 1.63, 23.0, 29.0],
	[A+"barbarian", 1.86, 5.6, 1.5, 26.0, 20.0],
	[U+"kimono_female", 1.64, 5.9, 1.55, 23.0, 26.0],
	[U+"cowboy_male", 1.74, 6.1, 1.45, 25.0, 25.0],
	[U+"pirate_female", 1.56, 6.3, 1.78, 22.0, 24.0],
	["ultimate_platformer/character", 1.29, 6.6, 1.95, 19.0, 32.0],
	[U+"chef_male", 1.69, 5.65, 1.38, 24.0, 19.0],
	[U+"ninja_female", 1.6, 6.7, 1.85, 26.0, 30.0],
	[U+"pug", 1.48, 6.0, 1.57, 20.0, 21.0],
]
const LOST := [
	["teddy bear", "plush bear", "teddy_bear/plush_toy_304f8773", 0.65],
	["rubber duck", "bath duck", "leisure/rubber_duck_toy", 0.55],
	["top hat", "silk hat", "hat/top_hat_2803c3d1", 0.45],
	["teapot", "tea kettle", "teapot/teapot_255e4a26", 0.48],
	["crown", "royal crown", "ultimaterpg/crown2", 0.44],
	["camera", "instant camera", "mixed_bag_1/instantcamera", 0.53],
	["backpack", "rucksack", "ultimaterpg/backpack", 0.66],
	["lantern", "hand lamp", "lantern/lantern_46c3cd77", 0.69],
	["alarm clock", "clock", "electronics_appliances/alarm_clock_01", 0.59],
	["travel case", "suitcase", "suitcase/leather_suitcase_4896263e", 0.4],
	["watering can", "garden can", "watering_can/water_can_feadfb9d", 0.48],
	["ukulele", "little guitar", "leisure/ukulele_01", 0.87],
	["red book", "red journal", "fantasy_props_megakit/book_7", 0.18],
	["gold cup", "trophy", "trophy/trophy_52b72b15", 0.59],
	["potion", "elixir", "fantasy_props_megakit/potion_4", 0.63],
	["blue mug", "blue cup", A+"mug_full", 0.49],
	["apple", "red fruit", "ultimate_platformer/fruit", 0.49],
	["shield", "buckler", "fantasy_props_megakit/shield_wooden", 0.67],
]
const THEMES := [
	["clay", "candy", "bright", "petals", "lilitaone-regular"],
	["painted", "afternoon", "daylight", "leaves", "carterone"],
	["real", "morning", "evening", "clear", "archivoblack-regular"],
	["console", "sunset", "torches", "clear", "jersey10-regular"],
	["real", "night", "neon", "fireflies", "audiowide-regular"],
	["cel", "winter", "ice", "snow", "chewy-regular"],
	["real", "desert", "candles", "dust", "boogaloo-regular"],
	["painted", "dawn", "moonlit", "mist", "bangers-regular"],
]
const TAG := ["Red", "Blue", "Green", "Gold", "Purple", "Mint"]
const PAINT := ["ff385e", "3088ff", "a7e431", "ffb517", "bd60ff", "17e2ba"]
const BADGES := ["heart", "star", "cross", "sun", "moon", "diamond"]
const STOPS := ["Pearl Flat", "Juniper School", "Pillow Nursery", "Atlas Library", "Ivory Museum", "Brass Works", "Gull Clinic", "Kettle Inn", "Amber Palace", "Cloud Chapel", "Cask Cellar", "Bilge Hold", "Steam House", "Bonded Store", "Orrery", "Orbit Lab", "Pine Hamlet", "Echo Ruins", "Fallow Farm", "Fox Camp", "Bell Harbour", "Spice Market", "Mill Gardens", "Briar Town", "Tram Depot", "Salt Outpost", "Reed Court", "Light Quay", "Ghost Garden", "Crane Docks", "Snow Village", "Kite Park"]
