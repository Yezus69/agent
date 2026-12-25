extends RefCounted

const OX = 0
const KNIGHT = 1
const WITCH = 2
const TOWER = 3
const SNAKE = 4
const LENS = 5
const FROG = 6
const STONE = 7
const TWINS = 8
const PUPPET = 9
const CRAB = 10
const DRAKE = 11
const SKIPPER = 12
const GIANT = 13
const ROOT = 14
const MOTH = 15
const JELLY = 16
const MINER = 17
const WASP = 18
const CHIME = 19
const HUNTER = 20
const SNOW = 21
const TIDE = 22
const AXE = 23

# Keeper, skin, stature, radius, pace, opening pattern, second movement, field note
const BEASTS = [
	["Kiln Horn","ultimate_animated_animals/bull",3.15,1.8,3.8,["rush","stomp"],["rush","rush","quake"],"Bait a charge into stone"],
	["The Long Vow","ultimate_animated_characters/knight_golden_male",4.7,1.16,2.4,["cleave","thrust"],["thrust","cleave","whirl"],"Wait out the high cut"],
	["Lilac Veil","ultimate_animated_characters/witch",3.75,1.0,2.2,["mirror","fan"],["mirror","nova","fan"],"Find the witch with a shadow"],
	["Roaming Belfry","golem/golem_t_pose_55583851",4.1,1.6,1.35,["stomp","rain"],["quake","rain","stomp"],"Push into ladder, hit bell atop"],
	["Silkcoil","easy_enemy/snake_angry",4.15,1.28,3.8,["spit","thrust"],["venom","spit","rush"],"Cut across the coil"],
	["Prism Engine","ultimatespacekit/mech_barbarathebee",4.55,1.62,1.9,["ray","fan"],["ray","nova","ray"],"X  Shoot out its lamp"],
	["Gullet Rex","ultimate_monsters/frog",3.75,1.42,2.2,["gulp","leap"],["gulp","spit","leap"],"Break free of its pull"],
	["Basalt Dream","cute_monsters/cyclops",4.05,1.78,1.7,["ray","stomp"],["quake","ray","rain"],"Hit the eye as it strikes"],
	["The Two Dawns","ultimate_monsters/bluedemon",3.35,1.08,3.2,["slash","fan"],["rush","whirl"],"Break the red twin first"],
	["The Stringer","ultimate_monsters/tribal",4.0,1.2,2.65,["pull","fan"],["pull","rain","nova"],"Cut down the dancing doll"],
	["Copper Claw","cute_monsters/crab",3.1,1.65,2.7,["pinch","thrust"],["pinch","pinch","whirl"],"Circle to the pearl on its back"],
	["Coalwing","ultimate_monsters/dragon_evolved",4.7,1.7,3.5,["fire","rush"],["fire","rush","fan"],"Lure it through its fire"],
	["Keelbreaker","pirate_kit/characters_captain_barbarossa",4.1,1.22,2.5,["salvo","slash"],["salvo","thrust","salvo"],"Mind the tilt of the deck"],
	["Loose Ends","cubeworldkit/giant",5.3,1.6,2.15,["stomp","kick"],["kick","quake","leap"],"Cut both golden boot knots"],
	["Old Tangle","cute_monsters/tree",4.55,1.65,1.15,["roots","slam"],["roots","pull","quake"],"Escape the seed beds"],
	["Hush Eater","ultimate_monsters/ghost_skull",3.95,1.3,3.8,["drain","thrust"],["drain","nova","thrust"],"Keep breath for its scream"],
	["Halfdrop","slime/slime_3f97fc43",3.65,1.55,2.0,["leap","stomp"],["leap","leap","nova"],"Split the drops before they leap"],
	["Thistleback","ultimate_monsters/cactoro",4.05,1.21,2.8,["mine","spit"],["mine","rush","fan"],"Steer clear of buried thorns"],
	["Honey Pike","ultimate_monsters/armabee_evolved",2.85,1.35,4.15,["dive","spit"],["dive","dive","fan"],"Step across the dive"],
	["Choirmaster","skeletons_1.0/skeleton_mage",4.3,1.2,2.25,["hymn","slash"],["hymn","hymn","nova"],"Jump the singing waves"],
	["Jack of Knives","ultimate_monsters/ninja",3.65,1.14,4.6,["leap","slash"],["leap","thrust","whirl"],"Move after it jumps"],
	["Rime Shepherd","ultimate_monsters/yeti",4.55,1.48,2.38,["ice","slam"],["ice","leap","ice"],"Leave the falling ice behind"],
	["Undertow","ultimate_monsters/squidle",3.65,1.55,2.65,["pull","nova"],["pull","whirl","spit"],"Run against the tide"],
	["Orchard Reaper","ultimate_monsters/orc",4.35,1.25,2.95,["whirl","cleave"],["whirl","leap","cleave"],"Stay outside the spinning axe"]
]

# Wind-up, live time, recovery, reach, damage, motion
const MOVES = {
	"rush":[1.22,1.48,1.6,15,1.15,"run"],
	"stomp":[0.95,0.27,1.45,4.25,1.0,"attack2"],
	"quake":[1.12,0.3,1.6,3.65,1.22,"heavy"],
	"cleave":[1.65,0.41,1.7,5.75,1.48,"heavy"],
	"thrust":[0.69,0.42,1.22,4.1,1.02,"attack1"],
	"whirl":[1.1,1.42,1.9,4.55,0.9,"attack2"],
	"mirror":[1.23,0.3,1.12,20,0.84,"cast"],
	"fan":[0.9,0.3,1.3,20,0.84,"throw"],
	"rain":[1.0,0.45,1.55,20,0.94,"attack1"],
	"spit":[0.75,0.22,1.4,20,0.76,"attack1"],
	"venom":[0.9,0.33,1.3,20,0.9,"attack1"],
	"ray":[1.3,0.9,1.55,20,1.25,"shoot"],
	"nova":[1.12,0.3,1.42,20,1.0,"heavy"],
	"gulp":[1.06,1.4,1.83,9,1.2,"attack2"],
	"leap":[0.82,0.9,1.46,14,1.2,"jump"],
	"slash":[0.72,0.35,1.0,4.25,0.91,"attack1"],
	"pull":[1.03,1.35,1.48,13,1.0,"cast"],
	"pinch":[0.86,0.37,1.55,5.25,1.13,"attack2"],
	"fire":[1.0,0.42,1.18,19,1.0,"heavy"],
	"salvo":[1.25,0.5,1.3,20,1.22,"shoot"],
	"kick":[0.72,0.45,1.25,5.25,1.0,"attack1"],
	"roots":[0.91,0.62,1.1,20,0.75,"attack2"],
	"slam":[1.06,0.32,1.65,5.2,1.2,"heavy"],
	"drain":[1.15,0.82,1.26,7,0.88,"heavy"],
	"mine":[0.75,0.4,1.0,17,0.8,"throw"],
	"dive":[1.16,0.68,1.65,18,1.18,"attack1"],
	"hymn":[1.15,0.25,1.35,20,1.0,"cast"],
	"ice":[1.0,0.5,1.38,20,1.05,"throw"]
}

# Name, model, height, run, acceleration, jump speed
const BODIES = [
	["Toll","adventurers_2.0/knight",1.86,5.8,28,8.2],
	["Pip","adventurers_2.0/rogue_hooded",1.41,7.4,48,9.15],
	["Loam","adventurers_2.0/barbarian",1.95,5.7,26,8.05],
	["Mica","adventurers_2.0/ranger",1.64,6.65,39,9.35],
	["Mist","adventurers_2.0/mage",1.68,6.1,34,8.6],
	["Briar","ultimate_animated_characters/elf",1.46,7.2,43,9.6],
	["Finch","ultimate_animated_characters/ninja_female",1.57,7.65,50,9.4],
	["Russet","ultimate_animated_characters/knight_male",1.79,6.3,32,8.7],
	["Rook","skeletons_1.0/skeleton_rogue",1.73,6.85,40,9.0]
]
# Range, damage, wind, cooldown, cost, missile speed
const ARMS = [
	["Sword","adventurers_2.0/sword_1handed",1.86,1.12,0.17,0.54,0.145,0],
	["Spear","fantasy_weapons_bits/spear_a",2.85,1.31,0.23,0.65,0.155,0],
	["Hammer","fantasy_weapons_bits/hammer_a",1.83,1.87,0.4,0.89,0.215,0],
	["Bow","adventurers_2.0/bow_withstring",15.0,1.22,0.29,0.74,0.168,28],
	["Fists","",1.06,0.85,0.11,0.36,0.1,0],
	["Staff","adventurers_2.0/staff",11.5,1.38,0.35,0.8,0.175,18]
]
const SIGNS = ["Sun","Moon","Star"]
