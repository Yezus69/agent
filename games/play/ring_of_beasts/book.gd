extends RefCounted

# reach beyond the target's hide, wind-up, recovery, damage, breath
const ARMS = {
	"Sabre":[2.05, .16, .29, 16, 14],
	"Pike":[2.8, .24, .33, 20, 17],
	"Maul":[2.12, .39, .47, 32, 24],
	"Fists":[1.24, .10, .21, 12, 10],
	"Chain":[3.18, .31, .42, 23, 19],
	"Bow":[12.0, .28, .43, 19, 17]
}
const BOONS = ["Fury", "Shell", "Gale", "Quiver", "Bloom", "Fang"]
const GIFTS = ["+25% power", "Less hurt", "Fast breath", "+3 knives", "Mend each bell", "Heal on hits"]
const COURTS = ["Sun Dial", "High Span", "Salt Baths", "Ember Crown", "Hollow Court", "West Tilt", "Pillar Grove", "Red Teeth", "Flood Steps", "Sky Wells"]
# body, name, height, life, speed, gait, sequence, tell, recovery, armour
const CAST = [
	["orc", "Tangletooth",2.15,132,3.0,"hunt",["cut","rush"],.82,1.17,""],
	["dino","Rosejaw",2.45,145,3.6,"hunt",["rush","bite"],.91,1.41,""],
	["frog","Puddle King",1.66,105,3.9,"side",["leap","cut"],.68,1.23,""],
	["monkroose","Green Palm",1.86,117,3.1,"circle",["feint","rush"],.62,1.24,""],
	["fish","Blue Fin",1.98,125,3.65,"weave",["bite","spin"],.59,1.21,""],
	["bunny","Pearl Paw",1.65,94,4.5,"side",["dash","double"],.57,1.08,""],
	["orc_skull","Boneplate",2.15,83,2.1,"hunt",["rush","cut"],.86,2.1,"shield"],
	["mushnub","Bellcap",1.4,59,2.55,"hunt",["burst"],1.05,1.67,"above"],
	["alien","Sky Needle",1.98,105,2.8,"kite",["shot","fan"],.81,1.31,""],
	["greenblob","Pitch Pod",1.55,92,2.7,"hop",["leap"],.93,1.29,"split"],
	["yeti_db75","Snowdrum",2.0,74,3.2,"hop",["wave","leap"],1.12,2.05,"rest"],
	["armabee","Gold Dart",1.1,77,4.05,"fly",["dive","shot"],.63,1.32,""],
	["cactoro","Crookthorn",2.03,135,2.5,"wait",["fan","feint"],.84,1.42,""],
	["mushroomking","Lime Bell",1.78,85,2.62,"kite",["heal","shot"],.96,1.57,""],
	["ninja","Black Stitch",1.85,106,4.25,"wait",["double","feint","dash"],.54,1.09,""],
	["alpaking","Mole Silk",1.27,91,3.51,"dig",["erupt","bite"],.77,1.24,""],
	["wizard","Fusecoat",1.74,96,2.75,"kite",["bomb"],.83,2.01,"bomb"],
	["ghost_skull","Ivory Mask",1.94,90,2.63,"fly",["double","dive"],.72,1.45,"back"],
	["greenspikyblob","Needle Plum",1.48,92,2.75,"hop",["burst","dash"],.94,1.75,"rest"],
	["goleling","Ore Wing",1.53,113,3.43,"fly",["rain","dive"],1.07,1.21,""],
	["birb","Blue Piper",1.57,91,3.2,"circle",["fan","dash"],.67,1.12,""],
	["mushnub_evolved","Thorn Hat",1.74,72,2.58,"weave",["rush","wave"],.89,1.62,"above"],
	["tribal","Sun Carver",2.1,101,3.15,"side",["leap","feint"],.69,1.69,"shield"],
	["fish_8ce4","Sand Eel",1.6,125,4.25,"dig",["erupt","rush"],.66,1.47,""],
	["glub","Three Eyes",1.36,85,3.75,"fly",["heal","fan","dive"],1.03,1.36,""],
	["squidle","Long Tongue",1.71,116,3.1,"fly",["pull","burst"],.99,1.14,""],
	["alpaking_evolved","Silk Queen",1.68,99,3.65,"dig",["erupt","rain","dash"],.83,1.25,"split"],
	["ghost","Veil",2.06,109,3.83,"fly",["feint","dive","pull"],.76,1.2,""],
	["hywirl","Grey Knuckle",1.95,123,3.92,"circle",["spin","double","rush"],.6,1.23,""],
	["cactoro_2aed","Tin Brim",1.68,110,2.47,"kite",["rain","fan"],1.11,1.27,""],
	["armabee_evolved","Night Sting",1.29,95,4.22,"fly",["dive","dash","fan"],.58,1.43,""],
	["alien_8e94","Star Root",1.73,81,3.0,"weave",["rain","leap"],.87,1.89,"back"],
	["pinkblob","Sugar Drop",.94,39,4.14,"hop",["bite"],.64,1.2,""],
	["glub_evolved","Silkworm",1.02,34,3.93,"fly",["dive"],.61,1.44,""],
	["yeti","Rime the Drummer",5.95,490,3.32,"hunt",["wave","cut","leap","double","rain","wave"],1.08,1.45,""],
	["demon","Earl of Coals",5.8,470,3.6,"side",["rush","fan","feint","spin","rain","rush"],.97,1.32,""],
	["dragon_evolved","Vesperwing",5.1,450,4.1,"fly",["fan","dive","pull","wave","dive","rain"],1.04,1.44,""],
	["bluedemon","The Tide Baron",5.7,488,3.34,"weave",["cut","pull","rush","wave","double","burst"],1.02,1.35,""],
	["tribal_8cc4","Hollow Prince",5.25,455,3.81,"fly",["dive","shot","rain","spin","fan","double"],.94,1.39,""],
	["goleling_evolved","Opal Maw",5.18,465,3.25,"fly",["leap","burst","wave","fan","pull","rain"],1.13,1.32,""]
]
const HINTS = {"shield":"Circle the shield", "back":"Strike the back", "above":"A + B   Jump cut", "rest":"Hit while tired", "bomb":"X   Return bombs", "split":"Splits in two"}
const TELLS = {"cut":"Cleave","bite":"Snap","double":"Twin cut","rush":"Charge","dash":"Pierce","spin":"Whirl","wave":"Jump the wave","burst":"Blast","pull":"Hook","leap":"Slam","erupt":"Uproot","dive":"Dive","rain":"Skyfall","shot":"Bolt","fan":"Volley","heal":"Mend","bomb":"Live bomb","feint":"False cut"}

static func deal(r:RandomNumberGenerator, cards:Array) -> Array:
	var result := []
	while cards:
		result.append(cards.pop_at(r.randi_range(0,cards.size()-1)))
	return result

static func draw(r:RandomNumberGenerator) -> Array:
	var young := deal(r,range(6))
	var adults := deal(r,range(6,32))
	var bosses := deal(r,range(34,40))
	var places := deal(r,range(1,10))
	var first:int= [0,2,5,6][r.randi()%4]
	places.erase(first)
	if first: places.append(0)
	places.push_front(first)
	var bouts := []
	for n in 10:
		var pack := []
		if n in [4,9]:
			pack = [bosses.pop_back()]
		else:
			pack = [young.pop_back() if n < 2 else adults.pop_back()]
			var more := int(n>0) + int(n>=5 and (n>=7 or r.randf()<Yard.hard))
			for i in more:
				var pick = young.pop_back() if young and (n<4 or i==1) else adults.pop_back()
				pack.append(pick)
			pack.sort_custom(func(a,b): return priority(a)<priority(b))
		var gifts := deal(r,range(6)).slice(0,3)
		bouts.append({"pack":pack, "court":places[n], "gifts":gifts, "turn":r.randf_range(-.7,.7),
			"width":r.randf_range(.88,1.18), "side":r.randf_range(-1.6,1.6),"hue":r.randi()%5,"seed":r.randi()})
	return bouts

static func priority(id:int) -> int:
	var data = CAST[id]
	if "heal" in data[6]: return 0
	if data[9]=="bomb": return 3
	if data[9] in ["above","shield","back","rest"]: return 2
	return 1
