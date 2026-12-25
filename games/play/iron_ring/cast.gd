extends RefCounted
## Who fights: looks, weapons and numbers of the player and of everybody in the rings.

const Fighter := preload("res://play/iron_ring/fighter.gd")
const HAIR := [Color(0.12, 0.08, 0.06), Color(0.42, 0.24, 0.1), Color(0.75, 0.55, 0.28), Color(0.55, 0.16, 0.06), Color(0.7, 0.7, 0.72)]
const NAMES := {
	"brawler": ["Odo Breakjaw", "Hanno the Fist", "Big Marl"], "fencer": ["Sil the Needle", "Verrin Quickhand", "Dame Orla"],
	"wall": ["Old Bramgate", "Torr the Door", "Hild Ironside"], "spear": ["Ysa Longreach", "Kern of the Reeds", "Asha Farpoint"],
	"twin": ["Your Other Self", "The Mirror", "The Double"], "headsman": ["The Headsman of Carr"], "giant": ["Ruk the Mountain"], "lord": ["Lord Caldry of the Blades"],
}
const SAYS := {
	"brawler": "He swings and swings. Then he needs air.", "fencer": "She waits for the blow that misses.", "wall": "Nothing light gets past that shield.",
	"spear": "Come closer, if you can.", "twin": "It does what you did.", "headsman": "His blade breaks the floor. Jump.", "giant": "Nobody stops his run but a pillar.", "lord": "He gives nothing away. Not yet.",
}


static func hero(r: RandomNumberGenerator) -> Dictionary:
	var hues := [0.0, 0.58, 0.33, 0.09, 0.75, 0.5]
	return {"model": ["people/ranger_man", "people/ranger_woman", "people/ranger_man_3", "people/ranger_woman_3"][r.randi() % 4], "looks": {"cloth": [hues[r.randi() % hues.size()], 0.95, 1.05], "hair": HAIR[r.randi() % HAIR.size()]}}


static func foe(kind: String, me: CharacterBody3D, r: RandomNumberGenerator) -> CharacterBody3D:
	var h: float = Yard.hard
	var hurts := 0.15 * lerpf(0.55, 1.35, h)
	var tough := lerpf(0.95, 1.5, h)
	var luck := r.randi()
	var s := {"rival": true, "tall": 1.8, "run": 4.4, "walk": 2.4, "sprint": 0.0, "stamina": 4.0, "lock": 0.0, "weapon": "sword", "charge": 0.0, "roll": 3.2, "block": true, "parry": 0.0, "shield": 0.92, "mercy": 0.1,
		"dead": 0.0, "power": hurts, "carry": false, "climb": 0.0, "swim": 0.0, "fall_safe": 0.0, "bottom": -80.0, "push": 0.0, "backstab": 1.0, "turn": 7.5, "wide": 0.34}
	var looks := {"hair": HAIR[luck % HAIR.size()]}
	var arms := "sword"
	var poise := 0.0
	match kind:
		"brawler":
			s.merge({"model": "universal_base_characters/superhero_male_fullbody", "tall": 1.92, "run": 4.6, "wide": 0.4, "shield": 0.6}, true)
			arms = "fists"
			tough *= 0.95
			looks.skin = [Color(1, 1, 1), Color(0.75, 0.6, 0.5), Color(0.9, 0.8, 0.72)][luck % 3]
		"fencer":
			s.merge({"model": ["people/ranger_woman_2", "people/ranger_man_2"][luck % 2], "tall": 1.76, "run": 5.0, "roll": 3.6, "shield": 0.85}, true)
			looks.merge({"cloth": [0.6, 0.5, 1.5, 0.6], "holds": {"right": ["weapons/antique_estoc", 1.35], "left": ""}, "hat": ["hat/leather_hat_67d64945", 0.17, 0.13, 0.0]}, true)
			tough *= 0.72
		"wall":
			s.merge({"model": ["people/ranger_man_3", "people/villager_man_3"][luck % 2], "tall": 1.86, "run": 3.4, "turn": 2.6, "wide": 0.42, "wall": true, "shield": 1.0}, true)
			looks.merge({"cloth": [0.07, 0.6, 0.7, 0.07], "holds": {"right": ["mace/mace_20a5ce80", 0.8], "left": ["weapons/kite_shield", 1.15]}, "hat": ["helmet/helmet_57b15b3e", 0.34, -0.04, 0.0]}, true)
			poise = 1.0
			tough *= 0.8
		"spear":
			s.merge({"model": ["people/villager_woman_2", "people/villager_woman", "people/villager_man"][luck % 3], "tall": 1.76, "run": 5.2, "roll": 3.8, "shield": 0.7}, true)
			looks.merge({"cloth": [0.5, 0.9, 1.2, 0.02], "holds": {"right": "spear/spear_08c677b8"}}, true)
			arms = "spear"
			tough *= 0.75
		"twin":
			s.merge({"model": me.s.model, "tall": me.s.tall, "run": 4.9, "roll": 3.6}, true)
			looks = me.looks.duplicate(true)
			looks.cloth = [me.looks.cloth[0], 0.35, 0.45, me.looks.cloth[0]]
			looks.hair = Color(0.85, 0.85, 0.88)
			arms = "sword"
			tough *= 0.85
		"headsman":
			s.merge({"model": "people/ranger_man_2", "tall": 2.12, "run": 3.9, "wide": 0.46, "turn": 4.5, "shield": 0.7}, true)
			looks.merge({"cloth": [0.0, 0.5, 0.42, 0.02], "holds": {"right": ["sword/sword_02_db206ee7", 1.9, true], "left": ""}, "hat": ["helmet/low_poly_helmet_173f4358", 0.38, -0.05, 0.0], "mail": ["armor/gold_armor_718e5680", 0.8, -0.36, 0.0]}, true)
			poise = 2.0
			tough *= 2.1
			arms = "sword"
		"giant":
			s.merge({"model": "universal_base_characters/superhero_male_fullbody", "tall": 2.35, "run": 3.7, "wide": 0.52, "turn": 4.0, "shield": 0.7}, true)
			looks.merge({"skin": Color(0.8, 0.86, 0.72), "holds": {"right": ["hammer/war_hammer_10496d40", 1.6]}, "hat": ["helmet/viking_helmet_9a1f580d", 0.42, 0.02, 0.0]}, true)
			poise = 2.0
			tough *= 2.2
			arms = "hammer"
		"lord":
			s.merge({"model": "people/ranger_man_3", "tall": 1.95, "run": 4.8, "wide": 0.38, "turn": 8.0, "roll": 3.6}, true)
			looks.merge({"cloth": [0.0, 0.9, 0.65, 0.08], "holds": {"right": ["sword/sword_e0212152", 1.35, true], "left": ["shield/medieval_shield_ca253834", 0.85]}, "hat": ["crown/crown_978f0d98", 0.16, 0.16, 0.0], "mail": ["armor/gold_armor_718e5680", 0.68, -0.3, 0.0]}, true)
			poise = 1.0
			tough *= 1.9
	var f := Fighter.new("swordsman", s)
	f.kind = kind
	f.arms = arms
	f.looks = looks
	f.tough = tough
	f.poise = poise
	f.name_ = NAMES[kind][(luck / 7) % NAMES[kind].size()]
	f.name = kind
	f.set_meta("champion", kind in ["headsman", "giant", "lord"])
	f.set_meta("says", SAYS[kind])
	return f
