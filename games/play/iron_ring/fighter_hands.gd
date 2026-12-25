extends "res://kit/hero_hands.gd"
## As in the kit, but with a foe at arm's length the use button takes hold of him and flings him; on sandy ground, with nobody and
## nothing near, it scoops up sand.


func _use_or_take() -> void:
	var foe = h.foe
	if h.ring and is_instance_valid(foe) and foe.mode != "dead":
		var to: Vector3 = foe.global_position - h.global_position
		if Vector2(to.x, to.z).length() < 1.75 and absf(to.y) < 0.8:
			h.fight.begin(h.fight.GRAB)
			return
	super()
	if holds == null and h.ring and h.ring.get("sand", false) and is_instance_valid(foe) and h.fight.now.is_empty():
		h.fight.begin(h.fight.SAND)


func _throw() -> void:
	super()
	h.look.spin_last(_flying[-1].node if _flying else null)
