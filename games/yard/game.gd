extends Node3D
## Every practice game extends this. See yard/CONTRACT.md.


## What stands in the game's booklet, and facts for the harness.
func about() -> Dictionary:
	return {
		"title": "",
		"manual": "",  # what this is, what you want, what hurts, as a booklet would tell a child
		"buttons": {},  # only the used ones: {"a": "jump", "b": "swing the sword"}
		"steer": "camera",  # "camera": the stick pushes the body relative to the view; "tank": x turns, y drives
		"skills": [],
		"minutes": 6,
	}


## Lay out a new game from r, the only source of chance here. Every call must give a different place.
func build(_r: RandomNumberGenerator) -> void:
	pass


## What somebody who knows this game would go for right now, best first. Asked ten times a second.
func wants() -> Array:
	return []
