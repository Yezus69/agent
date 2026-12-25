extends StaticBody3D
## Tiny hit proxy for the Arena Trap Boulder winch so swords, spears, and bow arrows release the boulder.

var owner_boulder: Node3D


func take_hit(_share: float, _from = null, _why := "", _push := 0.0) -> bool:
	if is_instance_valid(owner_boulder) and owner_boulder.state == "ready":
		owner_boulder.release()
		return true
	return false
