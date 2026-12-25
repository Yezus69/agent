extends "res://kit/place_plan.gd"
## Floor plans of the house: the kit's plan with windows in an even row, and rooms that have none (vault, laser room, cellar).


func _stretch(f: int, c: Vector2i, step: Vector2i, back: Vector2i, n: int, one: int, two: int) -> void:
	var a := Vector3(c.x * cell, f * high, c.y * cell)
	var d := Vector3(step.x, 0, step.y)
	var holes := []
	for l in links:
		if l.floor != f or not (l.a == one and l.b == two or l.a == two and l.b == one):
			continue
		if l.how == "open":
			return
		if l.how == "rail":
			p.railing([a, a + d * n * cell], look.get("rail", look.get("trim")), look.get("rails", "bars"), 1.05)
			return
		if l.how in ["door", "arch"]:
			var x: float = (l.at - a).dot(d)
			if x > 0 and x < n * cell and absf((l.at - a).dot(Vector3(back.x, 0, back.y))) < 0.1:
				holes.append({"at": x + thick / 2, "wide": l.wide, "high": l.high, "arch": l.arch, "frame": l.get("frame", 0.14)})
	var m1 = rooms[one] if one >= 0 else null
	var m2 = rooms[two] if two >= 0 else null
	var out: bool = one < 0 or two < 0
	var in_: Dictionary = m1 if m1 else m2
	var share: float = in_.get("windows_share", look.get("windows", 0.0))
	if out and share > 0.0 and f >= ground:
		var size: Vector2 = in_.get("window", look.get("window", Vector2(1.2, 1.7)))
		var many := int(n * cell / maxf(2.7, size.x + 1.3))
		for i in many:
			var x := (i + 0.5) * n * cell / many + thick / 2
			var luck: float = p.r.randf()
			if luck < share and holes.all(func(h): return absf(h.at - x) > (h.wide + size.x) / 2 + 0.35):
				holes.append({"at": x, "wide": size.x, "high": size.y, "sill": look.get("sill", 0.95), "arch": look.get("bows", false), "glass": look.get("glass"), "frame": 0.12})
				in_.get_or_add("windows", []).append(a + d * (x - thick / 2))
				in_.get_or_add("panes", []).append({"at": a + d * (x - thick / 2) + Vector3(0, look.get("sill", 0.95) + size.y / 2, 0), "out": Vector3(back.x, 0, back.y) * (1.0 if two < 0 else -1.0), "size": size, "floor": f})
	var e := d * (thick / 2 - 0.01)
	var side := {"trim": look.get("trim"), "skirt": look.get("skirt", 0.0)}
	var right = m1 if step.x == 1 else m2
	var left = m2 if step.x == 1 else m1
	side.right = _part(right, "wall") if right else look.get("outside", look.get("wall"))
	side.left = _part(left, "wall") if left else look.get("outside", look.get("wall"))
	p.wall(a - e, a + d * n * cell + e, high, thick, side, holes)
