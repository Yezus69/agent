extends RefCounted

const WAYS = [Vector2i.RIGHT, Vector2i.LEFT, Vector2i.DOWN, Vector2i.UP]
var route := []
var target := Vector2i(999,999)
var vein := Vector2i(999,999)
var cost := 0.0

func plan(g):
	var m = g.mine
	var p: Vector2i = g.cell
	var dock := Vector2i(0,m.depths[g.grade])
	var q: Vector2i = m.hearts[g.grade]
	var action := "x"
	var name := "Fire heart %d" % (g.grade + 1)
	if g.returning():
		q = dock
		name = "Hoist the heart"
		if p.y == 0 and (g.last() or g.metal >= g.price()):
			q = m.shop
			name = "Wake the forge" if g.last() else "Smelt the ore"
			if g.heat > 0:
				name = "Hammer the billet"
				action = "b"
		elif p.y == 0:
			q = Vector2i.ZERO
			name = "Lower the lift"
		elif not g.last() and g.metal < g.price():
			if not m.ores.has(vein) or m.zone(vein.y) != g.grade:
				vein = _ore(g)
			q = vein
			name = "Ore for the forge"
	elif p.y == 0:
		q = Vector2i.ZERO
		name = "Lower the lift"
	if g.mode == "lift" or g.jam > 0:
		var coming = g.returning() and (g.last() or g.metal>=g.price())
		var away = coming == (g.dest.y > 0)
		cost = g.S * dock.y * 0.42 * int(away) + (1 if not away else -1) * g.miner.position.distance_to(g.world(g.dest)) * 0.42
		return [{"what":"Hoist the heart" if coming else "Lower the lift", "at":g.miner.position, "verb":"ride", "far":_left, "press":"b" if g.jam > 0 else ""}]
	if (p.x == 0 and q == dock and p.y != dock.y and g.returning()) or p == q and name != "Ore for the forge":
		if p.x == 0:
			cost = g.S * (p.y if p.y>0 else dock.y) * 0.42
			return [{"what":name, "verb":"use","press":"" if g.lift_lock else action,"at":g.world(p),"far":_left}]
		return [{"what":name, "verb":"use","press":action,"at":g.world(p),"radius":0.2}]
	if target != q or route.is_empty() or not route.has(p) or not _clear(g,p):
		target = q
		route = _path(g,p,q)
	if route.size() < 2:
		vein = Vector2i(999,999)
		return [{"what":name,"verb":"seek","at":g.world(q)}]
	var j := route.find(p)
	var next: Vector2i = route[mini(j + 1,route.size()-1)]
	var dir := next - p
	var hit: int = m.hp(next,g.grade)
	var press := ""
	if dir.y > 0:
		press = "y"
	elif dir.y < 0:
		press = "r"
	elif hit > 0:
		press = "b"
	elif not m.holds(next) and (j+2 >= route.size() or route[j+2] != next + Vector2i.DOWN):
		press = "l"
	if g.mode == "move":
		press = ""
	cost = g.S * dock.y * 0.42 if q.x == 0 else 0.0
	for k in range(j+1,route.size()):
		cost += g.S * (1.0 + m.hp(route[k],g.grade) * 0.8)
	if g.mode == "move" and g.dest == next:
		cost -= g.S * g.fraction()
	elif g.mode == "swing" and g.aim == next and hit:
		cost -= g.S * 0.8 * g.fraction()
	if g.mode == "swing" and g.aim == next:
		press = ""
	if g.oil<.2 and p.y>0 and g.torches>0 and not p in m.lamps:
		press="zl"
	if g.fight_near():
		press = "b"
	return [{"what":name,"verb":"dig" if hit else "walk","at":g.world(next),"far":_left,"press":press}]

func _left():
	return cost

func _clear(g,p):
	var j = route.find(p)
	return j + 1 < route.size() and g.mine.hp(route[j+1],g.grade) < 1000

func _ore(g):
	var best = 1e8
	var goal = g.mine.hearts[g.grade]
	for p in g.mine.ores:
		if g.mine.zone(p.y) != g.grade:
			continue
		var weight: float = p.distance_to(g.cell) + abs(p.x) * 0.07
		if g.mine.tile(p) == g.mine.GEM:
			weight -= 1.7
		if weight < best:
			best = weight
			goal = p
	return goal

func _path(g,origin: Vector2i,goal: Vector2i) -> Array:
	var m = g.mine
	var frontier := {0:[origin]}
	var from := {origin:origin}
	var dist := {origin:0}
	var small := 0
	var low := maxi(1,mini(origin.y,goal.y)-3) if origin.y>0 and goal.y>0 else 0
	var high: int = maxi(origin.y,goal.y) + 3
	while not frontier.is_empty():
		while not frontier.has(small):
			small += 1
		var p: Vector2i = frontier[small].pop_back()
		if frontier[small].is_empty():
			frontier.erase(small)
		if p == goal:
			var path := [p]
			while p != origin:
				p = from[p]
				path.push_front(p)
			return path
		for v in WAYS:
			var q: Vector2i = p + v
			if q.y < low or q.y > high:
				continue
			var hits: int = m.hp(q,g.grade)
			if hits >= 1000:
				continue
			var weight = 5 + hits * 4 + int(v.y < 0) * 2
			if m.water.has(q):
				weight += 3
			if v.x and not m.holds(q):
				weight += 2
			if g.metal < g.price() and m.ores.has(q):
				weight -= 6
			if dist[p] + weight >= dist.get(q,100000):
				continue
			from[q] = p
			dist[q] = dist[p] + weight
			var rank: int = dist[q] + 5 * (absi(goal.x-q.x) + absi(goal.y-q.y))
			if not frontier.has(rank):
				frontier[rank] = []
			frontier[rank].append(q)
			small = mini(small,rank)
	return []

