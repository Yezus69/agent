extends RefCounted
## For whoever teaches: the places one can stand and the ways between them, and what somebody who knows this game would do next.
## It does what a tidy person does: work on one line of the list with what has been seen, take one thing in each hand, and look around for the rest.

const House := preload("res://play/tidy_up/house.gd")
const UP := Vector3.UP
const WHAT := {"dishes": "dirty dishes into the dishwasher", "toys": "toys into the toy box", "rubbish": "rubbish into the right bins", "washing": "wet washing onto the line", "books": "books back on the shelf", "bed": "make the bed", "sweep": "sweep up the confetti"}
const OP := 5.0  # what one hand's work is worth, in metres

var g
var stale := true
var seeking := false
var detour := 0.0  # metres the way is longer than the crow flies from the next bend on
var tour := []  # what is to be done one after the other: {"do", "node", "item", "at"}
var rest := 0.0  # metres of all of it after the first
var extra := 0.0  # what comes after them and is not known yet
var what := ""
var chore := ""
var charging := false
var aimed := ""  # what the way was last measured for
var known_ := -1
var list_ := {}  # the places by room: [name, where, floor]
var own := 0
var look_at := ""  # the place one goes to have a look around
var order := []  # the places one has not been to, in the order in which one would go and look
var views := {}  # the place in every room from which one sees most of it
var steps_ := []  # metres from each of them to the next
var visited := {}  # places one has been near to
var arena := Vector3.INF  # where to fight


func _init(game) -> void:
	g = game


# ---- places and ways ---------------------------------------------------------------------------------------------------------
func spots() -> void:
	var h = g.house
	var f = g.furn
	var rooms := {}
	for m in h.rooms:
		rooms[m.id] = []
	rooms[-1] = []
	list_ = rooms
	var add := func(room: int, name_: String, p: Vector2, floor_: int, near := 0.5, what_: Node3D = null) -> String:
		if near > 0.0:
			for e in rooms[room]:
				if e[1].distance_to(p) < near:
					return e[0]
		Yard.spot(name_, Vector3(p.x, floor_ * House.HIGH - 0.12, p.y), 0.9)
		rooms[room].append([name_, p, floor_, what_])
		return name_
	for i in h.doors.size():
		var d: Dictionary = h.doors[i]
		if d.b < 0 and not d.garden:
			continue
		Yard.road(add.call(d.a, "door %d a" % i, d.at - d.dir * 0.58, d.floor, 0.0), add.call(d.b, "door %d b" % i, d.at + d.dir * (0.58 if d.b >= 0 else 0.8), d.floor, 0.0), "walk")
	if h.stair:
		var s: Dictionary = h.stair
		var foot = Vector2(s.foot.x, s.foot.z) - s.up * 0.42
		var head = Vector2(s.head.x, s.head.z) + s.up * 0.42
		var hall: Dictionary = h.room("hall")
		var land: Dictionary = h.room("landing")
		add.call(hall.id, "stair foot", foot, 0, 0.0)
		add.call(land.id, "stair head", head, 1, 0.0)
		Yard.road("stair foot", "stair head", "climb")
	for n in g.fixtures:
		if n.kind == "mess":
			continue
		var fl: int = 0 if n.room < 0 else h.rooms[n.room].floor
		var p: Vector2 = f.near(fl, n.stand, 0.8)
		if p != Vector2.INF:
			add.call(n.room, "at %s %d" % [n.kind, n.get_index()], p, fl, 0.0, n)
	if g.bed:
		var fl: int = h.rooms[g.bed.room].floor
		for side in [-1.0, 1.0]:
			var q: Vector3 = g.bed.global_transform * Vector3(side * (g.bed.size.x / 2 + 0.36), 0, 0.45)
			if f.is_free(fl, Vector2(q.x, q.z)):
				add.call(g.bed.room, "beside the bed %d" % side, Vector2(q.x, q.z), fl)
	var n_ := 0
	for t in g.items + g.messes:
		if not t.has_meta("stand") and not "stand" in t:
			continue
		var p: Vector2 = t.get_meta("stand") if t.has_meta("stand") else t.stand
		var fl: int = g.storey(t.position)
		var m: Dictionary = h.room_at(Vector3(p.x, t.position.y, p.y))
		n_ += 1
		t.set_meta("spot", add.call(m.get("id", -1), "thing %d" % n_, p, fl, 0.7, t))
	var o: Vector3 = g.owner_.position
	var by: Vector2 = f.near(0, Vector2(o.x, o.z) - h.front.dir * 0.75, 1.5)
	if by != Vector2.INF:
		add.call(0, "by the owner", by, 0)
	views = {}
	for m in h.rooms:
		var c: Vector2 = f.near(m.floor, m.box.get_center(), 1.5)
		if c != Vector2.INF and m.box.has_point(c):
			views[add.call(m.id, "room %d" % m.id, c, m.floor, 0.9)] = true
	if rooms[-1]:
		views[rooms[-1][0][0]] = true
	Yard.spot("me", g.robot.position, 3.0)
	Yard.spot("turn", Vector3(0, -50, 0), 0.01)
	Yard.spot("end", Vector3(0, -50, 0), 0.01)
	visited = {"me": true, "turn": true, "end": true}
	# straight ways inside each room, and bends where there is none
	for id in rooms:
		var list: Array = rooms[id]
		if list.size() < 2:
			continue
		var group := {}
		for e in list:
			group[e[0]] = e[0]
		var join := func(a: String, b: String) -> void:
			var ga: String = group[a]
			var gb: String = group[b]
			if ga != gb:
				for k in group:
					if group[k] == gb:
						group[k] = ga
		for turn in 2:  # first by doors and stairs, then what is still apart
			for i in list.size():
				for j in range(i + 1, list.size()):
					var gate: bool = list[i][0].begins_with("door") or list[i][0].begins_with("stair") or list[j][0].begins_with("door") or list[j][0].begins_with("stair")
					if (gate if turn == 0 else not gate and group[list[i][0]] != group[list[j][0]]) and f.straight(list[i][2], list[i][1], list[j][1]):
						Yard.road(list[i][0], list[j][0], "walk")
						join.call(list[i][0], list[j][0])
		for i in range(1, list.size()):
			if group[list[i][0]] == group[list[0][0]]:
				continue
			# the nearest one of the first group, then along the map
			var best := -1
			for j in list.size():
				if group[list[j][0]] == group[list[0][0]] and (best < 0 or list[j][1].distance_to(list[i][1]) < list[best][1].distance_to(list[i][1])):
					best = j
			var way := PackedVector3Array()
			var fl: int = list[i][2]
			if not g._walk(fl, list[best][1], list[i][1], way):
				continue
			var last: String = list[best][0]
			for k in way.size() - 1:
				var name_ := "bend %d %d %d" % [id, i, k]
				Yard.spot(name_, way[k], 0.8)
				group[name_] = name_
				Yard.road(last, name_, "walk")
				join.call(last, name_)
				last = name_
			Yard.road(last, list[i][0], "walk")
			join.call(last, list[i][0])


## Things that were carried off by the dog, kicked or dropped get a place of their own, so that one finds the way to them.
func follow() -> void:
	for t in g.items:
		if t.held != "" or t.home or not t.visible or t.by_dog or t.freeze or t.linear_velocity.length() > 0.3 or not t.has_meta("spot"):
			continue
		var p: Vector3 = t.global_position
		var s: Dictionary = Yard.spots[t.get_meta("spot")]
		if Vector2(p.x - s.pos.x, p.z - s.pos.z).length() < 1.0 and absf(p.y - s.pos.y) < 1.5:
			continue
		var m: Dictionary = g.house.room_at(p)
		var fl: int = g.storey(p)
		var at: Vector2 = g.furn.near(fl, Vector2(p.x, p.z), 1.5, m)
		if at == Vector2.INF:
			continue
		var room: int = m.get("id", -1)
		var best := ""
		for e in list_[room]:
			if e[2] == fl and e[1].distance_to(at) < 0.7 and g.furn.straight(fl, e[1], at):
				best = e[0]
				break
		if best == "":
			own += 1
			best = "own %d" % own
			Yard.spot(best, Vector3(at.x, fl * House.HIGH - 0.12, at.y), 1.2)
			visited[best] = true
			var some: Array = list_[room].filter(func(e): return e[2] == fl)
			some.sort_custom(func(a, b): return a[1].distance_to(at) < b[1].distance_to(at))
			var n := 0
			for e in some:
				if g.furn.straight(fl, e[1], at):
					Yard.road(best, e[0], "walk")
					n += 1
					if n > 4:
						break
			if n == 0 and some:
				Yard.road(best, some[0][0], "walk")
			list_[room].append([best, at, fl, null])
		t.set_meta("spot", best)
		stale = true


# ---- what next ------------------------------------------------------------------------------------------------------------------
func seen(n: Node) -> bool:
	return not n.has_meta("entry") or n.get_meta("entry").seen


func place_of(t) -> Node3D:
	match t.kind:
		"dish": return g.dishwasher
		"toy": return g.toybox if g.chores.has("toys") else null
		"paper", "bottle", "scrap": return g.bins[t.kind]
		"book": return g.shelf
		"pillow": return g.bed
		"garment": return g.line
		"keys": return g.owner_ if g.stage in ["home", "gulper"] else null
	return null


func held() -> Array:
	var r = g.robot
	var out := []
	if r.right:
		out.append(r.right)
	if r.left and r.left != r.right:
		out.append(r.left)
	return out


## Called by the game itself, ten times a second, so that every copy of the game thinks the same.
## At the end of every step of the game, when everybody has moved, and always right before the next decision. The way is measured anew as soon as the goal changes:
## the way to the old one says nothing any more.
class Late extends Node:
	var plan

	func _init(p) -> void:
		plan = p
		process_physics_priority = 100

	func _physics_process(_d: float) -> void:
		if plan.g.stage != "end" and (plan.g._tick % 6 == 5 or plan.stale or plan.topic() != plan.aimed):
			plan.think()


## What it is about right now, in the words of wants().
func topic() -> String:
	if charging:
		return "charging station"
	if g.cot and g.cot.awake:
		return "the crying baby"
	for p in g.people:
		if p.patience > 0.0 and p.leg < p.route.size():
			return "let them pass"
	return "Gulper" if g.stage == "gulper" else what if tour else ""


func think() -> void:
	var r = g.robot
	if g.stage == "end":
		tour = []
		return
	var need: float = 13.0 / g.lasts + 0.07 + (0.03 if g.storey(r.global_position) > 0 else 0.0)
	if r.battery < need:
		charging = true
	elif r.battery > 0.96:
		charging = false
	var n := 0
	for t in Yard.things:
		if t.seen:
			n += 1
	if n != known_:
		known_ = n
		if tour and tour[0].do == "find":
			stale = true
	if tour and _over(tour[0]):
		stale = true
	if stale or tour.is_empty():
		_build()
	for f in g.fixtures:  # the mark at what one looks at follows the thing itself, whatever the plan is
		if f.aimer:
			f.aimer.global_position = f.point() - UP * 0.15
	if "_spreads" in Yard:  # the yard remembers ways for a second; ours change with every step
		Yard._spreads.clear()
	var w := wants()
	aimed = topic()
	if w.is_empty():
		_where(r.global_position)
	else:
		var goal: Vector3 = w[0].at if w[0].at is Vector3 else w[0].at.global_position
		var at := Vector2(goal.x, goal.z)
		if charging:
			at = g.dock.stand
		elif tour and w[0].what == what:  # else something comes between: somebody wants to pass, the baby, Gulper
			at = _stand(tour[0])
		_where(r.global_position, goal, at)


## Three places go along with the robot: "me", "turn", the next bend of the way, and "end", the goal.
## With a free way straight to the goal there are no roads, so that one simply walks there.
func _where(p: Vector3, goal := Vector3.INF, stand := Vector2.INF) -> void:
	var me: Dictionary = Yard.spots["me"]
	me.pos = p - UP * 0.6
	me.roads = []
	Yard.spots["end"].pos = goal if goal != Vector3.INF else Vector3(0, -50, 0)
	detour = 0.0
	var q := Vector2(p.x, p.z)
	var fl: int = g.storey(p)
	var room: int = g.house.room_at(p).get("id", -1)
	for e in list_[room]:  # one has been there when one has seen what stands there
		if not visited.has(e[0]):
			var d: float = e[1].distance_to(q)
			if d < (0.8 if e[3] else 1.7) or d < 5.0 and e[3] and seen(e[3]):
				visited[e[0]] = true
	if goal == Vector3.INF:
		return
	var to: int = g.storey(goal)
	var st: Dictionary = g.house.stair
	if st:
		var foot: Vector3 = Yard.spots["stair foot"].pos
		var head: Vector3 = Yard.spots["stair head"].pos
		var on: bool = p.y > 0.25 and p.y < House.HIGH - 0.25 and st.rect.grow(0.25).has_point(q)
		var up: bool = to == 1
		if on or fl != to:
			var first := foot if up else head  # where the stairs begin for whoever goes there
			var then := head if up else foot
			var after: float = g.long(then, Vector3(stand.x, to * House.HIGH, stand.y)) + stand.distance_to(Vector2(goal.x, goal.z))
			if on or Vector2(first.x - p.x, first.z - p.z).length() < 0.45:
				_lead(p, then, after, goal, "climb")
				return
			_along(p, q, fl, Vector2(first.x, first.z), Yard._gap(foot, head) + after, goal)
			return
	var end := Vector2(goal.x, goal.z)
	var far := q.distance_to(end)
	if far < 0.95 and absf(goal.y - p.y) < 1.6 and g.house.room_at(goal).get("id", -1) == room and g.robot._clear(goal):
		return
	var reach := stand.distance_to(end)
	if g.furn.straight(fl, q, stand, 0.17):
		if q.distance_to(stand) > 0.4 and far > reach + 0.08:  # to where one stands to do it
			_lead(p, Vector3(stand.x, fl * House.HIGH, stand.y), reach, goal, "walk")
		return
	_along(p, q, fl, stand, stand.distance_to(Vector2(goal.x, goal.z)), goal)


## The next bend of the shortest way over the free floor, and how far it is from there.
func _along(p: Vector3, q: Vector2, fl: int, stand: Vector2, more: float, goal: Vector3) -> void:
	var w: PackedVector2Array = g.furn.walk(fl, q, stand)
	var n := w.size()
	if n < 2:
		if fl != g.storey(goal):
			_lead(p, Vector3(stand.x, p.y, stand.y), more, goal, "walk")
		return
	var a := 1
	var b := n - 1
	while a < b:  # the farthest point in sight
		var m := (a + b + 1) / 2
		if g.furn.straight(fl, q, w[m], 0.17):
			a = m
		else:
			b = m - 1
	for i in range(a, n - 1):
		more += w[i].distance_to(w[i + 1])
	_lead(p, Vector3(w[a].x, fl * House.HIGH, w[a].y), more, goal, "walk")


func _lead(p: Vector3, at: Vector3, more: float, goal: Vector3, how: String) -> void:
	var turn: Dictionary = Yard.spots["turn"]
	turn.pos = at
	turn.roads = [{"to": "end", "how": how, "open": Callable()}]
	Yard.spots["me"].roads = [{"to": "turn", "how": how, "open": Callable()}]
	detour = more - Yard._gap(at, goal)


## Where one stands to do it.
func _stand(s: Dictionary) -> Vector2:
	if s.has("at"):
		return Vector2(s.at.x, s.at.z)
	var n: Node3D = s.node
	if "stand" in n:
		return n.stand
	if n.has_meta("spot"):
		var p: Vector3 = Yard.spots[n.get_meta("spot")].pos
		return Vector2(p.x, p.z)
	return Vector2(n.global_position.x, n.global_position.z)


func _over(s: Dictionary) -> bool:
	match s.do:
		"take": return s.item.held != "" or s.item.home or s.item.by_dog
		"put": return s.item.home or s.item.held == ""
		"down": return s.item.held == ""
		"sweep": return s.node.left <= 0
		"find": return visited.has(s.spot)
	return false


## All places one has not looked at yet, one after the other: room by room, first its middle, then whatever stands there.
## The order stays, so that the way still to go only ever gets shorter.
func _order(p: Vector3) -> void:
	order = []
	steps_ = []
	var open := {}
	for id in list_:
		var some: Array = list_[id].filter(func(e): return not visited.has(e[0]) and (views.has(e[0]) or e[3] != null))
		if some:
			open[id] = some
	var a := p
	var room: int = g.house.room_at(p).get("id", -1)
	while open:
		var id := -9
		var least := 1e9
		for k in open:
			var c: float = open[k].map(func(e): return _far(a, Yard.spots[e[0]].pos)).min() + (0.0 if k == room else 3.0) + (4.0 if k < 0 else 0.0)
			if c < least:
				least = c
				id = k
		var some: Array = open[id]
		open.erase(id)
		room = id
		while some:
			var best = some[0]
			var near := 1e9
			for e in some:
				var c: float = _far(a, Yard.spots[e[0]].pos) - (9.0 if views.has(e[0]) else 0.0)
				if c < near:
					near = c
					best = e
			some.erase(best)
			var q: Vector3 = Yard.spots[best[0]].pos
			if order:
				steps_.append(g.long(a, q) + 0.3 + (q.distance_to(_point(best[3])) if best[3] else 1.1))
			order.append(best[0])
			a = q
	if order:
		steps_.append(0.0)


## The next place to look around: "" when there is none left.
func _unvisited() -> String:
	var i := 0
	while i < order.size():
		if visited.has(order[i]):
			if i > 0 and i < order.size() - 1:
				steps_[i - 1] += steps_[i]
			order.remove_at(i)
			steps_.remove_at(i)
		else:
			i += 1
	look_at = order[0] if order else ""
	return look_at


## Metres of looking around that are left after the next place.
func _search_left() -> float:
	var all := 25.0 if order else 0.0  # and if it was nowhere, once more to the right room
	for m in steps_:
		all += m
	return all


## Nobody has shown it yet: go and have a look at the next place one has not been to.
func _seek(thing: Node3D) -> Dictionary:
	if _unvisited() == "":  # one has been everywhere
		return {"do": "find", "node": thing, "spot": "", "look": null}
	var there = null
	for id in list_:
		for e in list_[id]:
			if e[0] == look_at:
				there = e[3]
	return {"do": "find", "node": thing, "spot": look_at, "at": Yard.spots[look_at].pos, "look": there}


func _point(n: Node3D) -> Vector3:
	return n.point() if n.has_method("point") else n.global_position


func _far(a: Vector3, b: Vector3) -> float:
	return a.distance_to(b) + 5.0 * absf(a.y - b.y)


func _nearest(from: Vector3, some: Array):
	var best = null
	for n in some:
		if best == null or _far(from, n.global_position) < _far(from, best.global_position):
			best = n
	return best


func _build() -> void:
	stale = false
	tour = []
	rest = 0.0
	extra = 0.0
	var r = g.robot
	var stops := []
	match g.stage:
		"list":
			if chore == "" or not g.chores.has(chore) or g.chores[chore].ready or (chore == "washing" and g.washer.left > 0.0) or _nothing_known(chore):
				chore = _choose()
			if chore == "":
				return
			what = WHAT[chore]
			stops = _work(chore)
		"owner":
			what = "ask the owner at the front door"
			stops = [{"do": "use", "node": g.owner_}]
		"search":
			what = "search cupboards for the keys"
			stops = _search()
		"gulper":
			what = "Gulper"
			return
		"home":
			what = "bring the keys to the owner"
			if not g._has("keys"):
				if held().size() == 2 or held().size() == 1 and held()[0].heavy:
					stops.append({"do": "down", "node": held()[0], "item": held()[0]})
				stops.append({"do": "take", "node": g.keys, "item": g.keys})
			stops.append({"do": "put", "node": g.owner_, "item": g.keys})
	if stops.any(func(s): return s.do == "find" or s.get("hidden", false)):
		var now_: Vector3 = r.global_position
		var was := 1e9
		if _unvisited():
			was = g.long(now_, Yard.spots[look_at].pos) + _search_left()
		if order.is_empty() or not seeking and stops[0].get("hidden", false):  # begin where one is now, if that is shorter
			var old := [order, steps_]
			_order(now_)
			if order and old[0] and g.long(now_, Yard.spots[order[0]].pos) + _search_left() > was:
				order = old[0]
				steps_ = old[1]
	seeking = stops.size() > 0 and stops[0].get("hidden", false)
	if stops and stops[0].get("hidden", false):
		if stops[0].do == "find":
			stops[0] = _seek(stops[0].node)
		else:
			stops.push_front(_seek(stops[0].node))
	# how much of it is still to come. What nobody has seen yet is worth all the places one has not looked at
	var p: Vector3 = r.global_position
	var lost := false
	for i in stops.size():
		var s: Dictionary = stops[i]
		var hid: bool = s.do == "find" or s.get("hidden", false)
		if i > 0:
			rest += OP
		if hid and not lost:
			lost = true
			rest += _search_left() + (0.0 if s.do == "find" else 14.0 if s.do in ["take", "put"] else 5.0)
			if i > 0:
				rest += _way_to_look(p, s) + OP * float(s.do != "find")
		elif not lost:
			if i > 0:
				rest += g.long(p, _pos(s)) + _reach(s)
			p = _pos(s)
		elif i > 0:
			rest += 14.0 if s.do in ["take", "put"] else 5.0
	for i in range(1, stops.size()):
		match stops[i].do:
			"sweep": rest += 2.0 * stops[i].node.left
			"wait": rest += stops[i].node.left
	rest += 40.0 * _unseen() + extra
	tour = stops


## From where one stands to the thing itself.
func _reach(s: Dictionary) -> float:
	var q := _pos(s)
	return q.distance_to(_point(s.node)) if not s.has("at") else 0.0


## Metres to the next place one would look at.
func _way_to_look(p: Vector3, s: Dictionary) -> float:
	if _unvisited() == "":
		return g.long(p, _pos(s))
	var q: Vector3 = Yard.spots[look_at].pos
	var there = _seek(s.node).look
	return g.long(p, q) + (q.distance_to(_point(there)) if there else 1.1)


func _pos(s: Dictionary) -> Vector3:
	if s.has("at"):
		return s.at
	var n: Node3D = s.node
	if "stand" in n:
		return Vector3(n.stand.x, n.global_position.y, n.stand.y)
	if n.has_meta("spot"):  # from where one reaches it, on its side of the wall
		var p: Vector3 = Yard.spots[n.get_meta("spot")].pos
		if Vector2(p.x - n.global_position.x, p.z - n.global_position.z).length() < 1.5 and absf(p.y - n.global_position.y) < 1.6:
			return Vector3(p.x, p.y + 0.12, p.z)
	return n.global_position


func _unseen() -> int:
	if g.stage != "list" or chore == "":
		return 0
	return g.items.filter(func(t): return t.chore == chore and not t.home and t.held == "" and t.visible and not seen(t)).size()


func _nothing_known(c: String) -> bool:
	if c in ["washing", "sweep"] or held().any(func(t): return t.chore == c):
		return false
	var open: Array = g.items.filter(func(t): return t.chore == c and not t.home and t.held == "" and t.visible)
	return open.size() > 0 and not open.any(func(t): return seen(t))


func _choose() -> String:
	var p: Vector3 = g.robot.global_position
	var best := ""
	var least := 1e9
	for c in g.chores:
		if g.chores[c].ready:
			continue
		var cost := 0.0
		var mine: Array = g.items.filter(func(t): return t.chore == c and not t.home and t.visible and t.kind != "basket")
		if held().any(func(t): return t.chore == c and t.kind != "basket"):
			cost -= 50.0
		var some := mine.filter(func(t): return seen(t))
		if c == "washing":
			cost += 60.0 if g.washer.left > 0.0 else 12.0 + _far(p, g.washer.global_position)
		elif c == "sweep":
			cost += 25.0
		elif some:
			cost += _far(p, _nearest(p, some).global_position)
		elif mine:
			cost += 22.0
		if cost < least:
			least = cost
			best = c
	return best


func _work(c: String) -> Array:
	var stops := []
	var r = g.robot
	var carry := []
	for t in held():
		if t.kind == "broom" and c == "sweep" or t.kind == "basket" and c == "washing" and g._once.has("washing in basket") and not g._once.has("basket out"):
			continue
		if t.kind not in ["basket", "broom"] and t.chore and g.chores.has(t.chore) and place_of(t):
			carry.append(t)
		else:
			stops.append({"do": "down", "node": t, "item": t})
	match c:
		"washing":
			_washing(stops, carry)
		"sweep":
			_sweeping(stops, carry)
		_:
			_fetch(c, stops, carry)
	return stops


func _deliver(stops: Array, carry: Array) -> void:
	var opened := []
	if carry.size() == 2 and place_of(carry[0]) != place_of(carry[1]):  # the shorter way of the two
		var from: Vector3 = _pos(stops[-1]) if stops else g.robot.global_position
		var a := _pos({"node": place_of(carry[0])})
		var b := _pos({"node": place_of(carry[1])})
		if g.long(from, b) + g.long(b, a) < g.long(from, a) + g.long(a, b) - 0.01:
			carry = [carry[1], carry[0]]
	for t in carry:
		var n := place_of(t)
		if n in [g.dishwasher, g.toybox] and not n.open and n not in opened:
			opened.append(n)
			extra += 8.0  # its open door may lie in the way
			stops.append({"do": "use", "node": n, "hidden": not seen(n)})
		stops.append({"do": "put", "node": n, "item": t, "hidden": not seen(n)})


func _fetch(c: String, stops: Array, carry: Array) -> void:
	var open: Array = g.items.filter(func(t): return t.chore == c and not t.home and t.held == "" and not t.by_dog and t.visible)
	var some := open.filter(func(t): return seen(t))
	var at: Vector3 = g.robot.global_position
	var trips := 0
	while (some or carry) and trips < 4:
		while carry.size() < 2 and some:
			var t = _nearest(at, some)
			if carry.size() == 1 and seen(place_of(carry[0])) and g.long(at, _pos({"node": place_of(carry[0])})) + (1.5 if carry[0].held == "" else 2.5) < g.long(at, _pos({"node": t})):
				break  # its place is nearer than the next thing
			some.erase(t)
			carry.append(t)
			stops.append({"do": "take", "node": t, "item": t})
			at = t.global_position
		_deliver(stops, carry)
		at = place_of(carry[-1]).global_position
		carry = []
		trips += 1
	var lost := open.filter(func(t): return not seen(t))
	if lost:
		stops.append({"do": "find", "node": _nearest(at, lost), "hidden": true})
	if trips <= 3:
		if g.items.any(func(t): return t.chore == c and t.by_dog):
			if stops.is_empty():
				stops.append({"do": "wait", "node": g.dog})
			else:
				extra += 30.0
			extra += 40.0  # wherever it leaves it: fetch it from there
		match c:
			"dishes":
				if g.dishwasher.open or trips:
					stops.append({"do": "use", "node": g.dishwasher, "hidden": not seen(g.dishwasher)})
				stops.append({"do": "use", "node": g.dishwasher, "hidden": not seen(g.dishwasher)})
			"toys":
				if g.toybox.open or trips:
					stops.append({"do": "use", "node": g.toybox, "hidden": not seen(g.toybox)})
				elif not g.chores.toys.ready:  # it was shut too early
					stops.append({"do": "use", "node": g.toybox})
			"bed":
				for i in 2:
					if not g.bed.pulled[i]:
						stops.append({"do": "use", "node": g.bed, "hidden": not seen(g.bed)})


func _washing(stops: Array, carry: Array) -> void:
	var o: Dictionary = g._once
	if not o.has("washing in basket"):
		_deliver(stops, carry)
		if g.washer.left > 0.0:
			stops.append({"do": "wait", "node": g.washer, "hidden": not seen(g.washer)})
		stops.append({"do": "use", "node": g.washer, "hidden": not seen(g.washer)})
	var l: Vector3 = g.line.global_position
	var by: Vector3 = l + g.line.global_basis * Vector3(1.15, 0, -0.75)
	if not o.has("basket out"):
		if g.basket.held == "":
			for t in carry:
				if o.has("washing in basket"):
					stops.append({"do": "down", "node": t, "item": t})
			stops.append({"do": "take", "node": g.basket, "item": g.basket})
		stops.append({"do": "down", "node": g.basket, "item": g.basket, "at": by})
	var wet: Array = g.items.filter(func(t): return t.kind == "garment" and not t.home and t.held == "")
	var more := carry.filter(func(t): return t.kind == "garment")
	if o.has("basket out"):
		_deliver(stops, carry.filter(func(t): return t.kind != "garment"))
	while wet or more:
		while more.size() < 2 and wet:
			var t = wet.pop_front()
			more.append(t)
			stops.append({"do": "take", "node": g.basket if not t.visible else t, "item": t})
		for t in more:
			stops.append({"do": "put", "node": g.line, "item": t})
		more = []


func _sweeping(stops: Array, carry: Array) -> void:
	if carry:
		_deliver(stops, carry)
	if g.broom.held == "":
		if g.broom.visible:
			stops.append({"do": "take", "node": g.broom, "item": g.broom})
		else:
			var shut: Array = g.closets.filter(func(c): return c.size.y > 1.5 and not c.searched)
			var known := shut.filter(func(c): return seen(c))
			var p: Vector3 = g.robot.global_position
			while known:
				var c = _nearest(p, known)
				known.erase(c)
				if c.open:
					stops.append({"do": "use", "node": c})
				stops.append({"do": "use", "node": c})
				p = c.global_position
			var dark := shut.filter(func(c): return not seen(c))
			if dark:
				stops.append({"do": "find", "node": _nearest(p, dark), "hidden": true})
			extra += OP + 1.0  # and then take it
	var at: Vector3 = g.robot.global_position
	var heaps: Array = g.messes.filter(func(m): return m.left > 0)
	var some := heaps.filter(func(m): return seen(m))
	while some:
		var m = _nearest(at, some)
		some.erase(m)
		stops.append({"do": "sweep", "node": m})
		at = m.global_position
	var lost := heaps.filter(func(m): return not seen(m))
	if lost:
		stops.append({"do": "find", "node": _nearest(at, lost), "hidden": true})


func _search() -> Array:
	var stops := []
	var k = g.keys
	var hands := held()
	if hands.size() == 2 or hands.size() == 1 and hands[0].heavy:
		stops.append({"do": "down", "node": hands[0], "item": hands[0]})
	if k.visible:
		if k.held == "":
			stops.append({"do": "take", "node": k, "item": k})
		return stops
	var at: Vector3 = g.robot.global_position
	var open: Array = g.closets.filter(func(c): return not c.searched)
	for turn in 2:
		var some := open.filter(func(c): return (g.house.rooms[c.room].use in g.hint) == (turn == 0))
		while some:
			var c = _nearest(at, some)
			some.erase(c)
			if c.open:
				stops.append({"do": "use", "node": c})
			stops.append({"do": "use", "node": c})
			at = c.global_position
	extra = OP + 1.5  # and then take them
	return stops


# ---- in the words of the yard -----------------------------------------------------------------------------------------------------
func wants() -> Array:
	var r = g.robot
	if r == null or g.stage == "end":
		return []
	if charging:
		return [{"what": "charging station", "verb": "go", "at": g.dock, "radius": 0.4, "far": func(): return r.global_position.distance_to(g.dock.global_position) + detour + 9.0 * (1.0 - r.battery) + rest + OP}]
	if g.cot and g.cot.awake:
		var c = g.cot
		return [{"what": "the crying baby", "verb": "rock", "at": c.aimer, "radius": 1.0, "press": "x" if r.handle == c else "", "far": func(): return r.global_position.distance_to(c.aimer.global_position) + detour + OP * (3 - c.rocks if c.awake else 0) + rest + OP}]
	for p in g.people:
		if p.patience > 0.0 and p.leg < p.route.size():  # let them pass
			return [{"what": "let them pass", "verb": "make way", "at": p, "radius": 1.0, "far": func(): return 5.0 * maxf(0.0, 1.15 - _beside(p, r.global_position)) + rest + OP}]
	if g.stage == "gulper":
		return [_fight()]
	if tour.is_empty():
		return []
	var s: Dictionary = tour[0]
	var n: Node3D = s.node
	var more := rest + OP
	var w := {"what": what, "verb": {"take": "take", "put": "put", "use": "use", "down": "put down", "sweep": "sweep", "find": "look for", "wait": "wait"}[s.do], "radius": 0.8}
	w.at = n.aimer if "aimer" in n and n.aimer else n
	match s.do:
		"find":
			if s.get("look"):
				w.at = _point(s.look)
			elif s.has("at"):
				w.at = s.at + UP * 1.1
		"take":
			var t = s.item
			if r.grab == n and r.going.right.is_empty() and r.going.left.is_empty():
				w.press = "zr" if r.right == null else "zl"
		"put":
			if r.place == n:
				w.press = "zr" if r.right == s.item else "zl"
		"use":
			if r.handle == n:
				w.press = "x"
		"down":
			if not s.has("at"):
				w.at = r.global_position + r.forward() * 0.75
				if r.down_at != Vector3.INF:
					w.press = "zr" if r.right == s.item else "zl"
				w.far = func(): return more + 2.0 * maxf(0.0, r.tilt + 0.85)
				return [w]
			w.at = s.at
			if Vector2(r.global_position.x - s.at.x, r.global_position.z - s.at.z).length() < 0.55:
				w.press = "zr"
		"sweep":
			var tip: Vector3 = r.global_position + r.forward() * 0.75
			if Vector2(n.global_position.x - tip.x, n.global_position.z - tip.z).length() < 0.7:
				w.press = "b"
			more += 2.0 * n.left
		"wait":
			more += n.left
	var goal: Vector3 = w.at if w.at is Vector3 else w.at.global_position
	w.far = func(): return r.global_position.distance_to(goal) + detour + more
	return [w]


## How far p is from the way somebody wants to go.
func _beside(who, p: Vector3) -> float:
	var a := Vector2(who.global_position.x, who.global_position.z)
	var q := Vector2(p.x, p.z)
	var best := 9.0
	for i in range(who.leg, mini(who.leg + 3, who.route.size())):
		var b := Vector2(who.route[i].x, who.route[i].z)
		best = minf(best, q.distance_to(Geometry2D.get_closest_point_to_segment(q, a, b)))
		a = b
	return best


## Free floor on nearly all sides: here one can step aside.
func _roomy(p: Vector3) -> int:
	var n := 0
	for i in 8:
		n += int(g.free_floor(p + Vector3(0.9, 0, 0).rotated(UP, i * PI / 4)))
	return n


## The nearest place on the ground floor with room enough for the fight.
func _arena() -> Vector3:
	var best := Vector3.INF
	var least := 1e9
	for id in views:
		var p: Vector3 = Yard.spots[id].pos
		if p.y > 1.0:
			continue
		var cost: float = g.long(g.robot.global_position, p) + 6.0 * (8 - _roomy(p + UP * 0.12))
		if cost < least:
			least = cost
			best = p + UP * 0.12
	return best


func _fight() -> Dictionary:
	var r = g.robot
	var u = g.gulper
	var p: Vector3 = r.global_position
	var w := {"what": "Gulper", "verb": "fight", "at": u, "radius": 1.0}
	if arena == Vector3.INF:
		arena = _arena()
	if u.mood in ["hunt", "roam", "wait"] and arena != Vector3.INF and (g.storey(p) > 0 or p.distance_to(arena) > 0.9 and _roomy(p) < 6):  # lead it to where there is room
		w.at = arena
		w.verb = "lure"
		w.far = func() -> float: return 9.0 * u.hp + 4.5 + r.global_position.distance_to(arena) + detour
		return w
	w.far = func() -> float:
		var to: Vector3 = r.global_position - u.global_position
		var d := Vector2(to.x, to.z).length()
		match u.mood:
			"dizzy":
				return 9.0 * (u.hp - 1) + d + 2.0
			"wind", "charge":  # out of its line
				var side: float = absf(Vector2(to.x, to.z).cross(Vector2(u.aim.x, u.aim.z))) if u.mood == "charge" else 0.9
				return 9.0 * u.hp + 3.0 * maxf(0.0, 1.0 - side / 0.9) + (0.5 * maxf(0.0, 2.2 - d) if u.mood == "wind" else 0.0)
			"suck":
				return 9.0 * u.hp + maxf(0.0, 2.5 - d)
		return 9.0 * u.hp + clampf(d - 3.0, 0.0, 4.0)
	if u.mood == "dizzy" and r.handle == u:
		w.press = "x"
	return w
