extends RefCounted
## What somebody who knows the game would do next: the danger first, then the dish, one step after the other, then the next cupboard to look into.
## Each answer says what the step is for, where the hands are needed now, which button does it once the thing is before the eyes, and how much
## is still to be done until this part of the work is finished, counted in metres of walking. That sum has to be honest: it may never grow when
## the right thing is done, or whoever goes by it stops in the middle. So where something has to be laid down first, the whole question is asked
## once more as if it lay there already.

const Vessel := preload("res://play/strange_kitchen/vessel.gd")
const SPOILT := 1.0  # butter as brown as this goes into the bin
const UP := Vector3.UP

var g  # game
var bot  # robot
var aim = null  # the thing it has set its mind on
var firsts := {}  # what has been looked up while thinking this one thought
var dones := {}
var ways := {}
var legs := {}  # lengths of ways between things
var spot_down := {}  # where a thing may be put down
var tops := []  # places on the worktops and the table

# how things stand, or how they are thought to stand after the next step
var L = null
var R = null
var lies := {}  # thing -> where it is thought to lie
var me := Vector3.ZERO
var real := true
var quiet := false  # the gas is off
var shut := false  # the fridge is shut


func wants() -> Array:
	firsts.clear()
	dones.clear()
	ways.clear()
	lies.clear()
	L = bot.left
	R = bot.right
	me = bot.global_position
	real = true
	quiet = false
	shut = false
	var w := _now()
	if w.is_empty():
		return []
	var at := _goal(w.at)
	var left: float = w.left - g.house.guide(me, at)
	var press: String = w.press
	if press and Yard.pad[Yard.PAD.find(press)] > 0.5 and not (press == "a" and (bot.arm.left.do == "work" or bot.arm.right.do == "work")):
		press = ""  # it is down already and nothing came of it: let go of it before pressing again
	return [{"what": w.what, "verb": w.verb, "at": at, "far": func() -> float: return left, "press": press, "say": w.say}]


# ---- small words ----------------------------------------------------------------------------------------------------------------------
## say: the line on the screen. more: what is still to be done there, in metres' worth.
func _want(say: String, verb: String, at, press := "", more := 0.0) -> Dictionary:
	var p := _at(at)
	var left := maxf(0.0, _way(p) - 0.7) + more
	var to: Vector3 = p - bot.eye()
	if real and Vector2(to.x, to.z).length() < 1.7 and absf(to.y) < 2.0:
		left += clampf(0.45 * (acos(clampf(to.normalized().dot(bot.aim()), -1.0, 1.0)) - 0.16), 0.0, 0.6)
	else:
		left += 0.6
	return {"what": say, "verb": verb, "at": p, "left": left, "press": press if real else "", "say": say, "whole": false}


## The same step under the name of what it is for, with what comes after it.
func _for(what: String, w: Dictionary, after := 0.0) -> Dictionary:
	if w and not w.whole:
		w.what = what
		w.left += after
	return w


func _at(n) -> Vector3:
	return n if n is Vector3 else lies[n] if lies.has(n) else bot._point(n)


func _in(t) -> bool:
	return t != null and (t == L or t == R)


var _goals := {}


## Where this is for somebody who only knows the told places.
func _goal(p: Vector3) -> Vector3:
	var c := Vector3i(p * 25.0)
	if not _goals.has(c):
		_goals[c] = g.house.fair_goal(p) - p
	return p + _goals[c]


## How far it is on foot from where one stands.
func _way(p: Vector3) -> float:
	var c := Vector3i(p * 25.0)
	if not ways.has(c):
		ways[c] = g.house.way(me, _goal(p))
	return ways[c]


## How far it is from one thing to another, on foot.
func _leg(a, b) -> float:
	var p := _at(a)
	var q := _at(b)
	var kp := Vector3i(p * 5.0)
	var kq := Vector3i(q * 5.0)
	if not legs.has(kp):
		legs[kp] = {}
	if not legs[kp].has(kq):
		legs[kp][kq] = g.house.walk(p, q)
	return legs[kp][kq]


func _hearth() -> Vector3:
	return g.stove.global_transform * Vector3(0.5 * g.stove.wide, 0.9, 0.4)


func first(k: String):
	if not firsts.has(k):
		firsts[k] = g.first(k)
	return firsts[k]


func _side_of(t) -> String:
	return "left" if t == L else "right"


func _key(side: String) -> String:
	return "zl" if side == "left" else "zr"


func _full() -> bool:
	return L != null and R != null


func _has(kind: String) -> String:  # which hand has one of these
	return "right" if R and R.kind == kind else "left" if L and L.kind == kind else ""


# ---- one thing first, then the rest ------------------------------------------------------------------------------------------------------
## Where one will stand when this is done.
func _from(w: Dictionary) -> Vector3:
	var to: Vector3 = me - w.at
	var p: Vector3 = w.at + Vector3(to.x, 0, to.z).limit_length(1.0)
	var room: String = g.house.room_of(w.at + UP * 0.05)
	return Vector3(p.x, g.house.rooms[room].y if room else me.y, p.z)


## First this, and then whatever comes next when it is done. `done` makes it so in thought.
func _then(k: Dictionary, done: Callable) -> Dictionary:
	var was := [me, real, L, R, quiet, shut, aim]
	var there := lies.duplicate()
	var known_ways := ways
	me = _from(k)
	real = false
	ways = {}
	done.call()
	var w := _now()
	me = was[0]
	real = was[1]
	L = was[2]
	R = was[3]
	quiet = was[4]
	shut = was[5]
	if was[1]:
		aim = was[6]
	lies = there
	ways = known_ways
	if w:
		k.what = w.what
		k.left += w.left
	k.whole = true
	return k


## Lay down what this hand holds, then go on with the hand free.
func _down_and(side: String) -> Dictionary:
	var t = L if side == "left" else R
	var k := _down(t)
	var at: Vector3 = k.at
	return _then(k, func() -> void:
		lies[t] = at
		if side == "left":
			L = null
		else:
			R = null)


## The hand whose thing is needed least right now.
func _least() -> String:
	var worth := {"plate": 3, "eggs": 1, "salt": 1, "butter": 1, "bowl": 4, "pan": 5, "spatula": 4, "whisk": 2, "herbs": 2, "wish": 9, "key": 8}
	var l: int = worth.get(L.kind, 0)
	var r: int = worth.get(R.kind, 0)
	if L.holds_food():
		l += 5
	elif _done_with(L.kind):
		l = 0
	if R.holds_food():
		r += 5
	elif _done_with(R.kind):
		r = 0
	return "left" if l < r else "right"


# ---- what hands do ----------------------------------------------------------------------------------------------------------------------
## Get this thing into a hand: free one, open what it lies in, grasp it.
func _get(t, say := "") -> Dictionary:
	if _full():
		return _down_and(_least())
	if not known(t):
		return _search(t)
	if t.home != null and t.home.open < 0.55:
		if t.home.to > 0.5:
			return _want(say if say else "Take the " + t.label, "take", t.home, "", 0.8)
		return _open(t.home, 1.8, say if say else "Open the " + t.home.label)
	var press := ""
	if bot.pick.take == t:
		press = _key(bot.free_hand()) if bot.free_hand() else ""
	elif bot.off(t.middle(), 0.05) < INF:
		press = "l"
	return _want(say if say else "Take the " + t.label, "take", t, press, 0.55 if bot.pick.take != t else 0.4)


## What it costs to get a thing when one stands here, and to come there with it.
func _fetching(t, from, to) -> float:
	if t == null:
		return 0.0
	return maxf(0.0, _leg(from, t) - 0.7) + 1.15 + _leg(t, to) + (1.6 if t.home and t.home.open < 0.55 else 0.0) + (DARK if not known(t) else 0.0)


func _open(c, more: float, say: String) -> Dictionary:
	var press := ""
	if bot.pick.use == c:
		press = "x"
	elif bot.off(c.point(), c.size_of(), 1.5) < INF:
		press = "l"
	return _want(say, "open", c, press, more + (0.2 if bot.pick.use != c else 0.0))


func _press(u, more: float, say: String) -> Dictionary:  # a knob, a button, a door
	if _full():
		return _down_and(_least())
	var press := ""
	if bot.pick.use == u:
		press = "x"
	elif bot.off(u.point(), u.size_of(), 1.5) < INF:
		press = "l"
	return _want(say, "use", u, press, more + (0.2 if bot.pick.use != u else 0.0))


## Put this down, near the stove when one is in the kitchen.
func _down(t) -> Dictionary:
	if t.kind in ["pan", "pot"] and t.kind in g.need:
		var u := _burner(t)
		if u >= 0:
			return _place(t, g.stove.burners[u].place, "Put the %s on the stove" % t.label)
	var p := _free_top(t)
	var press := ""
	var e: Vector3 = bot.eye()
	var side := _side_of(t)
	if real and bot.arm[side].do == "" and p.distance_to(e) < 1.4 and acos(clampf((p - e).normalized().dot(bot.aim()), -1.0, 1.0)) < 0.36:
		press = _key(side)
	return _want("Put the %s down" % t.label, "put", p, press, 0.3)


func _free_top(t) -> Vector3:
	var old: Dictionary = spot_down.get(t, {})
	if old and old.changes == g.changes and old.me.distance_to(me) < 1.2 and old.late > g.ticks:
		return old.at
	if tops.is_empty():
		for p in g.kitchen.tops:
			if not p.use in ["machine", "corner"]:
				for q: Vector3 in [p.at, p.at + Basis(UP, p.yaw).x * 0.145, p.at.lerp(p.back, 0.7)]:
					tops.append(q)
		var mid: Vector3 = g.home.table_at + UP * g.home.table_top
		tops.append(mid)
		for s in g.home.seats:
			if s.kind == "chair" and s.room == g.home.table_room:
				var q: Vector3 = mid.lerp(s.mat.global_position, 0.5)
				tops.append(Vector3(q.x, mid.y, q.z))
	var hearth := _hearth()
	var all := []
	for p: Vector3 in tops:
		all.append([p.distance_to(hearth) + 0.6 * p.distance_to(me), p])
	all.sort()
	var best: Vector3 = tops[-1]
	for q: Array in all:
		var p: Vector3 = q[1]
		var free := true
		for o in lies:
			if Vector2(p.x - lies[o].x, p.z - lies[o].z).length() < 0.05 + 0.42 * (maxf(o.size.x, o.size.z) + maxf(t.size.x, t.size.z)):
				free = false
		if free and bot.room_at(p, t):
			best = p
			break
	if real:
		spot_down[t] = {"at": best, "changes": g.changes, "me": me, "late": g.ticks + 90}
	return best


## What it costs to lay this down when one stands at v, and to come back to it.
func _laying(t, v) -> float:
	var was := [me, real]
	me = _at(v)
	real = false
	var p := _free_top(t)
	me = was[0]
	real = was[1]
	return 1.6 * maxf(0.0, _leg(v, p) - 0.7) + 0.9


func _place(t, p, say: String) -> Dictionary:
	var side := _side_of(t)
	var press := ""
	if real and bot.arm[side].do == "" and bot.pick[side] == p:
		press = _key(side)
	return _want(say, "put", p, press, 0.3)


func _burner(t) -> int:
	var i: int = g.stove.burner_of(t)
	if i >= 0:
		return i
	for k in 4:
		if g.stove.burners[k].place.holds == null or not is_instance_valid(g.stove.burners[k].place.holds):
			return k
	return -1


## Use a tool on something: get the tool, go there, press.
func _use(kind: String, v, verb: String, what: String, more: float, say: String, after := 0.0) -> Dictionary:
	var side := _has(kind)
	if side == "":
		var t = first(kind)
		if t == null:
			return {}
		return _for(what, _fetch(t), _leg(t, v) + more + 0.5 + after)
	var press := ""
	if bot.pick.work == v and bot.pick.tool == side:
		press = "a"
	return _for(what, _want(say, verb, v, press, more), after)


## Several things done to the same vessel one after the other. steps: [tool, verb, how much work, line on the screen]
func _chain(what: String, v, steps: Array, after := 0.0, away := false) -> Dictionary:
	var hold := []
	for t in [L, R]:
		if t:
			hold.append(t)
	var sum := after
	for i in steps.size():
		var s: Array = steps[i]
		if i > 0:
			sum += s[2] + 0.3
		if hold.any(func(q): return q.kind == s[0]):
			continue
		var t = first(s[0])
		if t == null:
			return {}
		if hold.size() > 1:  # one of the two has to go: the one that is not needed any more
			var out = hold[0]
			for h in hold:
				if not steps.slice(i + 1).any(func(q): return q[0] == h.kind):
					out = h
			hold.erase(out)
			sum += _laying(out, v) if i > 0 else 0.0
		if i > 0:
			sum += _fetching(t, v, v) + 0.2
		hold.append(t)
	if away and hold.size() > 1:  # and in the end a hand has to be free
		sum += _laying(hold[1], v)
	var s: Array = steps[0]
	return _use(s[0], v, s[1], what, s[2], s[3], sum)


# ---- finding things ------------------------------------------------------------------------------------------------------------------------
func known(t) -> bool:
	if t.hand != "" or t.home == null:
		return true
	return t.home.looked or t.has_meta("told") or t.dear and g.r_tell(t.kind)


## Look into the next cupboard that might hold it.
func _search(t) -> Dictionary:
	var c = _next_cup(t, me)
	if c == null:
		return _open(t.home, 1.8, "Open the " + t.home.label) if t.home and t.home.open < 0.55 else _want("Take the " + t.label, "take", t, "", 0.5)
	return _open(c, DARK + rest_of_round, "Look for the %s: open the %s" % [t.label, c.label])


const DARK := 10.0  # what fetching a thing will cost whose place is not known yet
var round_ := []  # the cupboards in the order in which one looks into them
var round_for := ""
var rest_of_round := 0.0  # from the first of them on


## The next cupboard of the round. The round is made once for each thing and then kept to.
func _next_cup(t, from: Vector3):
	round_ = round_.filter(func(c): return not c.looked)
	if round_for != t.kind or round_.is_empty():
		round_for = t.kind
		round_ = []
		var left: Array = g.kitchen.cups.filter(func(c): return not c.looked and c.kind != "freezer")
		var at := from
		while left:
			var best = left[0]
			var least := 1e9
			for o in left:
				var d := _flat(o.point(), at) + _unlike(t, o)
				if d < least:
					least = d
					best = o
			round_.append(best)
			left.erase(best)
			at = best.point()
	if round_.is_empty():
		return null
	rest_of_round = 0.9 * round_.size()
	for i in range(1, round_.size()):
		rest_of_round += _leg(round_[i - 1], round_[i])
	return round_[0]


func _flat(p: Vector3, q: Vector3) -> float:
	return Vector2(p.x - q.x, p.z - q.z).length()


func _unlike(t, c) -> float:
	if t.kind in ["butter", "milk", "herbs", "eggs"]:
		return 0.0 if c.kind == "fridge" else 12.0
	if t.kind in ["pan", "pot"]:
		return (0.0 if c.high > 0.22 else 12.0) if c.kind == "drawer" else 12.0 if c.kind == "fridge" else 0.0
	var small: bool = t.size.y < 0.07 and t.kind != "plate" or t.kind in ["whisk", "spatula", "spoon"]
	return (0.0 if c.kind != "fridge" and (c.kind == "drawer") == small else 12.0) + (3.0 if c.kind == "oven" else 0.0)


## Out in the kitchen, at a height one can use it.
func _handy(t) -> bool:
	if _in(t) or lies.has(t):
		return true
	if t.home or t.get_meta("flung", false):
		return false
	var y: float = t.global_position.y - g.house.rooms.kitchen.y
	return y > 0.6 and y < 1.25 and g.house.inside("kitchen", t.global_position)


func _in_store(t) -> bool:
	return g.locked and g.lock in g.uses and g.house.room_of(t.global_position + UP * 0.05) == g.plan.store


## Is this kind no longer needed?
func _done_with(k: String) -> bool:
	if not dones.has(k):
		dones[k] = _is_done(k)
	return dones[k]


func _is_done(k: String) -> bool:
	var bowl = first("bowl")
	var pan = first("pan")
	var plate = first("plate")
	var dished: bool = plate != null and plate.food.dish != "" and plate.food.dish != "toast"
	var poured: bool = pan != null and pan.food.get("egg", 0.0) > 0.0 or dished
	match k:
		"eggs":
			if g.dish == "boiled":
				var pot = first("pot")
				return dished or pot != null and pot.food.eggs >= g.cook.eggs
			return poured or bowl != null and bowl.food.eggs >= g.cook.eggs
		"salt":
			if g.dish == "boiled":
				return dished and plate.food.get("salt", 0)
			return poured or bowl != null and bowl.food.salt > 0
		"flour", "milk": return poured or bowl != null and bowl.food[k]
		"whisk": return poured or bowl != null and bowl.food.beat >= 1.0
		"bowl": return poured
		"butter": return poured or pan != null and pan.food.get("butter", 0.0) > 0.0
		"pan", "spatula", "pot", "spoon": return dished
		"herbs": return dished and plate.food.get("herbs", 0.0) > 0.0
		"honey": return dished and plate.food.get("honey", 0)
		"bread": return plate != null and plate.food.get("toast", 0)
	return false


# ---- the order of things --------------------------------------------------------------------------------------------------------------------
func _now() -> Dictionary:
	if g.won >= 0.0 or not is_instance_valid(bot):
		return {}
	if g.reading:
		return {"what": "read the note", "verb": "read", "at": me, "left": 0.4, "press": "a", "say": "Read it, then press A", "whole": true}
	if not g.read:
		return _for("read the note on the fridge", _press(g.gear.note, 0.8, "Find the kitchen: read the note on the fridge"))
	# gas for nothing, something burning, the fridge left open: that comes first, and then the rest
	if not quiet:
		var knob = null
		var turns := 0.0
		for u: Dictionary in g.stove.burners:
			if u.power > 0 and _no_more(u):
				turns += 0.5 * (4 - u.power) + 0.7
				if knob == null:
					knob = u
		if knob:
			var k := _press(knob.use, turns, "Turn the gas OFF")
			return k if k.whole else _then(k, func() -> void: quiet = true)
	var f = g.kitchen.fridge
	if f.to > 0.5 and not shut and not _wanted_from(f):
		var k := _press(f, 0.6, "Shut the fridge")
		return k if k.whole else _then(k, func() -> void: shut = true)
	if g.wish.state == "on" and not g.stove.burners.any(func(u): return u.power > 0 and not (quiet and _no_more(u))) and not _cooking():
		var w := _wish()
		if w:
			return w
	return _boil() if g.dish == "boiled" else _fry()


func _cooking() -> bool:
	var pan = first("pan")
	return pan != null and pan.food.get("egg", 0.0) > 0.0


func _wanted_from(c) -> bool:
	for t in c.inside:
		if is_instance_valid(t) and t.dear and not _done_with(t.kind):
			return true
	return false


func _no_more(u: Dictionary) -> bool:
	var t = u.place.holds
	if t == null or not is_instance_valid(t):
		return true
	if t.kind == "pan":
		if t.food.get("told", false) or t.food.get("butter", 0.0) > 0.0 and t.food.brown > SPOILT:
			return true
		if t.food.get("egg", 0.0) > 0.0:
			return g.cook.ready(t)
		return t.food.get("butter", 0.0) <= 0.0
	if t.kind == "pot":
		return t.food.water < 0.1 or t.food.eggs == 0 and first("plate") != null and first("plate").food.dish == "boiled"
	return false


## Bring everything out onto the worktop, two things a trip: whatever makes all that is left the shortest comes first.
func _gather() -> Dictionary:
	var out := []
	var dark := []
	var hearth := _hearth()
	for k in g.need:
		if _done_with(k):
			continue
		var t = first(k)
		if k == "eggs" and g.two_ways and t and t.hand == "" and not t.has_meta("had"):  # the nearer of the two
			for e in g.kinds.eggs:
				if e != t and e.food.n >= g.cook.eggs and _to(e, hearth) < _to(t, hearth):
					t = e
		if t == null or _handy(t):
			continue
		if known(t):
			out.append(t)
		else:
			dark.append(t)
	if out.is_empty() and dark.is_empty():
		return {}
	var held := []
	for t in [L, R]:
		if t and t.kind != "key":
			held.append(t)
	var trips := {}  # what each thing costs on a trip of its own, from the stove and back
	var sum := 0.9 * held.size()
	var cold: bool = g.kitchen.fridge.to > 0.5 and not shut
	for t in out:
		trips[t] = _to(t, hearth) + _leg(t, hearth) + _handling(t)
		sum += trips[t]
		cold = cold or t.home == g.kitchen.fridge
	if cold:  # it has to be shut again
		sum += 1.5
	var cup = null
	if dark:
		sum += DARK * (dark.size() - 1)
		cup = _next_cup(dark[0], hearth)
	var later := 0.0  # a search after what comes first
	if dark:
		later = DARK + rest_of_round + (_leg(cup, hearth) if cup else 0.0)
	var now = null
	var what := ""
	var least := 1e9
	if _has("key"):  # the key is in the hand: to the larder with it
		for t in out:
			if _in_store(t):
				now = t
				what = "fetch"
	if now == null and held.size() < 2:
		for t in out:
			var c: float = _to(t, me) + _leg(t, hearth) - trips[t] - (1.0 if t == aim else 0.0)
			if c < least:
				least = c
				now = t
				what = "fetch"
	if held and not _has("key"):
		var c := minf(_leg(me, _free_top(held[0])), _leg(me, hearth)) - 0.9 - (1.0 if aim == held[0] else 0.0)
		if c < least:
			least = c
			now = held[0]
			what = "down"
	if now == null and dark:
		now = dark[0]
		what = "search"
	aim = now
	var name: String = "get everything ready for the " + g.cook.DISHES[g.dish].short
	match what:
		"fetch": return _for(name, _fetch(now), _leg(now, hearth) + 0.9 + sum - trips[now] + later)
		"down": return _down_and(_side_of(now))
	return _for(name, _search(now), sum)


func _handling(t) -> float:
	return (2.9 if t.home and t.home.open < 0.55 else 1.5) + 0.9


## The way to a thing, with the key fetched first where it is locked up.
func _to(t, from: Vector3) -> float:
	if not _in_store(t):
		return _leg(from, t)
	var k = first("key")
	if _has("key") or k == null:
		return _leg(from, g.lock) + _leg(g.lock, t) + 1.4
	return _leg(from, k) + _leg(k, g.lock) + _leg(g.lock, t) + 2.8


func _fetch(t) -> Dictionary:
	if _in_store(t):
		if _has("key"):
			return _for("", _press(g.lock, 0.8, "Unlock the larder"), _leg(g.lock, t) + 0.6)
		var k = first("key")
		if k:
			return _for("", _get(k, "Fetch the larder key: it hangs in the hall"), _leg(k, g.lock) + 1.8 + _leg(g.lock, t))
	return _get(t, "" if t.has_meta("had") or not known(t) else "Fetch the %s: %s" % [t.label, t.get_meta("where", "over there")])


# ---- in the pan ------------------------------------------------------------------------------------------------------------------------------
func _fry() -> Dictionary:
	var plate = first("plate")
	var pan = first("pan")
	var bowl = first("bowl")
	if plate == null or pan == null:
		return {}
	if plate.food.dish != "" and plate.food.dish != "toast":  # it is on the plate: what is missing on it, then carry it
		return _finish(plate)
	if pan.food.get("told", false) or pan.food.get("butter", 0.0) > 0.0 and pan.food.brown > SPOILT:
		return _use("pan", g.gear.bin, "throw", "throw it away", 0.5, "Into the bin with it")
	if pan.food.get("egg", 0.0) > 0.0:
		return _at_the_pan(pan, plate)
	if g.dish == "scramble" and not plate.food.get("toast", 0):
		var w := _toast(plate, false)
		if w:
			return w
	var w := _gather()
	if w:
		return w
	if bowl == null:
		return {}
	if bowl.food.beat < 1.0:
		return _beat(bowl)
	if g.dish == "scramble" and not plate.food.get("toast", 0):
		w = _toast(plate, true)
		if w:
			return w
	if _in(plate):
		return _down_and(_side_of(plate))
	return _pour(pan, bowl)


## All that happens in the bowl.
func _beat(bowl) -> Dictionary:
	if _in(bowl):
		return _down_and(_side_of(bowl))
	var f: Dictionary = bowl.food
	var steps := []
	if f.eggs < g.cook.eggs:
		var n: int = g.cook.eggs - f.eggs
		steps.append(["eggs", "crack", 0.5 * n, "Crack %d eggs into the bowl" % n if n > 1 else "Crack one more egg into the bowl"])
	if g.dish == "pancake":
		if not f.flour:
			steps.append(["flour", "pour", 0.6, "Add the flour"])
		if not f.milk:
			steps.append(["milk", "pour", 0.6, "Add the milk"])
	elif f.salt == 0:
		steps.append(["salt", "salt", 0.6, "Salt the eggs"])
	steps.append(["whisk", "beat", 1.8 * (1.0 - f.beat) + 0.2, "Beat the eggs: hold A"])
	return _chain("mix the batter" if g.dish == "pancake" else "beat the eggs", bowl, steps)


## The pan on the stove, butter into it, the gas on medium, and while it melts the bowl into one hand and the spatula into the other.
func _pour(pan, bowl) -> Dictionary:
	const POUR := "pour the eggs into the foaming butter"
	var i: int = g.stove.burner_of(pan)
	var hob: Vector3 = g.stove.burners[maxi(0, _burner(pan))].place.global_position
	var melt: float = pan.food.get("melt", 0.0)
	var butter: bool = pan.food.get("butter", 0.0) > 0.0
	var slice = first("spatula")
	var needs_slice: bool = slice != null and not _in(slice) and melt < 0.75
	var rest: float = 1.5 * (1.0 - melt) + 1.2 * bowl.food.left + 0.3
	var tools := 0.0  # what still has to come into the hands, and what has to leave them for it
	if not _in(bowl):
		tools += _fetching(bowl, hob, hob)
	if needs_slice:
		tools += _fetching(slice, hob, hob)
	var others := []
	for t in [L, R]:
		if t and not t in [bowl, slice, pan]:
			others.append(t)
	if not butter and _has("butter") == "" and first("butter"):
		others.append(first("butter"))
	if others and not (needs_slice or _in(slice)):  # one hand may keep what it has
		others.pop_front()
	for t in others:
		tools += _laying(t, hob)
	var power: int = g.stove.burners[i].power if i >= 0 else 0
	var gas := 0.5 * posmod(2 - power, 4) + 0.9 if power != 2 else 0.0
	if i < 0:
		var more := (0.0 if butter else 0.9 if _has("butter") else 0.8 + _fetching(first("butter"), hob, hob)) + gas + tools + rest
		if _in(pan):
			return _for(POUR, _place(pan, g.stove.burners[_burner(pan)].place, "Put the pan on the stove"), more)
		return _for(POUR, _get(pan), _leg(pan, hob) + 0.9 + more)
	if not butter:
		return _use("butter", pan, "put", POUR, 0.6, "Put butter into the pan", gas + tools + rest)
	var u: Dictionary = g.stove.burners[i]
	if power != 2:
		return _for(POUR, _press(u.use, gas - 0.6, "Turn the gas to MEDIUM"), tools + rest)
	if not _in(bowl):
		return _for(POUR, _get(bowl, "Take the bowl: the butter is melting"), tools - _fetching(bowl, hob, hob) + _leg(bowl, hob) + 0.2 + rest)
	if needs_slice:
		return _for(POUR, _get(slice, "Take the spatula: the butter is melting"), _leg(slice, hob) + 0.2 + rest)
	if melt < 0.96:
		return _for(POUR, _want("Wait until the butter foams", "wait", pan, "", rest))
	return _use("bowl", pan, "pour", POUR, rest, "It foams: pour the eggs in")


func _at_the_pan(pan, plate) -> Dictionary:
	const COOK := "cook the eggs until they are just right"
	var f: Dictionary = pan.food
	if g.cook.ready(pan):
		const SLIDE := "slide it onto the plate"
		if _in(plate):
			return _down_and(_side_of(plate))
		if not _handy(plate):
			return _for(SLIDE, _fetch(plate), 3.5 + 2.0 * _leg(plate, pan))
		return _use("pan", plate, "slide", SLIDE, 0.6, "Slide it onto the plate")
	if f.egg < 1.0:
		return _use("bowl", pan, "pour", "pour the eggs into the foaming butter", 0.3 + 0.8 * (1.0 - f.egg), "Pour it all in")
	var rest := 0.0
	match g.dish:
		"omelette": rest = 0.9 * maxf(0.0, 0.9 - f.stir) + 2.0 * maxf(0.0, 0.55 - f.set) + 0.8 * (1.0 - f.get("fold", 0.0))
		"pancake": rest = 2.0 * maxf(0.0, 0.5 - f.set) + (0.8 if not f.get("turned", false) else 0.0) + 1.5 * maxf(0.0, 0.5 - f.get("gold", 0.0))
		_: rest = 2.0 * maxf(0.0, 0.72 - f.set)
	var i: int = g.stove.burner_of(pan)
	if i < 0:
		if not _in(pan):
			return _for(COOK, _get(pan), rest + 1.5)
		return _for(COOK, _place(pan, g.stove.burners[_burner(pan)].place, "Back on the stove with the pan"), rest)
	if g.stove.burners[i].power == 0 and f.get("warm", 0.0) < 0.5:
		return _for(COOK, _press(g.stove.burners[i].use, 0.8, "Turn the gas to MEDIUM"), rest)
	var tool := "spatula" if _has("spatula") else "spoon" if _has("spoon") and g.dish != "pancake" else ""
	if tool == "":
		var s = first("spatula")
		if s == null:
			s = first("spoon")
		return _for(COOK, _get(s, "Quick, the spatula!"), rest + 0.5 + _leg(s, pan)) if s else {}
	match g.dish:
		"pancake":
			if not f.get("turned", false):
				if f.set < 0.5:
					return _for(COOK, _want("Wait until it bubbles", "wait", pan, "", rest))
				return _use(tool, pan, "flip", COOK, rest, "Flip it!")
			return _for(COOK, _want("Wait until it is golden", "wait", pan, "", rest))
		"omelette":
			if f.set < 0.55 or f.stir < 0.5 and f.set < 0.98:
				if f.stir >= 0.9:
					return _for(COOK, _want("Wait until it is nearly set", "wait", pan, "", rest))
				return _use(tool, pan, "stir", COOK, rest, "Stir gently: hold A")
			return _use(tool, pan, "fold", COOK, rest, "Fold it now!")
	return _use(tool, pan, "stir", COOK, rest, "Stir until it sets: hold A")


## Bread into the toaster, toast onto the plate.
func _toast(plate, now: bool) -> Dictionary:
	const TOAST := "lay toast on the plate"
	var b = first("bread")
	if b == null or g.gear.slot == null:
		return {}
	if b.food.toast >= 1.0:
		if not now and not _has("bread"):
			return {}
		if _in(plate):
			return _down_and(_side_of(plate))
		if not _handy(plate):
			return _for(TOAST, _fetch(plate), 2.5 + 2.0 * _leg(plate, _hearth()))
		return _use("bread", plate, "lay", TOAST, 0.4, "Lay the toast on the plate")
	if g.gear.slot.holds == b:
		if now:
			return _for(TOAST, _want("Wait for the toast", "wait", g.gear.slot, "", 1.4 * (1.0 - b.food.toast) + 1.8 + _leg(g.gear.slot, plate)))
		return {}
	const SLOT := "put bread into the toaster"
	if _in(b):
		return _for(SLOT, _place(b, g.gear.slot, "Put the bread into the toaster"))
	return _for(SLOT, _fetch(b), _leg(b, g.gear.slot) + 0.9)


## What is missing on the plate, then to the table with it.
func _finish(plate) -> Dictionary:
	if plate.food.get("set", 1.0) > 1.75:
		return _use("plate", g.gear.bin, "throw", "throw it away", 0.5, "Nobody eats charcoal: into the bin")
	var m: Array = g.missing(plate)
	var what: String = "serve the breakfast to " + g.eater.label
	if "bread" in m:
		var w := _toast(plate, true)
		if w:
			return w
	var steps := []
	for k in m:
		if k in ["herbs", "honey", "salt"] and first(k):
			steps.append([k, {"herbs": "sprinkle", "honey": "pour", "salt": "salt"}[k], 0.6, {"herbs": "Sprinkle the herbs on top", "honey": "Pour honey over it", "salt": "Salt the eggs"}[k]])
	if steps:
		if _in(plate) and _full() and _has(steps[0][0]) == "":
			return _down_and(_side_of(plate))
		return _chain(what, plate, steps, _leg(plate, g.seat.mat) + (0.9 if _in(plate) else 2.0), not _in(plate))
	if g.wish.state == "on":
		var w := _wish()
		if w:
			return w
	if not _in(plate):
		return _for(what, _get(plate, "Take the plate"), _leg(plate, g.seat.mat) + 0.9)
	return _for(what, _place(plate, g.seat.mat, "Bring it to %s, gently" % g.eater.label))


# ---- in the pot --------------------------------------------------------------------------------------------------------------------------------
func _boil() -> Dictionary:
	var pot = first("pot")
	var plate = first("plate")
	if pot == null or plate == null:
		return {}
	if plate.food.dish == "boiled":
		return _finish(plate)
	var f: Dictionary = pot.food
	if not plate.food.get("toast", 0) and f.eggs == 0:
		var w := _toast(plate, false)
		if w:
			return w
	var w := _gather()
	if w:
		return w
	if f.water < 1.0 and f.eggs == 0:
		return _use("pot", g.gear.sink, "fill", "fill the pot with water", 1.4 * (1.0 - f.water) + 0.2, "Fill the pot with water: hold A")
	if _in(plate):
		return _down_and(_side_of(plate))
	const BOIL := "boil the eggs"
	var near: bool = _handy(plate) and _at(plate).distance_to(_at(pot)) < 1.5
	var i: int = g.stove.burner_of(pot)
	var hob: Vector3 = g.stove.burners[maxi(0, _burner(pot))].place.global_position
	var spoon = first("spoon")
	var done: float = f.get("cook", 0.0)
	var rest := 2.0 * maxf(0.0, 1.0 - done) + 0.9
	var ladle: float = 0.0 if spoon == null or _in(spoon) else _fetching(spoon, hob, hob) + 0.2
	var power: int = g.stove.burners[i].power if i >= 0 else 0
	var gas := 0.5 * posmod(3 - power, 4) + 0.9 if power != 3 and done < 0.9 else 0.0
	var n: int = maxi(0, g.cook.eggs - f.eggs) if done <= 0.0 else 0
	var eggs := 0.4 * n + (0.0 if n == 0 or _has("eggs") else _fetching(first("eggs"), hob, hob))
	if i < 0:
		if not _in(pot):
			return _for(BOIL, _get(pot), _leg(pot, hob) + 0.9 + eggs + gas + ladle + rest)
		return _for(BOIL, _place(pot, g.stove.burners[_burner(pot)].place, "Put the pot on the stove"), eggs + gas + ladle + rest)
	if n > 0:
		return _use("eggs", pot, "put", BOIL, 0.4 * n, "Put %d eggs into the water" % n if n > 1 else "Put one more egg into the water", gas + ladle + rest)
	if gas > 0.0:
		return _for(BOIL, _press(g.stove.burners[i].use, gas - 0.6, "Turn the gas to HIGH"), ladle + rest)
	if not plate.food.get("toast", 0):
		w = _toast(plate, done < 0.6)
		if w:
			return w
	if ladle > 0.0:
		return _for(BOIL, _get(spoon, "Take the spoon"), _leg(spoon, hob) + 0.2 + rest)
	if done < 1.0:
		return _for(BOIL, _want("Boiling... wait for the eggs", "wait", pot, "", rest))
	if not near:
		return _for(BOIL, _fetch(plate), _leg(plate, hob) + 2.0)
	return _use("spoon", pot, "lift", BOIL, 0.6, "Lift the eggs onto the plate")


# ---- what somebody asked for ----------------------------------------------------------------------------------------------------------------------
func _wish() -> Dictionary:
	var q: Dictionary = g.wish
	var t = q.thing
	if t == null or not is_instance_valid(t):
		return {}
	var to: Vector3 = q.who.point()
	var thing: String = "coffee" if q.kind == "coffee" else t.label
	var what: String = "bring the %s to %s" % [thing, q.who.label]
	if q.kind == "coffee" and (not g.cup_ready(t) or g.gear.brewing > 0.0):
		var m = g.gear.spout
		if m == null:
			return {}
		var bring := 1.15 + _leg(m, to) + 0.9
		if m.holds == t:
			if g.gear.brewing > 0.0:
				return _for(what, _want("Wait for the coffee", "wait", m, "", 0.2 * g.gear.brewing + 0.2), bring)
			return _for(what, _press(g.gear.coffee.get_meta("button"), 0.5, "Press the coffee button"), 1.4 + bring)
		if _in(t):
			return _for(what, _place(t, m, "Put the cup under the spout"), 2.7 + bring)
		return _for(what, _get(t, "%s wants coffee: take a cup" % q.who.label if known(t) else ""), _leg(t, m) + 3.6 + bring)
	if not _in(t):
		return _for(what, _get(t, "%s wants the %s from the %s" % [q.who.label, t.label, q.where] if q.kind != "coffee" else "Take the coffee, gently"), _leg(t, to) + 0.9)
	var press := ""
	if bot.pick.work == q.who and bot.pick.tool == _side_of(t):
		press = "a"
	return _for(what, _want("Bring the %s to %s" % [thing, q.who.label], "give", to, press, 0.3))
