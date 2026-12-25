extends "res://yard/game.gd"

const District := preload("res://play/find_it/district.gd")
const Post := preload("res://play/find_it/post.gd")
const L := preload("res://play/find_it/lines.gd")
const Hero := preload("res://kit/hero.gd")
const Cam := preload("res://kit/cam.gd")
const Foe := preload("res://kit/foe.gd")
const Look := preload("res://kit/look.gd")
const Ticket := preload("res://play/find_it/ticket.gd")
const UP := Vector3.UP
const JOBS := ["trail", "chest", "runner", "shelf", "claim", "step", "echo", "drawer", "lock", "hand", "roam", "freight"]
const VERBS := ["Find", "Locate", "Bring back", "Fetch", "Seek", "Track down", "Collect", "Recover"]

var rng: RandomNumberGenerator
var trip := []
var index := -1
var world: Node3D
var map: District
var hero: Hero
var cam: Cam
var target: Post
var door: Post
var clerk: Post
var stands := []
var claimed := false
var informed := false
var order := ""
var clock := 0.0
var elapsed := 0.0
var depart := 0.0
var route := {}
var tag := 0
var style := []
var job := ""
var dest := 0
var exit_id := 0
var agent_at := 0
var ticket: Ticket
var message := ""
var linger := 0.0
var lead := ""
var mark := ""
var satchel: Node3D
var smoke := false
var smoke_at := Vector3.ZERO
var plume := 0.0
var box: RigidBody3D
var freight := []
var cargo := []
var signpost := ""
var call_in := 0.0
var seen_fork := false
var returned := false
var visited := false
var remembered := false
var hint := ""
var station := ""
var lives := 3


func about() -> Dictionary:
	return {"title": "Bellpost • The Vanishing Line",
		"manual": "Fill your stamp book before the line vanishes. Each stop has a new courier and a lost thing to return. Read the ticket and match its colored seal on a stand or case. Signs name the next area. Ask the attendant by the gold ! for help. Follow gold crumbs, smoke or bell rings. Push freight with X, tag a moving pet or jump for high shelves. Run onto a pad when asked. X opens a case, talks, takes or posts the find at the red envelope door. The left stick moves and the right stick looks. A jumps, B swats, R rolls. Avoid ink imps. A wrong guess costs time. Ink bites drain hearts. Falling or losing all hearts costs a life. Each stop has a fresh departure clock.",
		"buttons":{"a": "jump", "x": "ask, open, take or post", "b": "swat", "r": "roll"}, "steer": "camera", "skills":[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "minutes": 9}


func shuffled(n: int) -> Array:
	var pool := range(n)
	var result := []
	while pool:
		result.append(pool.pop_at(rng.randi()%pool.size()))
	return result


func build(r: RandomNumberGenerator):
	rng = r
	var stops := shuffled(L.STOPS.size())
	var jobs := shuffled(L.LOST.size())
	var cast := shuffled(L.CREW.size())
	var art := shuffled(L.THEMES.size())
	var deck := shuffled(JOBS.size())
	var head: int = deck.find([0, 1, 2, 5, 6][stops[0]%5])
	var first: int = deck[head]
	deck[head] = deck[0]
	deck[0] = first
	for i in 12+roundi(6*Yard.hard):
		if i == art.size(): art += shuffled(L.THEMES.size())
		if i == cast.size(): cast += shuffled(L.CREW.size())
		if i == deck.size(): deck += shuffled(JOBS.size())
		trip.append({"place": stops[i], "item": jobs[i], "body": cast[i], "look": art[i], "job": JOBS[deck[i]], "seed": rng.randi(), "eyes": i%5 == head%5})
	lives = 4-roundi(Yard.hard*2)
	if not Lib.dark:
		ticket = Ticket.new()
		add_child(ticket)
	next_stop()


func next_stop():
	if world:
		freight = freight.filter(func(v): return v[0] in cargo)
		Yard.things.clear()
		Yard.spots.clear()
		Yard.here = ""
		world.free()
	index += 1
	route = trip[index]
	job = route.job
	rng = RandomNumberGenerator.new()
	rng.seed = route.seed
	claimed = false
	informed = false
	stands.clear()
	satchel = null
	plume = 0.0
	clerk = null
	box = null
	seen_fork = false
	visited = false
	remembered = false
	linger = 0
	call_in = 0.7
	depart = 0
	elapsed = 0
	message = ""
	hint = ""
	world = Node3D.new()
	add_child(world)
	map = District.new()
	world.add_child(map)
	map.layout(rng, route.place)
	style = L.THEMES[route.look]
	var light: String = style[2] if map.inside else style[1]
	if route.place == 30: light = "winter"
	if route.place == 15: light = "neon"
	if route.place == 25: light = "desert"
	var weather: String = "motes" if map.inside else "snow" if route.place == 30 else style[3]
	Look.dress(world, rng, {"where": "room" if map.inside else "outdoors", "style": style[0], "light": light, "weather": weather, "fill": 1.32 if light != "night" else 1.86, "fog": 0.62, "self": 1.35, "size": 45.0})
	var tags := shuffled(L.TAG.size())
	tag = tags[0]
	var item: Array = L.LOST[route.item]
	order = item[rng.randi()%2]
	lead = VERBS[rng.randi()%VERBS.size()]
	mark = L.TAG[tag]+" "+L.BADGES[tag]
	dest = map.dest
	agent_at = 1
	if job == "claim":
		if map.adj[0].has(3):
			map.adj[0].erase(3)
			map.adj[3].erase(0)
		dest = 2
		agent_at = 3
	if job in ["claim", "lock", "hand"]:
		clerk = piece("clerk", agent_at, 3, [], tag, "attendant")
	var sort := "stand" if job in ["claim", "trail", "echo", "roam", "freight"] else job
	var slot := rng.randi_range(0, 3)
	if absi(map.cells[dest].x) == 1 and map.cells[dest].y <= -2:
		slot = slot%2+(2 if map.cells[dest].x < 0 else 0)
	if job == "claim": slot = 1 if map.cells[2].x > 0 else 2
	target = piece(sort, dest, slot, item, tag, "lost "+order)
	stands.append(target)
	var spare := shuffled(map.pts.size())
	spare.erase(dest)
	spare.erase(0)
	spare.push_front(0)
	for k in 2+roundi(Yard.hard*2):
		var i: int = spare[k]
		var other := 0 if i == 0 else rng.randi_range(0, 2)
		var shape := sort
		if shape in ["runner", "hand"] and k != 1: shape = "stand"
		stands.append(piece(shape, i, other, item, tags[k+1], "other "+order))
	if index >= 2 and job not in ["lock", "chest", "drawer", "hand"]:
		var fake: Array = L.LOST[(route.item+5)%L.LOST.size()]
		var wrong := piece("stand", spare.back(), 2, fake, tag, "similar "+fake[0])
		wrong.set_meta("impostor", true)
		stands.append(wrong)
	exit_id = 0
	var face := 2
	if index > 0 and job in ["roam", "hand", "drawer", "runner", "step", "shelf", "echo"]:
		var path := map.route_to(0, dest)
		var candidates: Array = path.slice(1, -1) if job in ["hand", "runner", "shelf"] else spare.slice(1)
		for id in candidates:
			var options := free_walls(id)
			if options:
				exit_id = id
				face = options[rng.randi()%options.size()]
				break
	var gate_pos: Vector3 = map.outlet(exit_id, face)
	var angle := atan2(map.DIR[face].x, map.DIR[face].y)
	door = Post.new()
	door.make("door", gate_pos, angle, [], tag)
	world.add_child(door)
	map.block(gate_pos, Vector3(2.56, 3.1, 0.46), angle)
	Yard.thing(door, "mail door", {"good": true, "use": true, "size": Vector3(2.6, 3, 0.5)})
	smoke = job == "trail" and not map.inside and route.place%2 == 0
	if smoke:
		var empty_slot := (slot+2)%4
		smoke_at = map.reserve(dest, empty_slot)
		map.scenery("campfire", smoke_at, 0, 0.53)
		map.flame(smoke_at+UP*0.18, 1.35)
		map.lamp(smoke_at+UP, Color("ff9237"), 3.6, 6.0)
	elif job == "trail": trail(dest)
	if job == "claim": trail(agent_at)
	if job == "freight":
		box = heavy(target.position+target.basis*Vector3.FORWARD*1.29, 1.17)
	if index == 0:
		for n in 3:
			var crate := heavy(Vector3([-0.43, 0.43, 0.0][n], 0.835 if n == 2 else 0.0, -4.47), 0.83, true)
			cargo.append(crate)
	else:
		for b in cargo:
			if is_instance_valid(b):
				Yard.thing(b.get_node("Feet"), "loose freight", {"size": Vector3.ONE*0.83})
	map.furnish()
	var h: Array = L.CREW[route.body]
	hero = Hero.new("", {"model": "" if Lib.dark else h[0], "tall": h[1], "run": h[2], "jump": h[3], "gravity": h[4], "gain": h[5], "crouch": false, "carry": false, "bottom":-2.1, "weapon": "fists", "reach": 1.93, "heavy": 0, "roll": 2.7, "stomp": 2.0})
	world.add_child(hero)
	hero.died.connect(fell)
	var rig := {"distance": rng.randf_range(2.85, 4.32), "height": rng.randf_range(-0.06, 0.32), "tilt": rng.randf_range(-0.31, -0.16), "lag": rng.randf_range(0.035, 0.16), "fov": rng.randf_range(65.0, 77.0), "drift": rng.randf_range(0.2, 1.2)}
	if route.eyes: rig = {"kind": "first", "tilt":-0.16, "fov": 80.0}
	cam = Cam.new(hero, rig)
	world.add_child(cam)
	if index >= 2 and (index%3 != 1 or Yard.hard > 0.55):
		hunter(1 if index%2 == 0 else dest)
		if index > 7 and Yard.hard > 0.72: hunter(2)
	clock = 144.0-61.0*Yard.hard+map.pts.size()*2.0
	signpost = map.room_codes[dest]
	station = L.STOPS[route.place]
	if ticket: ticket.setup(self, style[4], rng.randi()%4)
	if index == 0: say("Bellpost    /    Collect %d stamps"%trip.size(), 2.4)


func free_walls(id: int) -> Array:
	var valid: Array = []
	for k in 4:
		if map.cells.find(map.cells[id]+map.DIR[k]) not in map.adj[id]:
			valid.append(k)
	return valid


func fell(_why):
	lives -= 1
	say("Missed a train!", 1.5)
	if lives <= 0: Yard.over(false, "Out of lives")


func hunter(i: int):
	var a: Vector3 = map.pts[i]
	var monster := "ultimate_monsters/ghost" if index%3 == 0 else "ultimate_monsters/squidle"
	var foe := Foe.new("bat", {"look": monster, "tall": 0.94, "flies": 0.95, "hearts": 2.0, "run": 3.2+1.44*Yard.hard, "does": "patrol", "sight": 12.0, "gap": 1.22, "wary": 0.14, "path":[a+Vector3.RIGHT*1.72, a-Vector3.RIGHT*1.72], "attacks":[{"do": "lunge", "clip": "attack1", "reach": 1.68, "far": 3.1, "dash": 6.5, "wind": 0.67, "hurts": 0.12, "mark": true}]})
	foe.position = a+UP
	world.add_child(foe)


func heavy(p: Vector3, width: float, aboard := false) -> RigidBody3D:
	var b := RigidBody3D.new()
	var shape := BoxShape3D.new()
	shape.size = Vector3.ONE*width
	var coll := CollisionShape3D.new()
	coll.shape = shape
	b.add_child(coll)
	b.position = p+UP*(width*0.5+0.008)
	b.collision_layer = 8
	b.collision_mask = 15
	b.mass = 6
	if not Lib.dark:
		var m := Lib.make("ultimate_platformer/cube_crate", width)
		m.position.y = -width/2
		b.add_child(m)
	(self if aboard else world).add_child(b)
	var base := Node3D.new()
	base.name = "Feet"
	base.position = Vector3.DOWN*width*0.5
	b.add_child(base)
	Yard.thing(base, "loose freight", {"size": shape.size})
	freight.append([b, b.position])
	return b


func piece(sort: String, i: int, k: int, item: Array, seal: int, title: String) -> Post:
	var p := map.reserve(i, k)
	var d: Vector3 = p-map.pts[i]
	var yaw := atan2(d.x, d.z)
	var obj := Post.new()
	obj.make(sort, p, yaw, item, seal)
	world.add_child(obj)
	if sort not in ["runner", "step"]:
		var dims := Vector3(1.12, 0.85, 1.12)
		match sort:
			"chest", "lock": dims = Vector3(1.56, 0.95, 1.1)
			"drawer": dims = Vector3(1.56, 1.56, 1.1)
			"clerk", "hand": dims = Vector3(0.78, 1.65, 0.65)
			"shelf": dims = Vector3(1.38, 2.1, 0.86)
		var body := StaticBody3D.new()
		var solid := CollisionShape3D.new()
		var shape := BoxShape3D.new()
		shape.size = dims
		solid.shape = shape
		solid.position.y = dims.y*0.5
		body.add_child(solid)
		obj.add_child(body)
	Yard.thing(obj, title, {"good": title.begins_with("lost"), "use": true, "size": Vector3(1, obj.base+0.58, 1)})
	return obj


func trail(i: int):
	if Lib.dark: return
	var line := map.route_to(0, i)
	var mat = map.glow(Color("ffbf38"), 2.3)
	for k in range(1, line.size()):
		var a: Vector3 = map.pts[line[k-1]]
		var b: Vector3 = map.pts[line[k]]
		var d := (b-a)*Vector3(1, 0, 1)
		for n in range(1, 10):
			var t := n/10.0
			var pos := a+d*t
			var slope := clampf((d.length()*t-map.half)/map.gap, 0, 1)
			pos.y = lerpf(a.y, b.y, slope)+0.063+sin(slope*PI)*0.19
			map.turned(pos, [[0.11, 0], [0.17, 0.045], [0.092, 0.11]], mat, 6, false)


func near(obj: Node3D) -> bool:
	var diff := hero.position-obj.position
	return Vector2(diff.x, diff.z).length() < 1.76 and absf(diff.y) < 2.2


func blocked() -> bool:
	return is_instance_valid(box) and (box.position-target.position).length() < 1.95


func current() -> Post:
	return door if claimed else clerk if clerk and not informed else target


func shut(obj: Post) -> bool:
	return obj.kind in ["chest", "drawer", "lock"] and not obj.unlocked


func say(line: String, secs := 1.6):
	message = line
	linger = secs


func objective() -> Array:
	if depart > 0: return ["Posted!", "Line complete" if index+1 == trip.size() else "Next stop ahead"]
	var seek := lead+" the "+order
	if claimed: return ["Post the "+order, "Red door  /  "+map.room_codes[exit_id]]
	if clerk and not informed:
		if job == "claim": return ["Remember the "+order, "Follow gold dots to the clerk"]
		return ["Ask about the "+order, "Attendant  /  "+map.room_codes[agent_at]]
	var clue := signpost+"  /  "+mark
	match job:
		"trail": clue = ("Look for smoke  /  " if smoke else "Follow gold dots  /  ")+mark
		"step": return ["Stand on its pad", order.capitalize()+"  /  "+mark]
		"claim": clue = "Go back for the "+mark.to_lower()
		"runner": clue = "Catch the pup  /  "+signpost
		"echo": clue = "Hear the bell  /  "+mark
		"shelf": clue = "High shelf  /  "+signpost
		"roam": clue = "Search for the "+mark.to_lower()
		"drawer": clue = "In a drawer  /  "+signpost
		"chest", "lock": clue = "In a trunk  /  "+signpost
		"freight": clue = "Behind freight  /  "+signpost
		"hand": clue = "Doctor  /  "+signpost
	return [seek, clue]


func _physics_process(dt: float):
	if not world or Yard.ended: return
	elapsed += dt
	linger -= dt
	door.operate(dt)
	if depart > 0:
		depart -= dt
		if satchel:
			var slide := smoothstep(0.73, 0.29, depart)
			satchel.global_position = (hero.position+UP*hero.tall*0.7).lerp(door.position+UP*1.15, slide)+UP*0.6*sin(PI*slide)
			satchel.scale = Vector3.ONE*maxf(0.01, 1.0-slide*slide)
		if depart <= 0:
			if index+1 == trip.size(): Yard.over(true, "Line complete")
			else: next_stop()
		return
	clock -= dt
	if clock <= 0:
		Yard.over(false, "Train departed")
		return
	for obj: Post in stands:
		obj.operate(dt)
		if obj.kind == "runner":
			var side := 1.42*sin(elapsed*(1.28+1.04*Yard.hard))
			obj.position = obj.start+obj.tangent*side
			obj.rotation.y = atan2(-obj.tangent.x, -obj.tangent.z)+(PI if cos(elapsed*(1.28+1.04*Yard.hard)) < 0 else 0.0)
	if smoke:
		plume -= dt
		if plume <= 0:
			plume = 0.39
			Look.burst("smoke", smoke_at+UP*1.36, {"size": 2.05, "color": Color("ed9957")})
	if job == "echo" and not claimed:
		call_in -= dt
		if call_in <= 0:
			call_in = 2.6
			if ticket: ticket.bell(target.position+UP)
	if job == "claim" and not informed and hero.position.distance_to(map.pts[dest]) < map.half: remembered = true
	if not visited and hero.position.distance_to(map.pts[exit_id]) < map.half-0.2: visited = true
	if not seen_fork and hero.position.distance_to(map.pts[1]) < 2.1 and map.adj[1].size() > 2:
		seen_fork = true
		Yard.did("choose the way")
	for v in freight:
		if is_instance_valid(v[0]) and not v[0].freeze and v[0].position.distance_to(v[1]) > 0.42:
			if v.size() == 2:
				v.append(true)
				Yard.did("push")
			if v[0].position.y < -4: v[0].freeze = true
	if hero.mode == "dead": return
	hint = ""
	if blocked() and not claimed and hero.position.distance_to(box.position) < 2.2:
		hint = "X   Shove freight"
		if Input.is_action_just_pressed("x"):
			var side := target.tangent
			if (box.position-target.position).dot(side) < 0: side = -side
			box.apply_impulse((side*6.4+UP*2.45)*box.mass, UP*0.31)
			hero.look.play("push", 0.48)
			Look.burst("dust", box.position)
			return
	var touch := Input.is_action_just_pressed("x")
	var obj := current()
	if near(obj):
		if claimed:
			hint = "X   Post find"
			if touch: deliver()
		elif obj == clerk:
			hint = "X   Ask attendant"
			if touch: talk()
		elif shut(obj):
			hint = "X   Open "+("drawer" if job == "drawer" else "trunk")
			if touch: open_case(obj)
		elif obj.unlocked and obj.swing < 0.64: pass
		elif job == "shelf" and hero.position.y-obj.position.y < 0.76: hint = "A   Jump to reach"
		elif job == "step":
			hint = "Stand on pad"
			if hero.position.distance_to(obj.position) < 0.92: collect()
		elif blocked():
			if not hint: hint = "Push the crate clear"
		elif job == "shelf": collect()
		else:
			hint = "X   Take "+order
			if touch: collect()
	elif not claimed:
		for other: Post in stands:
			if not near(other): continue
			hint = "X   Inspect" if other != target else "See attendant first"
			if not touch: break
			if shut(other) and job != "lock": open_case(other)
			elif other != target:
				clock -= 4.0
				if ticket: ticket.sound("mistake")
				say("Wrong item!   -4s" if other.has_meta("impostor") else "Wrong seal!   -4s")
				Look.burst("poof", other.position+UP)
			break


func open_case(obj: Post):
	if ticket: ticket.sound("tap")
	obj.unlocked = true
	hero.look.play("use", 0.45)
	Yard.did("open")
	Yard.did("open drawer" if job == "drawer" else "chest")
	if job == "lock": Yard.did("unlock")
	if obj == target: Yard.gain(0.16/trip.size(), "opened "+mark+" case")


func talk():
	if ticket: ticket.sound("talk")
	informed = true
	Yard.did("talk")
	Yard.did("guide")
	Yard.gain(0.18/trip.size(), "learned the claim")
	say("Key for "+signpost if job == "lock" else "Look in "+signpost+"!" if job == "hand" else "Remember that "+order+"?", 2.5)
	Look.burst("shine", clerk.position+UP*1.5)
	if clerk.actor:
		Lib.play(clerk.actor, "wave")
		var bend: Vector3 = map.pts[map.route_to(agent_at, dest)[1]]
		clerk.actor.look_at(Vector3(bend.x, clerk.position.y, bend.z))
		if not Yard.feel.get("bare", false): clerk.point(bend)


func collect():
	if ticket: ticket.sound("find")
	claimed = true
	returned = visited
	var share := 0.65
	if informed: share -= 0.18
	if target.unlocked: share -= 0.16
	Yard.gain(share/trip.size(), "found "+mark+" "+order)
	Yard.did("find hidden")
	if job != "step": Yard.did("take")
	if job == "runner": Yard.did("moving target")
	if job == "claim" and remembered: Yard.did("come back with it")
	Yard.did("carry")
	hint = ""
	say("Found!  Post at "+map.room_codes[exit_id])
	Look.burst("shine", target.position+UP*target.base)
	if not Lib.dark:
		target.emptied = true
		target.content.visible = false
		hero.look.play("pick", 0.37)
		satchel = Post.satchel(tag)
		satchel.rotation.y = PI
		satchel.position = Vector3(0, 0.52*hero.tall, 0.22)
		satchel.visible = cam.s.kind != "first"
		for part in [satchel]+satchel.get_children():
			part.visibility_range_begin = 0.87
		hero.add_child(satchel)


func deliver():
	if ticket: ticket.sound("final" if index+1 == trip.size() else "post")
	depart = 0.73
	door.unlocked = true
	if returned: Yard.did("come back with it")
	Yard.did("put down")
	Yard.did("in time")
	Yard.did("open")
	Yard.did("portal")
	Yard.gain(0.35/trip.size(), "posted "+order)
	Look.burst("confetti", door.position+UP*1.6)
	hero.stop(true)
	hero.look.play("cheer", 0.74)
	message = ""
	hint = ""


func wants() -> Array:
	if not world or Yard.ended or depart > 0: return []
	if not claimed and blocked():
		return [{"what": "move freight", "verb": "push", "at": box, "radius": 1.0, "press": "x" if hero.position.distance_to(box.position) < 2.2 else ""}]
	var obj := current()
	var verb := "post" if claimed else "ask" if obj == clerk else "open" if shut(obj) else "take"
	var button := ""
	if near(obj):
		button = "x"
		if obj == target:
			if job == "shelf": button = "a"
			if job == "step" or blocked(): button = ""
	var w := {"what": verb+" "+order, "verb": verb, "at": obj, "radius": 0.68 if obj == target and job == "step" else 1.08, "press": button}
	if obj == target and (job in ["roam", "step"] or job == "claim" and not remembered or smoke): w.hidden = true
	return [w]
