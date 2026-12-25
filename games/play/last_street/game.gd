extends "res://yard/game.gd"

const Rider = preload("res://play/last_street/rider.gd")
const Arena = preload("res://play/last_street/arena.gd")
const Art = preload("res://play/last_street/art.gd")
const Readout = preload("res://play/last_street/panel.gd")
const Marks = preload("res://kit/marks.gd")
const TAGS = ["YOU", "Taffy", "Hush", "Jolt", "Soot", "Jinx", "Mallow", "Tusk", "Flick", "Scout", "Nib", "Stitch", "Hex", "Mojo"]
const MODES = ["FREE FOR ALL", "DOUBLE ACT", "ONE GUN", "EMPTY HANDS", "RED TIDE", "BLACKOUT", "LOW GRAVITY", "CROWN RUN", "ONE HIT", "PROP HUNT"]
const LOOT = ["", "Pulse", "Zip", "Lance", "Burst", "Armour", "Bun", "Crown"]
const HEATS = 6
const HOLD = 10.0
const PTS = [0, 12, 9, 7, 5, 4, 3, 2, 1]
var rng: RandomNumberGenerator
var maps: Array
var modes: Array
var looks: Array
var skins: Array
var eyes: Array
var hosts: Array
var scores := []
var tags := []
var styles := []
var order := []
var index := -1
var n := 8
var round_root: Node3D
var zone: Arena
var art: Art
var panel
var sounds
var cam := Camera3D.new()
var player: Rider
var roster: Array[Rider] = []
var supplies := []
var bolts := []
var drums: Array[RigidBody3D] = []
var rule: int
var skin: int
var first: bool
var scope := false
var gravity: float
var yaw := 0.0
var pitch := 0.0
var swing := Vector2.ZERO
var lag: float
var height: float
var reach: float
var angle: float
var lens: float
var watching := 0
var frame := 0
var elapsed := 0.0
var skid := 0
var alive := 0
var winner := -1
var interval := 0.0
var radius := 55.0
var crown := -1
var engaged := false
var marked := -1
var notice := ""
var note_t := 0.0
var pop := ""
var flash := 0.0
var traces := []
var single := 1
var equipped := false
var home: Node3D
var aim_point := Vector3.ZERO
var aim_id := -1
var space: PhysicsDirectSpaceState3D
var query := PhysicsRayQueryParameters3D.new()


func about() -> Dictionary:
	return {
		"title": "Last Street • Comet Cup",
		"manual": "Finish in the top three on points over six heats. Outlast other pilots for 12, 9, 7, 5, 4, 3, 2 or 1 points. Add 3 per knockout and 1 per 50 damage each heat. Both survivors of a winning duo get first place. If only your partner wins you earn four extra. Left stick runs, right stick turns and looks. Lead moving targets. Grab floating gear, gold armour and buns by touch. Weapons and armour found away from home include a spare cell. Bring it back to your starting pit for a fresh plate, health and a bomb. Watch for orange muzzle flares and edge marks. Cover stops shots. Escape the red tide toward the green beacon. In pairs protect the blue pilot. A crown wins after ten seconds of control. In prop hunt, furniture can fire. Stay still to hide. The suit, view, arena and rules change every heat.",
		"buttons":{"zr": "fire", "a": "jump, hold against ledge to climb", "r": "dodge", "y": "lob bomb", "b": "eat bun", "zl": "guard front and sneak", "x": "reload early", "l": "focus sights", "select": "standings"},
		"steer": "camera", "skills":[1, 2, 3, 4, 5, 6, 7, 8, 9, 10], "minutes": 5
	}


func shuffled(a: Array) -> Array:
	for j in range(a.size() - 1, 0, -1):
		var k := rng.randi_range(0, j)
		var tmp = a[k]
		a[k] = a[j]
		a[j] = tmp
	return a


func build(r: RandomNumberGenerator):
	rng = r
	n = 8 + 2 * clampi(floori(Yard.hard * 3.25 + r.randf() * 0.55), 0, 3)
	maps = shuffled(range(Arena.NAMES.size()))
	modes = shuffled(range(MODES.size()))
	looks = shuffled(range(7))
	var night := looks.find(4)
	var outage := modes.find(5)
	if outage < HEATS:
		looks[night] = looks[outage]
		looks[outage] = 4
	hosts = shuffled(range(6))
	skins = shuffled(range(Rider.SUITS.size()))
	eyes = shuffled([true, false, true, false, true, false])
	styles = shuffled(range(14))
	tags = ["YOU"] + shuffled(TAGS.slice(1))
	order = range(n)
	for i in n:
		scores.append(0)
	space = get_world_3d().direct_space_state
	add_child(cam)
	cam.current = true
	cam.near = 0.055
	cam.far = 180
	if not Lib.dark:
		panel = Readout.new()
		add_child(panel)
		panel.g = self
		if Yard.role == "human":
			sounds = preload("res://play/last_street/sound.gd").new()
			add_child(sounds)
			sounds.cue(13)
	next_heat()


func next_heat():
	if round_root:
		round_root.free()
		Yard.things.clear()
		Yard.spots.clear()
		Yard.here = ""
	index += 1
	rule = modes[index]
	skin = looks[index]
	first = eyes[index]
	if Yard.health < 1.0:
		Yard.heal(1.0 - Yard.health, "new suit")
	gravity = (10.5 if rule == 6 else 22.0) * Yard.feel.get("gravity", 1.0)
	round_root = Node3D.new()
	add_child(round_root)
	roster.clear()
	supplies.clear()
	bolts.clear()
	traces.clear()
	alive = n
	winner = -1
	watching = 0
	interval = 0.0
	elapsed = 0
	frame = 0
	skid = -25
	crown = -1
	radius = 55.0
	marked = -1
	aim_id = -1
	engaged = false
	equipped = false
	notice = ""
	note_t = 0
	flash = 0
	single = rng.randi_range(1, 4)
	zone = Arena.new()
	round_root.add_child(zone)
	if not Lib.dark:
		art = Art.new()
		round_root.add_child(art)
		art.setup(self, rng.state)
	zone.build(maps[index], rng, art)
	var points := shuffled(zone.starts.duplicate())
	var pad := points[0] as Vector3
	var start_gun := single if rule == 2 else (0 if rule == 3 else 1)
	var bodies := shuffled(range(Rider.SUITS.size()))
	bodies.erase(skins[index])
	bodies.push_front(skins[index])
	for i in n:
		var a := Rider.new(i, tags[i], bodies[i], i / 2 if rule == 1 else i, styles[i] % 6)
		a.pit = points[i]
		a.position = a.pit + Vector3.UP * 0.08
		a.face = flat(-a.position).normalized()
		a.strafe = 1.0 if rng.randf() < 0.5 else - 1.0
		a.rotation.y = atan2(-a.face.x, -a.face.z)
		a.equip(start_gun)
		a.bombs = 0 if rule in [2, 3] else 1
		a.disguised = rule == 9
		round_root.add_child(a)
		roster.append(a)
		if i:
			Yard.thing(a, "partner" if a.side == 0 else a.tag, {"hurts": a.side != 0, "good": a.side == 0, "size": Vector3(0.96, a.tall, 0.96)})
		else:
			Yard.me = a
			Yard.tall = a.tall
			player = a
		if art:
			art.dress(a)
	home = Node3D.new()
	home.position = pad
	round_root.add_child(home)
	if rule != 8:
		Yard.thing(home, "home pit", {"good": true, "use": true, "size": Vector3(2, 0.45, 2)})
		if art:
			art.pit(home)
	var near := zone.sites.duplicate()
	near.sort_custom(func(a, b): return a.distance_squared_to(pad) < b.distance_squared_to(pad))
	if rule == 7:
		spawn_item(7, zone.middle)
	for p: Vector3 in zone.sites:
		if p == zone.middle and rule == 7:
			continue
		if p in points.slice(0, n):
			if rule == 3:
				var inward := Vector3(-signf(p.x), 0, 0) if absf(p.x) > zone.half.x - 3 else Vector3(0, 0, -signf(p.z))
				spawn_item(rng.randi_range(1, 4), p + inward * 3.65)
			continue
		var k := rng.randi_range(2, 6)
		if rule == 2:
			k = 6 if rng.randf() < 0.5 else 5
		elif rule == 8 and k >= 5:
			k = 3
		if p == near[1] and rule != 2:
			k = rng.randi_range(2, 4)
		spawn_item(k, p)
	for p in zone.decks:
		spawn_item(5 if rule == 2 else rng.randi_range(2, 4), p)
	drum_drop(near)
	lag = rng.randf_range(8.5, 27.0)
	height = rng.randf_range(0.87, 1.06) if first else rng.randf_range(1.03, 1.25)
	reach = rng.randf_range(2.5, 4.15)
	lens = rng.randf_range(69, 81) if first else rng.randf_range(59, 72)
	yaw = atan2(pad.x, pad.z)
	pitch = -0.105 if first else - 0.185
	angle = pitch
	swing = Vector2.ZERO
	scope = false
	if art:
		art.ready_view()
	camera_step(0.1)


func drum_drop(near):
	for i in 4:
		var b: RigidBody3D
		if i >= drums.size():
			b = RigidBody3D.new()
			var shape := CollisionShape3D.new()
			var cyl := CylinderShape3D.new()
			cyl.radius = 0.39
			cyl.height = 0.84
			shape.shape = cyl
			b.add_child(shape)
			b.mass = 2.0
			b.collision_layer = 8
			b.collision_mask = 25
			add_child(b)
			drums.append(b)
			if not Lib.dark:
				var pic = Lib.make("prototype_bits/barrel_c", 0.84)
				b.add_child(pic)
				pic.position.y = -0.42
		else:
			b = drums[i]
		b.transform = Transform3D(Basis.IDENTITY, near[i + 1] + Vector3(1.3, 0.57, 0))
		b.linear_velocity = Vector3.ZERO
		b.angular_velocity = Vector3.ZERO
		b.sleeping = false
		Yard.thing(b, "oil drum", {"hurts": true, "size": Vector3(0.8, 0.85, 0.8)})


func spawn_item(k: int, p: Vector3):
	var item := Node3D.new()
	item.position = p
	round_root.add_child(item)
	supplies.append({"kind": k, "node": item, "pos": p})
	Yard.thing(item, LOOT[k], {"good": true, "size": Vector3(0.72, 1.15, 0.72)})
	if art:
		art.loot(item, k)


func flat(v: Vector3) -> Vector3:
	return Vector3(v.x, 0, v.z)


func ray(a: Vector3, b: Vector3, mask: int, exclude: Array[RID] = []) -> Dictionary:
	query.from = a
	query.to = b
	query.collision_mask = mask
	query.exclude = exclude
	return space.intersect_ray(query)


func near_item(a: Rider, choice: int, limit: float):
	var best = null
	var d := limit * limit
	for l in supplies:
		if choice == 0 and l.kind > 4 or choice > 0 and l.kind != choice:
			continue
		var dist := a.position.distance_squared_to(l.pos)
		if dist < d:
			best = l
			d = dist
	return best


func collect(a: Rider):
	if a.cell and a.position.distance_squared_to(a.pit) < 2.56:
		a.cell = false
		a.spent = true
		var fill := minf(0.46, 1.0 - a.hp)
		a.hp += fill
		a.plate = 0.59
		a.ammo = Rider.CLIPS[a.gun]
		a.loading = 0
		if rule != 2:
			a.bombs += 1
		if not a.id:
			if fill > 0:
				Yard.heal(fill, "pit stop")
			Yard.did("come back with it")
			Yard.treat("recharged at home pit")
			say("PIT STOP   /   REFIT")
			if sounds:
				sounds.cue(8)
			Yard.forget(home)
			home.hide()
		Marks.burst(round_root, a.chest(), "magic", 2.0)
	for j in range(supplies.size() - 1, -1, -1):
		var l = supplies[j]
		if a.position.distance_squared_to(l.pos) > 1.65:
			continue
		var k: int = l.kind
		if k == 7:
			crown = a.id
			if not a.id and l.pos != zone.middle:
				Yard.did("steal")
		elif k == 6:
			if a.food >= 2 or rule == 8:
				continue
			a.food += 1
		elif k == 5:
			if a.plate >= 0.3 or rule == 8:
				continue
			a.plate = 0.45
		else:
			if a.gun == k or rule == 2:
				continue
			a.equip(k)
			if rule == 3:
				a.bombs = 1
		if not a.id:
			if k < 5:
				equipped = true
			Yard.did("take")
			Yard.did("prepare")
			Yard.treat("took " + LOOT[k])
			say("+ " + LOOT[k].to_upper())
			if sounds:
				sounds.cue(7)
		if k <= 5 and rule != 8 and not a.spent and not a.cell and a.position.distance_squared_to(a.pit) > 20:
			a.cell = true
			if not a.id:
				say(LOOT[k].to_upper() + "  +  CELL")
		supplies.remove_at(j)
		Yard.forget(l.node)
		l.node.queue_free()
		Marks.burst(round_root, l.pos + Vector3.UP * 0.65, "stars")


func say(s: String):
	notice = s
	note_t = 1.15


func _physics_process(dt: float):
	if Yard.ended or not zone:
		return
	if interval > 0:
		interval -= dt
		if interval <= 0:
			if index == HEATS - 1:
				var won := order.find(0) < 3
				if won:
					Yard.gain(1.0 - Yard.progress, "Comet Cup podium")
				Yard.over(won, "placed #" + str(order.find(0) + 1))
			else:
				next_heat()
		if panel and (Yard.role == "human" or Yard.tick == 5):
			panel.queue_redraw()
		return
	frame += 1
	elapsed += dt
	note_t -= dt
	flash -= dt
	var run := 36.0 if rule == 4 else 43.0
	var ratio := clampf(inverse_lerp(2.0 if rule == 4 else 17.0, run, elapsed), 0, 1)
	radius = lerpf(zone.half.length() + zone.middle.length() + 1.0, 0.35, ratio)
	if player.alive:
		controls(dt)
	camera_step(dt)
	if player.alive:
		aim()
	for a in roster:
		if not a.alive:
			continue
		if a.id:
			if (frame + 7 * a.id) % 13 == 0:
				think(a)
			a.hop = a.wall or (a.drive.length_squared() > 0.1 and frame % 293 == a.id)
			a.block(a.guard, dt)
		a.step(dt, self)
		if a.alive and frame % 6 == a.id % 6:
			collect(a)
		if crown == a.id:
			a.held += dt

		if frame % 12 == 0 and (flat(a.position - zone.middle).length() > radius or elapsed > run + 0.7):
			damage(a, null, 0.085 if elapsed < run else 0.21, "red tide")
		if a.alive and a.trigger and elapsed > (1.45 if rule == 8 else 0.95):
			try_fire(a)
	projectiles(dt)
	if crown >= 0 and roster[crown].held >= HOLD:
		winner = crown
	if frame % 6 == 0:
		assess()
	var last_side := -1
	var last := -1
	for a in roster:
		if a.alive:
			if last_side != -1 and a.side != last_side:
				last = -1
				break
			last_side = a.side
			last = a.id
	if last >= 0 or alive == 0 or winner >= 0:
		if winner < 0:
			winner = last
		finish()
	if art and (Yard.role == "human" or Yard.tick == 5):
		art.update(dt if Yard.role == "human" else 0.1)
		panel.queue_redraw()


func finish():
	var finishers := roster.duplicate()
	finishers.sort_custom(func(a, b):
		if a.alive != b.alive: return a.alive
		if not a.alive: return a.place < b.place
		if rule == 7 and winner >= 0: return a.id == winner and b.id != winner
		return a.hp > b.hp)

	for j in n:
		var a: Rider = finishers[j]
		if a.alive:
			a.place = 1 if rule == 1 else j + 1
		var pts: int = (PTS[a.place] if a.place < PTS.size() else 0) + 3 * a.frag + a.bonus()
		if rule == 1 and winner >= 0 and not a.alive and a.side == roster[winner].side:
			pts += 4
		scores[a.id] += pts
	order.sort_custom(func(a, b): return scores[a] > scores[b] or scores[a] == scores[b] and a > b)
	if player.place <= 3 or player.frag > 0:
		Yard.gain(0.12, "heat %d placed #%d, %d KOs, %d total" % [index + 1, player.place, player.frag, scores[0]])
	if player.place == 1:
		Yard.did("outplay")
	interval = 3.0 if index == HEATS - 1 else 2.3
	if sounds:
		if index == HEATS - 1:
			sounds.cue(13 if order.find(0) < 3 else 14)
		else:
			sounds.cue(9 if player.place <= 3 else 14)


func controls(dt):
	var move := Input.get_vector("left", "right", "forward", "back")
	var turn := Input.get_vector("look_left", "look_right", "look_up", "look_down")
	scope = Input.is_action_pressed("l")
	swing = swing.lerp(turn, 1.0 - exp(-dt * lag))
	yaw -= swing.x * dt * (2.65 if scope else 4.6)
	pitch = clampf(pitch - swing.y * dt * (1.48 if scope else 2.7), -0.86, 0.93)
	player.face = Vector3.FORWARD.rotated(Vector3.UP, yaw)
	player.rotation.y = yaw
	player.drive = Vector3(move.x, 0, move.y).rotated(Vector3.UP, yaw)
	player.hop = Input.is_action_pressed("a")
	player.trigger = Input.is_action_pressed("zr")
	if Input.is_action_just_pressed("r"):
		player.roll()
	if Input.is_action_just_pressed("x"):
		player.reload_gun()
	if Input.is_action_just_pressed("b"):
		player.snack()
	player.disguised = rule == 9 and player.fire <= -1.3 and player.tossed <= -1.3 and not player.trigger
	player.block(Input.is_action_pressed("zl") and not player.trigger, dt)
	if player.guard and move.length() > 0.15 and frame % 12 == 0:
		Yard.did("sneak")
	if Input.is_action_just_pressed("y"):
		toss(player, player.face * 14 + Vector3.UP * (5.5 + pitch * 11.5))


func camera_step(dt):
	if not roster[watching].alive:
		for a in roster:
			if a.alive:
				watching = a.id
				break
	var a := roster[watching]
	if watching:
		yaw = lerp_angle(yaw, a.rotation.y, 1 - exp(-dt * 5))
		pitch = -0.2
		scope = false
	angle = lerpf(angle, pitch, 1 - exp(-dt * 26))
	var fp := first and not watching
	var b := Basis(Vector3.UP, yaw) * Basis(Vector3.RIGHT, angle)
	var head := a.position + Vector3.UP * a.tall * (height if not watching else 1.1) * (0.72 if a.guard else 1.0)
	var p := head
	if not fp:
		var desired := head + b.z * (1.65 if scope else reach) + b.x * 0.76
		desired.x = clampf(desired.x, -zone.half.x - 1, zone.half.x + 1)
		desired.z = clampf(desired.z, -zone.half.z - 1, zone.half.z + 1)
		var hit := ray(head, desired, 1)
		p = head.lerp(hit.position, 0.88) if hit else desired
	cam.global_transform = Transform3D(b, p)
	cam.fov = lerpf(cam.fov, lens * (0.73 if scope else 1.0), 1 - exp(-dt * 19))
	if art:
		a.visible = not fp and head.distance_squared_to(p) > 1.76


func aim():
	var origin := cam.position
	var forward := -cam.basis.z
	var hit := ray(origin, origin + forward * 62, 9)
	aim_point = hit.position if hit else origin + forward * 62
	var best := INF
	aim_id = -1
	for a in roster:
		if not a.alive or not a.side:
			continue
		var to := a.chest() - origin
		var dist := to.dot(forward)
		if dist < 0.05:
			continue
		var miss := (to - forward * dist).length()
		var limit := 1.0 + dist * (0.085 if scope else 0.135)
		var error := miss / limit
		if error > 1.0 or error >= best or a.disguised and miss > 0.64:
			continue
		if ray(player.chest(), a.chest(), 9):
			continue
		best = error
		aim_id = a.id
	if aim_id >= 0:
		var a := roster[aim_id]
		var flight := a.position.distance_to(player.position) / maxf(1, Rider.SPEEDS[player.gun])
		var offset := origin + forward * (a.chest() - origin).dot(forward) - a.chest()
		var lead := flat(a.velocity) * flight
		var manual := offset * maxf(0.0, offset.dot(lead.normalized()))
		aim_point = a.chest() + lead * (0.86 if scope else 0.49) + manual.limit_length(lead.length() * 0.5)
		aim_point.y += clampf(offset.y, 0, 0.42)
		if scope and frame % 15 == 0:
			Yard.did("lock on")


func think(a: Rider):
	var p := a.position
	var skill := Yard.hard
	var prev := a.target
	var pick: Rider
	var cost := INF
	var view := a.chest()
	a.roam -= 0.217
	a.memory -= 0.217
	var mood := a.nature
	for other in roster:
		if not other.alive or other.side == a.side:
			continue
		var diff := other.position - p
		var d := diff.length()
		var loud := other.fire > -0.6
		if other.disguised and d > 3.2 and other.velocity.length() < 0.9:
			continue
		if d > (14 if rule == 5 and not loud else 32) or (not loud and d > 5.0 and (other.guard or a.face.dot(diff) < -0.42 * d)):
			continue
		var interest := d * (0.62 if other.id == prev else 1.0)
		if mood == 5 and index > 0 and other.id == order[0]:
			interest *= 0.41
		if crown == other.id:
			interest *= 0.3
		if mood == 4:
			interest *= 0.5 + other.hp
		if interest < cost and not ray(view, other.chest(), 9):
			pick = other
			cost = interest
	a.trigger = false
	a.guard = false
	if pick:
		a.seen = pick.position
		a.memory = 3.5
		a.target = pick.id
		if prev != pick.id:
			a.spool = 0.0
		a.spool += 0.217
		if pick.id == 0 and prev != 0:
			Yard.did("chased")
	else:
		a.spool = 0
		if a.memory <= 0:
			a.target = -1
		if prev == 0 and a.target != 0 and player.alive:
			Yard.did("shake off")
	if a.roam <= 0:
		a.strafe = -a.strafe
		a.roam = Yard.r.randf_range(0.75, 2.4)
		a.patrol = zone.sites[Yard.r.randi() % zone.sites.size()]
		if mood == 1 and zone.decks and not pick:
			a.patrol = zone.decks[Yard.r.randi() % zone.decks.size()]
		if rule == 1 and not pick:
			var mate := roster[a.id ^ 1]
			if mate.alive and mate.position.distance_to(p) > 7.0:
				a.patrol = mate.position
	if a.hp < 0.57:
		a.snack()
	var seek = near_item(a, 0, 50) if a.gun == 0 else null
	if rule == 7 and crown < 0:
		seek = near_item(a, 7, 50)
	elif not seek and (not pick or mood == 2):
		if a.hp < 0.62 and not a.food:
			seek = near_item(a, 6, 14)
		elif a.plate <= 0:
			seek = near_item(a, 5, 10)
		if not seek and a.gun == 1:
			seek = near_item(a, 0, 10)
	var path := Vector3.ZERO
	if not pick and a.memory <= 0:
		var heard := 23.0 if mood in [0, 5] else 15.0
		for noise in roster:
			if noise.side == a.side or not noise.alive or noise.fire < -0.48:
				continue
			var dist := p.distance_to(noise.position)
			if dist < heard:
				a.target = noise.id
				a.memory = 2.5
				a.seen = noise.position
				heard = dist
	if pick:
		var to := flat(pick.position - p)
		var d := to.length()
		var front := to.normalized()
		a.rotation.y = rotate_toward(a.rotation.y, atan2(-front.x, -front.z), 0.85 + skill * 0.75)
		a.face = -a.basis.z
		var gap: float = [4.0, 13.0, 8.0, 7.0, 11.0, 5.0][mood]
		if a.loading > 0 or a.eating > 0 or a.hp < 0.28 or crown == a.id:
			gap += 6.0
		path = front * clampf((d - gap) * 0.34, -1, 1) + front.cross(Vector3.UP) * a.strafe * (0.28 + 0.38 * skill if mood != 3 else 1.05)
		a.trigger = a.gun > 0 and a.spool > 0.68 - 0.31 * skill and a.face.dot(front) > 0.93
		if elapsed > 1.6 and a.bombs > 0 and d > 5 and d < 14 and a.spool > 1.25 and Yard.r.randf() < 0.035 + 0.065 * skill:
			toss(a, front * d * 1.21 + Vector3.UP * 5.6)
		if a.hurt > 0.0 and a.evade <= 0 and Yard.r.randf() < 0.16 + 0.42 * skill:
			a.roll()
		if (a.loading > 0 or (pick.fire > 0 and a.cool > 0.22)) and mood in [1, 4]:
			a.guard = true
	else:
		if a.gun and a.ammo < Rider.CLIPS[a.gun] * 0.5:
			a.reload_gun()
		if a.target >= 0:
			path = a.seen - p
		elif rule == 7 and crown >= 0 and crown != a.id:
			path = roster[crown].position - p
		elif mood == 1 and a.hp < 0.5 and elapsed < 15:
			a.guard = true
		else:
			path = a.patrol - p
	if seek:
		path = seek.pos - p
	if a.cell and a.hp < 0.55 and p.distance_to(a.pit) < 11 and flat(a.pit - zone.middle).length() < radius - 3:
		path = a.pit - p
	if flat(p - zone.middle).length() > radius - 2.0:
		path = zone.middle - p
	if a.wall and path.length_squared() > 3.0:
		path = zone.detour(p, p + path, 0.8 if a.strafe > 0 else 1.3) - p
	path = flat(path)
	if not pick and path.length_squared() > 0.1:
		a.rotation.y = rotate_toward(a.rotation.y, atan2(-path.x, -path.z), 1.1)
		a.face = -a.basis.z
	a.drive = path.limit_length(1) * (0.53 + 0.34 * skill)
	a.disguised = rule == 9 and a.fire <= -1.3 and a.tossed <= -1.3 and not a.trigger


func toss(a: Rider, v: Vector3):
	if not a.bombs or a.eating > 0 or a.dash > 0:
		return
	a.bombs -= 1
	a.tossed = 0.52
	launch(a, v, true)
	if sounds:
		sounds.play(12, a.position)
	if not a.id:
		Yard.did("throw")
		if engaged:
			Yard.did("throw at")


func try_fire(a: Rider):
	if a.cool > 0 or a.loading > 0 or a.dash > 0 or a.eating > 0 or a.tossed > 0 or a.guard or not a.gun:
		return
	var at := aim_point
	var speed: float = Rider.SPEEDS[a.gun]
	if a.id:
		if a.target < 0 or not roster[a.target].alive:
			return
		var foe := roster[a.target]
		var d := a.position.distance_to(foe.position)
		var h := Yard.hard
		var spread := (0.24 + 0.055 * d) * (1.17 - 0.76 * h) * (0.8 if a.nature == 1 else 1.0)
		at = foe.chest() + foe.velocity * d / speed * (0.28 + 0.54 * h) + Vector3(Yard.r.randfn(), Yard.r.randfn() * 0.72, Yard.r.randfn()) * spread
		a.cool = Rider.RATES[a.gun] * (1.52 - 0.46 * h)
		if art and a.side and a.position.distance_to(player.position) < 26:
			art.ping(a.position, false)
	else:
		Yard.did("shoot")
		a.cool = Rider.RATES[a.gun]
	if sounds:
		sounds.play(a.gun, a.chest(), -7 if not a.id else - 10)
	a.fire = 0.15
	launch(a, (at - a.chest()).normalized() * speed, false)
	a.ammo -= 1
	if a.ammo <= 0:
		a.reload_gun()


func launch(a: Rider, v: Vector3, bomb: bool):
	var b = {"by": a, "p": a.chest(), "v": v, "gun": a.gun, "bomb": bomb, "ttl": 1.17 if bomb else 1.4, "mesh": null}
	if art:
		art.tracer(b)
	bolts.append(b)


func projectiles(dt):
	for j in range(bolts.size() - 1, -1, -1):
		var b = bolts[j]
		var a: Rider = b.by
		b.ttl -= dt
		if b.bomb:
			b.v.y -= dt * 16.0
		var end: Vector3 = b.p + b.v * dt
		var o = ray(b.p, end, 9 if b.bomb else 15, [a.get_rid()])
		if o:
			end = o.position
			if b.bomb:
				b.v = b.v.bounce(o.normal) * 0.46
				end += o.normal * 0.025
				if b.v.length() < 0.8:
					b.ttl = 0
			else:
				if o.collider is Rider:
					var foe: Rider = o.collider
					if foe.side != a.side and foe.alive:
						var head := end.y > foe.position.y + foe.tall * 0.81
						var power: float = Rider.POWER[b.gun]
						if b.gun == 4 and end.distance_to(a.position) < 7:
							power *= 1.5
						if head:
							power *= 1.42
						if head and not a.id:
							Yard.did("headshot")
						damage(foe, a, power, "bolt")
				elif o.collider is RigidBody3D:
					o.collider.apply_impulse(b.v * 0.22, end - o.collider.position)
					blast(a, end, 3.4)
				elif art:
					Marks.burst(round_root, end, "sparks", 0.38)
				b.ttl = 0
		b.p = end
		if b.ttl <= 0:
			if b.bomb:
				blast(a, end, 5.2)
			if art:
				b.mesh.queue_free()
			bolts.remove_at(j)
		elif art:
			b.mesh.position = end


func blast(a: Rider, p: Vector3, size: float):
	if sounds:
		sounds.play(5, p, -1)
	Marks.burst(round_root, p, "sparks", 2.3)
	Marks.wave(round_root, p, size, 0.4)
	for b in drums:
		var away := b.position - p
		if away.length() < size:
			b.apply_central_impulse((away.normalized() + Vector3.UP) * 8)
	for other in roster:
		if not other.alive or (other.side == a.side and other != a):
			continue
		var d := p.distance_to(other.chest())
		if d < size and not ray(p, other.chest(), 1):
			damage(other, a, 0.78 - 0.6 * d / size, "blast")
			if a == player and a != other:
				Yard.did("blow up")


func damage(a: Rider, from: Rider, power: float, cause: String):
	if not a.alive:
		return
	if from:
		var dir := flat(a.position - from.position).normalized()
		if a.dash > 0.06:
			if not a.id:
				Yard.did("dodge a strike")
			return
		if a.guard and dir.dot(a.face) < -0.28:
			a.charge = maxf(0, a.charge - power * 0.7)
			if not a.id:
				Yard.did("block")
				if sounds:
					sounds.play(0, a.chest())
			Marks.burst(round_root, a.chest(), "magic", 0.6)
			return
		if rule == 8:
			power = 2.0
		elif from.id and not a.id:
			power *= 0.80 + Yard.hard * 0.20
		a.velocity += dir * (7.6 if cause == "blast" else 1.7) / a.mass_kg
		var soak := minf(power, a.plate)
		if a != from:
			from.dealt += minf(a.hp + a.plate, power)
		a.plate -= soak
		power -= soak
		if not a.id:
			if art:
				art.ping(from.position, true)
			if cause == "blast":
				Yard.did("knocked back")
		elif from == player:
			flash = 0.26
			pop = str(roundi((power + soak) * 100))
			Yard.did("hit")
			if sounds:
				sounds.play(6, player.position, -11)
			if a.velocity.length_squared() > 3:
				Yard.did("moving target")
			Yard.treat("hit " + a.tag)
		Marks.burst(round_root, a.chest(), "sparks", 0.6)
	a.hurt = 0.19
	a.hp = maxf(0, a.hp - power)
	if not a.id and power > 0:
		Yard.hurt(minf(Yard.health, power), cause)
		if sounds:
			sounds.play(11, a.chest())
	if a.hp > 0:
		return
	a.alive = false
	a.death_time = elapsed
	a.place = alive
	alive -= 1
	a.collision_layer = 0
	if crown == a.id:
		crown = -1
		spawn_item(7, ground_at(a.position))
	if a.id:
		Yard.forget(a)
	else:
		Yard.died(cause)
	if from and from != a:
		from.frag += 1
		if from == player:
			Yard.did("down a foe")
			Yard.treat("knocked out " + a.tag)
			if sounds:
				sounds.cue(9)
			say("KO   " + a.tag.to_upper() + "   +3")
	if rule != 8 and a.position.y >= -1:
		spawn_item(6, ground_at(a.position))


func ground_at(p: Vector3) -> Vector3:
	var hit := ray(p + Vector3.UP * 0.4, p - Vector3.UP * 12, 1)
	return hit.position if hit else zone.middle


func assess():
	engaged = false
	var best := INF
	var focus := -1
	for a in roster:
		if not a.side or not a.alive:
			continue
		var d := a.position.distance_to(player.position)
		if a.disguised and a.velocity.length() < 0.8 and d > 4:
			continue
		if d > (15 if rule == 5 else 30) or ray(player.chest(), a.chest(), 9):
			continue
		var value: float = d * (0.58 if a.id == marked else 1.0) * (0.5 if a.id == crown else 1.0)
		if value < best:
			focus = a.id
			best = value
	marked = focus
	engaged = focus >= 0


func wants() -> Array:
	if not player or not player.alive or interval > 0:
		return []
	var p := player.position
	if flat(p - zone.middle).length() > radius - 1.2:
		return [{"what": "escape the tide", "at": zone.middle, "verb": "run", "radius": 0.7}]
	if player.food and player.hp < 0.56 and player.eating <= 0:
		return [{"what": "eat a bun", "press": "b", "verb": "heal"}]
	if player.cell and p.distance_to(home.position) < 15 and flat(home.position - zone.middle).length() < radius - 4 and (not engaged or player.hp < 0.38) and crown != 0:
		return [{"what": "bring cell to pit", "verb": "recharge", "at": home, "radius": 1.2}]
	var l = near_item(player, 0, 60) if not player.gun else null
	if not l and rule == 7 and crown < 0:
		l = near_item(player, 7, 60)
	if not l and not engaged:
		if player.hp < 0.52 and not player.food:
			l = near_item(player, 6, 12)
		elif not equipped and rule != 2:
			l = near_item(player, 0, 11)
		if not l and player.plate < 0.15:
			l = near_item(player, 5, 9)
	if l:
		return [{"what": "take " + LOOT[l.kind], "verb": "take", "at": l.node, "radius": 0.9}]
	if engaged and roster[marked].alive:
		var a := roster[marked]
		return [{"what": "duel " + a.tag, "verb": "shoot", "at": a.chest(), "far": duel_left, "press": "zr" if aim_id == marked and player.loading <= 0 else ""}]
	if crown >= 0 and roster[crown].side:
		return [{"what": "catch crown", "at": roster[crown], "verb": "chase"}]
	var pos := zone.middle
	var best := INF
	for a in roster:
		if not a.alive or not a.side or (a.fire < -0.9 and a.position.distance_to(p) > 12):
			continue
		var d := a.position.distance_to(p)
		if d < best:
			pos = a.position
			best = d
	return [{"what": "track shots" if best < INF else "hold safe ground", "at": pos, "radius": 1.0}]


func duel_left() -> float:
	var a := roster[marked]
	var to := a.chest() - cam.position
	return maxf(0.0, to.length() - 6.0) + 10.0 * (a.hp + a.plate) + 3.0 * (1.0 + cam.basis.z.dot(to.normalized()))
