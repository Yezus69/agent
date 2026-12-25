extends "res://kit/place.gd"

const DIR := [Vector2i.UP, Vector2i.RIGHT, Vector2i.DOWN, Vector2i.LEFT]
const UP := Vector3.UP
var cells := []
var adj := []
var pts := []
var inside := false
var half := 4.0
var gap := 4.0
var wide := 3.6
var dest := 0
const IDS := preload("res://play/find_it/assets.gd").IDS
const SETS := preload("res://play/find_it/stops.gd").SETS
var loc := 0
var exit_room := 0
var exit_face := 2
var specs := []
var ceiling := 4.6
var accent := ""
var room_codes := []
var occupied := {}
var major := []
var minor := []
var thresholds := {}
var pennants := []
var wall_mat := ""
var trim := "wood #664334"
var paving := "wood floor"


func layout(rng: RandomNumberGenerator, stop: int):
	start(rng, {"style": "toon"})
	inside = stop < 16
	loc = stop
	specs = SETS[loc]
	paving = specs[0]
	wall_mat = specs[1]
	trim = ("metal #" if loc in [12, 13, 15, 24, 29] else "wood #")+specs[2]
	accent = "plaster #"+specs[3]
	major = Array(specs[5].split(" "))
	minor = Array(specs[6].split(" "))
	ceiling = rng.randf_range(4.45, 5.1) if loc not in [3, 4, 8, 9, 11, 12, 13] else rng.randf_range(5.6, 6.4)
	half = rng.randf_range(3.85, 4.6) if inside else rng.randf_range(4.8, 5.9)
	gap = rng.randf_range(3.6, 5.4)
	wide = rng.randf_range(3.1, 3.7) if inside else rng.randf_range(3.6, 4.6)
	var side := 1 if rng.randf() < 0.5 else -1
	var corner := Vector2i(side, -1)
	var turn := Vector2i(0, -2) if rng.randf() < 0.5 else Vector2i(0, 0)
	cells = [Vector2i.ZERO, Vector2i.UP, corner, turn+Vector2i(side, 0), turn]
	if turn == Vector2i.ZERO:
		cells[4] = Vector2i(-side, -1)
	var n := 6 + roundi(Yard.hard*3) + rng.randi_range(0, 1)
	while cells.size() < n:
		var c: Vector2i = cells[rng.randi_range(1, cells.size()-1)] + DIR[rng.randi()%4]
		if not c in cells and c.y <= 0 and absi(c.x) < 4:
			cells.append(c)
	for i in cells.size():
		adj.append([])
		for d in DIR:
			var j := cells.find(cells[i]+d)
			if j >= 0 and (j != 0 and i != 0 or j+i == 1 or j+i == 3):
				adj[i].append(j)
		var h := 0.0
		if i > 1:
			h = (1.0 if rng.randf() < 0.62 else 0.0)*rng.randf_range(1.75, 2.55)
		var p := vec(cells[i])*(half*2+gap)+UP*h
		pts.append(p)
		Yard.spot(str(i), p, 1.55)
	var choices := []
	for i in range(3, cells.size()):
		if cells[i].x != 0 and absi(cells[i].x) >= absi(cells[i].y):
			choices.append(i)
	if choices.is_empty(): choices = [3]
	dest = choices[rng.randi()%choices.size()]
	var codes := range(cells.size())
	for i in cells.size():
		room_codes.append(specs[4]+" "+str(codes.pop_at(rng.randi()%codes.size())+1))
		occupied[i] = []


func furnish():
	for i in cells.size():
		for j in adj[i]:
			if j > i: join(i, j)
	for i in cells.size():
		build_room(i)
	if not inside and seen: skyline()
	done(false)


func vec(c: Vector2i) -> Vector3:
	return Vector3(c.x, 0, c.y)


func join(i: int, j: int):
	var d := vec(cells[j]-cells[i])
	var a: Vector3 = pts[i]+d*half
	var b: Vector3 = pts[j]-d*half
	var key := "%d/%d"%[i, j]
	Yard.spot(key, (a+b)/2, 1.3)
	Yard.road(str(i), key)
	Yard.road(key, str(j))
	var yaw := atan2(d.x, d.z)
	var along := d.cross(UP)
	var low := minf(a.y, b.y)
	var width := wide if inside or i == 0 else r.randf_range(2.75, minf(half*1.65, wide*1.8))
	width = minf(width, half*1.2)
	thresholds[Vector2i(i, j)] = width
	if absf(b.y-a.y) > 0.025:
		stairs(a if a.y < b.y else b, b if b.y > a.y else a, width, paving, {"rail": "" if inside else "both", "rails": trim, "kind": "planks"})
	else:
		box((a+b)*0.5-UP*0.35, Vector3(width, 0.35, gap), paving, yaw)
		if not inside:
			for side in [-1, 1]:
				var k: Vector3 = along*width*side*0.49
				railing([a+k, b+k], trim, "planks")
	if not inside and i == 0 and j == 3:
		for v in [-1, 1]:
			var screen: Vector3 = a.lerp(b, 0.37)+along*v*(width*0.5+0.14)
			var height := maxf(a.y, b.y)+3.5
			screen.y = 0
			box(screen, Vector3(0.26, height, gap*0.78), wall_mat, yaw)
			box(screen+UP*height, Vector3(0.41, 0.2, gap*0.78), trim, yaw, "", false)
			if seen: beam(a+along*v*(width*0.5)+UP*1.3, b+along*v*(width*0.5)+UP*1.3, 0.1, 0.12, trim)
	if inside:
		var high := maxf(a.y, b.y)+ceiling
		for side in [-1, 1]:
			box((a+b)*0.5+along*(wide*0.5+0.13)*side-UP*(a.y+b.y)*0.5+UP*low, Vector3(0.26, high-low, gap), wall_mat, yaw)
		box((a+b)*0.5+UP*(high-(a.y+b.y)*0.5), Vector3(wide+0.5, 0.3, gap), trim, yaw)

		for side in [-1.0, 1.0]:
			var post: Vector3 = along*wide*0.49*side
			beam(a+post+UP, b+post+UP, 0.09, 0.13, trim)
			beam(a+post, b+post, 0.08, 0.3, trim)
		ceiling_lamp((a+b)*0.5+UP*(high-(a.y+b.y)*0.5), Color("ffe4ab"), 1.45, 6.0)
	elif seen:
		viaduct(a, b, d, width)
		for s in [-1, 1]:
			var e: Vector3 = (a+b)*0.5 + along*width*0.44*s
			box(e-UP*(e.y+4.5), Vector3(0.35, e.y+4.3, 0.35), trim, 0, "", false)


func reserve(i: int, k: int) -> Vector3:
	occupied[i].append(k)
	return pts[i]+vec(DIR[k]+DIR[(k+1)%4])*(half*0.54)


func route_to(i: int, j: int) -> Array:
	var frontier := [[i]]
	var done_ := [i]
	while frontier:
		var way: Array = frontier.pop_front()
		if way.back() == j: return way
		for next in adj[way.back()]:
			if next not in done_:
				done_.append(next)
				frontier.append(way+[next])
	return []


func build_room(i: int):
	var p: Vector3 = pts[i]
	var span := half*2
	box(p-UP*0.42, Vector3(span, 0.42, span), paving)
	if inside:
		box(p+UP*ceiling, Vector3(span, 0.3, span), "plaster #ffe3b7")
		if seen:
			for k in [-1, 1]:
				for axis in [Vector3.RIGHT, Vector3.BACK]:
					box(p+axis*k*half*0.66+UP*(ceiling-0.24), Vector3(span, 0.24, 0.24), trim, atan2(axis.x, axis.z), "", false)
			chamber(i, p)
			var hue := Color(specs[3])
			if loc in [5, 6, 12, 13, 15]:
				for d in DIR:
					inlay(p+vec(d)*1.67, 3.5, 0.085, accent, atan2(d.x, d.y))
			else:
				rug(p, Vector2(half*1.07, half*1.24), hue)
			if loc in [3, 7, 8, 9]:
				scenery("chandelier", p+UP*(ceiling-1.63), 0, 1.63, "none")
				lamp(p+UP*(ceiling-1.58), Color("ffda8f"), 4.0, 10)
			else:
				ceiling_lamp(p+UP*ceiling, Color("fff3e2") if loc in [6, 13, 15] else Color("ffdcaa"), 2.9, 9.0)
	else:
		box(p-UP*(p.y+6), Vector3(span-0.2, p.y+5.6, span-0.2), "stone wall" if loc not in [16, 18, 19, 22, 25, 28, 30] else "rock cliff")
		if seen: plaza(i, p)
	for k in 4:
		var dir: Vector2i = DIR[k]
		var d := vec(dir)
		var yaw := atan2(d.x, d.z)
		var right := d.cross(UP)
		var j := cells.find(cells[i]+dir)
		var opened: bool = j in adj[i]
		var hole: float = thresholds[Vector2i(mini(i, j), maxi(i, j))] if opened else 0.0
		var a := p + d*half
		if inside:
			housewall(a, yaw, d, right, hole, i, k, j)
		else:
			rim(a, yaw, d, right, hole, i, k, j)
		if k not in occupied[i]:
			corner_set(i, k, p, d, right)


func inlay(p: Vector3, w: float, l: float, mat, angle := 0.0):
	box(p+UP*0.008, Vector3(w, 0.012, l), mat, angle, "bflrk", false)


func plaza(i: int, p: Vector3):
	var path := "paving"
	if loc in [16, 18, 19, 22, 26, 28, 31]: path = "grass path"
	elif loc in [20, 29]: path = "wood floor"
	elif loc in [21, 23, 24, 27]: path = "stone tiles"
	elif loc in [25, 30]: path = "gravel"
	var w := wide*0.77
	for j in adj[i]:
		var d := vec(cells[j]-cells[i])
		inlay(p+d*(half+w*0.5)*0.5, w, half-w*0.5, path, atan2(d.x, d.z))
	inlay(p, w, w, path)
	if loc in [17, 20, 21, 23, 24, 27, 29, 31]:
		for s in [-1, 1]:
			for y in [0.0, PI/2]:
				inlay(p+Vector3.BACK.rotated(UP, y)*s*(w/2+0.08), w+0.25, 0.08, accent, y)
	if i == 0 or i%2 == 0:
		lamp(p+UP*3.7, Color("ffdf9f"), 1.5, 8)


func housewall(a: Vector3, yaw: float, d: Vector3, right: Vector3, hole: float, i: int, k: int, j: int):
	var wall := wall_mat
	var length := half-hole*0.5
	for s in [-1, 1]:
		var mid: Vector3 = a+right*s*(half*0.5+hole*0.25)
		box(mid, Vector3(length, ceiling+0.05, 0.26), wall, yaw)
		if not seen: continue
		for rail in [[0.0, 0.25, 0.42, trim], [0.23, 0.76, 0.32, "wood #"+specs[2]], [0.98, 0.075, 0.4, accent], [1.06, 0.07, 0.42, trim], [ceiling-0.32, 0.34, 0.47, trim], [ceiling-0.42, 0.1, 0.36, accent]]:
			box(mid+UP*rail[0], Vector3(length, rail[1], rail[2]), rail[3], yaw, "", false)
		if not hole:
			box(mid-d*0.14, Vector3(0.105, 1.02, 0.14), accent, yaw, "", false)
	if hole:
		var head := ceiling-0.68 if loc in [4, 8, 9, 13] else 3.54
		box(a+UP*head, Vector3(hole, ceiling-head, 0.3), wall, yaw)
		if seen:
			box(a+UP*(head-0.18), Vector3(hole+0.84, 0.23, 0.56), trim, yaw, "", false)
			box(a+UP*(head+0.05), Vector3(hole+1.0, 0.075, 0.62), accent, yaw, "", false)
			for s in [-1, 1]:
				var col: Vector3 = a+right*s*(hole/2+0.11)
				box(col, Vector3(0.32, head, 0.49), trim, yaw, "", false)
				for h in [0.04, head-0.46]:
					box(col+UP*h, Vector3(0.47, 0.27, 0.61), accent, yaw, "", false)
				if loc in [3, 7, 8, 9, 10, 11]:
					torch(col-d*0.26+UP*2.02, -d, Color("ffac61"), s == 1)
				elif loc in [5, 6, 12, 13, 15]:
					box(col-d*0.26+UP*1.42, Vector3(0.1, 1.25, 0.08), glow(Color(specs[3]), 2.2), yaw, "", false)
			signboard(a-d*0.34+UP*(head+0.04), yaw, room_codes[j])
	elif not (i == exit_room and k == exit_face):
		set_wall(a, d, right, yaw, i, k)


func set_wall(a: Vector3, d: Vector3, right: Vector3, yaw: float, i: int, k: int):
	var entry: PackedStringArray = major[(i+k)%major.size()].split(":")
	var what: String = entry[0]
	var tall := float(entry[1])
	var dims := bounds(what, tall)
	var at := a-d*(0.26+dims.z*0.5)
	scenery(what, at, yaw, tall)
	if not seen: return
	if what in ["oakdesk", "lab", "benchwork", "desk", "school"]:
		scenery("control" if what == "lab" else "texts", at+UP*tall, yaw, 0.47 if what == "lab" else 0.25, "none")
	var panel: String = specs[7]
	var rise := maxf(2.45, tall+0.92)
	if panel in ["space", "steam", "freight", "medical", "port", "stars"] or (k+i)%2 == 1:
		if rise+0.8 < ceiling-0.2: window_frame(a-d*0.16+UP*rise, right, d, yaw, panel)
	elif rise+0.78 < ceiling-0.4:
		if panel == "blackboard":
			box(a-d*0.18+UP*(rise-0.67), Vector3(2.8, 1.34, 0.1), trim, yaw, "", false)
			box(a-d*0.23+UP*(rise-0.58), Vector3(2.59, 1.18, 0.05), "plaster #214233", yaw, "", false)
			letters(a-d*0.276+UP*rise, yaw, "A   B   C      +      1   2   3", 0.009)
		else:
			scenery("painting" if panel == "painting" else "picture", a-d*0.18+UP*(rise-0.65), yaw, 1.28, "none")


func window_frame(at: Vector3, right: Vector3, d: Vector3, yaw: float, panel: String):
	var c := Color("9ee6ff") if panel in ["steam", "space", "medical", "stars", "port"] else Color("ffe6ba")
	box(at+UP*-0.68, Vector3(2.48, 1.36, 0.06), glow(c, 1.21), yaw, "", false)
	for k in [-1, 1]:
		box(at+UP*(0.72*k-0.055), Vector3(2.8, 0.11, 0.3), trim, yaw, "", false)
	for k in [-2, -1, 0, 1, 2]:
		box(at+right*k*0.62-UP*0.72, Vector3(0.09, 1.44, 0.19), trim, yaw, "", false)
	box(at+UP*0.25, Vector3(2.48, 0.065, 0.19), trim, yaw, "", false)
	lamp(at-d*0.82, c, 1.58, 6.1, false)


func rim(a: Vector3, yaw: float, d: Vector3, right: Vector3, hole: float, i: int, k: int, j: int):
	var length := half-hole*0.5
	if i == 0:
		transom(a, yaw, right, d, hole)
	for s in [-1, 1]:
		var mid: Vector3 = a+right*s*(half*0.5+hole*0.25)
		var edge := right*length*0.5
		if (i == 0 and k != 0 and not hole) or (i == exit_room and k == exit_face):
			box(mid, Vector3(length, 3.28, 0.28), wall_mat, yaw)
			box(mid+UP*3.28, Vector3(length, 0.19, 0.6), trim, yaw, "", false)
		else:
			railing([mid-edge, mid+edge], trim, "wall" if loc in [17, 22, 23, 26, 28] else "planks", 0.94)
	if seen and (i == 0 or i == exit_room and k == exit_face) and (not hole or i == 0):
		facade(a, d, right, yaw, length, i, k)
	if hole:
		if i == 0 or i == 1 or loc in [17, 21, 23, 24, 26, 29]: block(a+UP*3.04-d*0.49, Vector3(hole+0.65, 1.23, 1.47), yaw)
		if i == 0:
			for s in [-1, 1]:
				box(a+right*s*(half*0.5+hole*0.25), Vector3(length, 3.3, 0.27), wall_mat, yaw)
		for s in [-1, 1]:
			var foot: Vector3 = a+right*s*(0.5*hole+0.19)
			if i == 0 or i == 1 or loc in [17, 21, 23, 24, 26, 29]:
				box(foot, Vector3(0.34, 3.62, 0.39), trim, yaw)
				if seen:
					for h in [0.0, 3.23]:
						box(foot+UP*h, Vector3(0.58, 0.3, 0.56), accent, yaw, "", false)
			elif s == 1:
				lamp_post(foot, 3.22)
		if seen:
			if i == 0 or i == 1 or loc in [17, 21, 23, 24, 26, 29]:
				box(a+UP*3.48, Vector3(hole+1.48, 0.27, 0.54), trim, yaw, "", false)
				box(a+UP*3.75, Vector3(hole+1.73, 0.12, 0.75), accent, yaw, "", false)
				signboard(a-d*0.52+UP*4.01, yaw, room_codes[j], room_codes[i])
				if loc in [21, 24, 31, 30, 18, 23]:
					awning(a, yaw, hole, d, right)
				else:
					bunting(a-d*0.15, right, hole)
				lamp(a-d+UP*2.8, Color("ffc988"), 2.8, 7.5)
			else:
				signboard(a+right*(0.5*hole+0.19)-d*0.18+UP*2.28, yaw, room_codes[j], room_codes[i])
	elif not (i == exit_room and k == exit_face):
		var def: PackedStringArray = major[(i+k)%major.size()].split(":")
		var h := float(def[1])
		var dims := bounds(def[0], h)
		var at := a-d*(dims.z*0.5+0.27)
		scenery(def[0], at, yaw, h)
		if def[0] == "firepit" and seen:
			flame(at+UP*0.33, 0.94)
			lamp(at+UP, Color("ff9d52"), 4, 6)
		if seen and def[0] == "booth":
			scenery("fruit", at+UP*(h*0.328), yaw, 0.23, "none")


func awning(a: Vector3, yaw: float, hole: float, d: Vector3, right: Vector3):
	var w := (hole+1.34)/13.0
	for n in range(-6, 7):
		var mat := accent if n%2 == 0 else "fabric #fff3ca"
		var x := a+right*w*n+UP*3.74
		var lip := x-d*1.23-UP*0.62
		beam(x, lip, w+0.005, 0.075, mat)
		box(lip-UP*0.19, Vector3(w, 0.22, 0.06), mat, yaw, "", false)


func bunting(a: Vector3, right: Vector3, hole: float):
	if pennants.is_empty():
		for tint in [specs[3], "ffcc64", "519da7"]:
			var cloth := ShaderMaterial.new()
			cloth.shader = preload("res://play/find_it/pennant.gdshader")
			cloth.set_shader_parameter("dye", Color(tint))
			pennants.append(cloth)
	var pole := a+UP*3.37
	for k in 10:
		var p: Vector3 = pole + right*hole*(k*0.1-0.5)
		var t := p+right*hole*0.1
		p.y -= sin(PI*k/10)*0.5
		t.y -= sin(PI*(k+1)/10)*0.5
		beam(p, t, 0.04, 0.04, trim)
		var mat: Material = pennants[k%3]
		tri(mat, p, t, (p+t)*0.5-UP*0.4)
		tri(mat, t, p, (p+t)*0.5-UP*0.4)


func corner_set(i: int, k: int, p: Vector3, d: Vector3, right: Vector3):
	var def: PackedStringArray = minor[(i+k+r.randi()%minor.size())%minor.size()].split(":")
	var height := float(def[1])
	var tree_ := height > 3.5
	var place_at := p+(d+right)*(half-(1.27 if not inside else 1.05))
	var yaw := atan2((d+right).x, (d+right).z)
	var size := bounds(def[0], height)
	if not tree_ and maxf(size.x, size.z) > 1.6:
		height *= 1.6/maxf(size.x, size.z)
	scenery(def[0], place_at, yaw, height, "trunk" if tree_ else "box")
	if not seen or inside: return
	if loc in [16, 18, 19, 22, 23, 25, 26, 28, 30, 31]:
		for near_ in [d, right]:
			var base: Vector3 = place_at-near_*1.29
			var fruit := "cap" if loc in [16, 19, 28] else "squash" if loc == 18 else "yellow" if k%2 == 0 else "pink"
			scenery("blossom" if tree_ else "bush", base, yaw, 0.78, "none")
			for n in 3:
				scenery(fruit, base+(d+right)*-0.55+near_*(n-1)*0.43, yaw+n*1.8, 0.38 if n != 1 else 0.52, "none")


func bounds(key: String, h: float) -> Vector3:
	return size_of(Lib.find(IDS[key])[0], h)


func scenery(key: String, p: Vector3, yaw: float, h: float, solid := "box"):
	prop(Lib.find(IDS[key])[0], p, yaw, h, solid)


func skyline():
	var water := loc in [20, 22, 24, 26, 27, 29]
	var level := -2.65
	var ground := "grass" if loc not in [17, 25, 30] else paving
	if water:
		var sea := StandardMaterial3D.new()
		sea.albedo_color = Color("329eb4")
		sea.roughness = 0.27
		box(UP*(level-0.3), Vector3(260, 0.3, 260), sea, 0, "bflrk", false)
	else:
		box(UP*(level-0.3), Vector3(260, 0.3, 260), ground, 0, "bflrk", false)
	var placed := []
	var landmark: String = specs[7]
	var pitch := half*2+gap
	for i in cells.size():
		for d in DIR:
			var c: Vector2i = cells[i]+d
			if c in cells or c in placed: continue
			placed.append(c)
			var pt := vec(c)*pitch
			var yaw := atan2(d.x, d.y)
			var size := bounds(landmark, 1.0)
			var high := minf(16.0, pitch*0.87/maxf(size.x, size.z))
			if landmark == "train": yaw += PI/2
			if (placed.size()+i)%3 != 0:
				if water and landmark != "ship":
					box(pt+UP*(level-0.4), Vector3(pitch*0.94, 2.45, pitch*0.94), "stone wall", 0, "", false)
					scenery(landmark, pt+UP*(level+2.05), yaw, high, "none")
				else:
					scenery(landmark, pt+UP*(level-0.17), yaw, high, "none")
			elif not water:
				for u in [-1, 1]:
					scenery("pine" if loc != 25 else "banana", pt+UP*level+Vector3(u*2, 0, u*2), yaw, 8.2, "none")
	for k in 26:
		var p := Vector3.BACK.rotated(UP, TAU*k/26.0)*(77+12*sin(k*3.44))
		prop(Lib.find("medieval_hexagon/mountain_a")[0], p+UP*(level-4.0), float(k), 10+fmod(17.3*k, 14.0), "none")


func signboard(p: Vector3, yaw: float, word: String, rear := ""):
	box(p-UP*0.32, Vector3(2.32, 0.64, 0.13), "wood #233046", yaw, "", false)
	for y in [-0.32, 0.27]:
		box(p+UP*y, Vector3(2.46, 0.06, 0.16), accent, yaw, "", false)
	letters(p-Vector3.BACK.rotated(UP, yaw)*0.083, yaw, word.to_upper(), 0.0085)
	if rear: letters(p+Vector3.BACK.rotated(UP, yaw)*0.083, yaw+PI, rear.to_upper(), 0.0085)


func letters(p: Vector3, yaw: float, word: String, scale_: float):
	var label := Label3D.new()
	label.text = word
	label.font = Lib.font("fonts/lilitaone-regular")
	label.font_size = 48
	label.pixel_size = scale_
	label.position = p
	label.rotation.y = yaw+PI
	label.outline_size = 6
	label.modulate = Color("ffefbf")
	label.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(label)


func outlet(room: int, side_: int):
	exit_room = room
	exit_face = side_
	var d := vec(DIR[side_])
	return pts[room]+d*(half-0.52)


func chamber(i: int, p: Vector3):
	var high := ceiling-0.35
	match loc:
		3, 4, 8, 9:
			for k in 4:
				var d := vec(DIR[k])
				var along := d.cross(UP)
				for sign_ in [-1.0, 1.0]:
					var hang: Vector3 = p+d*(half-0.25)+along*sign_*(half-0.87)+UP*(high-1.76)
					box(hang, Vector3(0.73, 1.65, 0.095), accent, atan2(d.x, d.z), "", false)
					for h in [0.11, 1.42]:
						box(hang+UP*h, Vector3(0.75, 0.075, 0.13), "metal #ecbb64", atan2(d.x, d.z), "", false)
					var mid := hang+UP*0.79-d*0.063
					quad("metal #f6dc9d", mid-along*0.22, mid-UP*0.42, mid+along*0.22, mid+UP*0.42)
		5, 10, 11, 12, 13, 15:
			for v in [-1, 1]:
				var a: Vector3 = p+UP*(high-0.18)+Vector3(v*2.27, 0, -half)
				var z := Vector3.BACK*half*2
				beam(a, a+z, 0.28, 0.32, "rusty metal" if loc != 11 else trim)
				beam(a-Vector3.RIGHT*0.36, a+z-Vector3.RIGHT*0.36, 0.15, 0.18, accent)
				for n in 4:
					box(a+z*(0.12+0.25*n)-Vector3(0.18, 0.2, 0), Vector3(0.78, 0.23, 0.13), trim, 0, "", false)
			if loc == 15:
				for k in [-1, 1]:
					box(p+Vector3(1.55*k, high-0.1, 0), Vector3(0.09, 0.08, 2*half), glow(Color("61eafd"), 2.2), 0, "", false)
		0, 1, 2, 6, 7, 14:
			for k in 4:
				var d := vec(DIR[k])
				var along := d.cross(UP)
				if loc == 2 or loc == 7:
					bunting(p+d*(half-0.38)+UP*(high-3.41), along, half*1.92)
				else:
					box(p+d*(half-0.24)+UP*(high-0.44), Vector3(half*2, 0.076, 0.13), accent, atan2(d.x, d.z), "", false)


func facade(a: Vector3, d: Vector3, right: Vector3, yaw: float, length: float, i: int, k: int):
	var centre := a-d*0.155
	if i == exit_room and k == exit_face:
		for s in [-1, 1]:
			var side: Vector3 = centre+right*s*1.74
			box(side, Vector3(0.32, 3.4, 0.35), trim, yaw, "", false)
			box(side+UP*2.08-d*0.19, Vector3(0.24, 0.6, 0.25), glow(Color("ffc493"), 2.5), yaw, "", false)
			box(side+UP*2.68-d*0.19, Vector3(0.37, 0.13, 0.35), trim, yaw, "", false)
	if i != 0: return
	for n in [-1, 1]:
		var edge: Vector3 = a+right*n*(half-0.22)
		box(edge, Vector3(0.28, 3.44, 0.29), trim, yaw, "", false)
		var panel: Vector3 = centre+right*n*(half-length*0.53)
		for h in [0.04, 0.4, 2.95]:
			box(panel+UP*h, Vector3(length, 0.16 if h < 1.0 else 0.11, 0.15), trim, yaw, "", false)
		if k == 0:
			var post_s: Vector3 = panel+UP*1.23
			box(post_s, Vector3(0.88, 1.46, 0.07), accent, yaw, "", false)
			for h in [0.09, 1.32]:
				box(post_s+UP*h, Vector3(0.91, 0.05, 0.096), "fabric #ffeab0", yaw, "", false)
			var letter := post_s+UP*0.73-d*0.067
			box(letter-UP*0.2, Vector3(0.6, 0.4, 0.06), "plaster #fff1cd", yaw, "", false)
			for sign_ in [-1, 1]:
				beam(letter+UP*0.16+right*sign_*0.28-d*0.045, letter-UP*0.07-d*0.045, 0.05, 0.035, trim)
		elif k != 2 and loc not in [17, 25, 28]:
			window_frame(panel+UP*2.09, right, d, yaw, "port")


func viaduct(a: Vector3, b: Vector3, axis: Vector3, width: float):
	var side := axis.cross(UP)
	var yaw := atan2(axis.x, axis.z)
	var n := maxf(a.y, b.y)
	if loc in [16, 19, 26, 28, 30]:
		for k in 3:
			var mid := a.lerp(b, k*0.4+0.1)
			for sign_ in [-1, 1]:
				var foot: Vector3 = mid+side*sign_*width*0.5
				box(foot, Vector3(0.16, n+3.68-foot.y, 0.21), trim, yaw, "", false)
			var peak := Vector3(mid.x, n+3.65, mid.z)
			box(peak, Vector3(width+0.75, 0.15, 0.26), trim, yaw, "", false)
			if k != 1:
				for sign_ in [-1, 1]:
					var bush: Vector3 = peak+side*(width*0.49)*sign_+UP*0.05
					scenery("blossom" if loc != 28 else "bush", bush, yaw, 0.76, "none")
		for sign_ in [-1, 1]:
			var across: Vector3 = (a+b)*0.5+side*width*0.4*sign_
			across.y = n+3.78
			box(across, Vector3(0.18, 0.13, gap), trim, yaw, "", false)
	elif loc in [20, 21, 23, 24, 27, 29, 31]:
		for k in 2:
			var mid := a.lerp(b, 0.35+k*0.3)
			for sign_ in [-1, 1]:
				var y: Vector3 = mid+side*sign_*(width*0.5-0.05)
				if sign_ != (-1 if k == 0 else 1): continue
				box(y, Vector3(0.19, 1.27, 0.19), trim, yaw, "", false)
				box(y+UP*1.27, Vector3(0.23, 0.34, 0.23), glow(Color("ffd997"), 1.75), yaw, "", false)
				box(y+UP*1.61, Vector3(0.29, 0.14, 0.29), trim, yaw, "", false)
				lamp(y+UP*1.45, Color("ffda93"), 1.25, 4.3)

func transom(a: Vector3, yaw: float, right: Vector3, d: Vector3, hole: float):
	box(a+UP*3.28, Vector3(half*2, 1.46, 0.26), wall_mat, yaw)
	if not seen: return
	box(a+UP*4.68, Vector3(half*2+0.29, 0.16, 0.58), trim, yaw, "", false)
	box(a+UP*4.52, Vector3(half*2+0.22, 0.12, 0.49), accent, yaw, "", false)
	for s in [-1, 1]:
		var post: Vector3 = a+right*(half-0.22)*s
		box(post+UP*3.28, Vector3(0.31, 1.43, 0.38), trim, yaw, "", false)
		var step_: float = (half-hole*0.5)/5.0
		for i in 3:
			var mark: Vector3 = post-right*s*step_*(i+1)-d*0.15+UP*3.98
			quad(accent, mark-right*0.21, mark-UP*0.28, mark+right*0.21, mark+UP*0.28)
