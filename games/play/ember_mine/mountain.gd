extends RefCounted

const AIR = 0
const SOIL = 1
const ROCK = 2
const ORE = 3
const GEM = 4
const LAVA = 5
const WALL = 6
const RUIN = 7
const GRASS = 8
const RUBBLE = 9
const W = 23
const HP = [0, 2, 4, 3, 4, 0, 0, 0, 2, 2]
const NAMES = ["", "Soil", "Granite", "Gold ore", "Sunstone", "Lava", "Bedrock", "Shrine", "Turf", "Debris"]
const ZONES = ["Root Hollow", "Glasswater", "Lost Choir", "The Crucible"]
var tiles := {}
var damage := {}
var stairs := {}
var boards := {}
var water := {}
var lamps := {}
var depths := []
var hearts := []
var caverns := []
var nests := []
var top := 0
var shop := Vector2i.ZERO
var ores := {}
var ends := []
var flow := {}

func create(r: RandomNumberGenerator):
	shop.x = r.randi_range(4, 6) * (1 if r.randf() < 0.5 else -1)
	var start = 1
	var s = 1 if r.randf() < 0.5 else -1
	for level in 4:
		var dock = start + r.randi_range(2, 4)
		depths.append(dock)
		var d = dock + r.randi_range(3, 5) + roundi(Yard.hard * 2)
		if level > 0 and (r.randf() < 0.7 or level == 2):
			s *= -1
		var h = Vector2i((r.randi_range(12, 15) + roundi(3 * Yard.hard) + level / 2) * s, d)
		hearts.append(h)
		var end = d + r.randi_range(1, 2)
		ends.append(end)
		for y in range(start, end + 1):
			for x in range(-W, W + 1):
				var p = Vector2i(x,y)
				var t = SOIL if r.randf() < 0.68 - 0.17 * level else ROCK
				if y == 1:
					t = GRASS
				elif x != 0 and r.randf() < 0.135:
					t = GEM if r.randf() < 0.13 else ORE
				if x == 0 and y > dock:
					t = WALL
				tiles[p] = t
		for j in range(5):
			var width = r.randi_range(1, 3)
			var c = Vector2i(-s * r.randi_range(4, W - 3), r.randi_range(dock, end - 1))
			if j == 0:
				c = Vector2i(s * r.randi_range(5, absi(h.x) - 5), r.randi_range(dock, d - 1))
			if j == 1:
				c = Vector2i(s * r.randi_range(5, absi(h.x) - 4), dock - 1)
			caverns.append(c)
			var high = r.randi_range(1,3)
			for i in range(-width, width + 1):
				for dy in range(mini(c.y - start, high + int(absi(i) < width))):
					tiles[c + Vector2i(i,-dy)] = AIR
			if j == 0 or j == 3:
				nests.append([c, false])
			var well = c + Vector2i(r.randi_range(-width,width),1)
			if j % 2 == 0 and level > 0:
				tiles[well] = LAVA
			elif j > 0 or level == 0:
				tiles[well] = AIR
				water[well] = 4
		var dockside = Vector2i(0,dock)
		for i in [-1,1]:
			tiles[dockside + Vector2i(i,0)] = AIR
			tiles[dockside + Vector2i(i,1)] = ROCK
			tiles[dockside + Vector2i(2*i,0)] = ORE
		for i in range(-2, 3):
			for j in range(r.randi_range(2, 3)):
				tiles[h + Vector2i(i,-j)] = AIR
			tiles[h + Vector2i(i,1)] = RUIN
		tiles[h + Vector2i(s*3,0)] = GEM
		tiles[h - Vector2i(s*3,0)] = ORE
		tiles[h - Vector2i(s*3,1)] = ORE
		nests.append([h + Vector2i(s,-1), false])
		nests.append([h + Vector2i(-s*6,1), true])
		if level > 0 or Yard.hard > 0.5:
			nests.append([Vector2i(-s * 6,d), true])
		start = end + 1
	top = ends[3] + 1
	for x in range(1,absi(shop.x)+2):
		tiles[Vector2i(signi(shop.x)*x,1)] = RUIN
	for p in water.keys():
		if tile(p) != AIR:
			water.erase(p)
		elif tile(p+Vector2i.DOWN)==AIR:
			flow[p]=true
	for p in tiles:
		if tiles[p] == ORE or tiles[p] == GEM:
			ores[p] = true
	extend(0)

func extend(level):
	for y in range(depths[level] + 1):
		var p = Vector2i(0,y)
		tiles[p] = AIR
		damage.erase(p)
		water.erase(p)
	boards[Vector2i(0,depths[level])] = true

func zone(depth):
	for n in 4:
		if depth <= ends[n]:
			return n
	return 3

func tile(p: Vector2i) -> int:
	if absi(p.x) > W or p.y < 0:
		return WALL
	if p.y == 0:
		return AIR
	return tiles.get(p, WALL)

func hp(p: Vector2i, level: int) -> int:
	var t = tile(p)
	if t == AIR:
		return 0
	if HP[t] == 0 or zone(p.y) > level:
		return 1000
	return maxi(1, HP[t] + zone(p.y) - level + int(Yard.hard > 0.7 and t == ROCK)) - damage.get(p,0)

func holds(p: Vector2i) -> bool:
	return p.x == 0 or p.y == 0 and p == shop or tile(p + Vector2i.DOWN) != AIR or boards.has(p) or stairs.has(p)

