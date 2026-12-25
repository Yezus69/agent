extends RefCounted

const PITCH = 24.0
const DIR = [Vector2i.UP, Vector2i.RIGHT, Vector2i.DOWN, Vector2i.LEFT]
const TOOLS = ["Spring", "Hook", "Crab", "Ballast", "Prism", "Frost", "Magnet"]
const NAMES = ["Ivory Pool", "Glass Orchard", "Low Water", "Moon Vault", "Silent Nave", "Gilt Reef",
	"The Crossing", "Shell Works", "Lily Court", "Amber Pit", "Shark Gate", "Windless", "Tide Archive",
	"Spindle", "Salt Market", "Pale Wood", "Lantern Hall", "Night Garden", "Crown Jetty", "Fathoms",
	"Black Opal", "Dusk Well", "Pearl Mill", "Kiln", "North Star"]
const INK = [0x35ccce, 0xb892ff, 0xff9452, 0x75de82, 0xf68394, 0x609cff, 0xffcc65]
const STYLES = {
	"garden":["Glass Orchard","Lily Court","Pale Wood","Night Garden"],
	"works":["Spindle","Shell Works","Pearl Mill","Kiln","Amber Pit"],
	"pool":["Ivory Pool","Gilt Reef","Low Water","Fathoms","Shark Gate","Dusk Well"],
	"archive":["Salt Market","Tide Archive","Windless"],
	"choir":["Stone Choir","Veiled Choir","Seventh Bell","Silent Nave"]}
var rooms := []
var edges := []
var cells := {}
var tools := []
var prizes := []
var names := []
var colors := []
var r: RandomNumberGenerator
var helmet: bool

func shuffle(list: Array) -> Array:
	var a = list.duplicate()
	for i in range(1, a.size()):
		var j = r.randi_range(0, i)
		var temp = a[j]
		a[j] = a[i]
		a[i] = temp
	return a

func generate(rng: RandomNumberGenerator):
	r = rng
	helmet = r.randf() < 0.45
	names = shuffle(NAMES)
	colors = shuffle(INK)
	var tools_a = shuffle([1,5,6])
	var tools_b = shuffle([0,2,3,4])
	tools = [tools_a.pop_back(), tools_b.pop_back()] + shuffle(tools_a + tools_b).slice(0,3)
	while not attempt():
		pass
	for e in edges:
		e.a = rooms[e.i].p + e.d * 6.6
		e.b = rooms[e.j].p - e.d * 6.6
		e.mid = (e.a + e.b) * 0.5
		e.side = e.d.cross(Vector3.UP)
		e.visited = false
		e.node = Node3D.new()
		e.node.position = e.a
		e.node.basis = Basis(-e.side, Vector3.UP, e.d)
	for k in prizes.size():
		rooms[prizes[k]].prize = k
	for room in rooms:
		if room.id > 1 and room.prize < 0:
			room.hot = r.randf() < 0.24 + 0.27 * Yard.hard
		room.ink = Color.hex((colors[room.sector] << 8) + 255)
		room.height = r.randf_range(7.1,11.5)
		room.motif = "sky"
		for theme in STYLES:
			if room.title in STYLES[theme]: room.motif = theme
		if room.hot: room.motif = "kiln"

func attempt() -> bool:
	rooms = []
	edges = []
	cells = {}
	prizes = []
	add(Vector2i.ZERO,0,0)
	for n in range(1,8):
		var src = [0] if n == 1 else range(1,n)
		if not attach(src, 1, 0, -1):
			return false
	var leaves = shuffle(range(2,8))
	leaves.sort_custom(func(a,b): return rooms[a].links.size() < rooms[b].links.size())
	prizes = leaves.slice(0,2)
	var bases = [0,0,2,1,0,0]
	for k in 6:
		var src = []
		for room in rooms:
			if room.id > 0 and room.sector == bases[k]:
				src.append(room.id)
		if not attach(src, 2 if k == 5 else 3, k+1, tools[k] if k < 5 else 7):
			return false
		prizes.append(rooms.size()-1)
	rooms[0].title = "Diving Bell"
	rooms[19].title = "Stone Choir"
	rooms[22].title = "Veiled Choir"
	rooms[24].title = "Seventh Bell"
	for a in rooms:
		for d in [Vector2i.RIGHT,Vector2i.UP]:
			var b = cells.get(a.cell + d, -1)
			if b < 0 or a.links.has(b) or absf(a.p.y - rooms[b].p.y) > 4.5 or b == 24 or a.id == 24:
				continue
			var same = a.sector == rooms[b].sector
			if r.randf() < (0.66 if same else 0.52) and mini(b,a.id) != 0:
				connect_rooms(maxi(b,a.id), mini(b,a.id), -1 if same else 8)
	return true

func attach(src, n, group, lock):
	var order = shuffle(src)
	if lock >= 0:
		order.sort_custom(func(a,b):
			if lock == 7: return rooms[a].depth > rooms[b].depth
			return rooms[a].prize < rooms[b].prize)
	for i in order:
		var path = []
		if grow(rooms[i].cell,n,path):
			var parent = i
			for cell in path:
				var gap = [-3.5,0.0,0.0,3.5][r.randi()%4]
				var kind = lock
				if kind >= 0:
					gap = 2.15 if kind == 0 else (4.1 if kind == 6 else 0.0)
				elif rooms.size() == 4 or (group > 0 and r.randf() < 0.16):
					kind = 9
					gap = 4.0
				add(cell,rooms[parent].p.y+gap,group)
				rooms[-1].depth = rooms[parent].depth+1
				connect_rooms(parent,rooms.size()-1,kind)
				parent = rooms.size()-1
				lock = -1
			return true
	return false

func grow(cell, n, path) -> bool:
	if n == 0:
		return true
	for d in shuffle(DIR):
		var c = cell+d
		if cells.has(c) or path.has(c):
			continue
		path.append(c)
		if grow(c,n-1,path):
			return true
		path.pop_back()
	return false

func add(c,h,group):
	var i = rooms.size()
	cells[c] = i
	rooms.append({"id":i,"cell":c,"p":Vector3(c.x*PITCH,h,c.y*PITCH),"sector":group,"depth":0,
		"title":names[i],"links":{},"visited":false,"prize":-1,"hot":false})

func connect_rooms(i,j,lock):
	var dv = rooms[j].cell - rooms[i].cell
	var e = {"id":edges.size(),"i":i,"j":j,"d":Vector3(dv.x,0,dv.y),"lock":lock,"solved":lock==-1,
		"motion":0.0,"level":0.0,"dest":0.0,"crossed":false,"bar":null,"door":null,"deck":null,"lift":null}
	edges.append(e)
	rooms[i].links[j] = e
	rooms[j].links[i] = e

