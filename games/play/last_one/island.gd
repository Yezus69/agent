extends Node3D

const N := 193
const HALF := 192
const U := Vector3.UP
const R := Vector3.RIGHT
const F := Vector3.BACK
var g
var r: RandomNumberGenerator
var heights := PackedFloat32Array()
var grid := AStarGrid2D.new()
var towns := []
var forest := []
var clearings := []
var houses := []
var trees := []
var grass := []
var props := []
var lake: Vector3
var mast: Vector3
var vault: Node3D
var doors := []
var start: Vector3
var sun_angle: float
var season: float
var scenery
var signposts := []
var bridge_y := 0.8
var edges := PackedFloat32Array()

func build(game, rng):
	g = game
	r = rng
	grid.region = Rect2i(-181,-181,363,363)
	grid.diagonal_mode = AStarGrid2D.DIAGONAL_MODE_ONLY_IF_NO_OBSTACLES
	grid.default_compute_heuristic = AStarGrid2D.HEURISTIC_OCTILE
	grid.default_estimate_heuristic = AStarGrid2D.HEURISTIC_OCTILE
	grid.jumping_enabled = true
	grid.update()
	var angle := r.randf_range(0,TAU)
	season = r.randf()
	sun_angle = r.randf_range(0,TAU)
	lake = snapped_place(polar(angle,r.randf_range(77,97)))
	mast = snapped_place(polar(angle+r.randf_range(1.1,5.2),r.randf_range(14,34)))
	for i in 5:
		var p := snapped_place(polar(angle+(i+1)*TAU/6+r.randf_range(-0.17,0.17),r.randf_range(86,115)))
		if i % 2 == 0:
			towns.append(p)
		else:
			forest.append(p)
	if r.randf() < 0.5:
		towns.reverse()
	for i in 6:
		forest.append(polar(angle+i*TAU/6+0.38, r.randf_range(46,74)))
	terrain()
	for i in towns.size():
		var p: Vector3 = ground(towns[i])
		towns[i] = p
		var factory := i == 1
		var turn := r.randi_range(0,3)
		var count := r.randi_range(3,4)
		for j in count:
			var spin := ((j+turn)%4)*PI/2
			var face := F.rotated(U,spin).round()
			var offset := r.randi_range(-4,4) * R.rotated(U,spin).round()
			house(p - face*r.randi_range(12,16)+offset,spin,factory)
		landmark(p+R*4,["farmbuildings/towerwindmill","farmbuildings/silo","farmbuildings/watertower"][i], [12.0,16.0,14.0][i],2.1)
		landmark(p-F*6+R*2,"toonshootergamekit/water_tank_floor" if factory else "dungeon_remastered/crates_stacked",1.6 if factory else 1.18,0.66)
		landmark(p-R*6,"toonshootergamekit/shipping_container" if factory else "farmbuildings/well",2.4 if factory else 2.1,1.2)
		g.cache(p+F*3,1)
		if i == 0:
			start = p+F*4
	mast = ground(mast)
	vault = g.cache(mast,2)
	landmark(mast-F*3,"farmbuildings/windmill",13,1.3)
	bridge()
	for p in towns:
		for j in 2:
			cargo(p+Vector3(-4+j*1.5,18.0+j*6,4.5),j)
	for i in 30:
		var angle2 := angle + i*2.4
		var p := ground(polar(angle2,sqrt(r.randf_range(0.08,1.0))*137))
		if open_field(p,7):
			clearings.append(p)
			landmark(p+R*3,"survival/tent" if i%2 else "dungeon_remastered/crates_stacked",1.95 if i%2 else 1.4,1.3)
			g.cache(p,r.randi_range(0,1))
	scatter()
	for i in 19:
		var p := ground(polar(angle + i*2.4,r.randf_range(32,148)))
		if open_field(p,3) and not grid.is_point_solid(cell(p)):
			g.cache(p,0)
	if not Lib.dark:
		scenery = preload("res://play/last_one/art.gd").new()
		add_child(scenery)
		scenery.build(self)

func cargo(p: Vector3,k: int):
	var box := RigidBody3D.new()
	box.mass = 7
	box.collision_mask = 3
	box.position = p
	box.rotation.y = 0.36*k
	box.gravity_scale = 0.32
	box.linear_damp = 1.2
	var hit := CollisionShape3D.new()
	var shape := BoxShape3D.new()
	shape.size = Vector3.ONE*1.26
	hit.shape = shape
	box.add_child(hit)
	add_child(box)
	var bottom := Node3D.new()
	bottom.position.y = -0.63
	box.add_child(bottom)
	if not Lib.dark:
		bottom.add_child(Lib.make("toonshootergamekit/crate",1.26))
	Yard.thing(bottom,"movable cargo",{"size":shape.size})

func polar(a: float, dist: float) -> Vector3:
	return Vector3(cos(a),0,sin(a))*dist

func snapped_place(p: Vector3) -> Vector3:
	return p.snapped(Vector3(2,1,2))

func terrain():
	var noise := FastNoiseLite.new()
	noise.seed = r.randi()
	noise.frequency = 0.012
	noise.fractal_octaves = 3
	noise.fractal_gain = 0.33
	noise.noise_type = FastNoiseLite.TYPE_SIMPLEX_SMOOTH
	var phases := Vector3(r.randf()*TAU,r.randf()*TAU,r.randf()*TAU)
	for i in 360:
		var a := deg_to_rad(i)
		edges.push_back(158+7*sin(3*a+phases.x)+6*sin(5*a+phases.y)+4*sin(11*a+phases.z))
	heights.resize(N*N)
	for z in N:
		for x in N:
			var p := Vector3(2*x-HALF,0,2*z-HALF)
			var coast := edges[roundi(rad_to_deg(atan2(p.z,p.x)))%360] - p.length()
			var h := 7.2+noise.get_noise_2d(p.x,p.z)*12.5
			h = maxf(1.4,h)
			h = lerpf(clampf(coast*0.22,-1.2,2.2),h,smoothstep(3,31,coast))
			var d := p.distance_to(lake)
			h = lerpf(clampf((d-24)*0.22,-1.1,0.76),h,smoothstep(28,41,d))
			heights[x+z*N] = h
	for p in towns+[mast]:
		var h := maxf(3,height(p))
		var radius := 24.0 if p != mast else 9.0
		for z in range(-20,21):
			for x in range(-20,21):
				var i := int((p.x+HALF)*0.5+x)+N*int((p.z+HALF)*0.5+z)
				heights[i] = lerpf(h,heights[i],smoothstep(radius,radius+14,2*Vector2(x,z).length()))
	var shape := HeightMapShape3D.new()
	shape.map_width = N
	shape.map_depth = N
	shape.map_data = scaled_heights()
	var land := body(Vector3.ZERO,shape)
	land.scale = Vector3.ONE*2

func scaled_heights():
	var a := heights.duplicate()
	for i in a.size():
		a[i] *= 0.5
	return a

func height(p: Vector3) -> float:
	var x := clampf((p.x+HALF)*0.5,0,N-1.01)
	var z := clampf((p.z+HALF)*0.5,0,N-1.01)
	var i := int(x)+N*int(z)
	x -= int(x)
	z -= int(z)
	var a := heights[i]
	var b := heights[i+N+1]
	if z < x:
		return a+(heights[i+1]-a)*x+(b-heights[i+1])*z
	return a+(heights[i+N]-a)*z+(b-heights[i+N])*x

func ground(p: Vector3) -> Vector3:
	p.y = height(p)
	if absf(p.x-lake.x) < 29 and absf(p.z-lake.z) < 2.0:
		p.y = maxf(p.y,bridge_y)
	return p

func open_field(p: Vector3, margin: float) -> bool:
	if p.y < 1.0 or p.distance_to(mast) < 7+margin or p.distance_to(lake) < 29+margin:
		return false
	for t in towns:
		if p.distance_to(t) < 25+margin:
			return false
	for t in clearings:
		if p.distance_to(t) < 4+margin:
			return false
	return true

func cell(p: Vector3) -> Vector2i:
	return Vector2i(clampi(roundi(p.x),-181,181),clampi(roundi(p.z),-181,181))

func free_cell(p: Vector3) -> Vector2i:
	var c := cell(p)
	if not grid.is_point_solid(c):
		return c
	for i in range(1,6):
		for dir in [Vector2i.UP,Vector2i.DOWN,Vector2i.RIGHT,Vector2i.LEFT]:
			var test: Vector2i = c+dir*i
			if grid.is_in_boundsv(test) and not grid.is_point_solid(test):
				return test
	return c

func path(p: Vector3, q: Vector3) -> PackedVector3Array:
	var pts := grid.get_id_path(free_cell(p), free_cell(q),true)
	var route := PackedVector3Array()
	var previous := Vector2i.ZERO
	var run := 0
	for i in range(1,pts.size()):
		var delta: Vector2i = pts[i]-pts[i-1]
		var way := delta.sign()
		if i > 1 and way != previous:
			route.append(ground(Vector3(pts[i-1].x,0,pts[i-1].y)))
			run = 0
		var gap := maxi(absi(delta.x),absi(delta.y))
		var limit := 8 if way.x*way.y else 11
		var prev: Vector2i = pts[i-1]-way*run
		run += gap
		while run>limit:
			prev += way*limit
			route.append(ground(Vector3(prev.x,0,prev.y)))
			run -= limit
		previous = way
	if pts.size():
		route.append(ground(Vector3(pts[-1].x,0,pts[-1].y)))
	return route

func body(p: Vector3, shape: Shape3D) -> StaticBody3D:
	var b := StaticBody3D.new()
	b.position = p
	var col := CollisionShape3D.new()
	col.shape = shape
	b.add_child(col)
	add_child(b)
	return b

func block(p: Vector3,s: Vector3, obstacle := true) -> StaticBody3D:
	var shape := BoxShape3D.new()
	shape.size = s
	var b := body(p,shape)
	if obstacle:
		var lo := Vector2i(ceili(p.x-s.x*0.5-0.46),ceili(p.z-s.z*0.5-0.46))
		var hi := Vector2i(floori(p.x+s.x*0.5+0.46),floori(p.z+s.z*0.5+0.46))
		grid.fill_solid_region(Rect2i(lo,hi-lo+Vector2i.ONE))
	return b

func house(p: Vector3, turn: float, mill: bool):
	var a := R.rotated(U,turn).round()
	var b := F.rotated(U,turn).round()
	houses.append([p,turn,mill,r.randi_range(0,3)])
	for side in [-1.0,1.0]:
		block(p+a*4*side+U*1.55,a.abs()*0.24+b.abs()*8.2+U*3.1)
		block(p+b*4*side+U*1.55+a*2.5,a.abs()*3+b.abs()*0.24+U*3.1)
		block(p+b*4*side+U*1.55-a*2.5,a.abs()*3+b.abs()*0.24+U*3.1)
		block(p+b*4*side+U*2.75,a.abs()*2+b.abs()*0.24+U*0.7,false)
		var center: Vector3 = p+b*4*side
		var door := block(center+U*1.18,a.abs()*2+b.abs()*0.14+U*2.36,false)
		var mark := Node3D.new()
		door.add_child(mark)
		mark.position = -U*1.18
		doors.append({"p":center,"node":door,"base":mark,"slide":a*2.08,"open":false,"turn":turn})
		Yard.thing(mark,"sliding door",{"use":true,"size":a.abs()*2+b.abs()*0.16+U*2.35})
	block(p+U*3.12,Vector3(8.65,0.26,8.65),false)
	if mill:
		var ramp := block(p+a*5.2+b*0.65+U*1.5,a.abs()*1.82+b.abs()*6.94+U*0.22)
		ramp.rotate(a,0.485)
		block(p+a*5.2-b*3.3+U*1.625,a.abs()*1.85+b.abs()*1.95+U*3.25)
		for side in [-1,1]:
			block(p+b*4.09*side+U*3.73,a.abs()*8.2+b.abs()*0.14+U*0.94,false)
		block(p-a*4.09+U*3.73,a.abs()*0.14+b.abs()*8.2+U*0.94,false)
		block(p-a*2.4-b*1.58+U*6.4,Vector3(1.3,6.3,1.3),false)
	else:
		pitched_roof(p,a,b)
	block(p+U*0.005,Vector3(8.2,0.1,8.2),false)
	landmark(p+a*2.8+b*2.56,"resource_bits/fuel_a_barrel" if mill else "dungeon_remastered/bed_frame",1.03 if mill else 0.74,0.55,turn)

	g.cache(p+U*0.055,1)
	landmark(p-a*3+b*2,"toonshootergamekit/crate" if mill else "dungeon_remastered/barrel_large",1.3,0.54)
	landmark(p+a*2.8-b*2,"toonshootergamekit/gas_tank" if mill else "dungeon_remastered/table_long_decorated_a",1.24 if mill else 0.86,0.56,turn)

func pitched_roof(p: Vector3,a: Vector3,b: Vector3):
	for side in [-1,1]:
		var slope := block(p+a*side*2.14+U*3.96,a.abs()*4.82+b.abs()*8.98+U*0.28,false)
		slope.rotate(b,-side*0.41)
	block(p-a*2+b*2.25+U*4.44,Vector3(0.75,1.95,0.8),false)

func slide(d: Dictionary):
	if d.open:
		for f in g.fighters:
			if f.hp > 0 and f.position.distance_to(d.p) < 1.45:
				return
	if g.sound:
		g.sound.play_at("slide",d.p)
	d.open = not d.open
	d.node.position = d.p+U*1.18+(d.slide if d.open else Vector3.ZERO)
	d.node.collision_layer = 0 if d.open else 1

func bridge():
	var p := lake + U*bridge_y
	block(p-U*0.14,Vector3(58,0.28,4),false)
	for side in [-1,1]:
		block(p+U*0.52+F*side*2,Vector3(50,1.04,0.15))

func landmark(p: Vector3,id: String,h: float,rad: float,turn := 0.0):
	if not Lib.dark:
		props.append([p,id,h,turn])
	if rad > 0:
		var size := Vector3(rad*2,h,rad*2)
		if "container" in id:
			size.x *= 2
		block(p+U*h*0.5,size)

func scatter():
	for i in 920:
		var p: Vector3
		if i < 470:
			p = forest[i%forest.size()]+polar(r.randf()*TAU,sqrt(r.randf())*30)
		else:
			p = polar(r.randf()*TAU,sqrt(r.randf())*154)
		p = ground(p.round())
		if not open_field(p,1) or grid.is_point_solid(cell(p)):
			continue
		var h := r.randf_range(4.7,10.2)
		var rock := r.randf()<0.18
		if rock:
			h = r.randf_range(1.3,3.6)
		var species := r.randi_range(0,8)
		trees.append([p,h,rock,species])
		var rad := h*0.38 if rock else h*0.045
		block(p+U*h*0.41,Vector3(rad*2,h*0.88,rad*2))
		if i%4 == 0:
			var field := ground(p+R*2)
			if field.y>0.7:
				grass.append(field)

