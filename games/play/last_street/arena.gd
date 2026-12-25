extends Node3D

const NAMES = ["Punchcard Row", "Snowcap", "Maroon Bell", "Kite Field", "Pennant Keep", "Candydrop", "Wickwater", "Vent City", "Drift No. 8", "One Palm", "Dry Silo", "Launch Club", "Pillar Garden", "Switch Works"]
const FLOORS = ["asphalt", "snow", "sand", "concrete", "cobblestones", "paving", "mud", "concrete", "gravel", "sand", "dry grass", "metal", "stone tiles", "gravel"]
const SIDES = ["brick wall", "log wall", "planks", "corrugated metal", "castle wall", "planks", "planks", "brick wall", "rock cliff", "rock cliff", "wood", "metal", "stone wall", "corrugated metal"]
const COVER = [
	["city_builder_bits/car_sedan", "toonshootergamekit/dumpster", "city_builder_bits/car_hatchback"],
	["medieval_village_megakit/prop_crate", "pirate_kit/environment_cliff4", "fantasy_props_megakit/barrel"],
	["boat/small_boat_64629529", "fantasy_props_megakit/crate_metal", "pirate_kit/environment_cliff1"],
	["scifiessentialskit/prop_crate_tarp_large", "resource_bits/fuel_a_barrels", "scifiessentialskit/prop_crate"],
	["medieval_dungeon/column_broken2", "dungeon_remastered/crates_stacked", "medieval_dungeon/column"],
	["prototype_bits/barrel_c", "sushirestaurantkit/sushi_truck", "furniture_bits/couch_pillows"],
	["fantasy_props_megakit/barrel", "boat/medieval_fantasy_boat_719224df", "medieval_village_megakit/prop_crate"],
	["ultimatetexturedbuildings/ac_unitx4", "toonshootergamekit/water_tank", "modularscifimegakit/prop_crate3"],
	["cubeworldkit/minecart", "pirate_kit/environment_cliff2", "dungeon_remastered/crates_stacked"],
	["boat/small_boat_64629529", "pirate_kit/environment_cliff4", "fantasy_props_megakit/barrel_apples"],
	["hay_bale/hay_bale_16f3d033", "tractor/tractor_game_asset_fe97d02d", "medieval_village_megakit/prop_crate"],
	["space_base_bits/cargo_b_stacked", "space_base_bits/spacetruck_large", "space_base_bits/cargo_a_stacked"],
	["medieval_dungeon/column_broken2", "modular_dungeon/column2", "medieval_dungeon/column"],
	["scifiessentialskit/prop_crate_tarp", "resource_bits/fuel_c_barrels", "scifiessentialskit/prop_crate_tarp_large"]
]
const HEIGHT = [[1.75, 1.45, 1.66], [1.5, 2.35, 1.1], [1.38, 1.6, 1.9], [1.82, 1.2, 1.58], [2.0, 1.75, 4.5], [1.4, 3.55, 1.08], [1.4, 1.1, 1.7], [1.25, 3.5, 1.85], [1.25, 2.8, 1.88], [1.17, 2.05, 1.32], [1.25, 2.45, 1.68], [2.65, 2.52, 2.45], [1.85, 4.1, 3.7], [1.55, 1.32, 2.25]]
var kind: int
var xs := PackedFloat32Array()
var zs := PackedFloat32Array()
var half := Vector3.ZERO
var sites: Array[Vector3] = []
var starts: Array[Vector3] = []
var decks: Array[Vector3] = []
var middle: Vector3
var rng: RandomNumberGenerator
var art
var floor_y := 0.0
var ridge := Vector3.ZERO
var towers := []
var rails := StaticBody3D.new()
var blocks := StaticBody3D.new()


func pitch(n, avg) -> PackedFloat32Array:
	var a := PackedFloat32Array([0.0])
	for j in n:
		a.append(a[-1] + rng.randf_range(avg - 0.7, avg + 0.7))
	var mid := a[-1] * 0.5
	for j in a.size():
		a[j] -= mid
	return a


func build(map: int, source, visual):
	rng = source
	art = visual
	kind = map
	add_child(blocks)
	rails.collision_layer = 16
	add_child(rails)
	var count := rng.randi_range(4, 5)
	var long := kind in [0, 2, 3, 8, 13]
	xs = pitch(3 if long else count, 8.1)
	zs = pitch(5 if long else rng.randi_range(3, 5), 8.6)
	half = Vector3(xs[-1] + 2.8, 0, zs[-1] + 2.8)
	floor_y = -0.55 if kind == 6 else 0.0
	slab(Vector3(0, floor_y, 0), Vector3(half.x * 2, 1.5, half.z * 2), FLOORS[kind])
	for sign_ in [-1, 1]:
		for side in [true, false]:
			var w := half.z if side else half.x
			var loc := Vector3((half.x + 0.25) * sign_, 0, 0) if side else Vector3(0, 0, (half.z + 0.25) * sign_)
			var v := Vector3(0.5, 1, 2 * w + 1) if side else Vector3(2 * w, 1, 0.5)
			slab(loc + Vector3.UP * 0.84, v * Vector3(1, 1.6, 1), SIDES[kind])
			solid(loc + Vector3.UP * 4, v * Vector3(1, 10, 1), rails)
	var inside := []
	var cx := xs.size() / 2
	var cz := zs.size() / 2
	if kind == 9:
		ridge = Vector3(xs[cx], 0, zs[cz])
		for j in 3:
			var r := 7.25 - j * 1.85
			var piece := CollisionShape3D.new()
			var cylinder := CylinderShape3D.new()
			cylinder.height = 1.07
			cylinder.radius = r
			piece.position = ridge + Vector3.UP * (j + 0.47)
			piece.shape = cylinder
			blocks.add_child(piece)
			if art:
				art.terrace(piece.position, r, j)
	for i in xs.size():
		for j in zs.size():
			var p := Vector3(xs[i], 0, zs[j])
			if kind == 9 and i == cx and j == cz:
				p.y = 3.0
			sites.append(p)
			if i == 0 or j == 0 or i == xs.size() - 1 or j == zs.size() - 1:
				starts.append(p)
			else:
				inside.append(p)
			var key := str(i, "/", j)
			Yard.spot(key, p, 2.5)
			if i:
				Yard.road(str(i - 1, "/", j), key, "jump" if kind == 9 and j == cz and i in [cx, cx + 1] else "walk")
			if j:
				Yard.road(str(i, "/", j - 1), key, "jump" if kind == 9 and i == cx and j in [cz, cz + 1] else "walk")
	middle = inside[rng.randi() % inside.size()]
	if kind == 9:
		middle = ridge + Vector3.UP * 3
	var high_row := rng.randi_range(0, zs.size() - 2) if kind in [0, 4, 7, 8, 12] else - 1
	var first := rng.randi_range(0, xs.size() - 3) if high_row >= 0 else - 1
	if kind == 6:
		for x in xs:
			slab(Vector3(x, 0, 0), Vector3(3.4, 0.63, half.z * 2), "planks")
		for z in zs:
			slab(Vector3(0, 0.015, z), Vector3(half.x * 2, 0.65, 3.4), "planks")
	for i in xs.size() - 1:
		for j in zs.size() - 1:
			var p := Vector3((xs[i] + xs[i + 1]) / 2, 0, (zs[j] + zs[j + 1]) / 2)
			var area := Vector3(xs[i + 1] - xs[i], 0, zs[j + 1] - zs[j])
			var high := rng.randf() < (0.48 if kind in [4, 7, 12] else 0.23)
			if kind == 9:
				if i in [cx - 1, cx] and j in [cz - 1, cz]:
					continue
				high = false
			var upper := j == high_row and (i in [first, first + 1] or kind == 7)
			if kind == 3 and i == 1:
				continue
			if kind == 0 and i == 1 and not upper:
				high = false
			if kind == 6:
				high = false
			if high or upper:
				p.y = 3.28 if upper else rng.randf_range(1.12, 2.2)
				var dim := Vector3(area.x - 3.5, p.y + 0.14, area.z - 3.5)
				slab(p, dim, SIDES[kind])
				if art:
					art.facade(p, dim, kind)
				if upper:
					var stair := Vector3(p.x, 1.24, p.z + dim.z * 0.5 + 0.49)
					slab(stair, Vector3(2.32, 1.32, 1.05), SIDES[kind])
					if art:
						art.facade(stair, Vector3(2.32, 1.32, 1.05), kind)
				decks.append(p)
				var k := str("perch", i, "/", j)
				Yard.spot(k, p, 1.6)
				if upper:
					if towers:
						var last = towers[-1]
						var mid := Vector3(xs[i], p.y, p.z)
						slab(mid, Vector3(3.51, 0.28, 2.25), "planks" if kind in [4, 8, 12] else "metal")
						Yard.road(last, k)
						if art:
							art.span(mid)
					towers.append(k)
				for a in [i, i + 1]:
					for b in [j, j + 1]:
						Yard.road(str(a, "/", b), k, "climb")
				continue
			if rng.randf() < 0.11 and kind != 0:
				continue
			var t := rng.randi_range(0, 2)
			var model: String = COVER[kind][t]
			var size: Array = Lib.find(model)[0].size
			var h: float = HEIGHT[kind][t] * rng.randf_range(0.9, 1.1)
			var turn := rng.randi() % 4
			var rotated := turn % 2 == 1
			h = minf(h, minf(area.x - 3.25, area.z - 3.25) * size[1] / maxf(size[0], size[2]))
			var v: Vector3 = Vector3(size[2] if rotated else size[0], size[1], size[0] if rotated else size[2]) * h / size[1]
			p.x += rng.randf_range(-1, 1) * (area.x - v.x - 3.0) * 0.44
			p.z += rng.randf_range(-1, 1) * (area.z - v.z - 3.0) * 0.44
			p.y = floor_y
			solid(p + Vector3.UP * h * 0.48, v * Vector3(0.91, 0.96, 0.91))
			if art:
				art.prop(model, p, h, turn * PI / 2)
	if art:
		art.scenery(self)


func slab(top: Vector3, v: Vector3, mat: String):
	var c := top - Vector3.UP * v.y * 0.5
	solid(c, v)
	if art:
		art.box(c, v, mat)


func solid(c: Vector3, v: Vector3, parent: StaticBody3D = blocks):
	var shape := CollisionShape3D.new()
	var cube := BoxShape3D.new()
	cube.size = v
	shape.shape = cube
	shape.position = c
	parent.add_child(shape)


func nearest(p: Vector3) -> Vector3:
	var near := Vector3.ZERO
	var dist := INF
	for at in sites:
		var d := at.distance_squared_to(p)
		if d < dist:
			near = at
			dist = d
	return near


func detour(a: Vector3, b: Vector3, bias: float) -> Vector3:
	var p := nearest(a)
	if p.distance_squared_to(a) > 3.3:
		return p
	var flat := b - p
	if absf(flat.x) > absf(flat.z) * bias:
		p.x = b.x
	else:
		p.z = b.z
	return p
