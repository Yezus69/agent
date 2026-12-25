extends RefCounted

const UP = Vector3.UP
const PALETTES = [
	["29ad92","f4d998","245476","64dabc"],
	["4e3759","9d5358","281f40","ff5219"],
	["60348c","ae71ba","2f245a","ff7edc"],
	["df7343","ffcb7c","954854","fd9953"],
	["9ed7ef","f5fcff","435ec5","46f3ff"],
	["9b8182","efb588","473956","dd8769"]]
const TREES = ["ultimatenature/palmtree_4","ultimatespacekit/tree_spiral_1","mushroom/mushroom_1caf9880","ultimatenature/cactusflowers_4","ultimatenature/pinetree_snow_3","ultimatespacekit/roof_antenna"]
const SPROUT = ["coral/coral_c26e4785","crystal/glowing_crystal_5cfc211a","ultimatespacekit/tree_light_2","ultimatenature/cactusflowers_2","crystal/magical_glowing_crystals_76f78731","space_base_bits/rocks_a"]
var art
var w
var b: int
var rng: RandomNumberGenerator
var pos := PackedVector3Array()
var uv := PackedVector2Array()
var normals := PackedVector3Array()
var stuff: ShaderMaterial
var copies := {}

func _init(a):
	art = a
	w = a.w
	rng = a.rng
	b = w.biome
	stuff = ShaderMaterial.new()
	stuff.shader = preload("ground.gdshader")
	for i in 4:
		stuff.set_shader_parameter(["soil","trail","stone","vein"][i],Color(PALETTES[b][i]))
	stuff.set_shader_parameter("kind",b)

func tri(a: Vector3,c: Vector3,d: Vector3, x: Vector2,y: Vector2,z: Vector2):
	var n := (c-a).cross(d-a).normalized()
	pos.append(a)
	pos.append(d)
	pos.append(c)
	normals.append(n)
	normals.append(n)
	normals.append(n)
	uv.append(x)
	uv.append(z)
	uv.append(y)

func mesa(p: Vector3,r: float,h: float, distant := false):
	var n := (8 if distant else int(11+r*1.3))
	var angle := rng.randf_range(0,TAU)
	var levels := [[],[],[],[],[]]
	var cuts := [0.,.14,.68,h*.51,h+.18]
	var span := [.985,1.,.99,1.05,1.41 if distant else 1.05]
	for i in n:
		var v := Vector3.FORWARD.rotated(UP,angle+TAU*i/n)
		var scale := rng.randf_range(.83,1.17) if distant else rng.randf_range(.993,1.028)
		for k in 5:
			var bump := 0.0 if k<2 else rng.randf_range(-.08,.09)
			var m := float(cuts[k])*(1.+bump*2.3)
			levels[k].append(p+v*(float(span[k])+bump)*r*scale-UP*m)
	for i in n:
		var j := (i+1)%n
		tri(p,levels[0][i],levels[0][j],Vector2.ZERO,Vector2.RIGHT,Vector2.RIGHT)
		for k in 4:
			var y := Vector2(1,.5+float(cuts[k])/10.)
			var z := Vector2(1,.5+float(cuts[k+1])/10.)
			tri(levels[k][i],levels[k+1][i],levels[k][j],y,z,y)
			tri(levels[k][j],levels[k+1][i],levels[k+1][j],y,z,z)

func flush(silhouette := false):
	var a := []
	a.resize(Mesh.ARRAY_MAX)
	a[Mesh.ARRAY_VERTEX] = pos
	a[Mesh.ARRAY_NORMAL] = normals
	a[Mesh.ARRAY_TEX_UV] = uv
	var terrain := ArrayMesh.new()
	terrain.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES,a)
	var region = art.mesh(art,terrain,Vector3.ZERO,stuff)
	if silhouette:
		region.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	pos = PackedVector3Array()
	normals = PackedVector3Array()
	uv = PackedVector2Array()

func scatter(id: String, p: Vector3, height: float, angle: float):
	if not copies.has(id):
		copies[id] = []
	copies[id].append(Transform3D(Basis(UP,angle).scaled(Vector3.ONE*height),p))

func batches():
	for id in copies:
		var sample := Lib.make(id,1.)
		for n in [sample]+sample.find_children("*","MeshInstance3D",true,false):
			if not n is MeshInstance3D or not n.mesh: continue
			var x: Transform3D = n.transform
			var parent = n.get_parent()
			while parent and parent is Node3D:
				x = parent.transform*x
				parent = parent.get_parent()
			var m := MultiMesh.new()
			m.transform_format = MultiMesh.TRANSFORM_3D
			m.mesh = n.mesh
			m.instance_count = copies[id].size()
			for i in m.instance_count:
				m.set_instance_transform(i,copies[id][i]*x)
			var node := MultiMeshInstance3D.new()
			node.multimesh = m
			node.material_override = n.material_override
			art.add_child(node)
		sample.free()

func trim():
	var pebbles := ["ultimatenature/rock_3","ultimatenature/rock_snow_2","space_base_bits/rock_b","ultimatespacekit/rock_2"]
	for i in w.basic:
		var p: Vector3 = w.spots[i]
		var rad: float = w.ground[i][1]
		var phi := rng.randf_range(0,TAU)
		for j in 10:
			var a := phi+j*TAU/10
			var dir := Vector3.FORWARD.rotated(UP,a)
			var q := p+dir*rad*.81
			var off := false
			for e in w.graph[w.key(i)].roads:
				var delta: Vector3 = w.spots[w.graph[e.to].id] - p
				if delta.normalized().dot(dir)>.74:
					off = true
					break
			if off: continue
			if i == 0 and (q.z>p.z or absf(dir.x)<.33): continue
			if rng.randf()<.34:
				var height := rng.randf_range(.55,1.35)
				if b==5: height *= .45
				scatter(SPROUT[b],q-UP*.06,height,a)
				scatter(SPROUT[b],q+dir.cross(UP)*.4-UP*.04,height*.55,a+.7)
			var plant: String = "ultimatenature/grass_short" if b==0 or b==3 else "ultimatespacekit/grass_1"
			if b not in [1,4,5]:
				for k in 5:
					var t := q + Vector3(rng.randf_range(-.5,.5),-.025,rng.randf_range(-.5,.5))
					scatter(plant,t,rng.randf_range(.12,.42),a+k)
			if rng.randf()<.68:
				var rock: String = pebbles[[0,3,3,2,1,2][b]]
				scatter(rock,q+dir*.23-UP*.08,rng.randf_range(.19,.52),a)
	flush()
	var o: Vector3 = w.origin + Vector3.FORWARD*42
	for i in 52:
		var a := i*TAU/52.0
		var d := Vector3.FORWARD.rotated(UP,a)
		var h := rng.randf_range(1.0,18.0)
		h *= [0.59,1.36,.85,.63,1.25,1.15][b]
		var p := o+d*rng.randf_range(107,161)+UP*h
		var r := rng.randf_range(9,21)
		if b==3: r *= 1.53
		if b==1: r *= .74
		mesa(p,r,h+19,true)
		if i%4==0:
			match b:
				0: scatter("ultimatespacekit/geodesicdome",p-UP*.8,8.,a)
				1: scatter("volcano/fortress_volcano_d9c3d590",p-UP*3,22.,a)
				2: scatter("ultimatespacekit/tree_swirl_2",p-UP*.5,20.,a)
				3: scatter("obelisk/obelisk_0590d1be",p-UP*.9,18.,a)
				4: scatter(SPROUT[b],p-UP*2.,22.,a)
				5: scatter("rocket/rocket_808e6f4c",p-UP*.1,23.,a)
			continue
		for j in 3:
			var at := p+d.rotated(UP,TAU*j/3)*r*.5
			scatter(TREES[b],at-UP*.24,rng.randf_range(4,13),a+j)
	flush(true)
	batches()
