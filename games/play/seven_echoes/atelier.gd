extends RefCounted

const DARK = Color("193042")
const TEAL = Color("287178")
const GOLD = Color("f4b450")
const BRASS = Color("ab632e")
const WHITE = Color("ffecbf")
const LIT = Color("ffdf85")
const MINT = Color("49f4ee")
const UP = Vector3.UP
const X = Vector3.RIGHT
const Z = Vector3.BACK
const I = Basis.IDENTITY

var mats = {}
var meshes = {}
var batches = {}
var host
var base = Transform3D.IDENTITY
var font

func prepare():
	font = Lib.font("fonts/kanit-regular")
	for pair in [["wall","marble/marble_6_painted",3.0],["tile","stone_tiles/large_grey_tiles_diff_painted",4.3],
			["black","marble/dark_marble_painted",2.4],["gold","metals/brass_painted",2.0],
			["mosaic","mosaic_tiles/marble_mosaic_tiles_diff_painted",2.4]]:
		var m = Lib.surface(pair[1],null,pair[2],"painted").duplicate()
		m.roughness = 0.52 if pair[0] != "gold" else 0.32
		m.metallic = 0.33 if pair[0] == "gold" else 0.05
		mats[pair[0]] = m
	var m = StandardMaterial3D.new()
	m.roughness = 0.55
	mats.paint = m
	var glow = m.duplicate()
	glow.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	glow.albedo_color = Color(1.85,1.85,1.85)
	mats.lit = glow
	mats.glass = ShaderMaterial.new()
	mats.glass.shader = preload("res://play/seven_echoes/sea.gdshader")
	mats.water = ShaderMaterial.new()
	mats.water.shader = preload("res://play/seven_echoes/water.gdshader")
	for material in mats.values():
		if material is StandardMaterial3D:
			material.vertex_color_use_as_albedo = true
			material.vertex_color_is_srgb = true
	meshes.box = BoxMesh.new()
	for sides in [8,16,48]:
		var c = CylinderMesh.new()
		c.height = 1
		c.radial_segments = sides
		c.rings = 1
		meshes[str(sides)] = c
	for key in ["rim","thin","hoop"]:
		var t = TorusMesh.new()
		t.outer_radius = 1.0
		t.inner_radius = {"rim":0.9,"thin":0.976,"hoop":0.94}[key]
		t.rings = 56
		t.ring_segments = 6
		meshes[key] = t

func start(node):
	base = Transform3D.IDENTITY
	host = node

func finish():
	for key in batches:
		var parts = batches[key]
		var m = MultiMesh.new()
		m.transform_format = MultiMesh.TRANSFORM_3D
		m.use_colors = true
		var kind = key.get_slice(":",0)
		var mat = key.get_slice(":",1)
		m.mesh = meshes[kind]
		m.instance_count = parts.size()
		for i in parts.size():
			m.set_instance_transform(i,parts[i][0])
			m.set_instance_color(i,parts[i][1])
		var node = MultiMeshInstance3D.new()
		node.multimesh = m
		node.material_override = mats[mat]
		if mat in ["lit","glass","water"]:
			node.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		host.add_child(node)
	batches.clear()

func piece(mesh,mat,c,at,size,rot):
	var key = mesh+":"+mat
	if not batches.has(key): batches[key] = []
	batches[key].append([base*Transform3D(rot.scaled_local(size),at),c])

func block(mat,c,at,size,rot=I):
	piece("box",mat,c,at,size,rot)

func disk(mat,c,at,r,h,sides=16,rot=I):
	piece(str(sides),mat,c,at,Vector3(2*r,h,2*r),rot)

func ring(mat,c,at,r,kind="hoop",rot=I):
	piece(kind,mat,c,at,Vector3.ONE*r,rot)

func bar(mat,c,a,b,w,d=0.0):
	var v = b-a
	var rot = Basis.looking_at(v,Z if absf(v.normalized().y)>0.95 else UP)
	block(mat,c,(a+b)*0.5,Vector3(w,w if d==0.0 else d,v.length()),rot)

func prop(id,height,at,yaw=0.0):
	var n = Lib.make(id,height)
	host.add_child(n)
	n.transform = base*Transform3D(Basis(UP,yaw),at)
	return n

func label(text,at,sz,color=WHITE,rot=I):
	var n = Label3D.new()
	n.font = font
	n.double_sided = false
	n.text = text
	n.font_size = 64
	n.outline_size = 8
	n.outline_modulate = Color("08121a")
	n.pixel_size = sz/64.0
	n.modulate = color
	n.transform = base*Transform3D(rot,at)
	host.add_child(n)
	return n

func lamp(at,ink,power,reach):
	var n = OmniLight3D.new()
	n.light_color = ink
	n.light_energy = power
	n.omni_range = reach
	n.omni_attenuation = 1.55
	n.position = base*at
	host.add_child(n)
	return n

