extends Node3D

const Make = preload("res://kit/items_make.gd")
const Marks = preload("res://kit/marks.gd")
const SKY = preload("res://kit/look_sky.gdshader")
const DAWN = ["348be1","258cdf","4655a5","177dab","d75463","45348d","24184c"]
const HAZE = ["b8efef","ffe2ac","ffbcdb","ffd4b3","ffc28b","ff9570","ae8ffc"]
const INK = ["52cf83","2ad4ef","a6baff","f3b452","fa7043","ec618c"]
const GEMS = ["ff3668","ff9c21","ffe532","91ff4c","23f9cf","3bacff","a667ff","ff6fec"]
const BOOK = {
	"oak":["wood_floor/wood_table_001_diff_painted",2.0,"b98985"],
	"paper":["fabric/floral_jacquard_diff_painted",2.5,"77aed1"],
	"parquet":["wood/wood_planks_3_painted",4.0,"db9e85"],
	"gold":["wood_floor/laminate_floor_03_diff_toon",1.6,"ffe497"],
	"rug":["fabric/quatrefoil_jacquard_fabric_diff_painted",0.85,"c996b8"],
	"turf":["grass/leafy_grass_diff_painted",4.2,"7aff86"],
	"garden":["grass/leafy_grass_diff_painted",3.2,"42e095"],
	"leaves":["grass/withered_grass_diff_painted",3,"ff9265"],
	"sand":["sand/sand_01_diff_painted",4,"ffcb97"],
	"snow":["snow/snow_01_diff_painted",4,"b9ddff"],
	"rock":["stone_wall/stone_wall_diff_painted",4.5,"9b8092"],
	"bricks":["stone_wall/sandstone_blocks_08_diff_painted",4,"ffad77"],
	"ice":["rock_cliff/marble_cliff_05_diff_toon",4,"899fe9"],
	"plank":["planks/brown_planks_07_diff_painted",2.7,"fbbe87"],
	"path":["cobblestones/cobblestone_floor_08_diff_painted",3,"ffdfb0"]
}

var sun: DirectionalLight3D
var env: Environment
var sky_mat: ShaderMaterial
var library := {}
var angle := 0.0
var floating := []
var spinning := []
var motes: MultiMeshInstance3D
var prize: MeshInstance3D
var burst_time := 0.0

func init(s):
	angle = (s%200)*0.007-0.7
	if Lib.dark:
		return
	motes = MultiMeshInstance3D.new()
	var field := MultiMesh.new()
	field.transform_format = MultiMesh.TRANSFORM_3D
	field.mesh = QuadMesh.new()
	field.instance_count = 1000
	motes.multimesh = field
	motes.custom_aabb = AABB(Vector3(-200,-50,-300),Vector3(1800,200,600))
	motes.material_override = ShaderMaterial.new()
	motes.material_override.shader = preload("res://play/lantern_house/motes.gdshader")
	motes.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	add_child(motes)
	prize = Make.once("lh lamp",lamp)
	Make.lamp(prize,Vector3.UP*0.45,Color("ffcb46"),3.8,3.2)
	add_child(prize)
	prize.hide()
	sun = DirectionalLight3D.new()
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 52
	sun.light_angular_distance = 0.55
	add_child(sun)
	env = Environment.new()
	env.background_mode = Environment.BG_SKY
	env.sky = Sky.new()
	sky_mat = ShaderMaterial.new()
	sky_mat.shader = SKY
	env.sky.sky_material = sky_mat
	env.sky.radiance_size = Sky.RADIANCE_SIZE_64
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_white = 5.5
	env.tonemap_exposure = 1.15
	env.fog_enabled = true
	env.fog_sky_affect = 0.07
	env.fog_aerial_perspective = 0.24
	env.glow_enabled = true
	env.glow_intensity = 0.58
	env.glow_hdr_threshold = 1.25
	env.ssao_enabled = true
	env.ssao_radius = 0.92
	env.ssao_intensity = 2.0
	env.ssao_power = 1.8
	env.ssao_light_affect = 0.45
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.14
	var air := WorldEnvironment.new()
	air.environment = env
	add_child(air)
	get_viewport().msaa_3d = Viewport.MSAA_2X

func surface(key):
	if Lib.dark:
		return null
	if not library.has(key):
		var v = BOOK[key]
		var m = Lib.surface(v[0],null,v[1]).duplicate()
		m.albedo_color = Color(v[2])
		m.roughness = 0.84
		m.normal_scale = 0.32
		m.vertex_color_use_as_albedo = true
		m.texture_filter = BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS_ANISOTROPIC
		if key=="gold":
			m.metallic = 0.28
			m.emission_enabled = true
			m.emission = Color("632f09")
		library[key] = m
	return library[key]

func sky(k):
	if Lib.dark:
		return
	var z: int = 6 if k<0 else k
	var tint := Color(HAZE[z])
	motes.multimesh.visible_instance_count = 1000 if z==2 else (160 if z in [3,5] else 90)
	motes.material_override.set_shader_parameter("hue",Color("d8efff") if z==2 else Color("ffbd62"))
	motes.material_override.set_shader_parameter("snow",1.0 if z==2 else 0.0)
	prize.hide()
	sky_mat.set_shader_parameter("top",Color(DAWN[z]))
	sky_mat.set_shader_parameter("side",tint.lerp(Color("97dfff"),0.42))
	sky_mat.set_shader_parameter("ground",tint.darkened(0.18))
	sky_mat.set_shader_parameter("fall",5.1)
	sky_mat.set_shader_parameter("bright",1.15)
	sky_mat.set_shader_parameter("stars",0.95 if z in [2,5,6] else 0.0)
	sky_mat.set_shader_parameter("cover",0.42+angle*0.14)
	sky_mat.set_shader_parameter("softness",0.16)
	sky_mat.set_shader_parameter("cloud_lit",tint.lerp(Color.WHITE,0.65))
	sky_mat.set_shader_parameter("cloud_dark",tint.darkened(0.24))
	sky_mat.set_shader_parameter("planet",0.24)
	sky_mat.set_shader_parameter("planet_way",Vector3(0.45,0.24,-1).normalized())
	sky_mat.set_shader_parameter("planet_color",tint)
	sun.rotation = Vector3(-0.83+angle*0.28,-0.92+angle*0.65,0)
	sky_mat.set_shader_parameter("sun_way",sun.basis.z)
	sun.visible = k!=-1
	sun.light_energy = 1.65 if k in [2,5] else 2.15
	sun.light_color = Color("ffdfb7") if k!=2 else Color("f0f5ff")
	env.ambient_light_color = Color("b1bef7") if k==-1 else Color("c3caff")
	env.ambient_light_energy = 0.52 if k==-1 else 0.68
	env.fog_light_color = Color("8974bb") if k==-1 else tint.lerp(Color("6fbaff"),0.4)
	env.fog_density = 0.004 if k==-1 else 0.008

static func lamp(m):
	m.color = Color("ffbd32")
	m.turned("gold",Vector3.ZERO,[[0,0],[0.32,0],[0.39,0.09],[0.36,0.17],[0.27,0.2],[0.34,0.8],[0.44,0.87],[0.42,0.93],[0.16,1.1],[0.08,1.16],[0,1.16]],8,true)
	m.color = Color("fff08c")
	m.turned("glow",Vector3.ZERO,[[0.31,0.18],[0.36,0.81]],8,true)
	m.color = Color("ff9924")
	for i in 8:
		var v := Vector3.RIGHT.rotated(Vector3.UP,TAU*i/8.0)
		m.tube("gold",v*0.31+Vector3.UP*0.15,v*0.37+Vector3.UP*0.85,0.035,6)
	m.ring("gold",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.UP*1.26),0.15,0.045)
	m.color = Color("ffcf43")
	m.cut("gold",Vector3(0,0.48,0.37),Make.star(0.2),0.05)

func token(n,k,i):
	var m: Node3D
	match k:
		"racer":
			n.add_child(Lib.make("mini_game_variety/duck",1.04))
			return
		"heart":
			m = Lib.make("platformer/heart_red",0.62)
		"spark":
			m = Make.once("lh spark"+str(i),func(b):
				b.color = Color(GEMS[i])
				b.turned("gem",Vector3.ZERO,[[0,0],[0.32,0.39],[0.21,0.62],[0,0.73]],6,true)
				b.color = Color.WHITE
				b.cut("glow",Vector3(0,0.4,0.27),Make.star(0.12,0.36,4),0.05))
		"race flag":
			return
		"bell stand":
			m = Make.once("lh receiver",func(b):
				b.color = Color("4e3551")
				b.turned("wood",Vector3.ZERO,[[0,0],[1.3,0],[1.28,0.18],[0,0.18]],20)
				b.color = Color("ffba36")
				b.ring("glow",Vector3.UP*0.19,1.18,0.065)
				b.ring("gold",Vector3.UP*0.19,0.65,0.1))
			n.add_child(m)
			return
		_:
			m = Make.once("lh lamp",lamp)
			Make.lamp(n,Vector3.UP,Color("ffb939"),4,2)
	n.add_child(m)
	floating.append(m)

func celebrate():
	if not Lib.dark:
		prize.show()
		burst_time = get_parent().clock

func _process(_d):
	if Lib.dark:
		return
	var t: float = get_parent().clock
	if prize.visible:
		var u := t-burst_time
		prize.position = Yard.me.position+Vector3.UP*(1.74+0.47*minf(1.0,u*4))
		prize.rotation.y = 4.35*u
		prize.scale = Vector3.ONE*(0.82+0.24*sin(u*PI))
		if u>=1.0:
			prize.hide()
	for i in floating.size():
		var m: Node3D = floating[i]
		if not m.is_visible_in_tree():
			continue
		m.position.y = 0.49+0.16*sin(t*3.5+i)
		m.rotation.y = t*2.3
	for m in spinning:
		if m.is_visible_in_tree():
			m.rotation.z = t*0.7

