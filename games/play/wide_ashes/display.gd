extends CanvasLayer

const GOLD := Color("ffdb8b")
const IVORY := Color("fff1cd")
const INK := Color("120e18")
var g
var pen := Control.new()
var serif: Font
var sans: Font
var sky := ShaderMaterial.new()
var env := Environment.new()
var sun := DirectionalLight3D.new()
var veil := ShaderMaterial.new()
var hp := 1.0
var region := ""
var title_time := 0.0
var plumes := []
var seals := []
var last_key := 0
var gate := ShaderMaterial.new()
var cape := ShaderMaterial.new()
var light := OmniLight3D.new()
var lord
var clock := 0.0

func dress(game):
	g = game
	g.get_viewport().screen_space_aa = Viewport.SCREEN_SPACE_AA_FXAA
	serif = Lib.font("fonts/cinzel-variable")
	sans = Lib.font("fonts/lato-regular")
	var world := WorldEnvironment.new()
	world.environment = env
	env.background_mode = Environment.BG_SKY
	sky.shader = preload("res://play/wide_ashes/horizon.gdshader")
	env.sky = Sky.new()
	env.sky.sky_material = sky
	env.sky.radiance_size = Sky.RADIANCE_SIZE_32
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.reflected_light_source = Environment.REFLECTION_SOURCE_DISABLED
	env.ambient_light_color = Color("ffdcd0")
	env.ambient_light_energy = 0.64
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.14
	env.tonemap_white = 5.0
	env.adjustment_enabled = true
	env.adjustment_saturation = 1.14
	env.fog_enabled = true
	env.fog_sky_affect = 0.09
	env.fog_density = 0.008
	env.fog_light_energy = 1.0
	env.fog_light_color = Color("ecab82")
	env.fog_sun_scatter = 0.16
	env.glow_enabled = true
	env.glow_intensity = 0.58
	env.glow_hdr_threshold = 1.2
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 42
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.shadow_bias = 0.05
	sun.shadow_normal_bias = 1.0
	g.add_child(sun)
	g.add_child(world)
	light.omni_range = 5.0
	light.light_color = Color("ffcd9d")
	light.position = Vector3(0,2,1)
	g.hero.add_child(light)
	veil.shader = preload("res://play/wide_ashes/veil.gdshader")
	var v := ColorRect.new()
	v.material = veil
	v.size = Vector2(640,480)
	add_child(v)
	pen.draw.connect(_paint)
	add_child(pen)
	for i in 3:
		var plume := MeshInstance3D.new()
		var fabric := PlaneMesh.new()
		fabric.orientation = PlaneMesh.FACE_Z
		fabric.subdivide_depth = 48
		fabric.size = Vector2(12,65)
		plume.mesh = fabric
		plume.custom_aabb = AABB(Vector3(-8,0,-8),Vector3(16,68,16))
		plume.position = g.lords[i].home
		plume.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		var glow := ShaderMaterial.new()
		glow.shader = preload("res://play/wide_ashes/spiral.gdshader")
		glow.set_shader_parameter("hue",[Color("ff9e51"),Color("72f4df"),Color("ff6c45")][i])
		plume.material_override = glow
		g.add_child(plume)
		plumes.append(plume)
	for vault in g.vaults:
		var n := Node3D.new()
		g.add_child(n)
		n.position = vault.chest.position
		seals.append(n)
		var beacon := MeshInstance3D.new()
		beacon.mesh = plumes[0].mesh
		beacon.custom_aabb = plumes[0].custom_aabb
		beacon.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		var glow := plumes[0].material_override.duplicate() as ShaderMaterial
		glow.set_shader_parameter("hue",Color("ffc536"))
		beacon.material_override = glow
		n.add_child(beacon)
		beacon.scale = Vector3(.52,.44,.52)
		beacon.position.y = 2
		var flame = preload("res://kit/marks.gd").flame(n,1.15,Color("ffca47"))
		flame.position.y = 0.72
	var portal := MeshInstance3D.new()
	var slab := QuadMesh.new()
	slab.size = Vector2(5.48,8.04)
	gate.shader = preload("res://play/wide_ashes/eclipse.gdshader")
	portal.mesh = slab
	portal.material_override = gate
	portal.position = Vector3.UP*3.96
	g.gate_body.add_child(portal)
	var cloth := MeshInstance3D.new()
	var plane := PlaneMesh.new()
	plane.orientation = PlaneMesh.FACE_Z
	plane.subdivide_depth = 12
	plane.subdivide_width = 16
	cloth.mesh = plane
	cloth.position = Vector3(0,1.1,0.075)
	cape.shader = preload("res://play/wide_ashes/mantle.gdshader")
	cloth.material_override = cape
	g.skin.add_child(cloth)
	update_view(0.0)

func _process(dt:float):
	update_view(dt)

func update_view(dt:float):
	clock += dt
	for i in 3: plumes[i].visible = g.lords[i].hp>0
	cape.set_shader_parameter("speed",clampf(g.hero.velocity.length()*0.12,0,1))
	var t: float = sin(g.day*TAU)
	var day := smoothstep(-0.37,0.55,t)
	for i in 3: seals[i].visible = not g.vaults[i].done
	gate.set_shader_parameter("arcs",Vector3(int(g.lords[0].hp<=0),int(g.lords[1].hp<=0),int(g.lords[2].hp<=0)))
	gate.set_shader_parameter("open",smoothstep(0,1.55,g.end_time))
	var opening := smoothstep(0.15,2.0,g.end_time)
	day = lerpf(day,1.0,opening)
	var rain: float = g.rain*(1.0-opening)
	var spot := Vector3(-0.39+cos(g.day*TAU)*0.15,0.23+absf(t)*0.2,-1).normalized()
	sky.set_shader_parameter("timeofday",g.clock)
	sky.set_shader_parameter("sun",spot)
	sky.set_shader_parameter("rain",rain)
	sky.set_shader_parameter("light",day)
	sky.set_shader_parameter("opening",opening)
	env.fog_light_color = Color("706582").lerp(Color("efac84"),day).lerp(Color("8998ad"),rain)
	env.fog_density = 0.007+0.006*rain+0.008*pow(1.0-absf(t),6)
	env.ambient_light_color = Color("a1abd7").lerp(Color("ffe1d5"),day)
	env.ambient_light_energy = lerpf(0.49,0.63,day)+opening*0.38
	sun.basis = Basis.looking_at(-spot,Vector3.UP)
	sun.light_color = Color("98afff").lerp(Color("ffcb88"),day)
	sun.light_energy = (0.65+day*1.76)*(1.0-0.68*rain)+opening*1.85
	light.light_energy = 0.22+0.42*(1-day)
	veil.set_shader_parameter("rain",rain)
	veil.set_shader_parameter("now",clock)
	veil.set_shader_parameter("pain",clampf(g.danger*2.5,0,1))
	veil.set_shader_parameter("dying",smoothstep(0.15,0.66,g.death))
	veil.set_shader_parameter("end",0.54*sin(PI*opening))
	var here := "Wold of Glass"
	var p:Vector3 = g.hero.position
	for q in g.land.places:
		if p.distance_to(q.camp)<32 or p.distance_to(q.seat)<47: here=g.land.REGIONS[q.id]
	for c in g.land.caves:
		if p.distance_to(c.at)<9:
			here = "The Deep Kilns"
			veil.set_shader_parameter("rain",0.0)
	if region!=here:
		title_time = 3.4
		region = here
	title_time -= dt
	hp = move_toward(hp,Yard.health,dt*0.21)
	lord = null
	for f in g.lords.values():
		if f.hp>0 and f.alert: lord = f
		var axis: Vector3 = g.cam.basis.z
		var delta: Vector3 = f.position-p
		var along := axis.dot(delta)
		var between:bool = along>0.28 and along<g.cam.position.distance_to(p)+1.3 and absf(delta.y)<2.6
		var near:bool = absf(g.cam.basis.x.dot(delta))<f.radius*1.5
		f.model.visible = not (between and near)
	var key := hash([g.opened,g.death>0,g.toast_time>0,g.toast,g.info,g.flasks,g.stats,g.arcs,g.coals,g.kindled,g.focus!=null,g.weapon,g.coins,region,g.clock<6,title_time>0,Yard.health,int(hp*150),int(g.energy*100),int(g.poison*100),lord.hp if lord else -1])
	if g.focus or key!=last_key or g.clock<0.5:
		pen.queue_redraw()
		last_key = key

func text(font:Font,words:String,x:float,y:float,size:int,color:=IVORY,align:=0):
	var v := Vector2(x,y)
	if align!=0: v.x -= font.get_string_size(words,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x*align*0.5
	v = v.round()
	pen.draw_string_outline(font,v,words,HORIZONTAL_ALIGNMENT_LEFT,-1,size,4,Color(INK,0.9))
	pen.draw_string(font,v,words,HORIZONTAL_ALIGNMENT_LEFT,-1,size,color)

func gauge(x:float,y:float,w:float,h:float,amount:float,c:Color,echo:=0.0):
	pen.draw_rect(Rect2(x-2,y-2,w+4,h+4),Color("28202a"))
	pen.draw_rect(Rect2(x-2,y-2,w+4,h+4),Color("ba9662"),false,1)
	pen.draw_rect(Rect2(x,y,w*echo,h),Color("ffa664"))
	pen.draw_rect(Rect2(x,y,w*amount,h),c)
	pen.draw_rect(Rect2(x,y,w*amount,2),c.lightened(0.41))

func jewel(x:float,y:float,r:float,c:Color):
	var p := PackedVector2Array([Vector2(x-r,y),Vector2(x,y-r*1.4),Vector2(x+r,y),Vector2(x,y+r*1.4)])
	pen.draw_colored_polygon(p,c)
	pen.draw_polyline(PackedVector2Array([p[0],p[1],p[2],p[3],p[0]]),GOLD,1.4,true)

func _paint():
	if g.opened:
		text(serif,"Daylight returns",320,183,34,GOLD,1)
		pen.draw_line(Vector2(151,204),Vector2(489,204),GOLD,1)
		for i in 3: jewel(298+i*22,204,5,GOLD)
		return
	if g.death>0:
		text(serif,"Fallen",320,222,36,Color("ffa678"),1)
		text(sans,g.toast,320,256,18,IVORY,1)
		return
	var x := 44
	gauge(x,21,143+10*g.stats[0],10,Yard.health,Color("ce3d38"),hp)
	gauge(x,38,118+10*g.stats[1],6,g.energy,Color("40bca2"))
	pen.draw_circle(Vector2(29,32),16,INK)
	pen.draw_arc(Vector2(29,32),16,0,TAU,32,GOLD,1.6,true)
	jewel(29,32,8,Color("cc3e2b"))
	if g.poison>0: gauge(43,51,98,5,g.poison,Color("c3e542"))
	var task := "Find a gold kiln"
	if g.coals>0: task = "Kindle a lord’s fire"
	for i in 3:
		if g.kindled[i] and g.lords[i].hp>0: task = "Hunt the lords"
		if g.fires[i].has_meta("coal"): task = "Stoke the fire"
	if g.arcs==3: task = "Open Eclipse Gate"
	text(serif,task,620,31,18,IVORY,2)
	for i in 3: jewel(606-20*i,49,5.5,GOLD if g.lords[2-i].hp<=0 else INK)
	text(sans,"Arcs   "+str(g.arcs)+" / 3",549,55,16,GOLD,2)
	if title_time>0.0 and not lord:
		text(serif,region,320,129,25,IVORY,1)
		pen.draw_line(Vector2(206,140),Vector2(434,140),GOLD,1)
		jewel(320,140,4,INK)
	if g.info and not lord:
		var width := sans.get_string_size(g.info,HORIZONTAL_ALIGNMENT_LEFT,-1,18).x+38
		pen.draw_rect(Rect2(320-width/2,344,width,31),Color(INK,0.84))
		text(sans,g.info,320,366,18,GOLD,1)
		if g.nearest in g.fires.values() and (g.coins>0 or g.clock>4):
			text(sans,"Spend %d     ◀  Life %d      ▼  Breath %d      ▶  Force %d"%[g.cost(),g.stats[0],g.stats[1],g.stats[2]],320,400,17,IVORY,1)
	elif g.toast_time>0:
		text(sans,g.toast,320,364,19,GOLD,1)
	if lord:
		text(serif,lord.title if g.kindled[lord.id] else "Bound   /   kindle the fire",320,387,20,IVORY,1)
		gauge(115,396,410,10,lord.hp/lord.full,Color("da582d") if lord.phase else Color("af2b30"))
		jewel(320,401,4,INK)
	if g.focus and not g.cam.is_position_behind(g.focus.position):
		var dot: Vector2 = g.cam.unproject_position(g.focus.position+Vector3.UP*g.focus.HEIGHT[g.focus.id]*0.62)
		pen.draw_arc(dot,6,0,TAU,16,INK,4,true)
		pen.draw_arc(dot,6,0,TAU,16,Color.WHITE,2,true)
	text(serif,g.NAMES[g.weapon],19,436,19,IVORY)
	for i in 3: jewel(25+i*17,454,5.0,Color("ff8e30") if i<g.flasks else INK)
	text(sans,"Flask",76,460,16)
	text(sans,"%d  Cinders"%g.coins,620,458,18,GOLD,2)
	if g.coals: text(sans,"%d  Cold coal"%g.coals,620,435,16,IVORY,2)
	if g.clock<6:
		text(sans,"Bring the lords’ three arcs to Eclipse Gate",320,88,17,GOLD,1)


func slash(body: Node3D,reach:float,heavy:bool,reverse:bool):
	var s := SurfaceTool.new()
	s.begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
	for j in 29:
		var f := j/28.0
		var a := (f-.5)*(3.75 if heavy else 2.94)
		for edge in 2:
			var c := Color("ffe098") if edge==1 else Color("f58c52")
			c.a = (0.85 if edge else 0.0)*sin(f*PI)
			s.set_color(c)
			s.add_vertex(Vector3(sin(a),0,-cos(a))*reach*(1.0 if edge else 0.78))
	var cut := MeshInstance3D.new()
	cut.mesh = s.commit()
	var shimmer := StandardMaterial3D.new()
	shimmer.vertex_color_use_as_albedo = true
	shimmer.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	shimmer.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	shimmer.cull_mode = BaseMaterial3D.CULL_DISABLED
	shimmer.blend_mode = BaseMaterial3D.BLEND_MODE_ADD
	cut.material_override = shimmer
	cut.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	body.add_child(cut)
	cut.position.y = 1.32 if g.riding else 0.96
	cut.rotation.z = 0.28 if reverse else -0.28
	cut.rotation.y = -0.78 if reverse else 0.78
	var fade := cut.create_tween().set_parallel()
	fade.tween_property(cut,"rotation:y",-cut.rotation.y,0.25)
	fade.tween_property(cut,"transparency",1,0.26)
	fade.chain().tween_callback(cut.queue_free)

func ray(a:Vector3,b:Vector3):
	var n := MeshInstance3D.new()
	var m := CylinderMesh.new()
	m.top_radius = 0.012
	m.bottom_radius = 0.064
	m.height = maxf(a.distance_to(b),0.01)
	m.radial_segments = 6
	n.mesh = m
	n.material_override = g.land.glow(Color("ffad63"),3)
	g.add_child(n)
	n.position = a.lerp(b,0.5)
	n.basis = Basis(Quaternion(Vector3.UP,(b-a).normalized()))
	var fade := n.create_tween()
	fade.tween_property(n,"transparency",1,0.17)
	fade.tween_callback(n.queue_free)

