extends Control

const U=Vector3.UP
const ink=Color("142b46")
const gold=Color("ffcb57")
const paper=Color("fff2d4")
const aqua=Color("65ebe4")
const red=Color("ff6054")
const PALETTES=[
	["2480d6","ffefcf","fff4da","24d5d2","087dab","accaf3",1.63,42,.54],
	["735ab1","ffc6a3","ffcf95","4ccdcc","405794","b8aadb",1.38,23,.57],
	["367699","c3d9d6","ffefce","7ebb8a","287784","b1c9eb",1.15,36,.35],
	["2288cc","fff4d5","ffdfad","65ddd0","0d79ac","adceef",1.74,33,.60],
	["423c94","ef90a4","ffbf8b","15b7c7","224888","939cd0",1.06,19,.56]]
var g
var pip
var env:Environment
var water:MeshInstance3D
var sea:ShaderMaterial
var mood
var rain=0.0
var night=0.0
var spray=0.0
var was_wet=false
var font:Font
var underwater=false
var rim:Color
var weather
var last_frame=[]
var guide_layer
var animated=[]
var frames=0

func setup(game,style,side,mud):
	g=game
	pip=g.pip
	font=Lib.font("fonts/lilitaone-regular")
	mood=PALETTES[style]
	night=float(style in [1,4])
	rain=float(style==2)
	var filter=ColorRect.new()
	filter.size=Vector2(640,480)
	filter.z_index=-1
	add_child(filter)
	weather=ShaderMaterial.new()
	weather.shader=preload("res://play/low_tide/weather.gdshader")
	filter.material=weather
	weather.set_shader_parameter("warm",gold)
	rim=Color(mood[1]).lerp(Color(mood[0]),.24)
	var sun=DirectionalLight3D.new()
	sun.rotation_degrees=Vector3(-mood[7],side,0)
	sun.light_color=Color(mood[2])
	sun.shadow_enabled=true
	sun.light_energy=mood[6]
	sun.directional_shadow_max_distance=38
	sun.directional_shadow_mode=DirectionalLight3D.SHADOW_ORTHOGONAL
	sun.shadow_blur=1.12
	sun.shadow_opacity=.9
	g.add_child(sun)
	env=Environment.new()
	env.background_mode=Environment.BG_SKY
	var dome=Sky.new()
	var cover=ShaderMaterial.new()
	cover.shader=preload("res://play/low_tide/dome.gdshader")
	cover.set_shader_parameter("high",Color(mood[0]))
	cover.set_shader_parameter("haze",Color(mood[1]))
	cover.set_shader_parameter("light",Color(mood[2]))
	cover.set_shader_parameter("sun",sun.transform.basis.z)
	cover.set_shader_parameter("cloud",mood[8])
	dome.sky_material=cover
	dome.radiance_size=Sky.RADIANCE_SIZE_32
	env.sky=dome
	env.fog_enabled=true
	env.fog_sky_affect=0
	env.fog_mode=Environment.FOG_MODE_DEPTH
	env.fog_depth_begin=8
	env.fog_depth_end=116
	env.fog_depth_curve=1.42
	env.fog_density=1
	env.fog_light_color=rim
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color(mood[5])
	env.ambient_light_energy=.76
	env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure=.93
	env.adjustment_enabled=true
	env.adjustment_saturation=1.19
	env.adjustment_contrast=1.035
	pip.cam.environment=env
	water=MeshInstance3D.new()
	var plane=PlaneMesh.new()
	plane.size=Vector2(248,248)
	plane.subdivide_depth=144
	plane.subdivide_width=144
	water.mesh=plane
	sea=ShaderMaterial.new()
	sea.shader=preload("res://play/low_tide/water.gdshader")
	sea.set_shader_parameter("shoal",Color(mood[3]))
	sea.set_shader_parameter("abyss",Color(mood[4]))
	sea.set_shader_parameter("gleam",Color(mood[1]))
	sea.set_shader_parameter("clarity",mud)
	sea.set_shader_parameter("intake",g.town.bank.Mill)
	water.material_override=sea
	water.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	g.add_child(water)
	guide_layer=Control.new()
	add_child(guide_layer)
	guide_layer.draw.connect(compass)
	for item in g.find_children("*","Label3D",true,false):
		item.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		item.visibility_range_end=48
	for a in g.find_children("*","AnimationPlayer",true,false):
		if !pip.is_ancestor_of(a):
			animated.append([a,a.get_parent()])
	
func compass():
	if g.bare or g.stage>=g.steps.size() or g.finale>0:return
	var s=g.steps[g.stage]
	var offset=1.89 if s.id in ["brief","mill","ask","kit","hand","winch","gate","race","pilot","return"] else .78
	guide(g.pos(s)+U*offset)


func update_view():
	frames+=1
	if frames%12==1:
		for pair in animated:
			if is_instance_valid(pair[0]):
				var close=pair[1].global_position.distance_squared_to(pip.position)<361
				if pair[0].active!=close:pair[0].active=close
	if !g.bare and frames%3==0:guide_layer.queue_redraw()
	if frames%6==1:g.town.gardens.position.y=g.tide
	if frames%3==2 and g.finale<=0:return
	water.position.y=g.tide
	sea.set_shader_parameter("clock",g.age)
	sea.set_shader_parameter("wake",pip.position)
	sea.set_shader_parameter("run",1.0 if pip.wet and !pip.deep else 0.0)
	sea.set_shader_parameter("rip",.42 if g.open else 1.0)
	var deep=pip.cam.position.y<g.tide
	if underwater!=deep:
		underwater=deep
		env.fog_depth_begin=.2 if deep else 8
		env.fog_depth_end=19 if deep else 116
		env.fog_depth_curve=.85 if deep else 1.42
		env.fog_light_color=Color("106088") if deep else rim
		env.ambient_light_color=Color("70c4f1") if deep else Color(mood[5])
		env.ambient_light_energy=1.15 if deep else .76
	if was_wet!=pip.wet:
		spray=.86
		was_wet=pip.wet
	weather.set_shader_parameter("clock",g.age)
	weather.set_shader_parameter("turn",-pip.yaw*.7)
	weather.set_shader_parameter("pitch",-pip.tilt*.67)
	weather.set_shader_parameter("depth",float(deep))
	weather.set_shader_parameter("hurt",pip.flash)
	weather.set_shader_parameter("rain",rain if !pip.frozen and !g.inside else 0.0)
	weather.set_shader_parameter("snow",float(pip.frozen))
	weather.set_shader_parameter("night",night if !g.inside else 0.)
	weather.set_shader_parameter("spray",spray)
	spray=maxf(0,spray-.06)
	if g.stage<g.steps.size():
		var s=g.steps[g.stage]
		var state=[g.stage,int(g.limit-g.age),g.show_for>0,g.age<4.,Yard.health,Yard.deaths,pip.dead>0,pip.wet,pip.frozen,g.ready_for(s),g.finale>0]
		if state!=last_frame or (pip.wet or pip.air<1 or s.id in ["gate","win"]) and frames%6==1:
			queue_redraw()
			last_frame=state
	else:queue_redraw()

func badge(rect:Rect2,fill:Color,border:Color=Color.TRANSPARENT,r=12.0):
	var style=StyleBoxFlat.new()
	style.bg_color=fill
	style.set_corner_radius_all(int(r))
	style.set_border_width_all(2 if border.a>0 else 0)
	style.border_color=border
	style.shadow_size=3
	style.shadow_offset=Vector2(0,2)
	style.shadow_color=Color(0,0,.08,.27)
	draw_style_box(style,rect)

func text_at(p,txt,sz=20,color=paper,centre=false,face=font,stroke=0):
	var size=face.get_string_size(txt,HORIZONTAL_ALIGNMENT_LEFT,-1,sz)
	if centre: p.x-=size.x*.5
	p=p.round()
	if stroke: draw_string_outline(face,p,txt,0,-1,sz,stroke,ink)
	draw_string(face,p,txt,0,-1,sz,color)

func heart(p,c):
	draw_circle(p+Vector2(-4,-3),5.6,c,true,-1,true)
	draw_circle(p+Vector2(4,-3),5.6,c,true,-1,true)
	draw_colored_polygon([p+Vector2(-9,-1),p+Vector2(9,-1),p+Vector2(0,9)],c)

func stamp(p):
	draw_circle(p,24,paper,true,-1,true)
	draw_circle(p,21,red,true,-1,true)
	draw_circle(p,18,Color("cc3938"),false,1.5,true)
	draw_rect(Rect2(p-Vector2(13,8),Vector2(26,17)),paper)
	draw_polyline([p+Vector2(-13,-8),p+Vector2(0,2),p+Vector2(13,-8)],Color("d54135"),2,true)
	draw_circle(p,3,gold,true,-1,true)

func _draw():
	if !g:return

	if g.finale>0:
		guide_layer.visible=false
		badge(Rect2(92,340,456,116),ink,gold,24)
		text_at(Vector2(320,392),"The last ferry is home!" if g.victory else "Missed the ferry",34,gold,true)
		text_at(Vector2(320,430),"%d deeds    •    %d rescues"%[g.total if g.victory else g.deed-1,Yard.deaths],21,paper,true)
		return
	if g.stage>=g.steps.size():return
	var s=g.steps[g.stage]
	var p=Vector2(15,14)
	badge(Rect2(p,Vector2(156,34)),ink,Color("fef1cc"),17)
	for i in 5:
		heart(p+Vector2(20+24*i,18),red if i<ceil(Yard.health*5) else Color("496076"))
	text_at(p+Vector2(135,24),"×"+str(3-Yard.deaths),16,paper,true)
	var t=g.limit-g.age
	badge(Rect2(489,14,136,39),ink,Color("9be3db"),20)
	var phase=fmod(g.age/g.limit*2,1)
	draw_arc(Vector2(512,34),13,-PI*.5,TAU*(1-phase)-PI*.5,25,aqua,3,true)
	var h=(g.tide+2.79)*6
	draw_line(Vector2(505,40-h),Vector2(519,40-h),paper,2)
	text_at(Vector2(535,40),"%d:%02d"%[int(t)/60,int(t)%60],20)
	text_at(Vector2(600,39),"I" if g.age<g.limit*.5 else "II",16,gold,true)
	text_at(Vector2(557,71),"FLOOD" if phase<.5 else "EBB",15,paper,true,font,5)
	if pip.wet or pip.air<.98:
		badge(Rect2(15,55,156,29),ink)
		text_at(Vector2(26,75),"AIR",15,aqua)
		for i in 8:
			draw_circle(Vector2(63+13*i,69),4.8,aqua if pip.air*8>i else Color("3c5776"),true,-1,true)
		text_at(Vector2(22,103),"%.1f m"%maxf(0,g.tide-pip.position.y) + ("   COLD" if pip.frozen else ""),17,paper,false,font,5)
	var note=g.message if g.show_for>0 else ""
	var action=""
	if g.age<4.0 and !note:
		note="Call the last ferry before two tides pass."
	if s.id=="gate":
		text_at(Vector2(320,66),"TOLL   %.1f"%g.town.duty,24,gold,true,font,6)
	elif s.id=="win":
		var remaining=g.boy.position.distance_to(g.course[g.mile])
		for i in range(g.mile+1,g.course.size()):remaining+=g.course[i-1].distance_to(g.course[i])
		text_at(Vector2(320,66),"RIVAL   %.1f s"%(remaining/g.race_time),22,gold,true,font,6)
	if pip.dead>0:
		note="Pulled ashore  •  %d rescues left"%(3-Yard.deaths)
	elif pip.wet and pip.air<.26:
		note="Out of air! Hold A"
	elif pip.wet and absf(pip.position.y-g.tide)<2 and !pip.near_ladder() and !note and s.id in ["escape","return","kit","office","mill","ask","winch","pilot","race"]:
		note="Swim to yellow rungs or a slipway"
	if g.ready_for(s) and s.action:action=s.action
	elif pip.wet and pip.near_ladder():action="X   Climb"
	elif pip.wet:action="A   Rise      B   Dive"
	if note: text_at(Vector2(320,117),note,21,gold,true,font,6)
	if action:
		var w=font.get_string_size(action,0,-1,18).x+32
		badge(Rect2(320-w*.5,345,w,31),gold,ink,16)
		text_at(Vector2(320,367),action,18,ink,true)
	if g.cargo!="" and g.cargo!="key":
		text_at(Vector2(22,125 if pip.wet else 71),{"skiff":"TOWING","cat":"SOOT","letter":"KEEP DRY","clapper":"CLAPPER"}[g.cargo],16,gold,false,font,5)
	var width=clampf(font.get_string_size(s.title,0,-1,22).x+99,334,610)
	var x=floor(320-width*.5)
	badge(Rect2(x,397,width,68),Color("142b46f5"),Color("fff2d4"),18)
	stamp(Vector2(x+37,431))
	text_at(Vector2(x+74,422),"LAST FERRY     /     DEED  %d OF %d"%[s.deed,g.total],15,gold)
	text_at(Vector2(x+74,449),s.title,22,paper)

func guide(at:Vector3):
	var cam=pip.cam
	var vector=cam.to_local(at)
	if (at-pip.position).length()<2.8:return
	var location=cam.unproject_position(at)
	if vector.z>=-.1:
		location=Vector2(-1500 if vector.x<0 else 2140,240)
	var offset=location-Vector2(320,240)
	var unit=maxf(absf(offset.x)/292,absf(offset.y)/127)
	var target=Vector2(320,240)+offset/maxf(1,unit)
	var a=offset.normalized() if unit>1 else Vector2.DOWN
	if unit<=1:target-=a*26
	var b=a.orthogonal()
	guide_layer.draw_circle(target,13,ink,true,-1,true)
	guide_layer.draw_colored_polygon([target+a*10,target-a*6+b*7,target-a*3,target-a*6-b*7],gold)
	var label="%dm"%int(at.distance_to(pip.position))
	var where=(target+Vector2(-32,-16)).round()
	guide_layer.draw_string_outline(font,where,label,1,64,15,5,ink)
	guide_layer.draw_string(font,where,label,1,64,15,paper)



