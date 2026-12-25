
extends "res://play/new_house/layout.gd"

func casework(s):
	var t = s.t
	var h = s.h
	var w = s.width
	var d = s.deep
	var mid = -F*d*.5
	var fridge = s.type=="fridge"
	var drawer = s.type=="drawer"
	var entry = s.type=="entry"
	var c = cream if fridge else (shade if s.room=="Kitchen" or luxury>0 else walnut)
	var trim = c.lightened(.2)
	var dark = c.darkened(.45)
	paint(t,-F*(d-.03)+U*h*.5,Vector3(w,h,.06),ink if entry else cream)
	for a in [-1,1]:
		paint(t,mid+U*h*.5+X*a*(w*.5-.025),Vector3(.05,h,d),c)
	for y in [.05,h-.035]:
		paint(t,mid+U*y,Vector3(w,.07,d),c if fridge else walnut,"paint",.022)
	paint(t,U*.06+mid,Vector3(w-.05,.12,d-.1),dark)
	var pen = Make.new()
	if drawer:
		var low = h-.35
		paint(t,U*(low+.08)*.5,Vector3(w-.066,low-.08,.04),c)
		for i in 2:
			var y = .09+(low-.1)*(.25+i*.5)
			paint(t,U*y+F*.025,Vector3(w-.09,(low-.1)*.5-.022,.038),trim)
			paint(t,U*y+F*.055,Vector3(.24,.033,.06),gold,"gold")
		pen.color = walnut
		pen.box("paint",U*(low+.02)-F*.3,Vector3(w-.08,.038,.59))
		for a in [-1,1]:pen.box("paint",U*(low+.085)-F*.3+X*a*.41,Vector3(.032,.15,.58))
		pen.color = c
		pen.box("paint",U*(low+.14),Vector3(w-.07,.26,.065))
		pen.color = trim
		pen.box("paint",U*(low+.14)+F*.03,Vector3(w-.13,.19,.033))
		pen.color = gold
		pen.box("gold",Vector3(0,low+.14,.074),Vector3(.28,.04,.056))
	else:
		if not entry:
			for y in [.62,.96,1.30,1.64]:
				if y<h-.1:paint(t,mid+U*y,Vector3(w-.06,.04,d-.14),trim)
			for i in 4:
				if s.room not in ["Dining","Kitchen"]:
					prop(t,"furniture_bits/book_single",Vector3(-.26+i*.166,.085,-.297),.22+i*.029,PI,.12,.17)
					continue
				prop(t,["kitchen_objects/flourbag009","food_and_utensils/jam_1","ultimatefood/apple","ultimatefood/orange"][i],Vector3(-.3+i*.196,.085,-.32),[.24,.18,.12,.12][i])
		pen.color = c
		pen.box("paint",U*h*.5,Vector3(w-.024,h-.045,.106),.047)
		if fridge:
			pen.color = dark
			pen.box("metal",U*(h-.49)+F*.053,Vector3(w-.06,.022,.01))
			pen.color = gold
			for y in [h-.75,h-.29]:pen.box("metal",X*.324+U*y+F*.082,Vector3(.057,.3,.085))
			pen.color = Color("fff8d7")
			pen.box("paint",U*1.15+F*.059,Vector3(.46,.49,.009))
			plaque(s.panel,"Morning!",U*1.342+F*.071,.062,ink)
			for a in [-1,1]:
				pen.color = shade if a<0 else Color("d55638")
				pen.ball("paint",Vector3(a*.2,1.39,.074),.042)
			plaque(s.panel,"HONEY",U*1.73+F*.062,.1,shade)
		else:
			for j in 2:
				var m = U*h*(.25+.5*j)
				pen.color = trim
				pen.box("paint",m+F*.054,Vector3(w-.14,h*.5-.13,.036))
				pen.color = c
				pen.box("paint",m+F*.07,Vector3(w-.19,h*.5-.185,.023))
			pen.color = gold
			pen.ball("gold",Vector3(.329,h*.51,.124),.058)
			if not entry:
				pen.color = ink
				pen.box("paint",Vector3(0,h*.75,.089),Vector3(.71,.23,.016))
				plaque(s.panel,s.id.to_upper(),U*h*.75+F*.104,.106,cream)
	s.panel.add_child(pen.node())
	if s.id=="drawer":
		prop(t,"restaurant_bits/cuttingboard",mid+U*h,.032,PI,.51,.32)
		for i in 3:prop(t,["ultimatefood/apple","ultimatefood/orange","ultimatefood/banana"][i],mid+U*(h+.032)+X*(-.14+.13*i),.117,.7*i)
	elif s.type=="cupboard":
		prop(t,"ultimatehomeinterior/houseplant_5",mid+U*h+X*.19,.4)
		prop(t,"toonshootergamekit/cardboard_boxes",mid+U*h-X*.18,.21,PI,.36,.32)
	elif fridge:
		prop(t,"kitchen_objects/kettle004",mid+U*h-X*.13,.27)
		prop(t,"restaurant_bits/bowl",mid+U*h+X*.2,.122)

func appliance(s,id):
	var t = s.t
	var h = s.h
	var mid = -F*s.deep*.5
	if s.type in ["dishwasher","washer"]:
		var dw = s.type=="dishwasher"
		paint(t,mid+U*h*.5,Vector3(.93,h,.69),plate)
		paint(t,U*h*.46,Vector3(.81,h*.69,.025),ink)
		paint(t,U*(h-.093),Vector3(.88,.15,.041),shade)
		paint(t,X*.27+U*(h-.092)+F*.036,Vector3(.13,.055,.02),Color("b3eccb"))
		var pen = Make.new()
		pen.color = cream
		pen.box("paint",U*.408,Vector3(.89,.72,.072))
		if dw:
			pen.color = shade
			pen.box("metal",U*.684+F*.053,Vector3(.6,.058,.092))
			for y in [.29,.49]:paint(t,U*y+F*.012,Vector3(.83,.017,.035),plate)
		else:
			pen.color = shade
			pen.ball("metal",Transform3D(Basis(X,PI*.5),U*.42),.31,.21)
			pen.color = ink
			pen.ball("paint",Transform3D(Basis(X,PI*.5),U*.42+F*.032),.239,.26)
		s.panel.add_child(pen.node())
		var active = Make.new()
		active.color=Color("8fff94")
		active.box("glow",X*.27+U*(h-.092)+F*.05,Vector3(.12,.05,.022))
		s.pilot=active.node()
		node(self,t).add_child(s.pilot)
		s.pilot.hide()
	else:
		prop(t,"ultimatehomeinterior/"+id,mid,h,PI,.945,s.deep)
	if s.type=="sink":
		prop(t,"food_and_utensils/sponge_1",mid+U*(h-.14)+X*.31,.04)
		var stream = Make.new()
		stream.color = Color("77e6fc")
		stream.tube("paint",mid+U*(h-.056),mid+U*(h-.34),.017)
		s.flow = stream.node()
		node(self,t).add_child(s.flow)
		s.flow.hide()
	if s.type=="stove":
		var heat = Make.new()
		heat.color = Color("ff5919")
		heat.ring("glow",U*(h+.019)-F*.19+X*.19,.15,.022)
		s.heat = heat.node()
		node(self,t).add_child(s.heat)
		s.heat.hide()
		s.glow=Make.lamp(self,t*Vector3(.19,1.08,-.19),Color("ff792f"),1.2,.56)
		s.glow.hide()

func casement(t,sill,top,side,key):
	if side==0:
		var sash=node(self,t)
		var m=Make.new()
		m.color=shade
		var high=(top-sill)*.52
		for h in [sill+.1,sill+high]:
			m.box("paint",Vector3(0,h,.073),Vector3(2.15,.043,.045))
		for x in [-.53,.53]:
			m.box("paint",Vector3(x,sill+high*.5,.073),Vector3(.043,high,.043))
		m.color=gold
		m.box("gold",Vector3(0,sill+.117,.115),Vector3(.19,.039,.072))
		paint(t,Vector3(0,1.75,.09),Vector3(.073,.072,.069),walnut)
		sash.add_child(m.node())
		windows[key]=sash
	var rod := Make.new()
	rod.base=t
	rod.color = gold
	rod.tube("gold",Vector3(-1.43,top+.13,.14),Vector3(1.43,top+.13,.14),.027)
	var fabric = [Color("f47855"),Color("608282"),Color("4578a1"),Color("e69943"),Color("877199"),Color("77a292")][(theme+USES.find(key))%6]
	for a in [-1,1]:
		rod.ball("gold",Vector3(a*1.445,top+.13,.14),.062)
		for k in 4:
			var at = Vector3(a*(.97+k*.092),(sill+top+.14)*.5,.144+.032*(k%2))
			rod.color = fabric.lightened(.16*(k%2))
			rod.box("cloth",at,Vector3(.122,top-sill+.14+sin(k)*.064,.11),.044)
			rod.color = cream
			rod.box("paint",at-U*.17+F*.006,Vector3(.13,.079,.118),.018)
	add_child(rod.node())
	paint(t,U*sill+F*.12,Vector3(2.37,.067,.31),cream)
	if side==0:
		prop(t,"furniture_bits/cactus_small_a",Vector3(.61,sill+.037,.141),.24)
		prop(t,"ultimatehomeinterior/houseplant_5",Vector3(-.67,sill+.037,.135),.268)
	var sl = OmniLight3D.new()
	add_child(sl)
	sl.position = t*Vector3(0,2.05,.28)
	sl.light_color = Color("a8c3ff") if theme==4 else Color("fff1d4")
	sl.light_energy = .68 if theme==4 else 1.22
	sl.omni_range = 3.6

func outdoors():
	var snow = theme==2
	
	var ground = "snow/snow_01_diff" if snow else "grass/leafy_grass_diff"
	slab(Transform3D.IDENTITY,Vector3(8,-.25,4),Vector3(155,.14,155),Color.WHITE,ground,7.0)
	var tree = ["forest_nature/tree_1_c_color1","pine_tree/spruce_tree_4a652944","pine_tree/low_poly_pine_107e3eab","palm_tree/low_poly_palm_tree_58f44820","forest_nature/tree_1_b_color1","forest_nature/tree_1_c_color1"][theme]
	var bg = ["city_builder_bits/building_a","farmbuildings/barn","city_builder_bits/building_b"][outdoor]
	var ends=grid.keys().map(func(c):return c.x*unit)
	for side in [-1,1]:
		for i in range(-4,9):
			var x = i*4.5
			var z = (unit if side==1 else .0)+side*(8.0+art.randf()*3)
			model(self,tree,Vector3(x,-.23,z),art.randf_range(4.1,7.9),x)
			model(self,"forest_nature/bush_1_a_color1",Vector3(x+1.1,-.21,z-side*2),1.7,x*.3,3.6)
			if i%2==0:model(self,bg,Vector3(x+1,-.18,z+side*8),8 if outdoor!=1 else 5.8,PI if side<0 else 0.0)
		for i in 6:
			var p = Vector3((ends.min()-8 if side<0 else ends.max()+8),-.19,i*4-5)
			model(self,tree,p,art.randf_range(4,8),float(i))
			model(self,bg,p+X*side*8,7,PI*side*.5)


func house(random):
	plan(random)
	for key in rooms:
		var area = rooms[key]
		var base = Transform3D(Basis.IDENTITY,area.p)
		solid(base,U*(H+.08),Vector3(unit,.16,unit))
		solid(base,-U*.1,Vector3(unit,.2,unit))
		var tiles = key in ["Kitchen","Laundry","Bath"]
		var oak = ["wood_floor/laminate_floor_02_diff_toon","wood/walnut_veneer_02_diff_painted","wood_floor/laminate_floor_02_diff","wood_floor/laminate_floor_02_diff_retro","wood/walnut_veneer_02_diff","planks/weathered_brown_planks_diff"][theme]
		var floor_mat = ["home/checkers_toon","floor_tiles_08/floor_tiles_08_diff_painted","floor_tiles_08/floor_tiles_08_diff","home/checkers_retro","wood/walnut_veneer_02_diff","floor_tiles_08/floor_tiles_08_diff"][theme]
		var floor_tint = Color(["ffe2a1","ffd47d","dcebed","efb371","c19784","faf9df"][theme])
		slab(base,-U*.06,Vector3(unit,.12,unit),floor_tint,floor_mat if tiles else oak,3.24 if tiles else 2.4)
		slab(base,U*(H+.07),Vector3(unit,.14,unit),cream,"home/cream-plaster")
		for i in 4:
			var wall = area.faces[i]
			build_wall(key,wall.t,wall.door,wall.exterior,i)
		furnish(key,area.faces)
		if not blind: decor(key,area)
	if not blind:
		for s in sites.values():
			fixture(s)
			dress(s)
		for pen in pens.values():add_child(pen.node())
		pens.clear()
		lighting()

func build_wall(key,t,door,window,side):
	var w = unit*.5
	var c = Color(["f8c470","f4b492","a4ddd4","f9bec4","adced9","b2d587","f1d299","b1c3de","ced68b"][USES.find(key)])
	var half := .86 if door else (1.11 if window else 0.0)
	var top := 2.31 if door else 2.56
	var sill = 1.42 if side==0 and key in ["Kitchen","Laundry","Porch"] else 1.04
	var tone=Color(["fff0c6","f6b6a0","d4edff","eac496","7b83a2","dcdfb8"][theme])
	c=c.lerp(tone,[.15,.52,.75,.22,.77,.55][theme])
	if theme==4:c=c.darkened(.18)
	var wy = t.translated_local(-F*.04)
	for a in [-1,1]:
		var center = X*a*(w+half)*.5
		solid(wy,center+U*H*.5,Vector3(w-half,H,.08))
		slab(wy,center+U*H*.5,Vector3(w-half,H,.08),c,"home/cream-plaster")
		paint(t,center+U*.4,Vector3(w-half,.8,.03),shade)
		for y in [.08,.82]:
			paint(t,center+U*y,Vector3(w-half,.08,.065),cream)
	if half > 0:
		solid(wy,U*(H+top)*.5,Vector3(half*2,H-top,.08))
		slab(wy,U*(H+top)*.5,Vector3(half*2,H-top,.08),c,"home/cream-plaster")
		if door:
			for a in [-1,1]:paint(t,X*a*half+U*1.17,Vector3(.14,2.34,.17),cream)
			paint(t,U*top,Vector3(2,.14,.19),cream)
			paint(t,U*2.56,Vector3(1.24,.27,.07),ink)
			plaque(node(self,t),rooms[key].faces[side].to.to_upper(),U*2.55+F*.04,.157,cream)
		else:
			solid(wy,U*(top*.5),Vector3(half*2,top,.08))
			slab(wy,U*sill*.5,Vector3(half*2,sill,.08),c,"home/cream-plaster")
			if not blind:casement(t,sill,top,side,key)
			for x in [-half,0,half]:
				paint(t,X*x+U*(sill+top)*.5,Vector3(.08,top-sill,.13),cream)
			for y in [sill,sill*.3+top*.7,top]:
				paint(t,U*y,Vector3(half*2+.18,.075,.2),cream)
	paint(t,U*(H-.07),Vector3(2*w,.14,.15),cream)

func fixture(s):
	var t = s.t
	var h = s.h
	var w = s.width
	var d = s.deep
	var mid = -F*d*.5
	match s.type:
		"switch":
			paint(t,U*h,Vector3(.17,.23,.05),cream)
			var key = Make.new()
			key.color = gold
			key.box("metal",F*.04,Vector3(.08,.13,.045))
			switches[s.room] = key.node()
			s.node.add_child(switches[s.room])
		"sofa","bed":
			if s.type=="sofa":
				var seat = ["ultimatehomeinterior/couch_medium2","furniture_bits/couch_pillows","ultimatehomeinterior/couch_large1","ultimatehomeinterior/couch_large2"][(theme+luxury)%4]
				prop(t,seat,mid,.92,PI,w,d)
			else:prop(t,"furniture_bits/bed_double_a" if theme%2==0 else "ultimatehomeinterior/bed_king",mid,.87,PI*.5,d,w)
		"stove","sink","washer","dishwasher":
			var name_ = {"stove":"kitchen_oven_large","sink":"kitchen_sink","washer":"bathroom_washingmachine","dishwasher":"kitchen_oven"}[s.type]
			appliance(s,name_)
		"lamp":prop(t,"ultimatehomeinterior/light_stand1",mid,h,PI,w,d)
		"plant":
			var id={"palm":"houseplant_1","cactus":"houseplant_3","fern":"houseplant_7"}.get(s.id,"houseplant_6")
			prop(t,"ultimatehomeinterior/"+id,mid,h+.39,PI,w,d)
		"table","desk","iron":
			prop(t,"furniture_bits/table_medium_long",mid,h,PI,w,d)
		"bowl":
			prop(t,"restaurant_bits/bowl",mid,h,PI,.37,.37)
			paint(t,Vector3(0,.46,-d+.05),Vector3(.68,.22,.066),ink)
			plaque(s.node,"FIG   /   CAT" if s.id=="cat bowl" else "MILO   /   DOG",Vector3(0,.325,-d+.09),.083,cream)
			paint(t,mid+U*.009,Vector3(.77,.016,.55),Color("ffac64") if s.id=="cat bowl" else Color("8abdc1"),"cloth")
		"bin":prop(t,"ultimatehomeinterior/trashcan_green",mid,h,PI,w,d)
		"bath":prop(t,"ultimatehomeinterior/bathroom_bathtub",mid,h,PI*.5,d,w)
		"line":
			for a in [-1,1]:
				paint(t,X*a*.53-F*.2+U*.76,Vector3(.045,1.49,.043),walnut)
				paint(t,X*a*.53-F*.2+U*1.395,Vector3(.043,.045,.48),walnut)
			paint(t,U*1.38,Vector3(1.13,.018,.018),ink)
			for x in [-.37,.37]:
				paint(t,X*x+U*1.172,Vector3(.25,.399,.033),cream,"cloth")
				paint(t,X*x+U*1.37,Vector3(.034,.098,.049),gold)
		"basket":
			prop(t,"ultimatehomeinterior/trashcan_cylindric",mid,h,PI,w,d)
			paint(t,mid+U*(h-.02),Vector3(w*.69,.06,d*.62),shade,"cloth")
		"shelf","books":
			prop(t,"ultimatehomeinterior/shelf_small2",mid,h,PI,w,d)
			if s.type=="books":
				for j in 8:
					var x=-.37+j*.105
					var h1=art.randf_range(.26,.37)
					paint(t,Vector3(x,h+h1*.5,-.505),Vector3(.083,h1,.23),Color.from_hsv(.18*j,.48,.76))
					paint(t,Vector3(x,h+.07,-.39),Vector3(.075,.025,.02),cream)
		"pane":
			var lever=Make.new()
			lever.color=gold
			lever.tube("gold",Vector3(0,.31,.109-d),Vector3.ZERO,.018)
			lever.color=walnut
			lever.tube("paint",-X*.106,X*.106,.029)
			s.handle=lever.node()
			s.node.add_child(s.handle)
		"spill":pass
		"drawer","fridge","cupboard","entry":casework(s)
		_:
			prop(t,"ultimatehomeinterior/drawer_1",mid,h,PI,w,d)
			if s.type=="clock":prop(t,"electronics_appliances/alarm_clock_01",mid+U*h,.18)
			if s.type=="tv":prop(t,"television/3december_2021_day_16_tv_time_c8ca01f1",mid+U*h,.54)
			if s.type=="board":prop(t,"restaurant_bits/cuttingboard",mid+U*h,.03,PI,.55,.38)

func decor(key,area):
	var t = Transform3D(Basis.IDENTITY,area.p)
	var pendant = ["light_ceiling4","light_ceiling2","light_cube","light_ceiling1","light_icosahedron","light_ceiling3"][theme]
	prop(t,"ultimatehomeinterior/"+pendant,U*(H-.53),.53)
	textiles(key,area)
	for i in 4:
		var wall=area.faces[i]
		if not wall.exterior and not wall.door:
			picture(wall.t.translated_local(U*1.91),1.1,art.randi()%4)
		for side in [-1,1]:
			var tx=wall.t.translated_local(X*side*(2.33 if i>0 else 1.92))
			if i==0 and key not in ["Kitchen","Porch"]:
				if side==1 and key!="Dining":
					prop(tx,"ultimatehomeinterior/houseplant_"+str([1,4,6][luxury]),F*.53,1.05,PI,.63,.58)
				elif key!="Laundry":picture(tx.translated_local(U*1.78),.69,art.randi()%4)
			if i!=0 and luxury>0:
				paint(tx,U*1.48,Vector3(.065,2.94,.065),shade)
	if key=="Laundry":
		prop(area.faces[0].t,"ultimatehomeinterior/bathroom_towel",Vector3(-.55,1.09,.1),.29,PI,.36,.12)
	if key=="Nursery":
		prop(area.faces[0].t,"teddy_bear/teddy_0ce76299",Vector3(-1.75,0,.57),.53)
	if luxury==2 and key in ["Lounge","Study","Nursery"]:
		var axis=area.faces[0].t
		for side in [-1,1]:
			paint(axis,Vector3(side*1.55,1.5,.08),Vector3(.11,3.0,.19),cream)
			for y in [.19,2.81]:paint(axis,Vector3(side*1.55,y,.09),Vector3(.21,.14,.22),gold)
	if clutter>=2 and key in ["Lounge","Porch","Study","Nursery"]:
		var axis=area.faces[0].t
		var place=Vector3(-2.35,0,.51) if key!="Porch" else Vector3(.92,0,.37)
		prop(axis,"toonshootergamekit/cardboard_boxes_7769",place,.54,.17,.64,.46)
	if theme==2 or luxury==2:
		for i in 4:
			var b=area.faces[i].t
			paint(b,U*2.93+F*.09,Vector3(unit,.15,.17),walnut)
		paint(t,U*3,Vector3(.12,.19,unit),walnut)
	var l = OmniLight3D.new()
	l.position = area.p+U*2.44
	l.omni_range = 5.1
	l.light_energy = [4.5,4.3,3.8,4.1,3.8,4.6][theme]
	l.light_color = Color(["fff1d1","ffdaaa","effaff","ffce8e","ffbd78","ffe4c4"][theme])
	add_child(l)
	lamps[key] = l

func lighting():
	var world := WorldEnvironment.new()
	var env := Environment.new()
	world.environment = env
	outdoors()
	env.background_mode = Environment.BG_SKY
	var sky = Sky.new()
	var sky_mat = ProceduralSkyMaterial.new()
	sky_mat.sky_top_color = Color("254593") if theme!=4 else Color("171726")
	sky_mat.sky_horizon_color = Color("a8dfff") if theme!=4 else Color("6f7cb7")
	sky.sky_material = sky_mat
	env.sky = sky
	env.ssao_radius = .55
	env.ssao_intensity = 3.0
	env.ssao_power = 1.55
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = [1.13,1.16,1.12,1.1,.93,1.07][theme]
	env.tonemap_white = 4
	env.fog_enabled = true
	env.fog_light_color = Color("ffeaad") if theme!=4 else Color("365580")
	env.fog_density = .006
	env.fog_height = -1.4
	env.fog_height_density = .4
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("e4edff")
	env.ambient_light_energy = [.48,.37,.48,.43,.18,.4][theme]
	env.ssao_enabled = true
	add_child(world)
	var sun = DirectionalLight3D.new()
	add_child(sun)
	sun.rotation_degrees = Vector3(-35,-32,0)
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 28
	sun.light_energy = 2.15 if theme!=4 else .27
	sun.light_color = Color("ffe0ad") if theme!=4 else Color("9ab6ff")
	var beam=-rooms.Kitchen.faces[0].t.basis.z
	sun.rotation=Vector3(-.43,atan2(beam.x,beam.z)+.39,0)
	sun.light_energy=[2.5,2.05,2.72,1.9,.18,2.38][theme]


func handmade(what,kind):
	var pen=Make.new()
	pen.color=Color("de6045") if what=="red book" else shade
	match kind:
		"@book":
			pen.box("paint",U*.13,Vector3(.066,.26,.2))
			pen.color=cream
			pen.box("paint",U*.13-F*.01,Vector3(.051,.245,.19))
			pen.color=gold
			pen.box("paint",U*.184+F*.1,Vector3(.062,.035,.01))
		"@shirt","@quilt":
			pen.color=Color("5a9aba") if what!="quilt" else Color("df8950")
			pen.box("cloth",U*.034,Vector3(.29,.067,.225))
			pen.color=cream
			for i in [-1,1]:
				pen.box("cloth",X*.123*i+U*.072,Vector3(.043,.013,.213))
			pen.ball("cloth",U*.062-F*.083,.044,.27)
			pen.color=ink
			for i in 3:pen.ball("paint",U*.068+F*.037*i,.006)
		"@shoe":
			pen.color=cream
			pen.box("paint",U*.02,Vector3(.128,.042,.286))
			pen.color=Color("dc5a36")
			pen.box("cloth",U*.056,Vector3(.125,.072,.28))
			pen.ball("cloth",U*.096+F*.071,.061)
			pen.color=cream
			for i in 3:pen.box("paint",U*.092-F*.032*i,Vector3(.086,.014,.015))
		"@pens":
			for i in 5:
				pen.color=Color.from_hsv(.16*i,.7,.9)
				pen.tube("paint",U*.01+X*i*.025-F*.1,U*.01+X*i*.025+F*.1,.011)
	var n=Node3D.new()
	n.add_child(pen.node())
	return n

func art_index():return (theme+luxury*3+clutter)%6

func residents():
	resident("Grandpa","Lounge","ultimate_animated_characters/oldclassy_male",1.68)
	resident("Pip","Nursery","child/puppet_kid_b30af4c1",1.11)
	resident("Fig","Dining","cat/tuxedo_cat_animated_2_0_783fcb78",.37)
	resident("Milo","Dining","ultimate_animated_animals/shibainu",.52)
	var room = ["Laundry","Kitchen","Study" if rooms.has("Study") else "Porch","Porch","Kitchen","Bath" if rooms.has("Bath") else "Laundry"][art_index()]
	resident("Gran",room,pick(["ultimate_animated_characters/casual3_female","ultimate_animated_characters/casual_female","ultimate_animated_characters/oldclassy_female"]),1.61)

func resident(id,key,mesh,h):
	var s=station(id,key,Transform3D(Basis.IDENTITY,rooms[key].p),"person",h*.68,0,.6)
	var body=node(self)
	s.obj=body
	s.start=r.randf_range(0,TAU)
	s.speed=r.randf_range(.43,.83)
	s.animal=h<.7
	s.rest=0.0
	s.flee=0.0
	s.move=""
	s.skin=model(body,mesh,Vector3.ZERO,h,0)
	s.feet=rooms[key].p+Vector3(sin(s.start),0,cos(s.start))
	if key=="Kitchen":
		var x=rooms.Kitchen.reverse*.69
		s.feet=rooms.Kitchen.p+rooms.Kitchen.faces[0].t.basis*Vector3(x,0,-1.17)
		s.rest=2.3
	body.position=s.feet
	friends.append(s)

func family_tick(dt):
	for s in friends:
		var t=day*s.speed+s.start
		var to=rooms[s.room].p+Vector3(sin(t)*1.32,0,cos(t*1.5)*1.12)
		if s.has("destination"):to=s.destination
		elif s.id=="Milo":to=rooms[s.room].p+Vector3(cos(t*.75)*1.15,0,sin(t*.75)*1.22)
		for other in friends:
			if other==s or other.room!=s.room:continue
			var sep=s.feet-other.feet
			var desired=.78 if not s.animal else .58
			if sep.length()<desired:
				to+=sep.normalized()*(desired-sep.length())*3.2
		var near = me.position-s.feet
		near.y=0
		var dist=near.length()
		if s.room==here and dist<1.42:
			if s.flee>day:to=s.feet-near.normalized()
			elif dist<.78:to=s.feet-near.normalized()*.44
			else:to=s.feet
		var offset=to-rooms[s.room].p
		offset=offset.clamp(Vector3(-1.36,0,-1.36),Vector3(1.36,0,1.36))
		var dest=rooms[s.room].p+offset
		var delta=dest-s.feet
		if s.has("destination") and s.room!=here:
			dest=s.destination
			delta=dest-s.feet
		var moving = delta.length()>.02 and day>s.rest
		if moving:s.feet=s.feet.move_toward(dest,dt*(1.35 if s.flee>day else (.92 if s.animal else .72)))
		s.obj.position=s.feet
		s.pos=s.feet+U*s.h
		s.node.position=s.pos
		if not blind:
			var heading=delta if moving else near
			s.obj.rotation.y=lerp_angle(s.obj.rotation.y,atan2(-heading.x,-heading.z),dt*6.0)
			var now="walk" if moving else ("wave" if s.rest>day and not s.animal else "idle")
			if s.rest>1000:now="sleep"
			if s.get("requested",false) and not moving:now="sit" if s.id=="Fig" else "eat"
			if s.move!=now:
				Lib.play(s.skin,now)
				s.move=now


var night_light

func workshop(tasks):
	var s=sites.brewer
	var device = "coffee_machine/coffee_maker_low_poly_29472731"
	if tasks.drink in ["tea","hot cocoa"]:device="kitchen_fixtures/electrickettle016"
	if tasks.drink in ["banana milk","apple shake","orange juice"]:device="kitchen_fixtures/blender003"
	model(s.node,device,Vector3(.16,.0,-.464),.396)
	var ready=Make.new()
	ready.color=Color("86ed8d")
	ready.ball("glow",Vector3(.16,.28,-.31),.029)
	s.lit=ready.node()
	s.node.add_child(s.lit)
	s.lit.hide()
	var a = sites.iron
	var pen=Make.new()
	pen.color=ink
	pen.box("metal",U*.023,Vector3(.203,.044,.116))
	pen.color=shade
	pen.box("paint",U*.067,Vector3(.166,.072,.104))
	pen.color=cream
	pen.box("paint",U*.119,Vector3(.112,.065,.055))
	a.tool=pen.node()
	a.node.add_child(a.tool)
	a.tool.position=Vector3(.41,0,-.25)
	a.hot=Make.lamp(self,a.pos+U*.12,Color("fd7f38"),.68)
	a.hot.hide()
	night_light=Make.lamp(self,sites.lamp.pos-F*.04,Color("fff2bc"),2.44,1.32)


func picture(t,w,scene):
	var m=Make.new()
	m.base=t.scaled_local(Vector3.ONE*w)
	m.color=gold if luxury==2 else walnut
	m.box("paint",F*.04,Vector3(1,.835,.08))
	m.color=cream
	m.box("paint",F*.084,Vector3(.945,.78,.022))
	m.color=Color(["71b6b0","ec9569","3b5f73","8ab7d1"][scene])
	m.box("paint",F*.101,Vector3(.8,.64,.012))
	m.color=Color("ffe699")
	m.cut("paint",Vector3(.174,.115,.114),Make.circle(.122),.008)
	m.color=Color("48646c") if scene!=2 else Color("709995")
	m.cut("paint",F*.121,PackedVector2Array([Vector2(-.4,-.32),Vector2(-.4,-.09),Vector2(-.17,.22),Vector2(.14,-.08),Vector2(.31,.06),Vector2(.4,-.07),Vector2(.4,-.32)]),.006)
	m.color=Color("d8f1e2")
	m.cut("paint",F*.129,PackedVector2Array([Vector2(-.255,.103),Vector2(-.17,.22),Vector2(-.04,.092),Vector2(-.13,.126),Vector2(-.18,.07)]),.006)
	m.color=Color("254656")
	m.cut("paint",F*.138,PackedVector2Array([Vector2(-.4,-.32),Vector2(-.4,-.105),Vector2(.03,-.22),Vector2(.4,-.08),Vector2(.4,-.32)]),.006)
	add_child(m.node())

func textiles(key,room):
	var t=Transform3D(room.faces[0].t.basis,room.p)
	var rug=Color(["dd7649","b14e36","44759d","edb355","85494b","c77e45"][(theme+USES.find(key)+luxury)%6])
	var round_rug=key in ["Lounge","Nursery","Sunroom"] or luxury==2 and key=="Study"
	if round_rug:
		var m=Make.new()
		m.base=t
		m.color=rug
		m.turned("cloth",Vector3.ZERO,[[1.43,.003],[1.43,.009],[.001,.009]],40)
		for radius in [1.09,1.26,1.36,.58,.64]:
			m.color=cream
			m.ring("paint",U*.009,radius,.012,40)
		for i in 16:
			m.color=cream if i%2==0 else gold
			m.ball("paint",Vector3(.862*cos(i*PI/8),.012,.862*sin(i*PI/8)),.079,.035)
		m.cut("paint",Transform3D(Basis(X,-PI*.5),U*.011),Make.star(.48,.47,8),.004)
		add_child(m.node())
	else:
		var kitchen=key in ["Kitchen","Laundry","Bath"]
		if kitchen:t=t.translated_local(-F*(unit*.5-1.61))
		var size=Vector3(3.38,.012,1.04 if kitchen else 2.43)
		var a=size.x*.5
		var b=size.z*.5
		paint(t,U*.009,size,rug,"cloth")
		for side in [-1,1]:
			for edge in [.065,.122]:
				paint(t,U*.016+X*(a-edge)*side,Vector3(.024,.003,size.z-edge*2),cream)
				paint(t,U*.016+F*(b-edge)*side,Vector3(size.x-edge*2,.003,.024),cream)
			for edge in [.197,.24]:paint(t,U*.016+X*(a-edge)*side,Vector3(.02,.005,size.z-.24),ink)
		for i in range(-3,4):
			var x=t.translated_local(X*i*.387).rotated_local(U,PI*.25)
			paint(x,U*.017,Vector3(.227,.003,.227),cream if i%2==0 else gold)
			paint(x,U*.02,Vector3(.149,.003,.149),rug)
			paint(x,U*.023,Vector3(.076,.003,.076),ink)

func dress(s):
	var t=s.t
	var h=s.h
	var d=s.deep
	var wall=t.translated_local(-F*d)
	var i=art.randi()%4
	match s.type:
		"table":
			paint(t,U*(h+.003)-F*.68,Vector3(.37,.008,1.38),shade,"cloth")
			for x in [-.59,.59]:
				for z in [-.33,-.95]:
					paint(t,Vector3(x,h+.006,z),Vector3(.57,.01,.4),Color("e5854e") if luxury==1 else Color("e5b471"),"cloth")
					prop(t,"ultimatehomeinterior/fork",Vector3(x+.211,h+.014,z),.012,PI,.034,.197)
			var chair=["ultimatehomeinterior/chair_1","furniture_bits/chair_a","ultimatehomeinterior/chair_2"][luxury]
			for sign_ in [-1,1]:
				prop(t,chair,Vector3(1.37*sign_,0,-.65),.94,PI*.5*sign_,.51,.49)

				prop(t,"furniture_bits/chair_stool_wood",Vector3(.59*sign_,0,-.14),.44,PI,.4,.41)
		"board","coffee","top","drawer","desk","books","shelf","iron","bag","clock","tv":
			if s.id in ["linen","post","drawer"]:return
			if s.type=="bag":prop(t,"survival/backpack",Vector3(0,h,-.51),.51,PI,.39,.31)
			if s.type=="desk" and s.room=="Sunroom":
				for j in 3:prop(t,"furniture_bits/cactus_medium_a",Vector3(.55*(j-1),h,-.57),.33+.05*j)
			if s.room=="Study" and s.type=="desk":prop(t,"ultimatehomeinterior/light_desk",Vector3(-.54,h,-.32),.51)
			if s.type=="top":
				prop(t,"furniture_bits/lamp_table",Vector3(.27,h,-.52),.39)
			if s.type=="tv":return
			if s.type in ["coffee","board","books"] or i==2:
				prop(wall,"furniture_bits/shelf_b_large_decorated",Vector3(0,h+.67,.16),.33,PI,.99,.31)
			else:picture(wall.translated_local(U*1.8),.86,i)
			if clutter>0 and s.type=="drawer":
				prop(t,"furniture_bits/pictureframe_small_a",Vector3(-.24,h,-.5),.25,PI,.19,.09)
				if clutter>1:prop(t,"furniture_bits/cactus_small_b",Vector3(.19,h,-.46),.248)
		"stove","sink","dishwasher","washer":
			if absf((rooms[s.room].faces[0].t.affine_inverse()*wall.origin).x)>1.8:
				prop(wall,"furniture_bits/shelf_b_large_decorated",Vector3(0,1.61,.15),.34,PI,.92,.285)
			if s.type=="dishwasher":
				for j in 3:prop(t,"restaurant_bits/plate_small",Vector3(-.19,h+.03*j,-.34),.05,PI,.28,.28)
				prop(t,"adventurers_1.0/mug_empty",Vector3(.18,h,-.27),.15)
		"cupboard","entry":
			if s.type=="entry":
				paint(t,Vector3(0,.67,-.25),Vector3(.78,1.07,.12),Color("638ba0"))
				plaque(s.panel,"POST",U*1.51+F*.115,.15,cream)
		"line":
			paint(wall,U*1.85,Vector3(.89,.25,.06),shade)
			plaque(s.node,"LAUNDRY",Vector3(0,.482,-d+.041),.13,cream)
		"basket":
			prop(wall,"ultimatehomeinterior/bathroom_towel",Vector3(0,1.08,.06),.52)
		"plant","bin":
			if s.type=="bin" and s.room=="Kitchen":picture(wall.translated_local(U*1.74),.73,i)
			if s.type=="plant" and s.room!="Porch":prop(wall,"clock/cc0_wall_clock_3_8c95c5e8",Vector3(0,1.86,.072),.48,PI,.48,.086)

