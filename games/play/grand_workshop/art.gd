extends Node3D
const M = preload("res://play/grand_workshop/model.gd")
const U = Vector3.UP
const Z = Vector3.BACK
const X = Vector3.RIGHT
const O = Vector3.ZERO
const INK = M.INK
const DEEP = M.DEEP
const CREAM = M.CREAM
const BRASS = M.BRASS
const COPPER = M.COPPER
const MINT = M.MINT
const SUN = M.SUN
const NUT = M.NUT
const TIMBER = "aa6136"
const OAK = "e29851"
const SEAL = "ffda84"
const SIGNS = ["dd6442","489798","cc8834","4a81a3","4a81a3","9670a9","dd8550","559359"]
var chimes
var g
var last_outage=-1
var key_mesh
var env: Environment
var sun:DirectionalLight3D
var glow=[]
var trim
var liner
var parts=[]
var patron
var cat
var rng:=RandomNumberGenerator.new()
var bold
var tiles={}
var paper
var fists=[]
var tools={}
var cable
var lift

func pin(up,p,turn=0.):
	return g.pin(up,p,turn)

func prop(up,id,p,h=0.,rot=0.):
	var n=Lib.make(id,h)
	up.add_child(n)
	n.position=p
	n.rotation.y=rot
	return n

func place(up,m,p=O):
	var n=m.node()
	up.add_child(n)
	n.position=p
	return n

func signboard(up,text,p,h,c=CREAM):
	var n=Label3D.new()
	n.font=bold
	n.font_size=64
	n.pixel_size=h/50.
	n.text=text
	n.modulate=Color(c)
	n.outline_size=0
	n.position=p
	n.double_sided=false
	n.alpha_cut=Label3D.ALPHA_CUT_OPAQUE_PREPASS
	up.add_child(n)
	return n

func plankbox(up,p,size,which="boards",tint="ffffff",turn=0.):
	var k=which+tint
	if not tiles.has(k):
		var wood=["wood_floor/herringbone_parquet_diff_painted","wood/warm_wood_planks_painted","planks/brown_planks_04_diff_painted","wood_floor/wood_floor_diff_painted"][g.theme]
		var names={"boards":wood,"wall":"plaster/white_plaster_02_diff_painted","walnut":"wood/walnut_veneer_02_diff_painted","cedar":"planks/wood_table_worn_diff_painted","brick":"brick_wall/red_brick_diff_painted"}
		var mat=Lib.surface(names[which],null,2.7 if which=="boards" else 2.).duplicate()
		mat.albedo_color=Color(tint)
		tiles[k]=mat
	var n=MeshInstance3D.new()
	var b=BoxMesh.new()
	b.size=size
	n.mesh=b
	n.material_override=tiles[k]
	up.add_child(n)
	n.position=p
	n.rotation.y=turn
	return n

func light(up,p,c,energy,d,shadow=false):
	var l=OmniLight3D.new()
	up.add_child(l)
	l.position=p
	l.light_color=Color(c)
	l.light_energy=energy
	l.omni_range=d
	l.omni_attenuation=1.25
	l.shadow_enabled=shadow
	l.shadow_bias=.045
	l.shadow_blur=2.
	glow.append([l,energy])
	return l

func build(parent,seed_):
	g=parent
	rng.seed=seed_
	bold=Lib.font("lilitaone")
	trim=["285868","773c43","305e59","394b78"][g.theme]
	liner=["91babb","fbb96e","9dcf9a","cca5ac"][g.theme]
	env=Environment.new()
	g.cam.environment=env
	env.background_mode=Environment.BG_SKY
	var sky=Sky.new()
	var skies=ProceduralSkyMaterial.new()
	skies.sky_top_color=Color("3578c9")
	skies.sky_horizon_color=Color("ffefc4")
	skies.ground_horizon_color=Color("ffefc4")
	skies.ground_bottom_color=Color("729bc5")
	sky.sky_material=skies
	env.sky=sky
	env.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color=Color("ffdccc")
	env.ambient_light_energy=.51
	env.ambient_light_sky_contribution=0.
	env.tonemap_mode=Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure=1.14
	env.tonemap_white=5.
	env.glow_enabled=true
	env.glow_intensity=.45
	env.glow_strength=.7
	env.ssao_enabled=true
	env.ssao_radius=.47
	env.ssao_intensity=2.4
	env.ssao_power=1.6
	sun=DirectionalLight3D.new()
	add_child(sun)
	sun.rotation_degrees=Vector3(-31,157 if g.theme%2==0 else -152,0)
	sun.light_color=Color("ffddac")
	sun.light_energy=2.5
	sun.shadow_enabled=true
	sun.directional_shadow_max_distance=26
	sun.shadow_blur=1.3
	sun.shadow_bias=.035
	room()
	beyond()
	for k in 8: cabinet(k)
	main_bench()
	service()
	for i in 32:
		var m=M.new()
		m.part(i/4,g.stock[i].get_meta("grade"),g.pet,g.dye)
		var n=place(g.stock[i],m)
		parts.append(n)
	var key=M.new()
	key.part(8,1,0,0)
	key_mesh=place(g.key,key)
	for i in 2:
		var m=M.new()
		m.shaft(SUN if i else MINT,-U*.059,U*.059,.044,"cloth")
		for end in [-1,1]:
			m.shaft(BRASS,U*.05*end,U*.066*end,.054,"gold")
			m.shaft(INK,U*.064*end,U*.068*end,.015)
		place(g.bobbins[i],m)
	var remnant=M.new()
	remnant.block(OAK,O,Vector3(.956-g.measure*.02,.146,.265),"wood")
	for i in 6: remnant.block(INK,Vector3(i*.018-.039,.074,.079),Vector3(.003,.003,.045))
	place(g.offcut,remnant)
	patron=prop(g.patron,["people/ranger_woman_2","people/villager_man_3","people/villager_woman"][g.pet],Vector3(0,0,0),1.73,PI+.36)
	cat=prop(g.cat,"cat/tuxedo_cat_animated_2_0_783fcb78",O,.44,PI)
	var arc=M.new()
	for i in 36:
		var a=2.*g.room.x/36.
		var x=a*i-g.room.x
		arc.shaft("61e5ff",Vector3(x,sin(i*34.)*.06,0),Vector3(x+a,sin((i+1)*34.)*.06,0),.026,"glow",6)
	arc.block(SUN,O,Vector3(g.room.x*2,.015,.015),"glow")
	cable=place(g.spark,arc)
	hands()
	equipment()
	decorate()
	stagecraft()

func room():
	var w=g.room.x
	var d=g.room.y
	plankbox(self,-U*.1,Vector3(2*w,.2,2*d))
	plankbox(self,U*4.36,Vector3(2*w,.16,2*d),"walnut")
	wall(Vector3(0,0,-d),0,w*2,true)
	wall(Vector3(0,0,d),PI,w*2,false)
	for side in g.annex:
		var s=side[0]
		var z=side[1]
		var l=side[2]
		var h=side[3]
		var center=Vector3(s*(w+l*.5),0,z)
		plankbox(self,center-U*.1,Vector3(l,.2,2*h))
		plankbox(self,center+U*4.36,Vector3(l,.16,2*h),"walnut")
		wall(Vector3(s*(w+l),0,z),-s*PI*.5,2*h,true)
		for t in [-1,1]:
			var width=d-h-t*z
			wall(Vector3(s*w,0,t*(d-width/2)),-s*PI*.5,width,false)
			wall(center+Z*t*h,PI if t==1 else 0,l,false)
		var arch=pin(self,Vector3(s*w,0,z),-s*PI*.5)
		var m=M.new()
		for a in [-1,1]:
			m.block(NUT,Vector3(a*h,1.98,0),Vector3(.28,3.98,.48),"wood")
			m.block(trim,Vector3(a*h,.5,0),Vector3(.35,1.,.57))
			m.block(BRASS,Vector3(a*h,1.,0),Vector3(.36,.06,.58),"gold")
			m.block(TIMBER,m.rot(Vector3(a*(h-.5),3.12,0),-a*.85),Vector3(.23,1.61,.31),"wood")
		m.block(NUT,U*3.9,Vector3(2*h+.28,.76,.48),"wood")
		m.block(trim,Vector3(0,3.53,0),Vector3(2*h,.125,.55))
		m.block(BRASS,Vector3(0,3.5,.28),Vector3(2*h,.035,.017),"gold")
		place(arch,m)
		signboard(arch,"SUN  STORE" if s<0 else "WIND  STORE",Vector3(0,3.87,.245),.31)
		light(self,center+U*3.21,"ffd299",4.9,6.3,false)
	light(self,Vector3(0,3.38,.42),"ffddad",4.4,8.,true)
	light(self,Vector3(g.bench.position.x+.74,2.45,-d+1.73),"ffecbf",2.5,4.6,true)
	light(self,Vector3(0,2.68,d-1.),"ffd598",3.,5.2)

func wall(p,angle,width,win):
	var f=pin(self,p,angle)
	var m=M.new()
	var w=width*.5
	if win:
		plankbox(f,Vector3(0,.61,-.12),Vector3(width,1.22,.23),"brick")
		plankbox(f,Vector3(0,4.07,-.12),Vector3(width,.42,.23),"wall",liner)
		var bars=roundi(width/1.2)
		for i in bars+1:
			m.block(NUT,Vector3(-w+i*width/bars,2.59,0),Vector3(.105,2.78,.16),"wood")
		for y in [1.25,2.94,3.85]:
			m.block(TIMBER,Vector3(0,y,0),Vector3(width,.1,.18),"wood")
		m.block(OAK,Vector3(0,1.23,0),Vector3(width,.09,.4),"wood")
	else:
		plankbox(f,Vector3(0,2.12,-.12),Vector3(width,4.32,.24),"wall",liner)
		m.block(trim,Vector3(0,.61,0),Vector3(width,1.22,.075),"wood")
		for i in ceili(width/.32): m.block(INK,Vector3(-w+i*.32,.61,.044),Vector3(.015,1.14,.015))
		m.block(TIMBER,Vector3(0,1.21,.03),Vector3(width,.085,.125),"wood")
		for s in [-1,1]: m.block(NUT,Vector3(s*(w-.04),2.1,0),Vector3(.18,4.2,.16),"wood")
	m.block(NUT,U*.109,Vector3(width,.218,.15),"wood")
	m.block(NUT,U*4.088,Vector3(width,.325,.23),"wood")
	place(f,m)

func cabinet(k):
	var a=g.racks[k]
	var c=a.node
	var color=SIGNS[k]
	var m=M.new()
	m.block(NUT,Vector3(0,.83,.32),Vector3(2.44,1.63,.61),"wood")
	m.block(INK,Vector3(0,1.205,.391),Vector3(2.45,.55,.382))
	m.block(trim,Vector3(0,1.93,.257),Vector3(2.46,.86,.31),"wood")
	for s in [-1,1]:
		m.block(TIMBER,Vector3(s*1.22,1.28,.42),Vector3(.115,2.49,.71),"wood")
		m.block(BRASS,Vector3(s*1.22,1.34,.78),Vector3(.045,2.23,.022),"gold")
	m.block(OAK,Vector3(0,2.54,.39),Vector3(2.67,.115,.84),"wood")
	m.block(TIMBER,Vector3(0,1.54,.55),Vector3(2.41,.12,.94),"wood")
	m.block(INK,Vector3(0,.14,.45),Vector3(2.52,.23,.88))
	for y in [.38,.673]:
		for i in 5:
			var p=Vector3((i-2)*.463,y,.71)
			m.block(OAK if i%3 else TIMBER,p,Vector3(.444,.273,.32),"wood")
			m.block(NUT,p+Z*.166,Vector3(.19,.116,.017),"metal")
			m.block(CREAM,p+Z*.18,Vector3(.138,.057,.011))
			m.shaft(BRASS,p+Z*.185-U*.055,p+Z*.23-U*.055,.029,"gold")
	m.block(color,Vector3(0,2.045,.51),Vector3(2.32,.73,.21))
	m.block(INK,Vector3(0,2.045,.61),Vector3(2.2,.58,.06))
	for s in [-1,1]:
		m.badge(Vector3(s*1.,2.05,.66),.09)
	m.block(TIMBER,Vector3(0,.86,.57),Vector3(2.4,.068,1.05),"wood")
	place(c,m)
	signboard(c,g.NAMES[k],Vector3(0,2.05,.652),.259)
	m=M.new()
	m.block(INK,O,Vector3(2.33,.063,.64))
	m.block(color,Vector3(0,.04,.327),Vector3(2.32,.209,.09))
	m.block(BRASS,Vector3(0,-.012,.398),Vector3(.254,.041,.074),"gold")
	m.block(CREAM,Vector3(0,.072,.407),Vector3(.232,.097,.017))
	for i in 5: m.block(NUT,Vector3((i-2)*.56,.095,0),Vector3(.028,.21,.625),"wood")
	place(a.tray,m)
	signboard(a.tray,"PULL",Vector3(0,.072,.42),.064,INK)
	for i in 4: signboard(a.tray,"%02d"%a.line[i],Vector3((i-1.5)*.56,.032,.38),.119)

func main_bench():
	var f=g.bench
	var m=M.new()
	for s in [-1,1]:
		for z in [.85,1.29]:
			m.block(NUT,Vector3(s*1.79,.43,z),Vector3(.24,.86,.2),"wood")
			m.block(INK,Vector3(s*1.79,.09,z),Vector3(.27,.18,.23))
	m.block(trim,Vector3(0,.55,1.),Vector3(3.8,.55,.52),"wood")
	m.block(INK,Vector3(0,.71,1.3),Vector3(3.9,.23,.103))
	for i in 4:
		m.block(TIMBER,Vector3((i-1.5)*.919,.52,1.274),Vector3(.882,.27,.107),"wood")
		m.block(BRASS,Vector3((i-1.5)*.919,.56,1.35),Vector3(.235,.05,.045),"gold")
	m.block(OAK,Vector3(0,.847,.963),Vector3(4.,.105,.865),"wood")
	m.block(trim,Vector3(0,.91,.91),Vector3(1.58,.02,.861))
	for i in 25:
		m.block("8db8ac",Vector3((i-12)*.06,.921,.91),Vector3(.002,.002,.81))
	for i in 13:
		m.block("8db8ac",Vector3(0,.921,.91+(i-6)*.06),Vector3(1.53,.002,.002))
	m.shaft(INK,Vector3(0,.922,.82),Vector3(0,.985,.82),.396,"metal",32)
	m.shaft(BRASS,Vector3(0,.96,.82),Vector3(0,.995,.82),.343,"gold",32)
	m.shaft(DEEP,Vector3(0,.987,.82),Vector3(0,1.,.82),.317,"metal",32)
	place(f,m)
	paper=pin(f,Vector3(-.91,.919,1.06),.13)
	paper.rotation.x=-PI*.5
	m=M.new()
	m.block(OAK,O,Vector3(.56,.58,.032),"wood")
	m.block(CREAM,Z*.019,Vector3(.5,.531,.014))
	m.cog(Z*.028,.121,.009,10)
	m.block(BRASS,U*.24+Z*.034,Vector3(.23,.058,.021),"gold")
	place(paper,m)
	signboard(paper,"ORDER",Vector3(0,-.174,.038),.067,INK)

func service():
	var m=M.new()
	m.block(INK,Vector3(0,.42,.43),Vector3(1.85,.84,.81),"metal")
	m.block(TIMBER,Vector3(0,.864,.521),Vector3(2.15,.105,1.),"wood")
	m.block(trim,Vector3(0,1.51,.139),Vector3(1.94,1.29,.139),"wood")
	m.block(DEEP,Vector3(0,1.89,.22),Vector3(1.78,.373,.08))
	place(g.saw,m)
	signboard(g.saw,"SAW",Vector3(0,1.9,.275),.253)
	hanging_saw=prop(g.saw,"rpg_tools_bits/saw",Vector3(0,1.29,.31),.254,PI)
	m=M.new()
	m.block(INK,Vector3(0,.93,.29),Vector3(1.62,1.86,.58),"metal")
	m.block(trim,Vector3(0,1.27,.56),Vector3(1.42,1.046,.134))
	m.block(SUN,Vector3(0,1.65,.633),Vector3(1.26,.266,.034))
	m.disk(DEEP,Vector3(0,1.218,.64),.227,.045)
	m.rim(BRASS,Vector3(0,1.218,.67),.197)
	place(g.panel,m)
	signboard(g.panel,"BREAKER",Vector3(0,1.647,.658),.162)

func hands():
	for s in [-1,1]:
		var m=M.new()
		m.oval("80452c",O,Vector3(.071,.047,.08),"clay")
		for i in 4:
			var a=Vector3(s*(i-1.5)*.032,.009,-.028)
			var b=a+Vector3(-s*.012,.003,-.105+absf(i-1)*.017)
			m.shaft("c77a43",a,b,.0195,"clay",10)
			m.oval("e29956",a-Vector3(0,-.012,.028),Vector3(.016,.015,.031),"clay",8)
			m.shaft("743827",b+Z*.018,b+Z*.024,.0205,"clay",8)
			m.shaft("76382a",b+Z*.024,b-U*.035,.019,"clay",8)
		m.shaft("b46536",Vector3(-s*.034,-.017,.012),Vector3(-s*.088,-.005,-.022),.028,"clay")
		m.shaft("e49a5a",Vector3(-s*.088,-.005,-.022),Vector3(-s*.094,.001,-.075),.024,"clay")
		m.shaft(trim,Z*.051,Vector3(s*.059,-.105,.427),.083,"cloth")
		m.shaft(BRASS,Z*.047,Z*.091,.087,"gold")
		m.shaft(INK,Z*.066,Z*.082,.089)
		m.block("bc7546",Vector3(0,.044,-.009),Vector3(.094,.014,.076),"clay")
		for j in [-1,1]:
			m.block("fad67a",Vector3(j*.035,.052,-.009),Vector3(.004,.002,.052),"cloth")
		m.block(INK,Vector3(0,.07,.071),Vector3(.058,.032,.048),"metal")
		m.bolt(Vector3(0,.056,.022))
		var n=place(g.cam,m)
		n.scale=Vector3.ONE*.74
		n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		fists.append(n)

func animate(dt):
	var t=g.elapsed
	var active=g.mode not in ["walk","plan","drawer"]
	clock_arm.rotation.z=-t*.10472
	paper.visible=not g.contract
	cat.rotation.y=PI+sin(t*.82)*.35
	Lib.play(cat,"walk" if g.paw>0 and g.paw<.9 else "sit")
	cat.rotation.x=-.25*sin(clampf(g.paw,0.,1.3)*PI/1.3)
	Lib.play(patron,"cheer" if g.trial else ("wave" if t<2. else "idle"))
	if int(g.outage)!=last_outage:
		last_outage=int(g.outage)
		for pair in glow: pair[0].light_energy=pair[1]*(.06 if g.outage else 1.)
		sun.light_energy=.31 if g.outage else 2.5
		env.ambient_light_color=Color("91aedc") if g.outage else Color("ffdfce")
	var hand=g.in_hand
	for i in 32:
		var k=i/4
		if not g.stock[i].visible: continue
		var size=[.82,1.12,1.34,.61,.61,.72,.71,1.][k]
		if (k<7 and g.fitted[k]==i) or (hand==i and active): size=1.
		elif hand==i: size*=.41
		var n=parts[i]
		var state=[size,hand==i,g.mode in ["cut","saw"]]
		if g.mode!="test" and n.get_meta("pose",[])==state: continue
		n.set_meta("pose",state if g.mode!="test" else [])
		n.scale=Vector3.ONE*size
		n.position=O
		n.rotation=O
		n.visible=not (hand==i and g.mode in ["saw","cut"])
		if hand!=i and size!=1.:
			n.rotation.x=-.44
			if k==1:
				n.rotation.x=-.735
				n.rotation.y=-.53
			if k==0: n.rotation.y=-.29
		if k in [3,4] and size!=1.: n.position.x=(1 if k==3 else -1)*size*.31
		if size!=1.: n.position.y=.09 if hand!=i else 0.
		if i in g.fitted and g.mode=="test":
			if k in [3,4]: n.rotation.z=(1 if k==3 else -1)*sin(g.tested*12.)*.45
			if k==2: n.rotation.z=-t*7.
	key_mesh.scale=Vector3.ONE*(.53 if hand==32 and not active else 1.)
	operate(dt)
	balloon.position=Vector3(5.*sin(t*.13+.25+g.theme*1.4),1.+sin(t*.21+g.theme),-18.)

var balloon
var hanging_saw

func beyond():
	env.fog_enabled=true
	env.fog_density=.004
	env.fog_sky_affect=.13
	env.fog_light_color=Color("cfe4f9")
	env.fog_light_energy=1.03
	env.fog_aerial_perspective=.39
	var sky:ProceduralSkyMaterial=env.sky.sky_material
	sky.sky_curve=.21
	sky.sky_top_color=Color("0c80ca")
	sky.sky_horizon_color=Color("91dcfa")
	var clouds=M.new()
	for i in 32:
		var a=float(i)*TAU/32
		var u=Vector3(cos(a),0,sin(a))
		var base=u*rng.randf_range(43.,69.)+U*rng.randf_range(-12.,-3.)
		var h=rng.randf_range(2.1,10.5)
		clouds.color=Color("54759a")
		clouds.turned("paint",base,[[11.,-32.],[7.,h-13.],[3.8,h-4.],[1.8,h],[0,h+.9]],8,true)
		base+=U*rng.randf_range(-.5,14.)
		for j in 4:
			clouds.oval("ffefd5",base+X*float(j-2)*3.,Vector3(6.,rng.randf_range(1.4,4.3),5.),"paint",10)
	for i in 7:
		var p=Vector3(rng.randf_range(-1.5,1.5)+12.*(i-3),rng.randf_range(-7.,-3.2),rng.randf_range(-41.,-26.))
		clouds.color=Color("5b5969")
		clouds.turned("paint",p,[[0.,-14.],[3.,-11.],[4.8,-2.],[4.5,0.],[0.,0.]],8,true)
		clouds.oval("76a45a",p,Vector3(4.71,.88,4.6),"paint",10)
		if i%2: prop(self,"windmill/low_poly_stylised_windmill_dd0d65a5",p+U*.74,rng.randf_range(5.,9.),PI-.45)
		for j in 4:
			var a=p+Vector3(j*1.89-2.75,.37,2.4)
			clouds.color=Color("286959")
			clouds.turned("paint",a,[[.0,-.18],[.896,.0],[.545,.85],[.746,.91],[0.,rng.randf_range(2.1,3.42)]],7,true)
	place(self,clouds)
	balloon=prop(self,"hot_air_balloon/hot_air_balloon_a0fe31af",Vector3(0,3,-18.),5.)
	prop(self,"hot_air_balloon/low_poly_hot_air_balloon_001_aab2c93e",Vector3(-17.,2.,-28.),6.4)
	prop(self,"hot_air_balloon/low_poly_hot_air_balloon_001_aab2c93e",Vector3(23.,1.,-3.),4.1)


var stock_wood
var saw_guide
var blade
var reset_knob
var on_lamp
var sparks=[]
var spangles
var inked
var guard
var collar
var brake

func equipment():
	var m=M.new()
	m.block(TIMBER,Vector3(0,1.034,.65),Vector3(1.13,.166,.263),"wood")
	m.block(OAK,Vector3(0,1.112,.65),Vector3(1.1,.023,.245),"wood")
	for i in 51:
		m.block(INK,Vector3(-.5+i*.02,1.125,.731),Vector3(.004,.004,.067 if i%5==0 else .034))
	m.block(SUN,Vector3(g.measure*.02-.5,1.126,.65),Vector3(.013,.006,.243))
	stock_wood=place(g.saw,m)
	m=M.new()
	for s in [-1,1]:
		m.block(INK,Vector3(s*.39,.938,.65),Vector3(.129,.074,.395),"metal")
		m.block(trim,Vector3(s*.39,1.014,.819),Vector3(.133,.2,.088))
		m.bolt(Vector3(s*.39,1.027,.874),.035)
	m.shaft(BRASS,Vector3(-.6,1.03,.433),Vector3(.6,1.03,.433),.024,"gold")
	place(g.saw,m)
	m=M.new()
	m.block(INK,Vector3(0,1.118,.474),Vector3(.06,.159,.109))
	m.block(BRASS,Vector3(0,1.155,.629),Vector3(.027,.016,.372),"gold")
	m.block(SUN,Vector3(0,1.149,.82),Vector3(.033,.118,.028))
	saw_guide=place(g.saw,m)
	blade=prop(g.saw,"rpg_tools_bits/saw",O,.228)
	m=M.new()
	m.block(BRASS,Vector3(0,0,.02),Vector3(.093,.33,.055),"gold")
	m.shaft(SUN,Vector3(-.12,.166,.02),Vector3(.12,.166,.02),.051,"paint")
	reset_knob=place(g.panel,m,Vector3(.432,1.134,.696))
	m=M.new()
	m.disk(MINT,O,.084,.053,"glow")
	on_lamp=place(g.panel,m,Vector3(-.47,1.218,.673))
	m=M.new()
	m.disk(SUN,O,.084,.05,"glow")
	place(g.panel,m,Vector3(-.47,1.218,.672))
	m=M.new()
	for i in 3:
		m.shaft(BRASS,U*i*.033,U*(i*.033+.014),.33-i*.031,"gold",32)
	lift=place(g.bench,m,Vector3(0,.951,.82))
	m=M.new()
	for i in 2:
		var s=1-i*2
		m.block(SUN,Vector3(.39*s,.033,0),Vector3(.068,.118,.199))
		m.block(INK,Vector3(.39*s,.11,0),Vector3(.075,.081,.114),"metal")
		m.shaft(BRASS,Vector3(.39*s,.09,0),Vector3(.28*s,.09,0),.024,"gold")
		m.shaft(INK,Vector3(.283*s,.09,0),Vector3(.29*s,.09,0),.061,"metal")
		m.bolt(Vector3(.39*s,.02,.101),.028)
	guard=place(g.bench,m,Vector3(0,.967,.82))
	m=M.new()
	m.rim(BRASS,O,.193,.011)
	for i in 24:
		m.block(CREAM,m.rot(O,i*TAU/24)*Transform3D(Basis.IDENTITY,U*.193),Vector3(.008,.025,.012))
	m.plate(MINT,U*.198,[Vector2(-.026,.055),Vector2(0,0),Vector2(.026,.055)],.013,"glow")
	collar=place(self,m)
	m=M.new()
	m.plate(SUN,U*.168,[Vector2(-.024,-.038),Vector2(0,.018),Vector2(.024,-.038)],.011)
	brake=place(self,m)
	for item in ["DRILL","SPANNER","DRIVER","GLUE","BRUSH","PLIERS","BREAKER"]:
		m=M.new()
		if item=="DRILL" or item=="DRIVER":
			m.shaft("cddde5",O,X*.18,.016)
			for i in 6: m.shaft(INK,X*(.02*i),X*(.02*i+.009),.018)
			m.shaft(INK,X*.123,X*.215,.045)
			m.shaft(SUN,X*.194,X*.397,.084,"paint")
			m.shaft(INK,X*.285,X*.309,.086,"metal")
			m.shaft(BRASS,X*.18,X*.206,.063,"gold")
			m.block(INK,Vector3(.332,-.121,0),Vector3(.086,.24,.102))
			m.block(SUN,Vector3(.331,-.232,0),Vector3(.178,.054,.127))
		elif item in ["PLIERS","SPANNER","BREAKER"]:
			for s in [-1,1]:
				m.shaft("bccbd4",U*s*.022,Vector3(.086,s*.055,0),.026)
				m.shaft("bccbd4",Vector3(.086,s*.055,0),X*.139,.027)
				if item=="PLIERS":m.shaft(SUN,X*.12,Vector3(.391,.052*s,0),.028,"paint")
			m.bolt(Vector3(.136,0,.028),.032)
			if item!="PLIERS":
				m.shaft("b7c7c7",X*.12,X*.406,.031)
				m.shaft(trim,X*.228,X*.427,.039,"paint")
				m.rim(BRASS,X*.442,.049,.021)
		elif item=="GLUE":
			m.shaft(SUN,O,X*.112,.027,"paint")
			m.shaft(BRASS,X*.097,X*.167,.054,"gold")
			m.shaft(CREAM,X*.151,X*.38,.087,"paint")
			m.shaft(trim,X*.19,X*.253,.089,"paint")
			m.badge(Vector3(.221,0,.089),.044)
		else:
			m.block(g.COLORS[g.dye],X*.035,Vector3(.075,.159,.048),"paint")
			m.block(CREAM,X*.091,Vector3(.062,.152,.045),"cloth")
			m.block(BRASS,X*.144,Vector3(.066,.16,.051),"gold")
			m.shaft(COPPER,X*.151,X*.409,.039,"wood")
		tools[item]=place(self,m)
	m=M.new()
	m.color=Color(g.COLORS[g.dye])
	m.turned("shiny",O,[[.232,-.033],[.249,.031],[.25,.075]],32)
	for s in [-1,1]:
		m.oval(g.COLORS[g.dye],Vector3(s*.231,.003,.052),Vector3(.029,.062,.081))
		m.rim(g.COLORS[g.dye],Vector3(s*.126,.383,.262),.111,.014,"paint")
	inked=place(g.frame,m,U*.17)
	inked.visible=false

func operate(dt):
	var sawing=g.mode in ["cut","saw"]
	stock_wood.visible=sawing
	blade.visible=g.mode=="cut"
	hanging_saw.visible=not blade.visible
	saw_guide.visible=sawing
	on_lamp.visible=not g.outage
	reset_knob.rotation.x=1.03 if g.outage else -.79
	inked.visible=g.painted or (g.mode=="paint" and g.charge>.21)
	var flight=clampf((g.tested-.3)/1.3,0.,1.)
	lift.position.y=.918+flight*.112
	guard.position.x=.0
	guard.position.y=.967-flight*.16
	var k=g.job
	var t=g.elapsed
	var s=g.stroke
	var task=""
	var contact:Vector3=g.frame.position
	var right=O
	var left=O
	var tilt=0.
	collar.visible=g.turning()
	brake.visible=g.turning()
	if sawing:
		var p=Vector3(g.angle-.5,1.124-g.charge*.112,.65)
		blade.position=p+Vector3(.021,.013,sin(s)*.117)
		blade.rotation=Vector3(0,.975,.071)
		contact=g.saw.to_global(p)
		saw_guide.position.x=p.x
		right=g.saw.to_global(blade.position+Vector3(.148,.096,.202) if g.mode=="cut" else p+Vector3(.045,.072,.199))
		left=g.saw.to_global(Vector3(-.331,1.173,.698))
		collar.visible=false
		brake.visible=false
	elif g.mode in ["tool","align","remove","wind","paint"]:
		if k<7:
			contact+=g.socket(k)+Z*[.248,.134,.079,.116,.116,.284,.194][k]
			if g.mode=="align": contact+=Z*(1.-g.depth)*.185
		elif k==7:contact=g.panel.to_global(Vector3(0,1.21,.852))
		else: contact+=Vector3(0,.23,.399)
		var basis:Basis=g.focus.basis
		collar.transform=Transform3D(basis,contact)
		brake.transform=Transform3D(basis*Basis(Z,(g.angle-g.mark)*TAU),contact+Z*.017)
		left=contact+basis*Vector3(-.209,-.073,.073)
		right=contact+basis*Vector3(.174,-.114,.09)
		if g.mode=="tool":
			task="BREAKER" if k==7 else g.TOOLS[k]
			if k==7:contact=g.panel.to_global(Vector3(.432,1.205,.826))
		if g.mode=="paint" and g.depth>0:
			task="BRUSH"
			contact+=Vector3(.141*sin(s*.38),.153+.137*cos(s*.57),-.015)
		if g.mode=="remove":
			contact+=Z*(.168+g.charge*.158)
			task="PLIERS"
		if task:
			if task in ["SPANNER","PLIERS","BREAKER"]: tilt=.62*sin(s*.51)-.4
			elif task in ["DRILL","DRIVER"]: tilt=.03*sin(s*2.)
			else: tilt=-.32
			var tool=tools[task]
			tool.transform=Transform3D(basis*Basis(Z,tilt)*Basis(U,-.77),contact)
			right=tool.to_global(Vector3(.326,-.114 if task in ["DRILL","DRIVER"] else .0,.044))
		elif g.mode=="wind":right=contact+Vector3(.129,-.046,.03)
	show_effects(contact,task,dt)
	for id in tools: tools[id].visible=task==id
	for i in 2:
		var side=2*i-1
		var p=Vector3(side*.251,-.19+sin(g.pace+side)*.007,-.354)
		var rot=Vector3(.055,side*.47,-side*.09)
		var hand=fists[i]
		var size=.75
		if g.in_hand>=0 and i==1:
			p=Vector3(.196,-.19,-.381)
			rot=Vector3(.31,.24,-.83)
		if g.mode=="drawer":
			p=Vector3(-.255,-.193,-.457) if i==0 else Vector3((g.cursor-1.5)*.139,-.128,-.502)
			rot=Vector3(.135,0,-.13)
			size=.59
		if right!=O and g.ease>.24:
			p=g.cam.to_local(right if i else left)+Vector3(0,-.034,.046)
			rot=Vector3(.02,side*.63,side*-.69)
			size=1.35
		if g.mode in ["test","cat"]: p.y=-.57
		hand.scale=Vector3.ONE*lerpf(hand.scale.x,size,dt*10.)
		hand.rotation=hand.rotation.lerp(rot,1.-exp(-22.*dt))
		hand.position=hand.position.lerp(p,1.-exp(-21.*dt))


var clock_arm
var shade_mat

func pool(up,p,w,d):
	var n=MeshInstance3D.new()
	if not shade_mat:
		shade_mat=ShaderMaterial.new()
		var sh=Shader.new()
		sh.code="""shader_type spatial;
render_mode unshaded, cull_disabled, shadows_disabled, depth_draw_never;
void fragment(){vec2 dist=abs(UV*2.0-1.0); float f=pow(dist.x,4.)+pow(dist.y,4.);
ALBEDO=vec3(.034,.016,.01); ALPHA=.62*(1.-smoothstep(.0,1.0,f));}"""
		shade_mat.shader=sh
	n.mesh=PlaneMesh.new()
	n.mesh.size=Vector2(w,d)
	n.material_override=shade_mat
	n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	up.add_child(n)
	n.position=p

func pendant(m,p,size,chain):
	var a=m.base
	m.base=Transform3D(Basis.from_scale(Vector3.ONE*size),p)
	m.shaft(INK,U*.1,U*chain/size,.026)
	m.color=Color(trim)
	m.turned("metal",O,[[.48,-.035],[.49,0],[.25,.235],[.17,.253],[.12,.401],[0,.404]],24)
	m.color=Color(BRASS)
	m.ring("gold",O,.477,.023)
	m.ring("gold",U*.324,.15,.022)
	m.oval("ffda92",-U*.025,Vector3(.28,.124,.28),"glow")
	m.base=a

func rug(p,w,d,tone):
	var m=M.new()
	m.block(INK,O,Vector3(w,.014,d),"cloth",.005)
	m.block(tone,U*.008,Vector3(w-.09,.006,d-.09),"cloth")
	for i in [-1,1]:
		for f in [.136,.23]:
			m.block(OAK,Vector3((w*.5-f)*i,.012,0),Vector3(.022,.002,d-2*f),"cloth")
			m.block(OAK,Vector3(0,.012,i*(d*.5-f)),Vector3(w-2*f,.002,.022),"cloth")
		for j in 17:
			m.block(CREAM,Vector3((j-8)*w*.055,.004,(d*.5+.041)*i),Vector3(.052,.013,.112),"cloth")
		for s in [-1,1]:
			m.base=Transform3D(Basis(X,-PI*.5),Vector3((w*.5-.24)*s,.014,(d*.5-.24)*i))
			m.plate(BRASS,O,M.shape("diamond",.108),.002,"cloth",0.)
			m.base=Transform3D.IDENTITY
	m.base=Transform3D(Basis(X,-PI*.5),U*.014)
	var r=minf(d,w)*.32
	m.plate(INK,O,M.star(r,.78,12),.002,"cloth",0.)
	m.plate(OAK,Z*.002,M.star(r*.93,.72,12),.002,"cloth",0.)
	m.plate(tone,Z*.004,M.circle(r*.66,32),.002,"cloth",0.)
	m.plate(CREAM,Z*.006,M.star(r*.61,.3,4),.002,"cloth",0.)
	m.plate(INK,Z*.008,M.circle(r*.133),.002,"cloth",0.)
	place(self,m,p+U*.009)

func decorate():
	var w=g.room.x
	var d=g.room.y
	rug(O,4.19,5.04,["90443c","2d5e70","984c38","2a7176"][g.theme])
	var m=M.new()
	for j in 5:
		var z=(j-2)*d*.39
		m.block(NUT,Vector3(0,4.16,z),Vector3(2*w,.31,.233),"wood")
		for s in [-1,1]:
			m.block(INK,Vector3(s*(w-.36),4.149,z),Vector3(.18,.351,.279))
			m.bolt(Vector3(s*(w-.36),4.1,z+.14),.041)
	for s in [-1,1]:
		m.shaft(COPPER,Vector3(s*w*.69,3.98,-d),Vector3(s*w*.69,3.98,d),.062)
		for j in 7:
			var z=(j-3)*d*.29
			m.shaft(BRASS,Vector3(s*w*.69,3.98,z-.043),Vector3(s*w*.69,3.98,z+.043),.079,"gold")
		pendant(m,Vector3(s*1.93,3.23,0),.86,1.)
	for side in g.annex:
		var s=side[0]
		var z=side[1]
		var l=side[2]
		var center=Vector3(s*(w+l*.5),0,z)
		rug(center,2.38,2.23,trim)
		m.block(NUT,center+U*4.11,Vector3(l,.4,.194),"wood")
		pendant(m,center+U*3.41,.64,.85)
		for side_z in [-1,1]:
			var c=Vector3(s*(w+l-.57),0,z+side_z*2.21)
			var id="fantasy_props_megakit/"
			var roll=rng.randi_range(0,2)
			prop(self,id+["barrel","crate_metal","crate_wooden"][roll],c,.84,rng.randf_range(-.19,.19))
			if roll: prop(self,id+"farmcrate_empty",c+U*.84,.216)
			else: prop(self,"potted_plant/potted_plant_stylized_b45be92a",c+U*.84,.83)
			pool(self,c+U*.011,1.49,1.46)
			var lobe=Vector3(s*(w+.49),0,z+side_z*2.22)
			prop(self,"potted_plant/potted_plant_83986836",lobe,1.13)
			pool(self,lobe+U*.011,1.31,1.27)
	place(self,m)
	for k in 8:
		var n=g.racks[k].node
		pool(n,Vector3(0,.008,.62),3.65,2.63)
		var p=Vector3(-.65,2.595,.42)
		var b="fantasy_props_megakit/"
		if k%3==0:
			prop(n,b+"bookgroup_medium_1",p+X*.094,.27,PI)
			prop(n,"potted_plant/potted_plant_stylized_b45be92a",p+X*1.4,.69)
		elif k%3==1:
			prop(n,b+"farmcrate_empty",p,.27)
			prop(n,"toolbox/tool_box_6b6e386e",p+1.13*X,.38,PI-.04)
		else:
			prop(n,b+"book_stack_2",p,.274)
			prop(n,"rpg_tools_bits/map_rolled",p+X*1.2,.139,1.4)
		if k%2:
			m=M.new()
			for i in 3:
				m.cog(Vector3((i-1)*.36,2.729+.021*i,.38),.134+.021*i,.05,8+i)
			place(n,m,Vector3(.0,.0,.326))
		m=M.new()
		m.block(INK,Vector3(0,2.534,.814),Vector3(2.42,.097,.058))
		for s in [-1,1]:
			m.bolt(Vector3(1.205*s,2.392,.814),.034)
			m.bolt(Vector3(1.205*s,.311,.814),.034)
		place(n,m)
	desk_props()
	wall_props()

func desk_props():
	var f=g.bench
	pool(f,Vector3(0,.009,1.15),5.3,2.78)
	pool(f,Vector3(1.397,.905,.854),.72,.65)
	pool(f,Vector3(0,.925,.85),1.22,.93)
	prop(f,"fantasy_props_megakit/book_stack_1",Vector3(-1.749,.901,.784),.234)
	prop(f,"adventurers_2.0/mug_full",Vector3(-1.658,.901,1.171),.167,.47)
	prop(f,"rpg_tools_bits/map_rolled",Vector3(-1.718,1.135,.79),.073,.36)
	prop(f,"potted_plant/potted_plant_stylized_b45be92a",Vector3(1.773,.9,.781),.419)
	prop(f,"rpg_tools_bits/handplane",Vector3(1.787,.901,1.168),.092,.34)
	var m=M.new()
	for s in [-1,1]:
		var p=Vector3(s*1.96,.84,.949)
		m.block(INK,p,Vector3(.092,.129,.912),"metal")
		m.bolt(p+Z*.464,.034)
		for i in 3:
			var c=Vector3(s*(.812+i*.077),.93,.59)
			m.shaft([SUN,BRASS,MINT][i],c-U*.027,c+U*(.08+.034*i),.041,"paint")
			m.shaft(INK,c+U*(.064+.034*i),c+U*(.09+.034*i),.046)
	for j in 7:
		m.bolt(Vector3(.812+j*.04,.906,.976+sin(j*13.4)*.061),.024)
	m.shaft(INK,Vector3(-1.147,.911,.76),Vector3(-1.147,1.529,.76),.022)
	m.shaft(BRASS,Vector3(-1.147,1.529,.76),Vector3(-.802,1.739,.795),.028,"gold")
	m.shaft(trim,Vector3(-1.147,.907,.76),Vector3(-1.147,.948,.76),.097)
	m.disk(BRASS,Vector3(-1.147,1.529,.76),.056,.076,"gold")
	m.base=Transform3D(Basis(Z,.35),Vector3(-.735,1.567,.795))
	m.color=Color(SUN)
	m.turned("paint",O,[[.173,0],[.172,.03],[.094,.154],[.049,.18],[0,.18]])
	m.oval("fff4b0",O,Vector3(.124,.067,.124),"glow")
	m.base=Transform3D.IDENTITY
	m.block(INK,Vector3(0,.744,1.351),Vector3(2.13,.181,.025))
	place(f,m)
	signboard(f,"B E L L W I N D",Vector3(0,.747,1.369),.116,GOLDEN)
	light(f,Vector3(-.669,1.439,.98),"ffc366",.86,1.8)
	f=g.saw
	pool(f,Vector3(0,.009,.6),2.96,1.93)
	m=M.new()
	m.block(INK,Vector3(0,1.403,.207),Vector3(1.78,.61,.054))
	for i in [-1,1]:
		prop(f,"rpg_tools_bits/wrench_a",Vector3(i*.57,1.18,.285),.391)
		prop(f,"rpg_tools_bits/handdrill",Vector3(i*.781,1.19,.286),.41)
		m.block(NUT,Vector3(i*.96,.452,.865),Vector3(.098,.91,.096),"wood")
	for i in 2:
		m.block(trim,Vector3(0,.34+i*.31,.854),Vector3(1.74,.292,.055),"wood")
		m.block(BRASS,Vector3(0,.34+i*.31,.909),Vector3(.35,.052,.067),"gold")
	place(f,m)
	prop(f,"toolbox/tool_box_6b6e386e",Vector3(.808,.92,.48),.205,1.42)
	prop(f,"rpg_tools_bits/handplane",Vector3(-.806,.921,.457),.125,-.36)
	f=g.panel
	pool(f,Vector3(0,.009,.377),2.51,1.52)
	m=M.new()
	for s in [-1,1]:
		m.shaft(COPPER,Vector3(s*.39,1.83,.22),Vector3(s*.39,4.29,.22),.093)
		for i in 4:
			var p=Vector3(s*.39,1.94+i*.66,.22)
			m.shaft(BRASS,p-U*.047,p+U*.047,.117,"gold")
	for i in 6: m.block("5b7b80",Vector3(0,.226+i*.075,.597),Vector3(1.04,.039,.044))
	place(f,m)

const GOLDEN="f3d797"
func wall_props():
	var m=M.new()
	var f=pin(self,Vector3(0,1.96,g.room.y),PI)
	m.disk(NUT,O,.63,.224,"wood",36)
	m.rim(BRASS,Z*.126,.546,.04)
	m.disk(CREAM,Z*.117,.503,.038,"paint",36)
	for i in 12:
		var a=TAU*i/12.
		m.block(INK,m.rot(Vector3(sin(a)*.436,cos(a)*.436,.144),-a),Vector3(.028,.076,.018))
	place(f,m)
	m=M.new()
	m.block(INK,U*.157,Vector3(.038,.42,.028))
	m.disk(BRASS,O,.074,.032,"gold")
	clock_arm=place(f,m,Z*.18)
	for side in g.annex:
		var s=side[0]
		var z=side[1]
		var end=g.room.y
		var gap=end-side[3]-absf(z)
		if gap>.93:
			var p=Vector3(g.room.x*s,1.95,signf(z)*(end-gap/2))
			f=pin(self,p,-s*PI*.5)
			m=M.new()
			m.block(NUT,O,Vector3(.935,1.14,.097),"wood")
			m.block(CREAM,Z*.065,Vector3(.856,1.066,.045))
			m.block(trim,Z*.091,Vector3(.798,.97,.014))
			m.cog(Vector3(0,.089,.123),.301,.046,12)
			place(f,m)
			signboard(f,"AIR   POST",Vector3(0,-.319,.114),.129)


var specialty
var gold_lamp
var trail=[]
var arc_light
var was_charge=0.
var flare=0.

func stagecraft():
	chimes=preload("res://play/grand_workshop/chimes.gd").new()
	add_child(chimes)
	var m=M.new()
	for i in 6:
		var side=i*TAU/6.
		m.plate("ffe694",Vector3(cos(side),sin(side),0)*.092,M.star(.021 if i%2 else .032,.35,4),.005,"glow")
	spangles=place(self,m)
	for i in 11:
		var chip=M.new()
		chip.block(OAK if i%2 else SEAL,O,Vector3(.009,.014,.047),"glow")
		sparks.append(place(self,chip))
	arc_light=OmniLight3D.new()
	arc_light.omni_range=3.8
	arc_light.light_color=Color("47caff")
	g.spark.add_child(arc_light)
	arc_light.position.y=.38
	m=M.new()
	if g.pet==0:
		m.block(CREAM,O,Vector3(.34,.19,.022))
		for side in [-1,1]:
			m.shaft("c47433",Vector3(side*.168,.094,.016),Vector3(0,-.021,.016),.008)
			m.shaft(BRASS,Vector3(side*.135,.09,0),Vector3(side*.101,.168,0),.01)
		m.disk(SUN,Vector3(0,-.026,.021),.037,.015,"shiny")
		m.plate(CREAM,Vector3(0,-.026,.03),M.star(.026),.003)
	if g.pet==2:
		for side in [-1,1]:
			var p=X*.119*side
			m.shaft(BRASS,p,p+U*.158,.013)
			m.color=Color(BRASS)
			m.turned("gold",p,[[.076,0],[.082,.018],[.058,.037],[.047,.089],[0,.109]])
			m.oval(INK,p-U*.011,Vector3(.022,.026,.022))
	specialty=place(g.frame,m,Vector3(0,-.123,.104))
	gold_lamp=OmniLight3D.new()
	gold_lamp.light_color=Color("ffd06a")
	gold_lamp.omni_range=2.4
	g.frame.add_child(gold_lamp)
	gold_lamp.position=Vector3(0,.947,.221)
	for i in 14:
		m=M.new()
		m.plate([MINT,SEAL,SUN][i%3],O,M.star(.04,.27,4),.005,"glow")
		trail.append(place(self,m))

func show_effects(p,task,dt):
	var powered=g.charge>was_charge and g.mode!="paint"
	was_charge=g.charge
	flare=move_toward(flare,0.,dt*5.)
	if powered:flare=1.
	var t=g.elapsed
	if g.outage:
		arc_light.position.x=sin(t*4.)*g.room.x*.8
		arc_light.light_energy=4.+2.*cos(t*24.)
		cable.rotation.x=sin(t*11.)
	spangles.visible=g.key_down and g.in_hand!=32 and g.painted and g.goal()==8
	if spangles.visible:
		spangles.position=g.key.position+U*(.16+.04*sin(t*3.))
		spangles.rotation.z=t*1.6
	specialty.visible=g.trial
	specialty.rotation.z=sin(t*12.)*.1
	gold_lamp.light_energy=2.8 if g.trial and g.pet==1 else 0.
	for i in trail.size():
		var n=trail[i]
		n.visible=g.trial
		if not g.trial: continue
		var f=fposmod(g.tested*.74+i*.19,1.)
		n.position=g.frame.position+Vector3(cos(i*2.24+f*.7)*(.46+.61*f),.43-.81*f,sin(i*2.4)*.47)
		n.rotation.z=PI*f
		n.scale=Vector3.ONE*maxf(.005,sin(f*PI))
	for i in sparks.size():
		var n=sparks[i]
		n.visible=flare>0. and (g.mode=="cut" or task in ["DRILL","DRIVER","SPANNER","BREAKER"])
		if not n.visible:continue
		var f=fposmod(t*2.5+i*.265,1.)
		n.position=p+Vector3(sin(16.*i)*.269*f,.54*f-.76*f*f,f*cos(3.4*i)*.26)
		n.rotation.z=i+t*11.
		n.scale=Vector3.ONE*maxf(.01,(1.-f)*flare)

