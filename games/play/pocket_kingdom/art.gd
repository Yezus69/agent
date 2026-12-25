extends Node3D

const P = preload("paint.gd")
const U = Vector3.UP
const X = Vector3.RIGHT
const Z = Vector3.BACK
const WHITE = Color.WHITE
const BREAD = "ffe586"
const WOOD = "be6437"
const OAK = "713442"
const GOLD = "ffbd36"
const TEAL = "197784"
const PALETTE = [
	["ace347","dd8543","ffce67","72c8ef","turf","brick"],
	["ffce81","eb895b","ffefb4","7ee1fc","brick","brick"],
	["c5a6fc","605195","43f9e0","725a99","brick","brick"],
	["f8fffc","589fc7","8be6fd","bbe9ff","turf","brick"],
	["ec9c52","5c4966","ffb820","cf7180","steel","steel"],
	["99bb64","745878","cf9ad8","8974b8","turf","brick"],
	["fffbec","dfa8b4","ffcb54","ffb0b3","tile","paper"]]
var g
var h
var e:=Environment.new()
var rng:=RandomNumberGenerator.new()
var b=P.new()
var mat:={}
var door_art:=[]
var whirl:=[]
var cutouts:=[]
var tint:=Color.WHITE
var font
var chunky
var sky:=[]
var skins:={}
var now:=0.0
var guide
var ladle
var links:=[]
var scoop
var mixers:={}
var pot_items:=[]
var burners:=[]
var flags:={}
var freed:={}
var spinners:={}
var light_count:=-1
var steam:=[]
var blob

func tex(name_:String):
	return load("res://play/pocket_kingdom/"+name_+".png")

func paint(game):
	g=game
	h=g.home
	tint=[Color.WHITE,Color("fff0dc"),Color("e3f2ff")][g.ink]
	font=Lib.font("fonts/lilitaone-regular")
	chunky=Lib.font("fonts/titanone-regular")
	rng.seed=g.stamp
	var w:=WorldEnvironment.new()
	add_child(w)
	w.environment=e
	e.background_mode=Environment.BG_SKY
	e.ambient_light_source=Environment.AMBIENT_SOURCE_COLOR
	e.ambient_light_color=Color.WHITE
	e.ambient_light_energy=1.0
	e.reflected_light_source=Environment.REFLECTION_SOURCE_DISABLED
	e.fog_enabled=true
	e.fog_mode=Environment.FOG_MODE_DEPTH
	e.fog_depth_begin=5
	e.fog_depth_end=53
	e.fog_density=1.0
	e.fog_depth_curve=1.35
	e.fog_light_energy=1.0
	e.fog_sky_affect=0.0
	for i in 4:
		var s:=Sky.new()
		var m:=PanoramaSkyMaterial.new()
		m.panorama=tex("sky"+str(i))
		s.sky_material=m
		s.radiance_size=Sky.RADIANCE_SIZE_32
		sky.append(s)
	for k in ["grain","tile","brick","plank","turf","steel","wave","paper","carpet"]:
		var m:=StandardMaterial3D.new()
		m.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
		m.cull_mode=BaseMaterial3D.CULL_DISABLED
		var print_name:String=k
		if g.ink>0 and k in ["carpet","tile"]:
			print_name=("runner" if k=="carpet" else "floor")+str(g.ink)
		m.albedo_texture=tex(print_name)
		m.vertex_color_use_as_albedo=true
		m.vertex_color_is_srgb=true
		m.texture_filter=BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
		mat[k]=m
	b.hue=tint
	unlight(g.hero.look.model)
	dress()
	house()
	for world in g.maps:
		country(world)
		mixers[world]=world.find_children("*","AnimationMixer",true,false)
	scene()

func scene():
	for world in mixers:
		for mixer in mixers[world]: mixer.active=world==g.land
	if not g.land:
		e.sky=sky[[3,1,0][g.ink]]
		e.fog_light_color=[Color("ffe9c6"),Color("ffb882"),Color("d7cfff")][g.ink]
		e.fog_depth_begin=14
		e.fog_depth_end=56
	else:
		var k:int=g.land.kind
		e.sky=sky[[[3,0,2,3,1,2,1],[1,1,2,0,1,2,0],[0,3,2,3,2,2,3]][g.ink][k]]
		e.fog_light_color=Color(PALETTE[k][3]).lerp([Color("f6e4b4"),Color("ffb674"),Color("b4c2ff")][g.ink],0.25)
		e.fog_depth_begin=8
		e.fog_depth_end=48 if k in [2,5] else 58

func unlight(node):
	for x in node.find_children("*","MeshInstance3D",true,false):
		for i in x.mesh.get_surface_count():
			var orig=x.get_active_material(i)
			if not orig is BaseMaterial3D: continue
			if not skins.has(orig):
				var m:=ShaderMaterial.new()
				m.shader=preload("puppet.gdshader")
				m.set_shader_parameter("fabric",orig.albedo_texture)
				m.set_shader_parameter("paint",orig.albedo_color*tint)
				m.set_shader_parameter("dyed",orig.vertex_color_use_as_albedo)
				skins[orig]=m
			x.set_surface_override_material(i,skins[orig])

func model(parent,id,tall,pos:=Vector3.ZERO,yaw:=0.0):
	var node=Lib.make(id,tall)
	parent.add_child(node)
	node.position=pos
	node.rotation.y=yaw
	unlight(node)
	return node

func sprite(parent,k,p,tall,shade:=WHITE):
	var s:=Sprite3D.new()
	s.texture=tex(k)
	s.pixel_size=tall/s.texture.get_height()
	s.position=p+U*tall*0.5
	s.modulate=shade*tint
	s.billboard=BaseMaterial3D.BILLBOARD_FIXED_Y
	s.alpha_cut=SpriteBase3D.ALPHA_CUT_DISCARD
	s.texture_filter=BaseMaterial3D.TEXTURE_FILTER_LINEAR_WITH_MIPMAPS
	s.shaded=false
	s.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(s)
	if k.begins_with("tree") or k=="fir": cutouts.append([s,p,tall])
	return s

func words(parent,txt,p,sz,c:=WHITE):
	var l:=Label3D.new()
	l.font=font
	l.font_size=52
	l.pixel_size=sz/52.0
	l.outline_size=11
	l.outline_modulate=Color("34132b")
	l.modulate=c
	l.position=p
	l.text=txt
	parent.add_child(l)
	return l

func doors():
	for i in h.doors.size():
		var unlocked:bool=h.doors[i].cost<=g.spoons
		var left:int=g.maps[i].jobs.size()-g.maps[i].done.size()
		var a=door_art[i]
		a.num.text=("%d"%h.doors[i].cost if not unlocked else ("DONE" if left==0 else "OPEN"))
		a.num.modulate=Color("fff181" if not unlocked else "a6fff0" if left else "ffc17a")
		a.left.text="X" if left>0 and unlocked else ""
		a.bar.visible=not unlocked

func cupboard(entry):
	var root=entry.node
	var id=entry.id
	var m=g.maps[id]
	var color=Color(PALETTE[m.kind][1]).lightened(0.15)
	box(0,2.32,-0.18,4.7,4.64,0.52,OAK,"plank")
	box(0,2.47,0.09,4.25,4.8,0.19,WOOD,"plank")
	for side in [-1,1]:
		box(side*1.9,2.24,0.21,0.48,4.48,0.49,GOLD,"plank")
		for y in [0.25,4.25]: box(side*1.9,y,0.28,0.7,0.47,0.55,OAK)
		box(side*0.8,2.03,0.22,1.56,4.06,0.18,color,"plank",3.5)
		box(side*0.8,1.03,0.31,1.24,1.45,0.11,color.darkened(0.29),"paper")
		b.oval(Vector3(side*0.26,1.35,0.45),Vector3.ONE*0.17,GOLD)
		for y in [0.54,3.0]:
			box(side*1.34,y,0.42,0.75,0.16,0.1,OAK)
		b.oval(Vector3(side*1.93,4.82,0.05),Vector3.ONE*0.4,GOLD)
	box(0,4.6,0.14,5.02,0.3,0.81,GOLD)
	box(0,4.02,0.39,5.52,0.95,0.26,OAK,"plank")
	for y in [3.55,4.49]: box(0,y,0.46,5.68,0.11,0.28,GOLD)
	b.tube(Z*0.28+U*2.52,Z*0.45+U*2.52,1.01,GOLD,12)
	b.tube(Z*0.45+U*2.52,Z*0.47+U*2.52,0.87,"462536",12)
	b.finish(root,mat)
	var lock:=Node3D.new()
	root.add_child(lock)
	box(0,1.21,0.61,3.9,0.4,0.17,"606280","steel")
	box(0,1.22,0.75,0.7,0.7,0.22,GOLD)
	box(0,1.22,0.88,0.17,0.34,0.1,OAK)
	b.finish(lock,mat)
	words(root,g.TITLES[m.kind],Vector3(0,4.02,0.64),0.54)
	var num=words(root,"0",Vector3(0,2.5,0.52),0.56)
	var left=words(root,"",Vector3(0,1.35,0.53),0.51,Color("fff584"))
	door_art.append({"num":num,"left":left,"bar":lock})

func box(x,y,z,w,high,depth,c,texture:="grain",rep:=3.0,basis:=Basis.IDENTITY):
	b.box(Vector3(x,y,z),Vector3(w,high,depth),c,texture,rep,basis)

func house():
	var w:float=h.span
	var l:float=h.long
	var mir:float=h.mirror
	var ink:int=g.ink
	var wall:String=["ffa95a","ff9874","91d3d2"][ink]
	var oak:String=[OAK,"763347","463c65"][ink]
	box(0,-0.53,0,w*2,1.06,l*2,WHITE,"tile",6.4)
	box(0,0.012,0,4.2,0.024,l*2,WHITE,"carpet",4.2)
	box(0,5,-l-0.3,w*2+1,10,0.6,wall,"paper",2.8)
	box(0,10.0,0,w*2+1,0.45,l*2+1,WOOD,"plank",5)
	box(0,7.7,l+0.24,6,4.6,0.5,wall,"paper")
	for z in [-l]:
		for y in [1.74,6.4,9.28]:
			box(0,y,z*0.994,w*2,0.3,0.27,oak,"plank")
		box(0,0.86,z*0.995,2*w,1.71,0.19,WOOD,"plank")
	for j in 5:
		box(0,9.53,-l+0.5+j*(l-0.5)/2,w*2,0.54,0.57,oak,"plank")
	for s in [-1,1]:
		box(s*(w/2+1.5),5,l+0.24,w-3,10,0.5,wall,"paper")
		var m:float=mir*s
		var a:float=4.0*s
		for j in [-1,1]:
			box(m*(w+0.25),4.8,j*(0.5*l+1.5),0.5,10,l-3,wall,"paper")
			box(m*w,0.89,j*(0.5*l+1.5),0.25,1.78,l-3,WOOD,"plank")
			box(m*w,1.76,j*(0.5*l+1.5),0.46,0.2,l-3,oak)
			box(m*w,4.8,j*3.22,0.75,10,0.56,oak,"plank")
			box(m*(w+4),1.7,j*3.25,8,14,0.5,wall,"brick")
			box(m*(w+13),a+3.8,j*5.75,10,8,0.55,wall,"brick" if s<0 else "paper")
			box(m*(w+8),a+3.8,j*4.25,0.45,8,2.5,WOOD,"plank")
			box(s*(w-0.52),4.7,j*(l-0.48),0.81,9.64,0.9,oak,"plank")
		box(m*(w+13),a-0.5,0,10,1,11.5,WHITE,"plank" if s>0 else "brick",4.5)
		box(m*(w+18.22),a+3.8,0,0.5,8,12,wall,"plank")
		box(m*(w+13),a+7.7,0,10,0.36,12,WOOD,"plank")
		box(m*(w+4),7.8,0,8.1,0.4,7,oak,"plank")
		if s<0: box(m*(w+8.08),5.83,0,0.31,4.46,6.1,oak,"plank")
		else: box(m*(w+8.08),9.68,0,0.31,4.1,6.1,oak,"plank")
		box(m*(w+0.25),8,0,0.5,4,6.05,wall,"paper")
		box(m*w,6.0,0,0.74,0.5,6.6,oak)
		for j in 16:
			var y:float=(j+0.48)*0.25*s
			box(m*(w+0.25+j*0.5),y-0.19,0,0.51,0.37,6,WOOD,"plank",4)
			box(m*(w+0.25+j*0.5),y-0.018,0,0.52,0.064,3.45,BREAD if j%2 else "eb5153")
		var label=words(h,"CELLAR" if s<0 else "LOFT",Vector3(m*(w-0.4),5,0),0.88)
		label.rotation.y=-m*PI/2
		for j in [-1,1]:
			var pos:=Vector3(m*(w+3),1.5*s,j*2.61)
			b.tube(pos,pos+U*1.7,0.17,oak)
			sprite(h,"flame",pos+U*1.66,0.95)
			box(m*(w+12),a+1,j*4.72,6,2,1.6,oak,"plank")
	box(0,7.7,l+0.24,6,4.6,0.5,wall,"paper")
	box(0,-0.5,l+6.5,w*2,1,13,"a7de43","turf",4.6)
	box(0,1.4,l+13,w*2,3.5,0.5,WOOD,"brick")
	for j in 8:
		var q:=Vector3(sin(j*1.53)*0.23,0.007,l+0.76+j*1.41)
		b.tube(q,q+U*0.024,1.19,"ffd079",7,1.11,"brick")
	for s in [-1,1]:
		b.box(Vector3(s*4.35,0.02,l+6.8),Vector3(2.57,0.06,3.7),"9c4a30","turf",2.6)
		for t in [-1,1]:
			b.box(Vector3(s*4.35+t*1.29,0.076,l+6.8),Vector3(0.17,0.22,3.7),WOOD,"plank")
			b.box(Vector3(s*4.35,0.076,l+6.8+t*1.8),Vector3(2.6,0.22,0.17),WOOD,"plank")
		for i in 3:
			var q:=Vector3(s*4.85,0.04,l+5.59+0.97*i)
			for j in 4:
				var v:=X.rotated(U,PI*j/2+i)
				b.tube(q,q+v*0.32+U*0.54,0.06,"61992a" if j%2 else "8cce3b",5,0.18)
	for s in [-1,1]:
		box(s*w,3.2,l+6.5,0.84,0.31,13,"93c734","turf")
	for s in [-1,1]:
		box(s*w,1.4,l+6.5,0.6,3.5,13,WOOD,"brick")
		for j in 3:
			sprite(h,"tree"+str(j%2),Vector3(s*(w-1.4),0,l+2.85+4.0*j),6.4)
		for j in 10:
			sprite(h,"posy",Vector3(s*rng.randf_range(5.2,7.5),0,l+1+j),0.88)
	b.finish(h,mat)
	for entry in h.doors: cupboard(entry)
	guide=model(h,"sushirestaurantkit/rabbit_grey",1.88,Vector3(-3.96*mir,0,-4.54),PI-0.55*mir)
	Lib.play(guide,"wave")
	words(h,"GARDEN",Vector3(0,5.01,l-0.24),0.83).rotation.y=PI
	b.box(Vector3(0,5,l-0.15),Vector3(5.9,1.29,0.15),OAK,"plank")
	b.finish(h,mat)
	for i in 3: model(h.foods[i],g.FOOD[i],0.8 if i==1 else 1.06)
	decorate()
	var kettle=h.kettle
	model(h,"fantasy_props_megakit/cauldron",1.97,kettle+U*0.42)
	for i in 3:
		var veg=model(h,g.FOOD[i],0.5)
		pot_items.append(veg)
	for i in 10:
		var puff:=Node3D.new()
		h.add_child(puff)
		b.oval(Vector3.ZERO,Vector3.ONE*0.099,"fff3bd",6)
		b.finish(puff,mat)
		steam.append(puff)
	for i in 2:
		var y:=1.62+0.51*i
		b.tube(kettle+U*y,kettle+U*(y+0.101),1.02+0.06*i,GOLD,14)
	b.finish(h,mat)
	ladle=Node3D.new()
	h.add_child(ladle)
	ladle.position=kettle+U*2.04
	b.tube(Z*0.41,Z*0.87+U*1.17,0.071,WOOD,6,0.096)
	b.oval(Z*0.86+U*1.16,Vector3(0.16,0.25,0.16),GOLD,7)
	b.finish(ladle,mat)
	b.tube(kettle+U*2.02,kettle+U*2.20,0.84,"fb7341",14)
	b.finish(h,mat)


func country(m):
	var k:int=m.kind
	preload("countries.gd").new().setup(self,m)
	var cs:Array=PALETTE[k]
	var top:=Color(cs[0])
	var bottom:=Color(cs[1])
	var rim:=Color(cs[2])
	if g.ink==2:
		top=top.lerp(Color("abf1ff"),0.19)
		bottom=bottom.lerp(Color("4d407e"),0.19)
	elif g.ink==1:
		top=top.lerp(Color("ffda73"),0.16)
		bottom=bottom.lerp(Color("bb3f3c"),0.16)
	for i in m.pads.size():
		var data:Dictionary=m.pads[i]
		var p:Vector3=data.p
		var w:float=data.w
		if data.type==1 or data.type==3: continue
		var height:float=p.y-data.bottom
		box(p.x,p.y-0.16,p.z,w,0.32,w,top,cs[4],4.6)
		if k==3:
			for j in 7:
				var loc:=Vector3(p.x+rng.randf_range(-0.36,0.36)*w,p.y-0.034,p.z+rng.randf_range(-0.36,0.36)*w)
				b.oval(loc,Vector3(0.64,0.047,0.41),"cbebff",5)
			for j in 5:
				var pos:=p+Vector3(rng.randf_range(-w*0.44,w*0.44),-0.12,w/2)
				b.tube(pos,pos-U*rng.randf_range(0.45,1.56),0.19,"ccf6ff",5,0.02)
		if k==1:
			for x in [-1,1]:
				for z in [-1,1]:
					var beam:=p+Vector3(x,0,z)*0.48*w
					b.tube(beam.slide(U)-U*0.45,beam+U*0.47,0.2,WOOD,7)
					b.tube(beam+U*0.29,beam+U*0.38,0.23,BREAD,7)
		if k in [0,6]:
			for j in 7:
				var v:=float(j-3)*w/7
				b.oval(p+Vector3(v,-0.35,w/2),Vector3(w/12,0.53,0.18),top if k==0 else WHITE,6)
		box(p.x,p.y-0.39,p.z,w+0.08,0.16,w+0.08,rim)
		box(p.x,p.y-height*0.5-0.22,p.z,w-0.16,height-0.44,w-0.16,bottom,cs[5],5.2)
		for s in [-1,1]:
			var loc:Vector3=p+Vector3(s,0,-1)*w*0.376
			if i>0 and i<m.goal and i!=m.lift_at and k in [0,1,5,6] and rng.randf()<0.65:
				sprite(m,"posy",loc,0.83)
	for loc in m.trees:
		sprite(m,("fir" if k==3 else "tree"+str([0,0,2,3,1,2,1][k])),loc,5.65)
	if m.cut_path:
		var plank=m.pads[m.cut_path[0]].p
		b.tube(plank-U*10,plank-U*0.57,1.18,WOOD,8,1.12,"plank")
		b.tube(m.poles.back()-U*7,m.poles.back(),0.24,WOOD,8,0.24,"plank")
	for span in m.spans:
		b.box(span.p,span.size,WOOD if k!=4 else rim,"plank" if k!=4 else "steel",3.2,span.basis)
		for side in [-1,1]:
			b.box(span.p+span.basis.x*side*(span.size.x/2-0.13),Vector3(0.18,0.42,span.size.z),GOLD,"grain",2,span.basis)
	for p in m.poles:
		b.tube(p,p+U*4.92,0.24,WOOD,8,0.21,"plank")
		b.oval(p+U*5,Vector3.ONE*0.37,GOLD)
		for j in 5:
			b.tube(p+U*(0.11+j),p+U*(0.51+j),0.255,"cb2854" if k==3 else BREAD,8)
	for data in m.decor:
		b.box(data[0]-U,Vector3(data[1],2,data[1]),"ffe4aa","plank")
	if k==1: b.box(m.start+m.outer*17-U*0.75,Vector3(153,1,153),"47dbf5","wave",6)
	b.finish(m,mat)
	for data in m.pads:
		if data.type==1 or data.type==3:
			for side in [-1,1]:
				if data.type==1:
					var pos:Vector3=m.along*side*(data.w*0.5-0.13)
					b.box(pos+U*0.034,Vector3(0.27,0.12,data.w),"b4fffa","grain",3,Basis.looking_at(m.outer))
					b.tube(pos,pos+U*0.78,0.19,TEAL)
					b.oval(pos+U*0.82,Vector3.ONE*0.21,GOLD)
				else:
					var pos:Vector3=m.outer*side*(data.w*0.5-0.38)
					b.tube(pos,pos+U*12,0.08,OAK,6)
					for j in range(1,10): b.tube(pos+U*j,pos+U*(j+0.48),0.092,GOLD,6)
			b.box(-U*0.23,Vector3(data.w,0.50,data.w),"46dffd" if data.type==1 else GOLD,"steel")
			b.box(-U*0.7,Vector3(data.w-0.2,0.55,data.w-0.2),OAK,"plank")
			b.finish(data.node,mat)
	for c in m.coins:
		sprite(c,"coin",Vector3.ZERO,0.72)
	for c in m.berries:
		sprite(c,"berry",Vector3.ZERO,1.28)
	sprite(m.prize,"spoon",U*0.34,2.2)
	b.tube(Vector3.ZERO,U*0.24,1.42,"0c56db",12)
	b.tube(U*0.24,U*0.26,1.23,"53eeff",12)
	b.finish(m.button,mat)
	spinners[m]=model(m.key,"ultimate_platformer/key",0.85)
	model(m.powder,"modular_dungeon/bag_standing",1.38)
	var jail:=Node3D.new()
	m.cage.add_child(jail)
	b.tube(Vector3.ZERO,U*0.22,1.31,OAK,12)
	b.tube(U*0.2,U*0.26,1.3,GOLD,12)
	b.finish(m.cage,mat)
	for j in 12:
		var foot:=X.rotated(U,TAU*j/12.0)*1.14
		b.tube(foot+U*0.23,foot+U*2.28,0.072,"33233e",6)
		b.tube(foot+U*2.28,U*2.98+foot*0.24,0.082,"61394b",6)
	b.tube(U*2.17,U*2.36,1.29,OAK,12)
	b.tube(U*2.35,U*2.4,1.28,GOLD,12)
	b.oval(U*3.03,Vector3.ONE*0.29,GOLD)
	b.finish(jail,mat)
	var cook=model(m.cage,"sushirestaurantkit/rabbit_blond",1.42,U*0.26,m.yaw-m.side*PI/2)
	freed[m]=[jail,cook]
	signpost(m)
	model(m.cannon,"ultimate_platformer/cannon",1.89,Vector3.ZERO,m.yaw)
	var dash=model(m.rival,"ultimate_monsters/frog",1.7)
	Lib.play(dash,"run")
	for mob in m.guards+[m.chief]:
		mob.model=model(mob,"cute_monsters/pig" if mob.big else "ultimate_monsters/ghost" if k in [2,5] else "cute_monsters/mushroom",2.72 if mob.big else 1.32)
		mob.change("patrol")
	for n in m.chimney:
		b.tube(Vector3.ZERO,U*0.12,1.31,"4a3644",10)
		b.finish(n,mat)
		sprite(n,"flame",Vector3.ZERO,2.4)


func dress():
	scoop=sprite(self,"spoon",Vector3.ZERO,1.32)
	scoop.hide()
	var ring:=TorusMesh.new()
	ring.inner_radius=0.075
	ring.outer_radius=0.129
	ring.rings=8
	ring.ring_segments=5
	for i in 12:
		var part:=MeshInstance3D.new()
		add_child(part)
		part.mesh=ring
		var metal:=StandardMaterial3D.new()
		metal.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
		metal.albedo_color=Color("f3b736" if i%2 else "4c3153")
		part.material_override=metal
		part.hide()
		links.append(part)
	blob=MeshInstance3D.new()
	blob.mesh=QuadMesh.new()
	blob.mesh.size=Vector2(1.07,1.03)
	blob.mesh.orientation=PlaneMesh.FACE_Y
	var grad:=GradientTexture2D.new()
	grad.gradient=Gradient.new()
	grad.gradient.colors=PackedColorArray([Color("200b1dd4"),Color("190a23ae"),Color("200e2800")])
	grad.gradient.offsets=PackedFloat32Array([0,0.74,1])
	grad.fill_from=Vector2(0.5,0.5)
	grad.fill_to=Vector2(1,0.5)
	grad.fill=GradientTexture2D.FILL_RADIAL
	var m:=StandardMaterial3D.new()
	m.shading_mode=BaseMaterial3D.SHADING_MODE_UNSHADED
	m.transparency=BaseMaterial3D.TRANSPARENCY_ALPHA
	m.albedo_texture=grad
	blob.material_override=m
	add_child(blob)
	var root=g.hero.look._body
	var scarf:String=["ff3223","ff7a18","ff3257"][g.ink]
	b.oval(Vector3(0,0.59,0.19),Vector3(0.32,0.17,0.16),scarf)
	b.oval(Vector3(-0.19,0.63,0.285),Vector3(0.13,0.13,0.11),"ffad21")
	b.tube(Vector3(-0.18,0.61,0.33),Vector3(-0.28,0.44,0.65),0.065,scarf,6,0.11)
	b.oval(Vector3(0,0.25,0.21),Vector3(0.126,0.13,0.13),"fff3e9")
	b.finish(root,mat)

func decorate():
	var w:float=h.span
	var l:float=h.long
	var mir:float=h.mirror
	for s in [-1,1]:
		var f:=Vector3(s*5.5,0,-l+0.22)
		b.frame=Transform3D(Basis.IDENTITY,f)
		box(0,4.7,-0.04,3.82,4.3,0.33,OAK,"plank")
		box(0,4.8,0.15,3.36,4.1,0.14,"57dffc")
		b.oval(Vector3(0,6.65,0.04),Vector3(1.91,1.61,0.24),OAK)
		b.oval(Vector3(0,6.65,0.18),Vector3(1.68,1.37,0.12),"7cddff")
		b.oval(Vector3(-0.72,5,0.24),Vector3(0.77,0.31,0.08),"fff9e9")
		b.oval(Vector3(-0.97,5.26,0.24),Vector3(0.38,0.34,0.08),"fff9e9")
		for z in [3.16,4.83,6.3]:
			box(0,z,0.38,3.57,0.13,0.15,"984328")
		for q in [-1,1]:
			box(q*0.58,5.19,0.37,0.15,5.35,0.18,"994027")
			box(q*1.93,4.72,0.48,0.66,4.94,0.32,"ce3038","carpet",1.33)
			box(q*1.93,3.71,0.7,0.77,0.26,0.28,GOLD)
		box(0,2.57,0.37,4.62,0.28,0.76,OAK,"plank")
		box(0,2.7,0.46,4.6,0.12,0.75,GOLD)
		b.frame=Transform3D.IDENTITY
		for zz in [-1,1]:
			var at:=Vector3(s*(w-0.4),0,zz*3.28)
			b.tube(at,at+U*0.72,0.54,OAK,8,0.38)
			b.tube(at+U*0.66,at+U*0.83,0.52,GOLD)
			sprite(h,"posy",at+U*0.6,1.56)
			var loc:=Vector3(s*2.91,0,-l+0.8)
			if zz==-1:
				b.tube(loc,loc+U*2.35,0.27,TEAL,8,0.17,"plank")
				b.tube(loc+U*2.19,loc+U*2.46,0.41,GOLD,9,0.53)
				sprite(h,"flame",loc+U*2.32,1.29)
		var base:=Vector3(s*5.35,0,-l+1.58)
		feast(base,4.35)
		var p:=Vector3(s*(w-0.96),0,6.32)
		b.frame=Transform3D(Basis(U,-s*PI/2),p)
		shelf(4.5)
		b.frame=Transform3D.IDENTITY
	var p:Vector3=h.kettle
	b.tube(p,p+U*0.25,1.29,"6c3341",12,1.22,"brick")
	b.tube(p+U*0.25,p+U*0.35,1.23,GOLD,12,1.17)
	b.tube(p+U*0.35,p+U*0.59,1.17,"7a3544",12,1.11,"brick")
	for i in 8:
		var loc:=p+Vector3(sin(i*PI/4),0.54,cos(i*PI/4))*1.0
		sprite(h,"flame",loc,0.89)
		burners.append(h.get_child(-1))
	for j in 11:
		var x:float=(j-5)*1.41
		var loc:=Vector3(x,7.4+0.02*x*x,-l+1.44)
		b.tube(loc-U*0.03,loc+X*1.41+U*0.06*x,0.047,OAK,4)
		b.quad(loc-X*0.55,loc+X*0.55,loc-U*1.29,loc-U*1.29,[GOLD,TEAL,"df2932"][j%3],"grain",3,0.29)
		b.oval(loc-U*0.44,Vector3(0.18,0.18,0.07),BREAD,6)
	for s in [-1,1]:
		var a:=Vector3(s*mir*(w+12),s*4,0)
		for t in [-1,1]:
			for j in range(-2,3):
				var pt:=a+Vector3(j*1.14,2.03,t*4.67)
				jar(pt,j+2)
		for j in [-1,1]:
			var pt:=a+Vector3(4.58*mir*s,0,3.99*j)
			b.tube(pt,pt+U*1.45,0.56,WOOD,9,0.64,"plank")
			for y in [0.25,1.28]: b.tube(pt+U*y,pt+U*(y+0.17),0.68,OAK)
	b.finish(h,mat)

func jar(p:Vector3,q:int):
	var c:String=["c93043","5fbc64","e39633","bd3d69","397897"][q%5]
	b.tube(p,p+U*0.73,0.33,c,9)
	b.tube(p+U*0.21,p+U*0.52,0.335,"fff5c8",9)
	b.tube(p+U*0.73,p+U*0.86,0.36,GOLD,9)
	b.tube(p+U*0.77,p+U*0.89,0.26,c,9)

func shelf(size):
	box(0,2,0,size,4,0.76,OAK,"plank")
	for i in 4:
		box(0,0.17+i*1.08,0.49,size+0.27,0.18,0.79,WOOD,"plank")
		if i<3:
			for j in 4:
				jar(Vector3((j-1.5)*1.05,0.26+i*1.08,0.55),i+j)

func feast(p,len_):
	b.frame=Transform3D(Basis.IDENTITY,p)
	box(0,1.09,0,len_,0.21,1.62,BREAD,"plank")
	for s in [-1,1]:
		for j in [-1,1]:
			box(s*(len_/2-0.25),0.51,j*0.56,0.28,1.02,0.3,WOOD,"plank")
	box(0,0.99,0,len_+0.12,0.47,1.7,"ffe4c1","tile",1.23)
	for j in [-1,1]:
		var loc:=Vector3(j*1.26,1.23,0)
		b.tube(loc,loc+U*0.17,0.53,"fff6e8",10,0.72)
		for k in 3: b.oval(loc+Vector3((k-1)*0.32,0.35+0.23*(k%2),0),Vector3.ONE*0.32,["ffbc00","f3352c","a4d531"][k])
	jar(Vector3(0,1.23,0),4)
	b.frame=Transform3D.IDENTITY

func _physics_process(dt):
	if not g: return
	now+=dt
	animate(dt)
	for wheel in whirl:
		if wheel.is_visible_in_tree(): wheel.rotate_object_local(Z,dt*0.92)
	var hero=g.hero
	var q:=PhysicsRayQueryParameters3D.create(hero.position+U*0.2,hero.position-U*24,9)
	var hit=get_world_3d().direct_space_state.intersect_ray(q)
	if hero.look._blob: hero.look._blob.hide()
	blob.visible=not hit.is_empty() and hit.normal.y>0.2 and hero.mode!="swim"
	if blob.visible:
		blob.global_transform=Transform3D(Basis(Quaternion(U,hit.normal)),hit.position+hit.normal*0.055)


func signpost(m):
	var pieces:=[]
	for i in [m.cut,m.cross,0]:
		var n:=Node3D.new()
		m.add_child(n)
		var w:float=m.pads[i].w
		var flank:Vector3=m.along+m.outer*m.side if i==0 else (m.along-m.outer if i==m.cross else m.along+m.outer)
		n.position=m.pads[i].p+flank*w*0.32
		n.rotation.y=m.yaw if i!=m.cross else m.yaw-m.side*PI/2
		b.tube(Vector3.ZERO,U*1.42,0.117,WOOD)
		box(0,1.66,0,2.25,1.08,0.22,OAK,"plank")
		for y in [1.13,2.18]:
			box(0,y,0.02,2.34,0.094,0.23,GOLD)
		b.finish(n,mat)
		pieces.append([n,words(n,"",Vector3(0,1.65,0.14),0.36,Color("fff3ad"))])
	flags[m]=pieces

func animate(dt):
	var m=g.land
	var hero=g.hero
	var eye:Vector3=g.lens.position
	var focus:Vector3=hero.position+U
	var sight:Vector3=(focus-eye).slide(U)
	for entry in cutouts:
		var sprite_:Sprite3D=entry[0]
		if sprite_.get_parent()!=m and sprite_.get_parent()!=h: continue
		var v:Vector3=entry[1]-eye
		var t:float=clampf(v.dot(sight)/maxf(0.01,sight.length_squared()),0,1)
		var y:float=eye.lerp(focus,t).y-entry[1].y
		var rad:float=entry[2]*0.375
		sprite_.visible=not (t<0.94 and y>0.0 and y<entry[2]+0.6 and (v-sight*t).slide(U).length()<rad)
	var winning:bool=g.mode in ["award","finish"]
	var posing:bool=winning or g.mode in ["menu","leave"]
	if posing:
		hero.look._body.rotation.y=PI+g.lens.yaw-hero.face
		if winning:
			hero.look._body.rotation.x=0
			hero.look._body.position.y=0.0
	if not m:
		for i in burners.size():
			burners[i].scale.y=1+0.11*sin(now*13.0+3.1*i)
		for j in steam.size():
			var u:=fposmod(now*(0.72+0.11*(j%3))+j*0.14,1)
			var radius:=0.25+0.35*absf(sin(j*12.3))
			steam[j].position=h.kettle+U*(2.18+u*u*(1.82 if g.cook==3 else 0.99))+Vector3(cos(j*3.3+u),0,sin(j*3.3+u))*radius
			steam[j].scale=Vector3.ONE*(0.12+sin(u*PI)*(1.21 if g.cook==3 else 0.7))
		for i in 3:
			var veg=pot_items[i]
			veg.visible=i in h.accepted
			veg.position=h.kettle+X.rotated(U,i*TAU/3+now*0.71)*0.51+U*(2.03+0.07*sin(now*4.0+i))
		ladle.rotation.y+=dt*(7 if winning else 0.41*g.cook)
		var to:Vector3=hero.position-guide.position
		if to.length()<14:
			guide.rotation.y=rotate_toward(guide.rotation.y,atan2(-to.x,-to.z),dt*4.1)
	else:
		spinners[m].rotation.y=now*2
		for jet in m.chimney:
			var flame=jet.get_child(-1)
			flame.scale.y=1+0.16*sin(now*22) if m.is_hot(jet) else 0.19
			flame.position.y=flame.scale.y*1.11+0.1
		if m.cage.visible:
			var pair=freed[m]
			if winning:
				pair[0].position.y+=dt*6
				if pair[1].position.y<0.3:
					Lib.play(pair[1],"cheer")
					pair[1].position.y=0.31
		var texts=["High road","Summit","ZL + A\nLong leap"]
		match g.task:
			1: texts[0]="Dash Cup"
			2: texts[0]="Berry spur"
			3: texts[0]="Cook's pen"
			4: texts[1]="10 seconds"
			5: texts[0]="Cannon"
			6: texts[1]="Beware!"
		for actor in m.guards+[m.chief]:
			if actor.visible:
				if actor.mode in ["fly","dead"]:
					var waist:=1.36 if actor.big else 0.66
					var floor_y:float=maxf(0,actor.origin.y-actor.position.y)
					actor.model.position=actor.basis.inverse()*U*(waist+floor_y)-U*waist
				else:
					actor.model.position=Vector3.ZERO
		var names=flags[m]
		for j in names.size():
			if names[j][1].text!=texts[j]: names[j][1].text=texts[j]
		if m.prize.visible and not winning:
			var icon=m.prize.get_child(0)
			icon.show()
			icon.position.y=1.5+0.24*sin(now*4.1)
			icon.rotation.z=0.22*sin(now*3)
		if m.chief.held:
			var grip:Vector3=hero.position+U*1.19
			var tip:Vector3=m.chief.position+U*0.8
			for i in links.size():
				var t:=float(i+1)/13
				var at:Vector3=grip.lerp(tip,t)-U*sin(t*PI)*0.21
				var forward:Vector3=at.direction_to(tip)
				var aim:=Basis.looking_at(forward,U if absf(forward.y)<0.96 else X) if forward.length()>0.01 else Basis.IDENTITY
				links[i].transform=Transform3D(aim*Basis(Z,i*PI/2).scaled_local(Vector3(1,1,1.63)),at)
				links[i].show()
			light_count=1
	if light_count==1 and (not m or not m.chief.held):
		for item in links: item.hide()
		light_count=0
	scoop.visible=g.mode=="award"
	if winning:
		if m and m.prize.visible: m.prize.get_child(0).hide()
		scoop.position=hero.position+U*(2.38+0.22*cos(now*7))
		scoop.scale=Vector3.ONE*clampf(2.4-g.freeze,0.1,1.14)
		scoop.rotation.z=sin(now*5.6)*0.34

