extends RefCounted

const U=Vector3.UP
const R=Vector3.RIGHT
const B=Vector3.BACK
const GOLD=Color("ffc46f")
const CYAN=Color("5beaff")
const FIRE=Color("ff9441")
const STONE="stone_tiles/rock_tile_floor_diff"
const ANGEL="statue/angel_statue_ad7d6f9a"
const TOMB="gravestone/grave_final_efbf3e1b"
const CASKET="coffin/coffin_e5750f90"
const LAMP="fantasy_props_megakit/chandelier"
var a
var metal
var foot
var pale
var rose
var glass
var water
var gold
var cold
var tiles
var foam
var arch
var rng
var cache:={}
var tone
var mist
var pool_top
var fabric
var stained:={}
var drips
var colorway:="nave"
var dark
var red_stone
var mirror

func begin(abbey):
	a=abbey
	rng=a.q
	tone=[Color("3fceff"),Color("67ffce"),Color("799bff")][rng.randi()%3]
	mist=tone.lerp(Color("4e6c89"),0.7)
	tiles=["stone_tiles/large_grey_tiles_diff","stone_tiles/grey_cartago_02_diff"][rng.randi()%2]
	metal=material(Color("d79f55"),0.66,0.37)
	pale=a.surface(STONE,3.2)
	pale.albedo_color=Color("929daf")
	foot=a.surface(a.stones,4.5)
	foot.albedo_color=Color("828c9f")
	foot.roughness=0.52
	arch=a.surface(a.brick,3.0)
	arch.albedo_color=Color("767c8e")
	red_stone=a.surface("stone_tiles/grey_cartago_02_diff",3.72)
	red_stone.albedo_color=Color("a88476")
	red_stone.roughness=0.58
	dark=a.surface("cobblestones/volcanic_herringbone_01_diff",3.32)
	dark.albedo_color=Color("92acb7")
	dark.roughness=0.57
	a.surface(a.trim,2.0).albedo_color=Color("818995")
	gold=a.glow(GOLD,2.2)
	cold=a.glow(tone,2.4)
	rose=ShaderMaterial.new()
	rose.shader=preload("res://play/sunken_crypts/rose.gdshader")
	rose.set_shader_parameter("blue",tone)
	glass=rose.duplicate()
	glass.set_shader_parameter("lancet",true)
	water=ShaderMaterial.new()
	water.shader=preload("res://play/sunken_crypts/water.gdshader")
	water.set_shader_parameter("tint",tone.darkened(0.46))
	foam=water.duplicate()
	foam.set_shader_parameter("tint",Color("7ac73a"))
	mirror=water.duplicate()
	mirror.set_shader_parameter("tint",Color("116863"))
	for pair in [["sun",Color("ff733c")],["tide",Color("35d9ae")],["blood",Color("ee2351")],["nave",tone],["deep",Color("7398ce")]]:
		var one=rose.duplicate()
		one.set_shader_parameter("blue",pair[1])
		one.set_shader_parameter("red",Color("ffca63") if pair[0] in ["sun","blood"] else Color("ea3867"))
		var two=one.duplicate()
		two.set_shader_parameter("lancet",true)
		stained[pair[0]]=[one,two]
	fabric=ShaderMaterial.new()
	fabric.shader=preload("res://play/sunken_crypts/cloth.gdshader")
	fabric.set_shader_parameter("banner",1.0)
	drips=ShaderMaterial.new()
	drips.shader=preload("res://play/sunken_crypts/dust.gdshader")

func material(c,metallic,rough):
	var m=StandardMaterial3D.new()
	m.albedo_color=c
	m.metallic=metallic
	m.roughness=rough
	return m

func block(p,size,s,yaw=0.0):
	a.box(p,size,s,yaw,"b",false)

func prop(id,p,yaw,h):
	if not cache.has(id):cache[id]=Lib.find(id)[0]
	a.prop(cache[id],p,yaw,h,"none")

func quad(parent,t,w,h,m):
	var n=MeshInstance3D.new()
	var mesh=QuadMesh.new()
	mesh.size=Vector2(w,h)
	n.mesh=mesh
	n.material_override=m
	n.transform=t
	n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	parent.add_child(n)
	return n

func plane(p,w,h,m):
	return quad(a,a.frame*Transform3D(Basis(R,-PI/2),p),w,h,m)

func band(center,radius,width,s,up=false,count=40):
	var y=B if up else U
	var prev=center+R*radius
	for i in range(1,count+1):
		var x=i*TAU/count
		var next=center+(R*cos(x)+y*sin(x))*radius
		a.beam(prev,next,width,width,s)
		prev=next

func pointed(p,w,h,thick,s):
	for k in [-1,1]:
		var old=p+R*k*w
		for i in range(1,8):
			var f=float(i)/7
			var v=p+R*k*w*(1-f*f)+U*h*(1.5*f-0.5*f*f)
			var over=(v-old).normalized()*thick*0.11
			a.beam(old-over,v+over,thick,thick,s)
			old=v

func column(p,h,w):
	a.turned(p,[[w*1.48,0],[w*1.48,0.27],[w*1.18,0.45],[w*1.18,0.58],[w,0.7],[w*0.86,h-0.65],[w*1.31,h-0.4],[w*1.4,h]],a.trim,10,false)
	for l in [0.54,h-0.5]:
		a.turned(p+U*l,[[w*1.33,0],[w*1.4,0.08],[w,0.15]],metal,10,false)
	for i in 4:
		var v=Vector3(cos(PI*i/2),0,sin(PI*i/2))
		a.beam(p+v*w+U*0.62,p+v*w*0.88+U*(h-0.45),w*0.28,w*0.28,pale)

func stand(p,h,model,height,yaw):
	block(p,Vector3(1.54,0.17,1.54),a.trim)
	block(p+U*0.17,Vector3(1.29,h-0.26,1.29),pale)
	block(p+U*(h-0.13),Vector3(1.43,0.13,1.43),metal)
	prop(model,p+U*h,yaw,height)

func candles(p,amount=5):
	for i in amount:
		var at=p+Vector3(sin(2.4*i),0,cos(2.4*i))*0.108*sqrt(i)
		var h=rng.randf_range(0.11,0.39)
		a.turned(at,[[0.05,0],[0.046,h]],pale,6,false)
		a.flame(at+U*(h-0.02),0.24)

func flooring(m,high):
	var w=m.rad
	colorway=district(m.id)
	var deep=colorway=="deep"
	var wet=colorway=="tide"
	var warm=colorway in ["blood","sun"]
	rose=stained[colorway][0]
	glass=stained[colorway][1]
	var dots=[]
	for i in 74:
		var p=Vector3(rng.randf_range(-w,w),rng.randf_range(0.25,5.2),rng.randf_range(-w,w))
		dots.append(a.frame*Transform3D(Basis(),p))
	a.many(QuadMesh.new(),drips,dots,false,22)
	var major=m.id in ["Wake","Fork","Throne","Orra"]
	var boss=m.id in ["Throne","Orra"]
	var center=Vector3.ZERO
	var size=4.75 if major else 2.85
	var light=tone
	if m.id.begins_with("Sun") or m.id=="Orra": light=Color("ffac5a")
	if m.id=="Throne":light=Color("fc536e")
	if wet:light=Color("41e7aa")
	if deep:light=Color("6489b8")
	if m.id=="Well": center+=U*5.5
	a.lamp(center+U*5.4,light,1.7 if deep else 3.1,13)
	for x in [-1,1]:
		for z in [-1,1]:
			var p=Vector3(x,0,z)*(w-1.45)
			column(p,high,0.57)
			var delta=Vector3(-x,0,-z)
			if major and (m.id!="Fork" or x*z<0):
				stand(p+delta*1.29,1.0,ANGEL,3.45,atan2(x,z))
				candles(p+delta*2.12,7)
				a.lamp(p+delta*2.24+U*1.25,FIRE,2.0,6.5)
			elif m.id!="Well":
				prop(TOMB,p+delta*0.85,atan2(x,z),1.12)
				candles(p+delta*1.47,4)
	if deep or wet:
		if wet:plane(U*0.024,w*2-0.02,w*2-0.02,mirror)
		if m.id!="Well":
			for k in [-1,1]:
				var span=w-0.3
				var p=Vector3(k*(w-1.5),4.8,0)
				a.beam(p-B*span,p+B*span,1.1,0.58,a.trim)
				for i in range(-int(span),int(span)+1):
					var post=p+B*i-R*k*0.46
					a.beam(post,post+U*1.4,0.085,0.085,metal)
				a.beam(p-B*span+U*1.42-R*k*0.46,p+B*span+U*1.42-R*k*0.46,0.16,0.13,pale)
				if wet:
					for z in [-2,0,2]:
						prop("medieval_village_megakit/prop_vine1",p+B*z-U*2.5-R*k*0.6,k*PI/2,2.6)
		return
	for i in 2:
		var frame=a.frame
		a.frame=frame*Transform3D(Basis(U,PI/2*i),Vector3.ZERO)
		for k in [-1,1]:
			var p=Vector3(k*2.01,0.005,0)
			block(p,Vector3(0.48,0.015,w*2),a.trim)
			block(p+R*0.17,Vector3(0.045,0.018,w*2),metal)
			block(p-R*0.17,Vector3(0.045,0.018,w*2),metal)
			for z in range(-int(w)+1,int(w),2):
				block(p+B*z+U*0.013,Vector3(0.19,0.024,0.19),metal,PI/4)
		a.frame=frame
	if m.id!="Well" and major:
		a.turned(center,[[size,0.024],[size,0.035]],a.trim,48,false)
		a.turned(center,[[size-0.33,0.035],[size-0.33,0.042]],a.surface(tiles,3.25),48,false)
		for rad in [size-0.08,size-0.28,size*0.53,0.53]:
			band(center+U*0.046,rad,0.054,metal,true)
		for i in 16:
			var v=B.rotated(U,TAU*i/16)
			var perp=v.cross(U)
			var pos=center+U*0.055
			var tip=pos+v*size*(0.84 if i%2==0 else 0.58)
			var p=pos+v*size*0.3
			a.quad(metal,pos+v*0.2,p+perp*0.21,tip,p-perp*0.21)
			block(pos+v*(size-0.18),Vector3(0.105,0.025,0.105),metal,TAU*i/16+PI/4)
	if warm and not major:
		for k in [-1,1]:
			for j in [-1,1]:
				var p=Vector3(k*3,0,j*3)
				candles(p,9)
				a.lamp(p+U*0.6,FIRE,1.45,4.2)
	for d in [Vector3.RIGHT,Vector3.LEFT,Vector3.BACK,Vector3.FORWARD]:
		var v=d.cross(U)
		for j in [-1,1]:
			plane(d*(w-1.82)+v*(w*0.5+1.3)*j+U*0.029,(w-2.7) if d.z else 3.6,3.6 if d.z else w-2.7,water)
	if m.id=="Well":return
	if not major:
		prop(LAMP,U*(high-3.9),0,2.2)
		a.beam(U*(high-1.75),U*high,0.05,0.05,metal)
	if boss:
		for k in [-1,1]:
			pointed(Vector3(0,6,k*(w-2.2)),w-1.5,8.3,0.54,pale)

func window(p,width,h):
	quad(a,a.frame*Transform3D(Basis(),p+U*h/2),width,h,glass)
	for k in [-1,1]:block(p+R*k*width*0.5,Vector3(0.15,h*0.73,0.23),a.trim)
	pointed(p+U*h*0.72,width/2,h*0.29,0.16,a.trim)
	block(p+U*(-0.13),Vector3(width+0.55,0.2,0.65),pale)

func wall(m,d,hole,high,h):
	var w=m.rad
	var base=U*h
	var id=m.id
	var gate=m.ways.get(d,"")
	var major=id in ["Throne","Orra","Wake","Fork"]
	for k in [-1,1]:
		var x=3.0 if hole else 0.0
		for y in [0.0,0.55,high-0.7]:
			block(Vector3(k*(w+x)*0.5,y,0.14),Vector3(w-x,0.55 if y==0 else 0.16,0.39 if not y else 0.49),a.trim if y==0 else pale)
		if major or colorway=="sun":
			window(Vector3(k*(w+2.4)*0.5,2.2,0.09),1.32 if w<8 else 1.75,minf(6.0,high-2.85))
	if hole:
		for k in [-1,1]:
			column(Vector3(3.3*k,0,0.24),h+4.25,0.4)
		pointed(base+Vector3(0,4,0.18),3.27,3.05,0.51,pale)
		pointed(base+Vector3(0,4,0.46),3.25,3.02,0.062,metal)
		if h==0 and high>=11 and major:
			var pos=Vector3(0,9.4,0.13)
			var radius=1.72 if high<13 else 2.28
			quad(a,a.frame*Transform3D(Basis(),pos),radius*2,radius*2,rose)
			band(pos,radius,0.18,metal)
		var way=""
		for e in a.routes:
			if e.a==id and e.dir==d:way=e.b
			if e.b==id and e.dir==-d:way=e.a
		var accent=GOLD if way in a.sun_arm else (CYAN if way in a.blue_arm else FIRE)
		for k in [-1,1]:
			var p=base+Vector3(3.27*k,1.52,0.95)
			a.beam(p-B*0.55-U*0.52,p,0.11,0.11,metal)
			a.turned(p,[[0.08,-0.21],[0.18,0],[0.34,0.25],[0.35,0.34]],metal,9,false)
			a.flame(p+U*0.24,0.96)
			a.lamp(p+U*0.64+B*0.22,accent,3.4,7)
			if way in a.sun_arm or way in a.blue_arm:
				var at=p+U*1.6
				var enamel=gold if way in a.sun_arm else cold
				band(at,0.34,0.063,metal,false,10)
				a.beam(at-U*0.22,at+U*0.22,0.11,0.11,enamel)
				band(at+B*0.09+U*0.14,0.14,0.042,enamel,false,10)
				a.beam(at-U*0.18,at-U*0.18+R*0.11,0.068,0.068,enamel)
				a.beam(at-B*0.77,at,0.09,0.09,metal)
			if id in ["Throne","Wake","Orra"] and h==0:
				banner(Vector3(k*3.29,8.68,0.79),1.17,4.5)
		if id=="Wake" and gate=="Names":
			for k in [-1,1]:
				banner(Vector3(k*6.9,9.36,0.41),0.94,6.65)
	elif colorway=="deep":
		for k in [-1,0,1]:
			var base_at=Vector3(k*2.95,0,0.31)
			column(base_at,high,0.38)
			if k==0:continue
			for j in range(1,4):
				var pos=Vector3(k*1.48,j*1.14,0.58)
				block(pos,Vector3(2.51,0.18,1.26),a.trim)
				prop(CASKET,pos+U*0.18,0,0.55)
			candles(Vector3(k*1.5,0,1.43),7)
			prop(CASKET,Vector3(k*1.5,0,0.61),0,0.56)
			for i in 3:prop("skull/skull_152ed467",Vector3(k*1.48+i*0.28,1.32,1.1),PI+i,0.26)
		a.lamp(Vector3(0,1.5,2.18),FIRE,2.3,7)
	elif colorway=="tide":
		for k in [-1,0,1]:
			var p=Vector3(k*1.8,1.24,0.1)
			window(p,1.36,5.66)
			prop("medieval_village_megakit/prop_vine1",p+U*4.72+B*0.14,PI,2.6)
		prop(CASKET,B*1.23,0,0.64)
		a.lamp(U*2.8+B*2,Color("65ffd8"),2.6,10)
	else:
		var radius=2.07 if major else 1.57
		var mid=Vector3(0,5.2 if major else 4.36,0.09)
		quad(a,a.frame*Transform3D(Basis(),mid),radius*2,radius*2,rose)
		band(mid,radius+0.09,0.28,a.trim)
		band(mid+B*0.12,radius+0.16,0.061,metal)
		a.lamp(mid+B*1.74,FIRE if colorway in ["blood","sun"] else tone,3.35,10)
		if colorway in ["blood","sun"]:
			for k in [-1,1]:
				banner(Vector3(2.75*k,7.5,0.93),1.12,5.3)
		if id!="Well":
			prop(CASKET,B*1.23,0,0.64)
			for k in [-1,1]:
				column(Vector3(k*2.74,0,0.4),high,0.41)
				candles(Vector3(k*1.83,0,1.2))
		if major:
			pointed(Vector3(0,5,0.61),2.71,4.72,0.35,pale)

func district(id):
	if id=="Orra" or id in a.sun_arm:return "sun"
	if id=="Throne":return "blood"
	if id in a.blue_arm:return "tide"
	if id in ["Wake","Fork"]:return "nave"
	return "deep"

func banner(p,w,h):
	var n=MeshInstance3D.new()
	var mesh=PlaneMesh.new()
	mesh.orientation=PlaneMesh.FACE_Z
	mesh.size=Vector2(w,h)
	mesh.subdivide_width=14
	mesh.subdivide_depth=8
	n.mesh=mesh
	n.material_override=fabric
	n.transform=a.frame*Transform3D(Basis(),p-U*h/2)
	a.add_child(n)
	a.beam(p-R*w*0.61,p+R*w*0.61,0.12,0.09,metal)
	a.beam(p-B*0.96,p,0.1,0.1,metal)

func hall(e,length,h):
	var area=district(e.b)
	var watery=e.gate=="Poison"
	var isgate=e.gate!=""
	for k in [-1,1]:
		var edge=R*k*2.87
		for y in [0.13,1.1,4.85]:
			var start=edge+U*y
			a.beam(start,start+Vector3(0,h,-length),0.21,0.2,pale)
		if not watery:
			var p=R*k*1.82+U*(0.04 if not h else 0.15)
			if not h:
				a.beam(p,p-B*length,0.1,0.026,metal)
			else:
				a.beam(p+R*k*0.77,p+R*k*0.77+Vector3(0,h,-length),0.31,0.3,a.trim)
		for i in [0.24,0.76]:
			var p=Vector3(k*2.71,h*i,-length*i)
			column(p,4.46,0.23)
			if not h and not watery:
				candles(p-R*k*0.58)
			if (k==1 and i<0.5) or (k==-1 and i>0.5):
				a.torch(p+U*2.1-R*k*0.13,-R*k,FIRE)
		if area=="deep":
			for j in [0.16,0.51,0.86]:
				var hook=Vector3(2.72*k,h*j+4.6,-length*j)
				a.beam(hook,hook+U*(2.38+maxf(0,h)-h*j),0.09,0.1,metal)
				for count in 8:
					var t=hook-U*(0.25*count)
					band(t,0.143,0.036,metal,false,6)
				prop("skull/skull_152ed467",hook-U*2.23,PI*k/2,0.39)
		if area in ["tide","sun"]:
			for z in [0.18,0.68]:
				var p=Vector3(k*2.84,h*z+1.56,-z*length)
				if area=="tide":prop("medieval_village_megakit/prop_vine1",p,k*PI/2,3.26)
				else:
					var saved=a.frame
					a.frame=a.frame*Transform3D(Basis(U,-k*PI/2),p)
					banner(B*0.19+U*3.14,1.57,3.76)
					a.frame=saved
		if not isgate and not h:
			prop(TOMB,Vector3(k*2.4,0,-length*0.5),k*PI/2,1.72)
	for i in [0.24,0.76]:
		pointed(Vector3(0,h*i+4.3,-length*i),2.72,2.38,0.38,pale)
	a.lamp(Vector3(0,h*0.5+3.7,-length/2),FIRE if area=="sun" else tone,1.4,8)

func bridge(length):
	var mid=Vector3(0,0,-length*0.5)
	block(mid+U*14,Vector3(21.8,0.5,length),a.trim)
	block(mid-U*6,Vector3(21.8,0.35,length),a.brick)
	plane(mid-U*4.85,21.6,length,mirror)
	block(mid-U*5.7,Vector3(5.94,5.4,length),a.brick)
	for z in [-0.34,-length+0.34]:
		for s in [-1,1]:
			block(Vector3(6.85*s,-6,z),Vector3(7.73,20.1,0.64),a.brick)
		block(Vector3(0,6.2,z),Vector3(6,8,0.68),a.brick)
	for s in [-1,1]:
		var p=Vector3(s*2.87,0,0)
		var dir=R*s
		block(mid+dir*10.6-U*6,Vector3(0.6,21,length),a.brick)
		block(mid+dir*2.86,Vector3(0.29,0.25,length),a.trim)
		block(mid+dir*2.86+U*1.17,Vector3(0.26,0.14,length),metal)
		block(mid+dir*1.83+U*0.01,Vector3(0.42,0.021,length),a.trim)
		for k in [-1,1]:block(mid+dir*(1.83+k*0.21)+U*0.022,Vector3(0.043,0.024,length),metal)
		for j in 26:
			var v=p-B*length*(j+0.5)/26
			a.beam(v,v+U*1.26,0.084,0.084,a.trim)
			a.turned(v+U*1.3,[[0.08,0],[0.089,0.09],[0.0,0.22]],metal,5,false)
			if j%2==0 and j>0:
				a.beam(v+U*0.7,v+U*1.09-B*length/26,0.054,0.088,metal)
				a.beam(v+U*0.7,v+U*1.09+B*length/26,0.054,0.088,metal)
		for f in [0.2,0.8]:
			var at=p-B*length*f
			column(at,8.8,0.43)
			column(at+dir*6-U*5.6,19.5,0.82)
			a.torch(at+U*1.94-dir*0.39,-dir,FIRE)
		stand(mid+dir*6.9-U*5.65,4.83,ANGEL,6.82,s*PI/2)
		a.lamp(mid+dir*5.19+U*1.32,Color("80ffdf"),5.0,10)
		a.lamp(mid+dir*5.74-U*2.37,tone,4.0,9)
		var saved=a.frame
		a.frame=saved*Transform3D(Basis(U,-s*PI/2),mid+dir*10)
		for k in [-1,0,1]:
			window(Vector3(k*2.81,0.43,0.12),2.21,9.16)
		a.frame=saved
	for f in [0.2,0.8]:pointed(-B*length*f+U*8.6,2.87,4.68,0.6,a.trim)
	a.lamp(mid+U*4.8,Color("5fc6df"),1.7,12)

func pool():
	pool_top=plane(Vector3(0,0.34,-a.channel/2),6.0,a.channel,foam)
	for p in a.ford:
		block(p,Vector3(2.26,0.112,a.channel/7-0.06),pale)
		for k in [-1,1]:
			block(p+R*1.07*k,Vector3(0.09,0.117,a.channel/7-0.09),gold)
	a.lamp(Vector3(0,1.8,-a.channel/2),Color("acff37"),2.1,10)
