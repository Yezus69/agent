extends "res://kit/place.gd"

const U = Vector3.UP
const F = Vector3.FORWARD
const E = Vector3.RIGHT
const HEX = "medieval_hexagon/building_"
const PLANK = "planks/brown_planks_04_diff_toon #d4925f"
const WOOD = "wood #613744"
const STONE = "castle_wall/medieval_blocks_03_diff_toon #8d8195"
const GOLD = "wood #ffb322"
const MILK = "plaster #ffe6bd"
const RED = "wood #d83d32"
const TILE = "paving/large_square_pattern_01_diff_toon #e9be96"
const SIDE = 9.0
const PIT = -7.8
var ring := []
var point := {}
var out := {}
var exits := []
var walks := []
var homes := {}
var gate := {}
var hub := Vector3.ZERO
var mill: Vector3
var axis: Vector3
var bank := {}
var outer := {}
var inner: Vector3
var bell: Vector3
var gong: Node3D
var rope: Vector3
var last: String
var arch: Node3D
var g
var colors = {"Post":"c93939","Mill":"eba333","Pearl":"8576cd","Reed":"68ab39","Bun":"ef7543","Rime":"56bddd","Fern":"24a77e","Tin":"536a90","Keep":"3558bf","Bell":"f5b538"}

func shuffle(list: Array) -> Array:
	var a := []
	while list:
		a.append(list.pop_at(r.randi() % list.size()))
	return a

func yaw(v: Vector3) -> float:
	return atan2(-v.x,-v.z)

func lay(game, rng):
	g = game
	start(rng, {"style":"toon"})
	var grid = [F,F+E,E,E-F,-F,-F-E,-E,F-E]
	var names = shuffle(["Post","Rime","Pearl","Fern","Bun","Tin","Reed"])
	names.insert(2*(r.randi()%4),"Mill")
	ring = names
	var span := Vector3(r.randf_range(29,38),0,r.randf_range(29,38))
	hub = Vector3(r.randf_range(-4,4),0,r.randf_range(-4,4))
	for i in 8:
		var k = ring[i]
		var v: Vector3 = grid[i]
		var p: Vector3 = v*span
		var n := v
		if i%2:
			if r.randf()<0.5: n.x=0
			else: n.z=0
		else:
			p += n*r.randf_range(-1.6,1.6)
		point[k]=p
		out[k]=n
	var choices = []
	for i in 8:
		if mini(absi(i-ring.find("Post")),8-absi(i-ring.find("Post"))) in [2,3] and names[i]!="Mill":
			choices.append(names[i])
	last = choices[r.randi()%choices.size()]
	point.Keep=point[last]+out[last]*r.randf_range(33,39)
	out.Keep=out[last]
	mill = point.Mill
	axis = out.Mill
	box(U*(PIT-1),Vector3(260,1,260),"sand/coast_sand_01_diff_toon #e1bd96")
	for k in point:
		Yard.spot(k,point[k],1.65)
		quay(k,point[k],out[k])
	span_kind=shuffle(["stone","stone","rope","rope","slats","slats","cord","rope"])
	for i in 8:
		link(ring[i],ring[(i+1)%8],i)
	link(last,"Keep",8)
	tower()
	lock_build()
	stone_way()
	for k in ["Post","Keep"]:
		room(k)
	scenery()

func quay(k: String, p: Vector3, n: Vector3):
	var side = n.cross(U)
	var mat = {"Post":"brick_wall/red_brick_03_diff_toon #b95a4b","Tin":"corrugated metal #577780","Bun":"brick wall #c97f58","Fern":"mossy brick wall #518e70","Rime":"castle wall #90bdd5","Pearl":"marble #eadaca"}.get(k,STONE)
	var top = {"Rime":"snow #d6f2ff","Pearl":"marble #f2e2cb","Reed":PLANK,"Tin":"metal #82969d","Fern":"mossy cobblestones #a0b777"}.get(k,TILE)
	frame=Transform3D(Basis(U,yaw(n)),p)
	if k=="Mill":
		for s in [-1,1]:
			box(E*5.8*s+U*PIT,Vector3(6.4,-PIT-0.3,18),mat)
		box(U*-2.8,Vector3(5.2,2.5,18),mat)
		arch=StaticBody3D.new()
		add_child(arch)
		arch.transform=frame*Transform3D(Basis(),Vector3(0,PIT,3.5))
		var col=CollisionShape3D.new()
		var form=BoxShape3D.new()
		form.size=Vector3(5.2,5,0.3)
		col.shape=form
		col.position.y=2.5
		arch.add_child(col)
		Yard.thing(arch,"mill grate",{"size":Vector3(5.2,5,0.3)})
		for i in range(-5,6):
			g.cube(arch,Vector3(i*.49,2.5,0),Vector3(.14,5,.2),"583b47")
		for i in [-8.8,-4,1,5,8.8]:
			for j in [-1,1]:
				beam(F*i+E*j*2.39+U*PIT,F*i+E*j*2.39-U*3,.37,.49,WOOD)
				for h in [3.27,7.33]:
					beam(F*i+E*j*2.39-U*h,F*i+E*j*2.39-U*(h+.21),.4,.52,"metal #947060")
				beam(F*i+E*j*2.39-U*4.4,F*i+E*j*1.27-U*3,.29,.28,PLANK)
			beam(F*i+E*2.58-U*2.94,F*i-E*2.58-U*2.94,.34,.31,WOOD)
		for j in [-1,1]:
			beam(F*8.95+E*j*2.17-U*6.7,-F*8.95+E*j*2.17-U*6.7,.22,.33,"metal #c8763b")
			beam(F*8.94+E*j*1.36+U*(PIT+.018),-F*8.94+E*j*1.36+U*(PIT+.018),.16,.032,PLANK)
			for i in [-8,-5,-1,2,6]:
				beam(F*i+E*j*2.16-U*7.8,F*i+E*j*2.16-U*6.52,.32,.33,WOOD)
				if seen:
					turned(F*i+E*j*2.18-U*6.52,[[.16,0],[.14,.25]],GOLD,8,false)
		for i in [-7,-1,6]:
			lamp(Vector3(0,-3.1,i),Color("70fff6"),2.8,7)
	else:
		box(U*PIT,Vector3(18,-PIT-0.3,18),mat)
	box(-U*.3,Vector3(18,.3,18),top)
	frame=Transform3D()
	var lip=p+n*SIDE
	bank[k]=lip
	outer[k]=lip+n*6
	if k!=last and k!="Keep":
		Yard.spot(k+" shore",lip-n*.65,1.15)
		Yard.road(k,k+" shore")
		Yard.spot(k+" pool",outer[k]-U*3.25,2.1)
		Yard.road(k+" shore",k+" pool","drop",Callable(),false)
		Yard.road(k+" pool",k+" shore","climb",Callable(),false)
	for d in [n,-n,side,-side]:
		var off := 0.0 if d==n and k!=last or k=="Mill" and d==-n else 3.25
		landing(p+d*SIDE+d.cross(U)*off,d,0,k)
	if k=="Mill":
		inner=p-n*14
		for pair in [["inlet",lip+n*4],["valve",p+n*2],["outlet",p-n*6],["deep",inner]]:
			Yard.spot(pair[0],pair[1]-U*6.5,1.9)
		Yard.road("Mill pool","inlet","swim")
		Yard.road("inlet","valve","swim")
		Yard.road("valve","outlet","swim",func():return g.open)
		Yard.road("outlet","deep","swim")
		Yard.spot("Mill steps",p-n*8,1.4)
		Yard.road("deep","Mill steps","climb")
		Yard.road("Mill steps","Mill")
	buildings(k,p,n)

func landing(p: Vector3,n: Vector3,h: float,k: String):
	var hemp=k in ["Fern","Reed","Bun"] and n!=out[k]
	exits.append({"p":p,"n":n,"h":h,"k":k,"rope":hemp})
	if hemp:
		var side=n.cross(U)
		var tip=p+n*.18
		beam(p-U*.21,p+U*.59,.3,.3,WOOD)
		beam(p+U*.38-side*.75,p+U*.38+side*.75,.17,.22,GOLD)
		beam(tip-U*4,tip+U*.47,.125,.125,GOLD)
		for i in 10:
			var knot=tip-U*(.14+i*.39)
			beam(knot-side*.13,knot+side*.13,.2,.13,GOLD)
		return
	for s in [-1,1]:
		beam(p+U*(h+.48)+n.cross(U)*s*.67,p-U*3.95+n.cross(U)*s*.67,.16,.19,GOLD)
	for i in 12:
		beam(p+n*.11+U*(h+.12-i*.35)-n.cross(U)*.65,p+n*.11+U*(h+.12-i*.35)+n.cross(U)*.65,.12,.12,GOLD)

func link(a:String,b:String,i:int):
	var v:Vector3=point[b]-point[a]
	var length:float=maxf(absf(v.x),absf(v.z))
	var start_at:Vector3=point[a]+v*(SIDE/length)
	var end_at:Vector3=point[b]-v*(SIDE/length)
	var dir=v.normalized()
	var w=lerpf(3.35,1.92,Yard.hard)*r.randf_range(.96,1.25)
	var name1=a+"-"+b
	var name2=b+"-"+a
	Yard.spot(name1,start_at-dir*.8,1.18)
	Yard.spot(name2,end_at+dir*.8,1.18)
	Yard.road(a,name1)
	Yard.road(name2,b)
	var kind="slats" if i==8 else span_kind[i]
	var crown=(start_at+end_at)*.5
	var rise=0.0
	if kind=="stone":rise=(end_at-start_at).length()*.147
	if kind=="rope":rise=-.42
	if kind=="cord":w*=.77
	crown+=U*rise
	Yard.spot("span"+str(i),crown,1.25)
	Yard.road(name1,"span"+str(i))
	Yard.road("span"+str(i),name2)
	if seen:
		lights(start_at-dir*1.12,-dir,b)
		lights(end_at+dir*1.12,dir,a)
	walks.append([start_at,end_at,w,rise])
	var side=dir.cross(U)
	for j in 2:
		var x=start_at if j==0 else end_at
		var dv=(crown-x).normalized()
		var across=crown.distance_to(x)
		var mat=STONE if kind=="stone" else PLANK
		beam(x-U*.17-dv*.17,crown-U*.17+dv*.05,w,.34,mat,true)
		if !seen:continue
		if kind!="stone":
			for l in int(across*1.75):
				var p=x+dv*(l+.3)*.57
				beam(p-side*(w*.5+.05),p+side*(w*.5+.05),.036,.013,WOOD)
		for sign_ in [-1,1]:
			var offset=side*sign_*w*.49-U*.06
			var foot=x+offset
			var h=.52 if kind=="stone" else .22
			beam(foot,crown+offset,.17,h,WOOD if kind!="stone" else TILE)
			beam(foot-U*4.2,foot+U*1.04,.28,.28,WOOD)
			beam(foot+U*.69,foot+U*.91,.3,.3,MILK)
			if kind in ["rope","stone"]:
				var prev=foot+U*.95
				for j2 in range(1,9):
					var t=j2/8.0
					var base=foot.lerp(crown+offset,t)
					var top=base+U*(.95-.24*sin(t*PI*2))
					beam(prev,top,.1,.1,MILK)
					if j2%2==0:
						beam(base,top+U*.07,.12,.12,WOOD)
					prev=top
			if kind=="stone":
				beam(foot-U*3.2,crown+offset-U*.48,.42,.88,STONE)
				beam(foot-U*2.7,crown+offset-U*.24,.43,.21,TILE)

func tower():
	rope=hub+axis*4.35
	bell=hub+U*6
	turned(hub+U*PIT,[[3.9,0],[3.9,8.6],[3,9],[3,13],[4,13.8]],STONE,16,false)
	var shaft=CylinderShape3D.new()
	shaft.height=13.8
	shaft.radius=3.82
	shape(shaft,Transform3D(Basis(),hub-U*.9))
	for s in [-1,1]:
		beam(hub+axis*4.05+axis.cross(U)*s*.56-U*4,hub+axis*4.05+axis.cross(U)*s*.56+U*6.6,.13,.13,GOLD)
	for i in 28:
		beam(hub+axis*4.08+axis.cross(U)*.55+U*(6-i*.37),hub+axis*4.08-axis.cross(U)*.55+U*(6-i*.37),.14,.14,GOLD)
	for i in 8:
		var shaft_dir=axis.rotated(U,(i+.5)*PI/4)
		beam(bell+shaft_dir*3.48,bell+shaft_dir*3.48+U*5.1,.41,.41,WOOD)
	turned(bell+U*4.8,[[4.85,0],[4.88,.41],[2.2,2.4],[.26,5.5]],ROOF,12,false)
	turned(bell+U*4.64,[[4.91,0],[4.91,.37]],GOLD,12,false)
	turned(bell-U*1.1,[[3.55,0],[4.18,.6],[4.18,1.1]],WOOD,16,false)
	beam(bell+U*3.7,bell+U*11.5,.22,.22,GOLD)
	gong=Node3D.new()
	add_child(gong)
	gong.position=bell+U*3.88
	if seen:
		var shell=Lib.make("holiday_bits/bell",2.35)
		shell.position=-U*2.35
		gong.add_child(shell)
		g.cube(gong,-U*2.74,Vector3(.09,1.34,.09),"e59e3b")
	Yard.thing(gong,"Ferry bell",{"use":true,"size":Vector3(2,2,2)})
	Yard.spot("foot",rope-U*2.5,1.5)
	Yard.road("deep","foot","swim")
	Yard.spot("belfry",bell,3)
	Yard.road("foot","belfry","climb")

func room(k):
	var p=Vector3(150 if k=="Post" else -150,0,0)
	homes[k]=p
	box(p-U*.4,Vector3(12,.4,13),PLANK)
	for s in [-1,1]:
		box(p+E*s*6,Vector3(.4,6,13),STONE)
		box(p-F*s*6.5,Vector3(12,6,.4),STONE)
	box(p+U*6,Vector3(12,.4,13),WOOD)
	lamp(p+U*4,Color("ffbe77"),3.5,12)
	var keep=r.state
	indoors(k,p)
	r.state=keep
	Yard.spot(k+" door",gate[k],1.3)
	Yard.road(k,k+" door")
	Yard.spot(k+" hall",p,3)


const PINE="pine_tree/low_poly_pine_107e3eab"
const TREE="forest_nature/tree_1_c_color1"
const PALM="palm_tree/low_poly_palm_tree_58f44820"
const BUSH="forest_nature/bush_1_e_color1"
const BARREL="dungeon_remastered/barrel_small"
const GRASS="forest_nature/grass_1_c_color1"
const GREEN="moss #5b985d"
const ROOF="roof tiles #b03431"
const BLUE="wood #165d80"
const ROCK="forest_nature/rock_1_b_color1"
var text_font
var gardens

func scenery():
	if !seen:return
	gardens=preload("res://kit/place.gd").new()
	add_child(gardens)
	gardens.start(q,{"style":"toon"})
	var restore=r.state
	var rear=["165176","30608a","397a90","537a95"]
	for i in 56:
		var n=F.rotated(U,i*TAU/56)
		var p=n*q.randf_range(104,135)-U*7
		p.x=clampf(p.x,-114,114)
		var h=q.randf_range(11,43)
		turned(p,[[27,0],[14,h*.45],[9,h*.79],[3,h]],"rock cliff #"+rear[i%4],8,false)
		if h>30:turned(p,[[9.05,h*.79],[3.04,h]],"snow #ffe6e1",8,false)
	for i in 35:
		var n=F.rotated(U,i*TAU/35)
		var p=n*q.randf_range(83,97)
		if p.distance_to(point.Keep)<24:continue
		var h=q.randf_range(.1,4)
		turned(p-U*6,[[11,0],[9,5+h],[8,6+h]],STONE,8,false)
		turned(p+U*h,[[8.05,-.4],[7.85,.25]],GREEN,8,false)
		var t=["tower_b_blue","home_a_red","home_b_yellow","windmill_red","tower_a_red","home_b_blue","castle_red"][q.randi()%7]
		prop(HEX+t,p+U*(h+.19),yaw(-n),q.randf_range(7,17),"none")
		for j in 4:
			prop(PINE if i%3 else TREE,p+U*(h+.2)+n.rotated(U,j*1.7)*6,0,6 if j%2 else 9,"none")
	for i in 12:
		var n=F.rotated(U,i*TAU/12+.17)
		var p=n*q.randf_range(61,69)
		if p.distance_to(point.Keep)>18:
			gardens.prop("ships/boatwsail",p-U*.56,yaw(n)+.8,7.4,"none")
	for k in point:
		var n=out[k]
		var p=point[k]
		var side=n.cross(U)
		for j in 17:
			var a=p+n*q.randf_range(10.2,17)+side*q.randf_range(-9,9)+U*PIT
			prop(ROCK,a,q.randf()*TAU,.43 if j%2 else .74,"none")
			if j%3==1:
				prop("coral/coral_a3400433",a+side*.46,q.randf()*TAU,1.14,"none")
			elif j%3==0:prop("coral/coral_6987bd1a",a-n*.55,0,.71,"none")
		for s in [-1,1]:
			for j in 3:
				var a=p+n*(9.8+j*.85)+side*s*(5+j)
				turned(a+U*PIT,[[1.24,0],[1,3.6+j*.45],[.6,4.1+j*.5]],STONE,7,false)
				prop(GRASS,a-U*(3.82-j*.5),0,1.4,"none")
			for j in 10:
				var a=p+n*q.randf_range(10,14)+side*s*q.randf_range(4,10)
				var id="ultimatenature/lilypad" if j%4 else "medieval_hexagon/waterplant_c"
				gardens.prop(id,a-U*(.04 if j%4 else .29),q.randf()*TAU,.14 if j%4 else 1.1,"none")

	gardens.done(false)
	r.state=restore

func panel(p,n,title,color="142d46",w=2.4):
	if !seen:return
	var y=yaw(n)
	box(p-U*.34,Vector3(w,.7,.15),"wood #"+color,y,"",false)
	for s in [-1,1]:
		beam(p+n.cross(U)*s*w*.5-U*.33,p+n.cross(U)*s*w*.5+U*.33,.09,.18,MILK)
		beam(p-n.cross(U)*w*.5+U*.34*s,p+n.cross(U)*w*.5+U*.34*s,.17,.055,MILK)
	var label=Label3D.new()
	if !text_font:text_font=Lib.font("fonts/lilitaone-regular")
	label.font=text_font
	label.text=title
	label.font_size=64
	label.modulate=Color("fff3ca")
	label.outline_modulate=Color("331328")
	label.outline_size=8
	label.pixel_size=minf(.0078,w*.87/maxf(1,text_font.get_string_size(title,0,-1,64).x))
	label.position=p+n*.09
	label.rotation.y=y+PI
	label.shaded=false
	add_child(label)

func lights(p,n,t):
	var a=n.cross(U)
	var shade="wood #"+colors[t]
	for s in [-1,1]:
		var foot=p+a*2.15*s
		beam(foot,foot+U*4.83,.16,.16,WOOD)
		for h in [.32,2.59,4.45]:
			beam(foot+U*h,foot+U*(h+.11),.22,.22,GOLD)
		turned(foot+U*4.83,[[.2,0],[.18,.36],[.03,.57]],shade,6,false)
		beam(foot+U*3.74,foot+U*3.74-a*s*.27,.11,.11,WOOD)
		turned(foot+U*3.29-a*s*.26,[[.09,0],[.14,.09],[.13,.33],[.08,.46]],GOLD,8,false)
	beam(p+a*2.2+U*4.63,p-a*2.2+U*4.63,.19,.2,shade)
	panel(p+U*4.29,n,t.to_upper(),colors[t])

func bunting(p,a,b):
	var prev=p+a
	for i in range(1,15):
		var t=i/14.0
		var pt=p+a.lerp(b,t)-U*sin(PI*t)*.78
		beam(prev,pt,.035,.035,WOOD)
		var accent=[RED,MILK,GOLD,BLUE][i%4]
		var m=(prev+pt)*.5-U*(.52 if i%2 else .64)
		var u=prev.lerp(pt,.15)
		var v=prev.lerp(pt,.85)
		tri(accent,u,v,m)
		tri(accent,v,u,m)
		prev=pt


func buildings(k,p,n):
	var side=n.cross(U)
	var a = p+n*5+side*5
	var b = a-side*10
	var c = p-n*5+side*5
	var d = c-side*10
	var col=colors[k]
	var flag="wood #"+col
	var tree=TREE
	match k:
		"Keep":
			prop(HEX+"castle_blue",a,yaw(-n),12.9)
			prop(HEX+"tower_b_blue",b,yaw(side),11)
			prop(HEX+"tower_a_blue",d,yaw(n),10)
		"Mill":
			prop(HEX+"windmill_yellow",a,yaw(-side),8.2)
			prop(HEX+"home_a_yellow",b,yaw(side),6.1)
			prop(HEX+"watermill_yellow",c,yaw(n),7.4)
		"Post":
			prop(HEX+"home_b_red",a,yaw(-n),7.6)
			prop(HEX+"market_red",b,yaw(side),3.42)
			prop(HEX+"tower_a_red",d,yaw(n),10.2)
		"Bun":
			prop(HEX+"market_yellow",a,yaw(-side),3.56)
			prop(HEX+"home_b_yellow",b,yaw(-n),7.33)
			prop(HEX+"well_yellow",c,yaw(n),4.5)
		"Reed":
			prop(HEX+"home_a_green",a,yaw(-n),6)
			prop(HEX+"market_green",c,yaw(n),3.45)
			garden(b,n,side,GREEN)
		"Fern":
			tree=PALM
			for v in [a,b,c]:
				garden(v,n,side,GREEN)
				prop(tree,v,yaw(n),6.55,"trunk")
			for i in [-1,1]:
				prop("medieval_dungeon/column",c+n*2+side*i*1.8,0,3.6)
			beam(c+n*2+side*2.45+U*3.7,c+n*2-side*2.45+U*3.7,.8,.32,STONE)
		"Rime":
			tree=PINE
			prop(HEX+"home_a_blue",b,yaw(side),6)
			prop(HEX+"home_b_blue",a,yaw(-side),7.45)
			for v in [c,d]:
				garden(v,n,side,"snow #dfecff")
				for s in [-1,1]:
					prop(tree,v+n*1.2*s+side*s*1.34,0,5 if s==1 else 7,"trunk")
		"Tin":
			prop(HEX+"home_b_blue",a,yaw(-n),7.6)
			prop(HEX+"watermill_red",c,yaw(n),7.1)
			for j in 3:
				var foot=b+side*(j-1)*1.63
				var h=7.0+j*1.9
				turned(foot,[[.8,0],[.73,1.4],[.52,2.4],[.49,h],[.65,h+.1],[.63,h+.44]],"corrugated metal #515774",12)
				for i in 3:
					turned(foot+U*(h-1-i*1.5),[[.53,0],[.53,.45]],RED,12,false)
		"Pearl":
			for v in [a,b,c]:
				var floor_mat="marble #f2dbc1"
				for i in [-1,1]:
					for j in [-1,1]:
						prop("medieval_dungeon/column",v+side*j*1.83+n*i*1.83,0,4.9)
				box(v+U*4.88,Vector3(6,.38,6),floor_mat)
				box(v+U*5.26,Vector3(6.25,.2,6.25),flag)
				turned(v+U*5.45,[[2.94,0],[2.45,1.15],[1.23,2.4],[.24,2.9]],flag,16,false)
				prop(HEX+"well_blue",v,yaw(n),3.42)
	if k in ["Post","Keep"]:
		gate[k]=c+n*2.9
		prop(HEX+("home_a_red" if k=="Post" else "home_a_blue"),c,yaw(n),6.3)
		panel(gate[k]+U*2.96,n,"OFFICE" if k=="Post" else "HALL",col)
		for s in [-1,1]:
			prop("city_builder_bits/bush",gate[k]+side*1.45*s,0,1.18)
	elif k!="Rime":
		garden(d,n,side,GREEN)
		prop(tree,d,yaw(n),6.3,"trunk")
	if k in ["Post","Mill","Bun","Tin","Reed","Rime","Keep"]:
		bunting(p,n*5+side*4.8+U*5.65,n*5-side*4.8+U*5.65)
	for s in [-1,1]:
		for u in [-1,1]:
			var foot=p+side*2.22*s+n*2.13*u
			if k not in ["Pearl","Fern","Rime"]:
				prop("city_builder_bits/bush" if s==u else BARREL,foot,0,1.07 if u>0 else .89)
			if seen:
				var post=p+n*s*8.72+side*u*8.7
				beam(post-U*4,post+U*.87,.35,.35,WOOD)
				beam(post+U*.57,post+U*.83,.37,.37,MILK)
				beam(post+U*.89,post+U*1.18,.28,.28,flag)
	if !seen:return
	for v in [n,side,-n,-side]:
		var left=v.cross(U)
		var center=p+v*SIDE
		for s in [-1,1]:
			beam(center-U*.14+left*s*1.6,center-U*.14+left*s*8.97,.28,.26,MILK if k!="Reed" else PLANK)
			beam(center-U*.46,center-U*.46+left*s*8.95,.2,.35,WOOD)
			beam(center-U*.75,center-U*.75+left*s*8.95,.15,.21,flag)
			for i in [2.04,5.36,8.45]:
				var post=center+left*s*i
				beam(post-U*4.8,post,.34,.34,WOOD)
				for h in [.4,1.2]:
					beam(post-U*h,post-U*(h+.14),.37,.37,PLANK)
		beam(center-U*.12-left*1.6,center-U*.12+left*1.6,.27,.22,GOLD)
		if k=="Reed":
			for i in range(-8,9,2):
				beam(center+left*i-U*7.6,center+left*i-U*.7,.46,.46,WOOD)
				beam(center+left*i-U*2,center+left*(i+1)-U*.68,.2,.2,WOOD)
		if k!="Reed":
			beam(p+v*1.84+left*8.6+U*.01,p+v*1.84-left*8.6+U*.01,.12,.014,PLANK if k!="Reed" else MILK)
	for i in 16:
		var n1=F.rotated(U*1.0,TAU*i/16.0)
		var n2=F.rotated(U,TAU*(i+1)/16.0)
		var q1=p+n1*1.77+U*.013
		var q2=p+n2*1.77+U*.013
		beam(q1,q2,.11,.01,flag)
		tri(flag,q2,q1,p+n1*.7+U*.013)
		tri(flag,q1,q2,p+n1*.7+U*.013)

func garden(v,n,side,material):
	box(v-U*.075,Vector3(5.64,.17,5.64),material,0,"b",false)
	for s in [-1,1]:
		for j in [-1,1]:
			var loc=v+n*s*1.96+side*j*1.96
			prop(BUSH,loc+U*.08,0,.96,"none")
			prop("stylized_nature_megakit/flower_4_group" if j*s==1 else "stylized_nature_megakit/flower_3_group",loc-n*s*.82+U*.08,0,.91,"none")
		for dir in [n,side]:
			var center=v+dir*s*2.84
			beam(center-dir.cross(U)*2.9,center+dir.cross(U)*2.9,.18,.34,STONE)


var span_kind=[]
var lock_land=""
var lock_dir:Vector3
var toll:Vector3
var handles:Vector3
var gate_end:Vector3
var lift=[]
var lifted=0.0
var duty=0.0

func lock_build():
	var options=[]
	for i in [1,3,5,7]:
		if ring[i]!=last:options.append(ring[i])
	lock_land=options[r.randi()%options.size()]
	var mid=point[lock_land]
	lock_dir=(mid.sign()-out[lock_land]).normalized()
	var side=lock_dir.cross(U)
	var rim=mid+lock_dir*9
	var width=r.randf_range(13.5,18.5)
	toll=rim+lock_dir*(width+4)
	handles=rim-lock_dir*2.8+side*1.32
	gate_end=toll+lock_dir*1.42
	box(toll+U*PIT,Vector3(8,-PIT,8),STONE)
	box(toll-U*.35,Vector3(8.12,.34,8.12),PLANK,0,"",false)
	landing(toll-lock_dir*4-side*2.52,-lock_dir,0,"Toll")
	landing(rim-side*2.52,lock_dir,0,lock_land)
	for s in [-1,1]:
		prop("modular_dungeon/column",gate_end+side*s*2.58,0,5.45)
		beam(rim+side*s*1.76-U*5,rim+side*s*1.76+U*4,.34,.34,WOOD)
		beam(rim+side*s*1.76+U*3.62,rim+side*s*1.76+U*4,.42,.42,RED)
	beam(gate_end-side*3.64+U*5.4,gate_end+side*3.64+U*5.4,1.82,.48,RED)
	panel(gate_end+U*4.85,-lock_dir,"TOLL","962636",3.25)
	panel(rim+U*3.75,-lock_dir,"LOCK","962636",3.25)
	beam(rim+side*1.9+U*4,rim-side*1.9+U*4,.34,.17,WOOD)
	for j in 2:
		var hinge=AnimatableBody3D.new()
		hinge.sync_to_physics=false
		add_child(hinge)
		hinge.position=rim+lock_dir*width*j
		hinge.rotation.y=yaw(lock_dir if j==0 else -lock_dir)
		var col=CollisionShape3D.new()
		col.shape=BoxShape3D.new()
		col.shape.size=Vector3(2.66,.32,width*.5)
		col.position=F*width*.25-U*.16
		hinge.add_child(col)
		if seen:
			var part=preload("res://kit/place.gd").new()
			hinge.add_child(part)
			part.start(q,{"style":"toon"})
			part.box(F*width*.25-U*.28,Vector3(2.66,.28,width*.5),PLANK,0,"",false)
			for side_ in [-1,1]:
				part.beam(E*side_*1.32,E*side_*1.32+F*width*.5,.16,.32,RED)
				part.beam(E*side_*1.32+F*.6,E*side_*1.32+F*width*.32+U*.6,.12,.15,WOOD)
			part.done(false)
		lift.append(hinge)
		Yard.thing(hinge,"Bascule",{"size":Vector3(2.66,.36,width*.5)})
	Yard.spot("Till",handles,1.65)
	Yard.spot("Left rope",rim-side*2.52-lock_dir,1.24)
	Yard.spot("Right rope",toll-lock_dir*3-side*2.52,1.26)
	Yard.spot("Lock channel",rim+lock_dir*width*.5-side*2.52-U*2.9,2.5)
	Yard.spot("Toll",toll,2)
	Yard.road(lock_land,"Till")
	Yard.road("Till","Left rope")
	Yard.road("Left rope","Lock channel","swim")
	Yard.road("Lock channel","Right rope","climb")
	Yard.road("Right rope","Toll")
	Yard.road("Till","Toll","walk",func():return lifted<.05 and duty<=0)

func locks(d):
	duty=maxf(0,duty-d)
	var angle=1.0 if duty>0 or (fmod(g.age,23)<6 and !g.earned.has("gate")) else 0.0
	lifted=move_toward(lifted,angle,.7*d)
	for half in lift:
		half.rotation.x=smoothstep(0,1,lifted)*1.29

func stone_way():
	for i in [0,2,4,6]:
		var k=ring[i]
		if k=="Mill":continue
		var n=-out[k]
		var edge=point[k]+n*9
		var side=n.cross(U)
		if i==((ring.find("Mill")+4)%8):
			var target=hub+(edge-hub).normalized()*4.1
			for j in 10:
				var f=j/9.0
				var p=edge.lerp(target,f)+side*(1.42*sin(f*TAU))
				var h=-.26-.98*sin(f*PI)
				turned(p+U*PIT,[[1.22,0],[1.05,h-PIT-.17],[.9,h-PIT]],STONE,7)
				turned(p+U*h,[[.96,-.18],[.87,.03]],MILK,7,false)
			landing(hub-n*3.86,-n,6,"Bell")
		else:
			var p=edge+n*3
			var slip=i%4==0 or k=="Reed"
			var wetfloor="sand #f8cc82" if slip else STONE
			if slip:
				beam(edge-U*.2,edge+n*7-U*3.24,3.92,.36,wetfloor,true)
				for s in [-1,1]:
					beam(edge-U*.08+side*s*1.9,edge+n*7-U*3.12+side*s*1.9,.17,.35,GOLD)
			else:
				stairs(edge+n*6-U*3.55,edge,3.6,wetfloor)
			box(edge+n*8.5-U*7.86,Vector3(6,4.54,5),wetfloor,yaw(n))


func indoors(k,p):
	var office=k=="Post"
	var paint=RED if office else BLUE
	var inside_mat="plaster #fca465" if office else "marble #aaace2"
	block(p-F*6.04,Vector3(3.5,4.2,.77))
	prop("prototype_bits/door_a",p-F*6,0,2.66,"none")
	panel(p-F*5.98+U*3.15,F,"QUAY",colors[k])

	for s in [-1,1]:
		for z in [-4.7,0,4.7]:
			var foot=p+E*s*5.46-F*z
			beam(foot,foot+U*6,.34,.32,WOOD)
			prop("halloween_bits/lantern_hanging",foot+U*2.86-E*s*.46,0,.87,"none")
			beam(foot+U*3.7,foot+U*3.7-E*s*.59,.14,.16,WOOD)
			lamp(foot+U*3.12-E*s*.83,Color("ffae57"),2.4,5)
			if s==1:beam(p-E*5.8-F*z+U*5.65,p+E*5.8-F*z+U*5.65,.27,.4,WOOD)
		box(p+E*s*5.78,Vector3(.13,1.53,12.7),paint,0,"",false)
		box(p+E*s*5.78+U*1.49,Vector3(.21,.16,12.7),GOLD,0,"",false)
		box(p+E*s*5.78+U*1.65,Vector3(.12,3.83,12.7),inside_mat,0,"",false)
		box(p+F*6.2+E*s*2.9,Vector3(5.8,5.74,.15),inside_mat,0,"",false)
		for i in [-1,1]:
			prop("ultimate_modular_ruins/bookcase_full",p+E*s*5.08+F*i*2.45,s*PI*.5,2.96)
			prop("dungeon_remastered/banner_patterna_"+("red" if office else "blue"),p+E*i*3.36+F*s*5.94+U*2.26,PI if s==1 else 0.0,2.75,"none")
		if office:
			var table=p+E*s*3.57
			prop("dungeon_remastered/table_long",table,0,.86)
			prop("dungeon_remastered/candle_lit",table+U*.86+F*.98,0,.42,"none")
			prop("parcel",table+U*.86-F*1.05,.4,.29,"none")
			var side="BLUE" if s==1 else "RED"
			panel(table+U*2.64+E*s*.52,-E*s,side+" WAX","255496" if s==1 else "b52a32",2.53)
			for t in [-1,1]:
				beam(table+E*s*.52+F*t*1.16+U*.84,table+E*s*.52+F*t*1.16+U*2.99,.09,.09,WOOD)
		else:
			prop("dungeon_remastered/table_long_decorated_a",p+E*s*3.8+F,0,1.1)
			prop("medieval_dungeon/column",p+E*s*3.5+F*4,0,5.9)
			prop("medieval_dungeon/column",p+E*s*3.5-F*3.6,0,5.9)
		for h in [.23,5.11]:
			beam(p+F*s*6.06+E*5.63+U*h,p+F*s*6.06-E*5.63+U*h,.22,.19,WOOD)
		beam(p-F*5.93+E*s*.87,p-F*5.93+E*s*.87+U*2.92,.25,.31,WOOD)
		beam(p+E*s*1.61+F*5+U*.026,p+E*s*1.61-F*5+U*.026,.11,.026,GOLD)
	beam(p+E*1.06-F*5.93+U*2.81,p-E*1.06-F*5.93+U*2.81,.28,.27,WOOD)
	box(p-U*.065,Vector3(3.24,.09,10),"carpet #af1928" if office else "carpet #255589",0,"",false)
	if office:
		block(p+F*3,Vector3(1.76,1.12,1.4))
		panel(p+F*6.03+U*3.6,-F,"SALT POST","b52a32",4.9)
		for i in 3:
			prop("ultimate_modular_ruins/bookcase_full",p+F*5.64+E*2.21*(i-1),PI,2.76)
	else:
		prop("throne/throne_chair_7c37befa",p+F*4.69,PI,2.96)
		prop("dungeon_remastered/banner_shield_blue",p+F*5.77+U*2.67,PI,2.44,"none")


func _heap(s,at:Vector3)->Heap:
	return super._heap(s,batch_area(at))

func batch_area(at):
	if absf(at.x)>140:return E*signf(at.x)*36
	if at.length()>76:return Vector3(signf(at.x)*30,-40,signf(at.z)*30)
	return F*signf(at.z)*30

var batches={}

func many(mesh:Mesh,m:Material,list:Array,shadow:=true,far:=0.0,colours:=PackedColorArray())->void:
	if !colours.is_empty():
		super.many(mesh,m,list,shadow,far,colours)
		return
	for i in mesh.get_surface_count():
		var material=m if m else mesh.surface_get_material(i)
		var format_=mesh.surface_get_format(i)
		for t in list:
			var key=[material,format_,batch_area(t.origin)]
			if !batches.has(key):
				var st=SurfaceTool.new()
				st.begin(Mesh.PRIMITIVE_TRIANGLES)
				st.set_material(material)
				batches[key]=st
			batches[key].append_from(mesh,i,t)

func done(tell:=true)->void:
	super.done(tell)
	for key in batches:
		var obj=MeshInstance3D.new()
		obj.mesh=batches[key].commit()
		if key[2].y<0:
			obj.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(obj)
	batches.clear()

var marsh_hearts=[]
var low_banks=[]

func marsh():
	var main=ring[(ring.find("Mill")+4)%8]
	var neighbor=ring[(ring.find("Mill")+6)%8]
	var start_at=point[main]+axis*13
	var end_at=point[neighbor]-out[neighbor]*17
	var t=out[neighbor]
	var rng=RandomNumberGenerator.new()
	rng.seed=r.randi()
	var center=(start_at+end_at)*.5+(-axis+t)*rng.randf_range(2.55,4.5)
	var last_id=""
	for i in 9:
		var w=i/4.0
		var pos=start_at.lerp(center,w) if w<1 else center.lerp(end_at,w-1)
		if i%4:pos+=(-axis+t)*rng.randf_range(-1,1)
		var h=-1.22-.4*sin(i*1.95)
		var rad=1.22 if i%4 else 2.02
		var top=pos+U*h
		var sid="rushes "+str(i)
		Yard.spot(sid,top,1.3)
		low_banks.append([top,rad*1.1])
		if last_id:
			var previous=Yard.spots[last_id].pos
			var long=pos.distance_to(previous)>4.4
			if long or i%3!=0:
				boardwalk(previous,top)
			Yard.road(last_id,sid,"walk" if long or i%3!=0 else "jump")
		last_id=sid
		turned(pos+U*PIT,[[rad*1.1,0],[rad,6+h],[rad*.89,h-PIT]],"mud #846853",8)
		turned(top-U*.16,[[rad*.96,0],[rad*.91,.19]],GREEN,8,false)
		for j in 7:
			var aim=(t-axis).normalized().rotated(U,rng.randf_range(-.98,.98))*(1 if i%2 else -1)
			prop(GRASS,top+aim*rad*.87,0,.86,"none")
			var d=pos+aim*(rad+rng.randf_range(.1,1.34))
			turned(d+U*PIT,[[.64,0],[.61,5.42]],"mud #615747",6,false)
			prop("medieval_hexagon/waterplant_c",d-U*2.42,0,1.83,"none")
		if i in [2,6]:
			var heart=g.model("mini_game_variety/heart_teamred",top+U*.33,.56,"Lotus heart",yaw(axis),{"good":true})
			marsh_hearts.append(heart)
		if i==4:
			for j in [-1,1]:
				var d=top+(t-axis).normalized()*j*1.89
				prop(TREE,d,0,4.3,"trunk")
			prop("ultimatenature/lilypad",top+U*.02,0,.21,"none")
	for i in [0,8]:
		var k=main if i==0 else neighbor
		var pos=point[k]-out[k]*8
		var tag="mudflat "+k
		Yard.spot(tag,pos,1.5)
		Yard.road(k,tag)
		var rush="rushes "+str(i)
		var edge=pos-out[k]
		if i==8:
			boardwalk(edge,Yard.spots[rush].pos)
		Yard.road(tag,rush,"walk",func():return g.cargo!="letter" and g.tide< -1.69, false)
		Yard.road(rush,tag,"climb",Callable(),false)

func boardwalk(a:Vector3,b:Vector3):
	var side=(b-a).normalized().cross(U)
	var width=lerpf(1.65,1.14,Yard.hard)
	beam(a-U*.1,b-U*.1,width,.27,PLANK,true)
	for j in [-1,1]:
		var off=side*j*width*.44
		beam(a+off,b+off,.074,.095,GOLD)

func low_grip(at,dir):
	for item in low_banks:
		var d=at-item[0]
		var radius=item[1]
		if d.y< -3.7 or d.y>.2:continue
		d.y=0
		if d.length()>radius+.65:continue
		var n=d.normalized()
		if dir.dot(n)<-.08:
			return {"p":item[0]+n*radius,"n":n,"h":0.0,"bank":true}
	return {}

