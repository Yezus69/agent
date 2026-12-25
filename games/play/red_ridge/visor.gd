extends CanvasLayer

const Arms = preload("res://play/red_ridge/arms.gd")
var hud
var gun

func start(g):
	gun = Arms.new()
	g.cam.add_child(gun)
	hud = Display.new()
	hud.g = g
	add_child(hud)

func update_view(dt):
	gun.update(hud.g,dt)

func _process(_dt):
	hud.queue_redraw()

class Display extends Control:
	const ICE = Color("5afae5")
	const GOLD = Color("ffca49")
	const FIRE = Color("ff5035")
	const WHITE = Color("fbfcf7")
	const BLACK = Color("0c141ee0")
	const C = Vector2(320,240)
	const RAD = Vector2(575,62)
	var g
	var bold = Lib.font("fonts/anton-regular")
	var font = Lib.font("fonts/kanit-regular")

	func txt(s,x,y,size,c:=WHITE,heavy:=false,align:=0):
		var f = bold if heavy else font
		var p = Vector2(x,y)
		if align: p.x -= roundf(f.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x*align*0.5)
		draw_string_outline(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,4,Color("050911a0"))
		draw_string(f,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,size,c)

	func rect(x,y,w,h,c):
		draw_rect(Rect2(x,y,w,h),c)

	var spot:GradientTexture2D

	func disc(center:Vector2,radius:float,color:Color):
		if spot==null:
			spot = GradientTexture2D.new()
			spot.width = 96
			spot.height = 96
			spot.fill = GradientTexture2D.FILL_RADIAL
			spot.fill_from = Vector2(0.5,0.5)
			spot.fill_to = Vector2(1.0,0.5)
			spot.gradient = Gradient.new()
			spot.gradient.colors = PackedColorArray([WHITE,Color(1,1,1,0)])
			spot.gradient.offsets = PackedFloat32Array([0.965,1.0])
		draw_texture_rect(spot,Rect2(center-Vector2.ONE*radius,Vector2.ONE*radius*2),false,color)

	func banner(x,y,w,h,c):
		draw_colored_polygon([Vector2(x,y),Vector2(x+w,y),Vector2(x+w,y+h-10),Vector2(x+w-10,y+h),Vector2(x,y+h)],c)

	func diamond(p,r,c):
		var a := PackedVector2Array()
		for i in 5: a.append(p+Vector2.UP.rotated(i*PI/2)*r)
		draw_polyline(a,BLACK,6,true)
		draw_polyline(a,c,3,true)
		disc(p,2.5,c)

	func _draw():
		if g.red>0 or Yard.health<0.25:
			var power:float = maxf(g.red,0.18*float(Yard.health<0.25))
			for j in 10:
				draw_rect(Rect2(2+j*5,2+j*5,636-j*10,476-j*10),Color(0.92,0.04,0,power*(1.0-j*0.1)),false,5)
			var v:Vector3 = g.hero.to_local(g.wound)
			var d := Vector2(v.x,v.z).normalized()
			draw_line(C+d*94-d.orthogonal()*16,C+d*94+d.orthogonal()*16,FIRE,7)
		scanner()
		aim()
		banner(14,14,221,58,BLACK)
		rect(14,14,5,58,FIRE)
		txt("STOP THE WALKER",29,37,18,WHITE,true)
		txt(g.task(),29,61,18,GOLD,true)
		for i in 3:
			rect(180+i*14,23,10,14,ICE if g.online>i else Color("556471"))
		var health := Yard.health
		var color := ICE if health>0.32 else FIRE
		banner(14,411,160,54,BLACK)
		rect(27,430,20,6,color)
		rect(34,423,6,20,color)
		txt(str(ceili(health*100)),56,443,29,WHITE,true)
		for i in g.lives-1:
			draw_line(Vector2(105+i*11,440),Vector2(111+i*11,425),WHITE,6,true)
		for i in 10:
			var x := 26+i*13
			rect(x,450,11,6,Color("47525e"))
			rect(x,450,11*clampf(health*10-i,0,1),6,color)
		banner(459,411,167,54,BLACK)
		var w:int = g.weapon
		txt("%02d"%g.mag[w],474,451,39,GOLD if g.mag[w]<2 else WHITE,true)
		txt(g.GUNS[w],532,434,17,WHITE,true)
		txt("/ %03d"%g.ammo[w],532,454,17,Color("d0dde2"))
		if g.reload>0: rect(459,409,167*(1.0-g.reload/g.LOAD[w]),4,GOLD)
		disc(Vector2(597,448),7,GOLD)
		rect(594,438,6,5,GOLD)
		txt(str(g.frags),609,454,16,GOLD,true)
		if g.hint:
			banner(211,329,218,36,BLACK)
			txt("X   "+g.hint,320,355,20,WHITE,true,1)
			if g.near.has("work"): rect(211,365,218*g.near.work/g.duration(g.near),4,GOLD)
		elif g.reload>0: txt("RELOADING",320,348,17,WHITE,true,1)
		if g.saying>0: txt(g.toast,320,128,21,ICE,true,1)
		if g.door.open:
			var boss = g.squad.boss
			txt("M A S T O D O N",320,91,19,WHITE,true,1)
			rect(179,98,282,10,BLACK)
			rect(181,100,278*maxf(0.0,boss.hp/boss.full),6,FIRE)
		if g.respawn>0 or g.won>0:
			rect(0,179,640,119,BLACK)
			txt("RIDGE SECURED" if g.won>0 else ("STATION LOST" if g.lives<=0 else "SIGNAL LOST"),320,255,47,WHITE,true,1)
			txt("%d DOWN    /    %d RELAYS"%[g.kills,g.online],320,281,19,GOLD,true,1)

	func map_line(a:Vector2,b:Vector2):
		var v := a.direction_to(b)
		var p := a-v*a.dot(v)
		if p.length_squared()>27*27: return
		var chord := sqrt(27*27-p.length_squared())
		var u := maxf(-chord,a.dot(v)-9)
		var w := minf(chord,b.dot(v)+9)
		if u<w:
			draw_line(RAD+(p+v*u)*1.45,RAD+(p+v*w)*1.45,Color("52677c"),10,true)

	func scanner():
		disc(RAD,48,BLACK)
		for route in g.ridge.paths:
			var a:Vector3 = g.hero.to_local(route[0])
			var b:Vector3 = g.hero.to_local(route[1])
			map_line(Vector2(a.x,a.z),Vector2(b.x,b.z))
		for p in g.ridge.pads:
			var delta:Vector3 = g.hero.to_local(p)
			var pos := Vector2(delta.x,delta.z)*1.45
			if pos.length()<37:
				disc(RAD+pos,7,Color("7894ae66"))
		draw_arc(RAD,46,0,TAU,40,Color("80919a"),1.6,true)
		draw_arc(RAD,26,0,TAU,35,Color("75869b66"),1.3,true)
		draw_colored_polygon([RAD,RAD+Vector2(-32,-31),RAD+Vector2(32,-31)],Color("7bcfda32"))
		for i in 12:
			var d := Vector2.UP.rotated(i*PI/6)
			draw_line(RAD+d*41,RAD+d*46,WHITE,1.5)
		draw_colored_polygon([RAD+Vector2(0,-8),RAD+Vector2(5,4),RAD+Vector2(0,2),RAD+Vector2(-5,4)],WHITE)
		for f in g.squad.active:
			if f.hp<=0: continue
			var p:Vector3 = g.hero.to_local(f.position)
			var pos := Vector2(p.x,p.z)*1.45
			if pos.length()<43 and (f.seen or f.memory>0 or f.ally): disc(RAD+pos,3.7,ICE if f.ally else FIRE)
		if not g.objective or Yard.feel.get("bare", false): return
		if g.key:
			for site in g.sites:
				if site.step>=4 or site==g.objective: continue
				if site.has("needs") and site.needs.step<4: continue
				var target:Vector3 = g.hero.to_local(site.pos)
				disc(RAD+(Vector2(target.x,target.z)*1.45).limit_length(44),3.5,WHITE)
		var dest:Vector3 = g.objective.pos+Vector3.UP*1.6
		var d:Vector3 = g.hero.to_local(dest)
		var bearing := Vector2(d.x,d.z)
		disc(RAD+(bearing*1.45).limit_length(44),4,GOLD)
		if bearing.length()<2.3: return
		var screen:Vector2 = g.cam.unproject_position(dest) if not g.cam.is_position_behind(dest) else Vector2(800 if d.x>=0 else -100,240)
		screen = screen.clamp(Vector2(34,146),Vector2(606,305))
		if screen.distance_to(C)<42: screen.y = 188
		diamond(screen,10,GOLD)
		txt("%dm"%roundi(bearing.length()),screen.x,screen.y+31,17,WHITE,true,1)

	func aim():
		for f in g.squad.active:
			if not f.seen or f.ally or f.hp<=0 or g.cam.is_position_behind(f.center()): continue
			var p:Vector2 = g.cam.unproject_position(f.position+Vector3.UP*(f.h+0.32))
			if f!=g.squad.boss:
				rect(p.x-17,p.y-5,34,6,BLACK)
				rect(p.x-16,p.y-4,32*f.hp/f.full,4,FIRE)
			if f.wind>0:
				var pos:Vector2 = g.cam.unproject_position(f.center()+Vector3.UP*f.h*0.18)
				var r:float = 12.0-8.0*f.wind/f.warm
				disc(pos,r*1.5,Color("ff350677"))
				disc(pos,r,Color("fff5be"))
				draw_line(pos-Vector2.RIGHT*r*3,pos+Vector2.RIGHT*r*3,WHITE,2)
				if f.kind=="sniper": draw_line(pos,C,Color("ff4623cc"),1.8)
		disc(C,3.8,BLACK)
		disc(C,2.1,FIRE if g.ads>0.6 else WHITE)
		for j in 4:
			var d := Vector2.UP.rotated(j*PI/2)
			if g.ads<0.6:
				var p:Vector2 = C+d*(6+g.kick*80+g.weapon*3)
				draw_line(p,p+d*7,BLACK,4)
				draw_line(p,p+d*7,WHITE,2)
			if g.marker>0:
				var x := d.rotated(PI/4)
				draw_line(C+x*9,C+x*18,GOLD,3)
