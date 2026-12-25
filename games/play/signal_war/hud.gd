extends Node2D
const INK := Color("121f35")
const SHADOW := Color("0b1421dc")
const WHITE := Color("fff6df")
const GOLD := Color("ffd551")
const MUTE := Color("b3c5cf")
const RED := Color("ff5345")
const MID := Vector2(320,240)
var g
var type: Font
var heavy: Font
var bare := false

func _ready():
	type = Lib.font("fonts/lilitaone-regular")
	heavy = Lib.font("fonts/anton-regular")
	bare = Yard.feel.get("bare",false)
	z_index = 5

func label(x: float,y: float,s: String,sz: int,c := WHITE,edge := 0,num := false,align := 0):
	var font := heavy if num else type
	if align!=1:
		x -= roundf(font.get_string_size(s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz).x*(1 if align<0 else 0.5))
	var p := Vector2(roundf(x),roundf(y))
	if edge>0:
		draw_string_outline(font,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,edge,INK)
	draw_string(font,p,s,HORIZONTAL_ALIGNMENT_LEFT,-1,sz,c)

func rect(x,y,w,h,tone):
	draw_rect(Rect2(x,y,w,h),tone)

func tab(x,y,w,h,tone,slant := 6.0):
	draw_colored_polygon(PackedVector2Array([Vector2(x+slant,y),Vector2(x+w+slant,y),Vector2(x+w,y+h),Vector2(x,y+h)]),tone)

func jewel(p: Vector2,r: float,c: Color):
	draw_colored_polygon(PackedVector2Array([p+Vector2.UP*r,p+Vector2.RIGHT*r,p+Vector2.DOWN*r,p+Vector2.LEFT*r]),c)

func board():
	for i in 2:
		var side := 1 if i==0 else -1
		var x := 17 if i==0 else 623
		var s: float = g.score[i]/g.limit
		var col: Color = g.colors[i]
		tab(x if not i else x-232,14,232,32,SHADOW,7*side)
		tab(x if not i else x-57,14,57,32,col,7*side)
		label(x+31*side,39,str(mini(roundi(g.score[i]),int(g.limit))),24,INK,0,true)
		var left := x+side*68
		rect(left,22,side*154,10,Color("3b495b"))
		if s>0.002:
			rect(left,22,side*154*minf(s,1),10,col)
		for j in range(1,5):
			rect(left+side*30.8*j,22,1.5,10,INK)
		for j in 5:
			var f = g.guards[i*5+j]
			tab(left+j*side*17,35,11*side,5,col if f.dead<=0 else Color("495265"),side*2)
		label(left+side*118,42,"LINK %02d" % ceili(g.linked[i]-g.clock) if g.linked[i]>g.clock else "LOW",12,col if g.linked[i]>g.clock else MUTE)
	for i in 3:
		var hot: bool = i==g.hot
		var m: Dictionary = g.masts[i]
		var p := Vector2(320+(i-1)*41,30)
		var c: Color = MUTE if m.team<0 else g.colors[m.team]
		jewel(p,24,INK)
		jewel(p,21,GOLD if hot else c)
		jewel(p,17,INK if m.team<0 else c)
		label(p.x,p.y+7,"!" if m.flags==3 else g.RADIO[i],19,WHITE if m.team<0 else INK)
	var status := "HOLD %s   x3    /    %ds" % [g.RADIO[g.hot],ceili(g.shift-g.clock)]
	if g.player.cell:
		status = "SEND CELL AT A RADIO"
	elif g.clock<5:
		status = "HOLD RADIOS   /   FIRST TO %d" % g.limit
	elif g.player.held>=0 and g.masts[g.player.held].flags==3:
		status = "CONTESTED   /   CLEAR "+g.RADIO[g.player.held]
	elif g.player.held>=0:
		status = "SENDING  %s    +%d/s    /    %ds" % [g.RADIO[g.player.held],4 if g.player.held==g.hot else 2,ceili(g.shift-g.clock)]
	var w := type.get_string_size(status,HORIZONTAL_ALIGNMENT_LEFT,-1,17).x
	tab(306-w/2,54,w+23,23,SHADOW)
	label(320,71,status,17,GOLD)

func beacon(at: Vector3,s: String,c: Color,main: bool):
	var cam: Camera3D = g.camera
	var d := at-cam.position
	var in_view := not cam.is_position_behind(at)
	var p := cam.unproject_position(at) if in_view else Vector2(1000 if d.dot(cam.basis.x)>0 else -50,192)
	var edge := p.x<30 or p.x>610 or p.y<102 or p.y>340
	if not main and (edge or abs(p.x-320)<30 and p.y<165):
		return
	p = p.clamp(Vector2(30,106),Vector2(610,340))
	if edge and (p.x<31 or p.x>609):
		var t := 1 if p.x>320 else -1
		draw_polyline(PackedVector2Array([p+Vector2(16*t,-6),p+Vector2(22*t,0),p+Vector2(16*t,6)]),INK,6,true)
		draw_polyline(PackedVector2Array([p+Vector2(16*t,-6),p+Vector2(22*t,0),p+Vector2(16*t,6)]),c,3,true)
	jewel(p,19 if main else 15,INK)
	jewel(p,15 if main else 12,c)
	label(p.x,p.y+6,s,16,INK)
	if main:
		label(p.x,p.y+32,"%dm" % roundi(d.length()),15,WHITE,5)

func tags():
	var cam: Camera3D = g.camera
	if not bare:
		for i in 3:
			var m: Dictionary = g.masts[i]
			var hot: bool = i==g.hot
			if g.player.position.distance_to(m.pos)>6.8:
				beacon(m.pos+Vector3.UP*7.8,g.RADIO[i],GOLD if hot else (g.colors[m.team] if m.team>=0 else WHITE),hot)
		if g.depot_run and not g.driving:
			beacon(g.car.position+Vector3.UP*3.0,"X",GOLD,true)
		elif not g.player.stock and not g.driving:
			var ammo: Node3D = g.pack(false)
			if ammo:
				beacon(ammo.position+Vector3.UP*0.88,"X",GOLD,true)
		elif g.drop_site>=0:
			beacon(g.drop.position+Vector3.UP*2,"+",Color("ffac34"),true)
	for i in range(1,10):
		var f = g.guards[i]
		var at: Vector3 = f.position+Vector3.UP*(0.65 if f.dead>0 else 2.36)
		var d := at.distance_to(cam.position)
		if d<1.95 or d>g.sight or cam.is_position_behind(at) or f.dead>0 and (f.team or g.job!=1):
			continue
		var p := cam.unproject_position(at)
		if p.x<12 or p.x>628 or p.y<84 or p.y>390 or g.ray(cam.position,at,1|8):
			continue
		var c: Color = g.colors[f.team]
		if f.dead>0:
			label(p.x,p.y,"+  REVIVE",15,Color("89ff8a"),4)
		elif f.cell:
			label(p.x,p.y,"CELL",15,GOLD,4)
		elif f.team:
			var w := clampf(270/d,22,43)
			rect(p.x-w/2-1,p.y-3,w+2,7,INK)
			rect(p.x-w/2,p.y-2,w*f.hp,5,c)
			if f.shield>g.clock:
				label(p.x,p.y-6,"SAFE",13,MUTE,3)
			elif f.target==0 and f.fire-g.clock<0.3:
				label(p.x,p.y-5,"!",19,RED,4)
		else:
			if d<16:
				label(p.x,p.y-6,f.call,15,WHITE,4)
			draw_polyline(PackedVector2Array([p+Vector2(-6,0),p+Vector2(0,5),p+Vector2(6,0)]),INK,6)
			draw_polyline(PackedVector2Array([p+Vector2(-6,0),p+Vector2(0,5),p+Vector2(6,0)]),c,3)

func instruments():
	var f = g.player
	var team: Color = g.colors[0]
	tab(13,417,163,48,SHADOW)
	tab(13,417,6,48,team)
	label(30,445,str(ceili(Yard.health*100)),24,WHITE,0,true,1)
	label(83,441,g.JOBS[g.job],18,team,0,false,1)
	rect(27,451,138,7,Color("33445b"))
	rect(27,451,138*Yard.health,7,team if f.hp>0.28 else RED)
	for j in [1,2,3]:
		rect(27+j*34.5,451,2,7,INK)
	tab(453,417,165,48,SHADOW)
	tab(612,417,6,48,team)
	label(605,445,str(f.rounds) if not g.driving else str(ceili(g.armor*100)),25,WHITE,0,true,-1)
	label(604,460,"/ "+str(f.stock) if not g.driving else "HULL",14,MUTE,0,false,-1)
	label(469,438,"CANNON" if g.driving else g.weapons[g.job][0].to_upper(),17,WHITE,0,false,1)
	label(468,457,"X  EXIT" if g.driving else ("RELOAD" if f.reload>0 else "ZR  FIRE"),14,GOLD if f.reload>0 else MUTE,0,false,1)
	var ready: bool = f.gear<=g.clock
	var gear: String = ["SENTRY","MEND","HOOK"][g.job]
	if not ready:
		gear += "  %ds" % ceili(f.gear-g.clock)
	if not g.driving:
		label(22,408,"Y   "+gear,17,GOLD if ready else MUTE,4,false,1)
	if g.clock<7 or f.position.distance_to(f.base)<6:
		label(320,458,"L  Kit    R  Rally    X  Reload",16,WHITE,4)
	elif not g.driving and g.linked[0]<=g.clock and f.dead<=0:
		label(320,458,"Boost link at any radio",16,GOLD,4)
	if g.expires>g.clock:
		var line: String = g.topic+"   "+g.report
		var w := type.get_string_size(line,HORIZONTAL_ALIGNMENT_LEFT,-1,16).x
		tab(14,360,w+25,25,SHADOW)
		tab(14,360,4,25,team)
		label(28,378,g.topic,16,team,0,false,1)
		label(28+w,378,g.report,16,WHITE,0,false,-1)
	if g.until>g.clock:
		label(320,338,g.message,19,GOLD,5)
	elif g.car_ready<g.clock and f.position.distance_to(g.car.position)<3.4 and not g.driving:
		label(320,338,"X   /   Board" if g.armor>0.9 else "HOLD X   /   Fix and drive",18,GOLD,5)
		rect(246,345,148,5,INK)
		rect(246,345,148*g.fixing/1.35,5,GOLD)
	elif not f.rounds and not f.stock:
		label(320,338,"OUT   /   Find gold ammo",18,RED,4)
	elif g.fog>0.45:
		label(320,338,"SQUALL   /   %dm sight" % int(g.sight),16,WHITE,4)

func _draw():
	tags()
	board()
	instruments()
	if g.alert>0:
		var v: Vector3 = g.hit_dir.rotated(Vector3.UP,-g.yaw)
		var a := atan2(v.z,v.x)
		draw_arc(MID,65,a-0.53,a+0.53,15,Color(1,0.14,0.04,g.alert*1.6),8,true)
		var c := Color(1,0.13,0.06,g.alert*0.94)
		draw_rect(Rect2(0,0,640,480),c,false,14)
	if g.player.dead>0 or Yard.ended:
		rect(0,0,640,480,Color(0.05,0.1,0.19,0.47))
		tab(114,175,396,120,SHADOW,16)
		var main := "OFF AIR"
		var sub := "Rejoin in %ds     L  Kit  /  %s" % [ceili(g.player.dead),g.JOBS[g.job]]
		if Yard.ended:
			main = "VALLEY WON" if Yard.ended==2 else "SIGNAL LOST"
			sub = "%d tags    /    %d cells    /    %d deaths" % [g.kills,g.sends,Yard.deaths]
		label(320,241,main,44,GOLD,0,true)
		label(320,274,sub,19)
		return
	var r: float = 9+g.recoil*5-g.zoom*4
	draw_circle(MID,3.5,INK)
	draw_circle(MID,2.0,WHITE)
	for i in 4:
		var v := Vector2.UP.rotated(PI/2*i)
		draw_line(MID+v*r,MID+v*(r+6),INK,4)
		draw_line(MID+v*r,MID+v*(r+6),WHITE,2)
		if g.hit_mark>0:
			v = v.rotated(PI/4)
			draw_line(MID+v*9,MID+v*18,RED if g.hit_kind=="OUT" else GOLD,3,true)
	if g.hit_mark>0:
		label(354,233,g.hit_kind,19,GOLD,4)
	if g.player.reload>0:
		draw_arc(MID,27,-PI/2,TAU*(1-g.player.reload/g.reload_time)-PI/2,26,GOLD,4)

