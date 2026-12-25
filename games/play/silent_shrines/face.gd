extends Node2D

const PAPER=Color("fff4d6")
const GOLD=Color("ffd074")
const INK=Color("0d202bee")
const EDGES=Color("d2ad65")
const COLORS=[Color("74ffde"),Color("ffd067"),Color("9ee9ff"),Color("fff4ce")]
const NAMES=["X","ZR","Y","B"]
const U=Vector3.UP
const R=Vector2.RIGHT
const V=Vector2.DOWN
var g
var title
var letters


func setup(game):
	g=game
	title=Lib.font("fonts/cinzel-variable")
	letters=Lib.font("fonts/lato-regular")
	z_index=22
	var shadows=ColorRect.new()
	shadows.size=Vector2(640,480)
	shadows.show_behind_parent=true
	shadows.mouse_filter=Control.MOUSE_FILTER_IGNORE
	var mat=ShaderMaterial.new()
	mat.shader=Shader.new()
	mat.shader.code="""shader_type canvas_item;
	void fragment(){
		vec2 p=abs(UV-.5)*2.;
		float frame=smoothstep(.74,1.,p.y)*.26+pow(p.x,3.)*.09;
		COLOR=vec4(.02,.08,.11,frame);
	}"""
	shadows.material=mat
	add_child(shadows)

func _process(dt):
	queue_redraw()

func text(t:String,p:Vector2,size:int,color:=PAPER,center:=false,head:=false):
	var font=title if head else letters
	if center:p.x-=font.get_string_size(t,HORIZONTAL_ALIGNMENT_LEFT,-1,size).x/2
	p=p.round()
	draw_string_outline(font,p,t,HORIZONTAL_ALIGNMENT_LEFT,-1,size,4,Color("081620c0"))
	draw_string(font,p,t,HORIZONTAL_ALIGNMENT_LEFT,-1,size,color)

func fill(p,r,color):
	draw_colored_polygon(PackedVector2Array([p-V*r,p+R*r,p+V*r,p-R*r]),color)

func ring(p,r,color,w:=1.5):
	draw_arc(p,r,0,TAU,40,color,w,true)

func line(a,b,c,w:=1.5):
	draw_line(a,b,c,w,true)

func glyph(p,i):
	var c=COLORS[i]
	if i==0:
		draw_arc(p-R*3,6,-0.48*PI,PI*0.48,16,c,3,true)
		for s in [-1,1]:
			line(p-R*3+s*V*6,p-R*8+s*V*6,c,3)
			fill(p+R*8,2.6,c)
	elif i==1:
		ring(p,7,c,2.3)
		line(p,p-V*5,c,2)
		line(p,p+R*4,c,2)
		line(p-V*10-R*3,p-V*10+R*3,c,2)
	elif i==2:
		for j in 3:
			var d=V.rotated(j*PI/3)
			line(p-d*9,p+d*9,c,2.5)
		fill(p,4.5,c)
	else:
		for j in 3:
			var o=p+(j-1)*V*5
			line(o-R*8,o+R*(6-j*2),c,2.4)
			ring(o+R*(6-j*2)-V,1.3,c)

func compass():
	if Yard.feel.get("bare",false):return
	if g.visit and not g.visit.taken or g.keep.awake:return
	var points=[]
	if g.seals==4:
		points.append([g.gate,GOLD])
	else:
		for c in g.courts:
			if not c.taken and (c==g.next and g.flat(g.body.position,c.entry)<40 or g.marked or g.climb or g.body.position.y>=g.tower.y+11):
				points.append([c.entry,g.art.TONES[c.index]])
	for q in points:
		var v=q[0]-g.body.position
		var theta=wrapf(g.yaw-atan2(-v.x,-v.z),-PI,PI)
		var pos=Vector2(320+clampf(theta*138,-280,280),93)
		if absf(theta)>2.02:pos.y+=48
		fill(pos,9,INK)
		fill(pos,7,q[1])
		fill(pos,3,INK)
		if absf(theta)>1.0:
			var x=R*signf(theta)
			line(pos+x*12-V*4,pos+x*16,q[1],2)
			line(pos+x*12+V*4,pos+x*16,q[1],2)
		else:text("%d m"%int(v.length()),pos+V*23,15,PAPER,true)

func banner(t):
	if t.is_empty():return
	var p=Vector2(320,132)
	var wid=title.get_string_size(t,HORIZONTAL_ALIGNMENT_CENTER,-1,25).x+36
	text(t,p,25,PAPER,true,true)
	for s in [-1,1]:
		var x=R*s
		fill(p+x*wid*0.5-V*9,4,GOLD)
		line(p+x*(wid*0.5+8)-V*9,p+x*(wid*0.5+43)-V*9,GOLD)

func _draw():
	if not g:return
	if g.keep.hp==0:
		var t=smoothstep(0.2,1.45,g.keep.won)
		draw_rect(Rect2(0,0,640,42*t),INK)
		draw_rect(Rect2(0,480-42*t,640,42*t),INK)
		if t>0.9:
			text("The morning returns",Vector2(320,402),31,PAPER,true,true)
			for i in 4:
				fill(Vector2(263+38*i,458),10,GOLD)
				fill(Vector2(263+38*i,458),7,g.art.TONES[i])
		return
	var p=Vector2(37,35)
	line(p,p+R*128,INK,15)
	line(p,p+R*129,EDGES,11)
	line(p,p+R*128,INK,9)
	line(p,p+R*128*Yard.health,Color("f55542") if Yard.health>0.25 else Color("ff301d"),7)
	for i in 4:line(p+R*(32*i)-V*4,p+R*(32*i)+V*4,INK)
	fill(p,23,INK)
	fill(p,21,EDGES)
	fill(p,18,INK)
	ring(p,9,Color("f47455"),2)
	fill(p,5,GOLD)
	p=Vector2(456,33)
	if g.keep.awake:
		text("Iru",p-R*21+V*6,22,GOLD,true,true)
		for j in 4:
			fill(p+R*(j*36+35),15,INK)
			fill(p+R*(j*36+35),11,Color("f47357") if j<g.keep.hp else Color("5d675d"))
	else:
		text("Lake gate" if g.seals==4 else "Sun seals",p+V*6,19,PAPER,true,true)
		for j in 4:
			var o=p+R*(68+26*j)
			fill(o,14,INK)
			fill(o,11,EDGES)
			fill(o,9,g.art.TONES[j] if g.courts[j].taken else INK)
			if not g.courts[j].taken:fill(o,3,g.art.TONES[j])
	for j in 4:
		p=Vector2(38+47*j,427)
		var lit=[g.hand.held!=null,g.hand.still!=null or g.keep.freeze>0,g.wet or g.hand.life>0,g.hand.last_blow>0][j]
		fill(p,23,INK)
		fill(p,21,COLORS[j] if lit else EDGES)
		fill(p,19,Color("225158") if lit else INK)
		glyph(p,j)
		if j==1 and g.hand.cooldown>0:draw_arc(p,17,0,TAU*g.hand.cooldown/(3.6+g.hard),28,GOLD,2,true)
		text(NAMES[j],p+V*35,16,PAPER,true)
	compass()
	var q=Vector2(487,448)
	if g.visit and not g.visit.taken:
		var c=g.visit
		text(c.title,q,18,PAPER,true,true)
		var amount=0.
		if c.solved:amount=1
		elif c.kind in [4,5]:amount=clampf(c.level/(4.8+g.hard*2 if c.kind==4 else 6.6),0,1)
		elif c.kind==6:amount=c.timer/0.28
		elif c.kind==3:amount=g.hand.stored.length()/33
		elif c.kind==1:amount=clampf(-c.hinge*10,0,1)
		var tint=g.art.TONES[c.index]
		line(q-R*84+V*10,q+R*84+V*10,INK,5)
		line(q-R*84+V*10,q+R*(amount*168-84)+V*10,tint,2)
		fill(q+R*90+V*10,5,tint)
		if c.frozen>0:draw_arc(q-V*36,12,0,TAU*c.frozen/3.4,32,GOLD,3,true)
	elif g.flat(g.tower,g.body.position)<4:
		text("X   Mark all" if g.body.position.y>13.9 else "A   Climb",q,19,PAPER,true)
	elif g.hand.held:text("B   Cast     X   Drop",q,18,PAPER,true)
	elif g.keep.awake and g.keep.freeze>0:text("Still   %.1f"%g.keep.freeze,q,18,GOLD,true)
	elif not g.keep.awake:
		if g.seals==0 and not g.marked and g.clock>4.0 and g.flat(g.body.position,g.tower)<18:
			text("Scout from the tower",q,19,PAPER,true)
		else:text("Return to the lake" if g.seals==4 else "Open the lake gate",q,19,PAPER,true)
	if g.dead>0:
		draw_rect(Rect2(0,0,640,480),Color(0.09,0.06,0.09,0.53))
	elif g.hurt>0.85 and g.hurt<1.2:
		draw_rect(Rect2(0,0,640,480),Color(1,0,0,0.18))
	if g.note_time>0:banner(g.message)
