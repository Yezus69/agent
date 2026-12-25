extends RefCounted

const M=preload("res://kit/items_make.gd")
const U=Vector3.UP
const X=Vector3.RIGHT
const NAMES:=["Hare on a spring","A lucky eight","Ruby rampart","Beat the tide","Red-eye express","Crosswind","Candied cherries"]
const HINTS:=["Beat the hare through eight red buttons","Collect eight pips • Jump the tumblers","Collect eight rubies • Vault the thorns","Get all eight before the tide","Chase eight buttons around the railway","Find eight buttons in the blizzard","Eight cherries • Avoid the prickles"]
var actor:Node3D
var path:=[]
var spans:=[]
var obstacles:=[]
var total:=0.0
var time:=0.0
var run:=0.0
var speed:=0.0
var w
var g
var k:int
var retries:=0
var awake:=false

func make(world):
	w=world
	g=w.game
	k=w.kind
	path.append(U)
	for t in w.studs:
		var u:Vector3=path.back()
		var v:Vector3=t.position.normalized()
		path.append(v)
		var span:float=u.angle_to(v)*w.radius
		spans.append(span)
		total+=span
		var i:int=spans.size()
		if (i%2==0 or Yard.hard>.66 and i>2) and k!=0:
			var p:=Node3D.new()
			w.planet.add_child(p)
			var y:=u.slerp(v,.50)
			var x:=u.cross(v).normalized()
			p.position=y*w.radius
			p.basis=Basis(x,y,x.cross(y))
			var danger:=Node3D.new()
			p.add_child(danger)
			Yard.thing(danger,"spiked roller",{"hurts":true,"size":Vector3(3.5,1,1)})
			obstacles.append(danger)
			if not Lib.dark:
				var m:=M.new()
				m.color=g.art.INK
				m.tube("metal",-1.42*X,1.42*X,.32,9)
				for j in 6:
					var pos:=X*(-1.25+j*.50)
					m.color=g.art.RED
					m.tube("paint",pos-X*.16,pos+X*.16,.37,9)
					m.color=g.art.CREAM
					for l in 4:
						var dir:=U.rotated(X,l*PI/2)
						m.tube("paint",pos+dir*.29,pos+dir*.72,.16,6,.01)
				m.color=g.art.GOLD
				for j in [-1,1]:m.ball("gold",X*1.47*j,.31)
				var roller:=m.node()
				roller.add_to_group("keep_opaque")
				danger.add_child(roller)
	if k==0 or k==3:
		actor=g.marker(w.planet,U*w.radius,"wind-up hare" if k==0 else "tide bell",Vector3.ONE*1.55,false)
		if not Lib.dark:
			if k==0:
				var bunny:Node3D=g.art.model(actor,"sushirestaurantkit/rabbit_cyan_hair",Vector3.ZERO,1.45)
				Lib.play(bunny,"run",.1,1.22)
				g.art.winder(actor)
			else:
				g.art.model(actor,"toy_boat/coast_guard_boat",Vector3.ZERO,1.75)
				var m:=M.new()
				m.color=Color("39a6ec")
				m.ball("glass",U*.19,2.3,.4)
				actor.add_child(m.node())
	_reset()

func _reset():
	run=2.1 if k==0 else -1.7
	speed=(3.52+2.12*Yard.hard)*(1.0 if k==0 else .88)
	awake=false

func step(d:float):
	var hero=g.hero
	if not awake and hero.velocity.length()>1.1:awake=true
	time+=d
	if actor:
		if awake:run+=d*speed
		var ahead:=maxf(0,run)
		var i:=0
		while i<spans.size()-1 and ahead>spans[i]:
			ahead-=spans[i]
			i+=1
		var y:Vector3=path[i].slerp(path[i+1],clampf(ahead/spans[i],0,1))
		var x:Vector3=path[i].cross(path[i+1]).normalized()
		actor.position=(y+x*.115).normalized()*w.radius
		actor.basis=Basis(x,y,x.cross(y))
		if run>=total:
			Yard.did("race")
			retries+=1
			g.notice("Too late! Race again")
			w.order=0
			for t in w.studs:
				if not t.visible:
					t.show()
					Yard.thing(t,"ruby button",{"good":true,"size":Vector3.ONE*1.1})
			w.planet.basis=Basis.IDENTITY
			g.place(w.globe.global_position)
			_reset()
			return
	if k==5:
		hero.velocity.x+=sin(time*1.8)*d*(3+5*Yard.hard)
		if int(time/d)%120==0 and absf(sin(time*1.8))>.5:Yard.did("wind")
	for i in obstacles.size():
		var t:Node3D=obstacles[i]
		var move:=sin(g.clock*(1.55+Yard.hard)+i*4)
		t.position=X*move*(2.35 if k in [1,3,6] else 1.65)+U*.42
		t.rotation.x=-g.clock*4
		var rel:Vector3=t.global_basis.transposed()*(hero.position-t.global_position)
		if absf(rel.x)<1.8 and Vector2(rel.y,rel.z).length()<.85 and hero.position.y-w.globe.global_position.y<1.01:
			hero.take_hit(.105+.10*Yard.hard,t,"spiked roller",3.4)
	for i in w.studs.size():
		var t:Node3D=w.studs[i]
		if k==4:
			var u:Vector3=path[i+1]
			var v:=u.cross(path[i]).normalized()
			t.position=(u+v*.14*sin(time*1.7+i)).normalized()*w.radius
		if t.visible and g.close(t.global_position,1.35,2.9):
			g.remove(t)
			w.order+=1
			Yard.did("take")
			if retries==0:Yard.treat("ruby button")
	if w.order==w.studs.size():
		if actor:
			Yard.did("race")
			Yard.did("in time")
		w.win(0,NAMES[k])
		w.order=0
		w.land_on_board()

func guide():
	g.title=NAMES[k]
	g.tip=HINTS[k]
	g.count="%d / 8" % w.order
	if actor:g.count+="   %d s" % ceili((total-run)/speed)
