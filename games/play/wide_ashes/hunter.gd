extends CharacterBody3D

const FX := preload("res://kit/marks.gd")
const NAMES := ["Veyr, the Thorn","Ossa of the Reed","Orren, Last Bell","Briar hound","Ash monk","Hollow guard","Toll collector"]
const KNIGHT := "knight/knight_for_game_project_old_8551c2af"
const LOOK := ["werewolf/werewolf_stylized_animated_16cefdf8","rpg_characters/wizard",KNIGHT,"ultimate_animated_animals/wolf","rpg_characters/monk","rpg_characters/warrior",KNIGHT]
const HEIGHT := [3.35,3.1,3.65,1.1,1.8,1.9,2.35]
const MOVES := {
	"sweep":[1.05,3.65,210,0.21,"attack1"],
	"falling bell":[1.65,4.4,105,0.37,"heavy"],
	"leap":[1.32,3.6,360,0.26,"jump"],
	"seize":[0.88,3.4,86,0.33,"attack2"],
	"breath":[1.32,10.2,74,0.25,"cast"],
	"call":[1.3,0,360,0,"cast"],
	"reap":[0.86,4.2,360,0.23,"attack3"],
	"bite":[0.77,2.05,105,0.13,"attack1"],
	"cut":[0.98,2.55,130,0.17,"attack1"]
}
const PATTERNS := [
	[["leap","sweep","seize"],["call","seize","leap","reap","sweep"]],
	[["breath","sweep","falling bell"],["call","breath","reap","seize","breath"]],
	[["falling bell","sweep","leap"],["reap","leap","falling bell","sweep","reap"]]
]
var g
var id: int
var boss: bool
var title: String
var home: Vector3
var model: Node3D
var mode := "patrol"
var phase := 0
var guarding := false
var hp := 0.0
var full := 0.0
var timer := 0.0
var radius := 0.0
var alert := false
var strike := ""
var cycle := 0
var wind := 0.0
var aim := Vector3.ZERO
var landing := Vector3.ZERO
var marker: Node3D
var last_seen := Vector3.ZERO
var patience := 0.0
var bar: Node3D
var dealt := false
var offset := 0.0
var animator: AnimationPlayer
var summoned := false
var seen_phase := false
var hidden_ambush := false
var rest_tick := 0
var ward := 0.0
var recoil := Vector3.ZERO

func setup(game, pos:Vector3, kind:int):
	g = game
	id = kind
	boss = id<3
	title = NAMES[id]
	home = pos
	offset = pos.x*2.1+pos.z*0.9
	position = pos
	full = [21,30,41,2.5,4,5,10][id]*(0.88+Yard.hard*0.65)
	ward = [0.0,0.42,1.15,0.0,0.0,0.16,1.05][id]
	hp = full
	radius = [0.98,0.72,0.92,0.42,0.4,0.41,0.58][id]
	var col := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = radius
	cap.height = HEIGHT[id]
	col.shape = cap
	col.position.y = cap.height*0.5
	collision_layer = 4
	collision_mask = 1|2
	floor_snap_length = 0.6
	add_child(col)
	Yard.thing(self,title,{"hurts":true,"size":Vector3(radius*2,cap.height,radius*2)})
	rotation.y = atan2(pos.x,pos.z)
	if Lib.dark: return
	model = Lib.make(LOOK[id],HEIGHT[id])
	add_child(model)
	animator = Lib._player(model)
	animator.callback_mode_process = AnimationMixer.ANIMATION_CALLBACK_MODE_PROCESS_IDLE
	animator.active = false
	if not boss:
		bar = FX.bar(self,HEIGHT[id]+0.32,1.15)
		bar.hide()
	if id in [2,6]: g.hold(model,"rpg_characters/warrior_sword",HEIGHT[id]*0.79)
	_play("idle")

func _play(clip:String,speed:=1.0):
	if model: Lib.play(model,clip,0.10,speed)

func reset():
	if (boss or guarding) and hp<=0: return
	_clear()
	collision_layer = 4
	mode = "patrol"
	visible = true
	alert = false
	phase = 0
	hp = full
	cycle = 0
	timer = 0
	recoil = Vector3.ZERO
	velocity = Vector3.ZERO
	position = home
	if bar:
		bar.fill = 1
		bar.hide()
	if model:
		model.rotation = Vector3.ZERO
		FX.glow(model,Color.WHITE,0)
		_play("idle")

func _clear():
	if marker:
		marker.queue_free()
		marker = null

func stun(t:float):
	_clear()
	mode = "stun"
	timer = t
	_play("hit")

func _wake():
	if not alert:
		Yard.did("chased")
		alert = true
		mode = "hunt"
		if bar: bar.show()
	last_seen = g.hero.position
	patience = 4.2

func hurt(power:float, strong:bool, back:bool):
	if hp<=0: return
	_wake()
	if boss and not g.kindled[id]:
		FX.wave(g,position,3,0.35,Color("60eedd"))
		g.say("Bound   /   burn a coal at the local fire")
		return
	var defence := 0.0 if back or mode=="stun" else ward
	if defence>=power:
		FX.burst(g,position+Vector3.UP,"sparks")
		g.say("Armoured   /   build Force or strike heavier")
		return
	var lost := power-defence
	hp -= lost
	if bar: bar.fill = maxf(0,hp/full)
	FX.flash(model)
	FX.burst(g,position+Vector3.UP*HEIGHT[id]*0.5,"sparks",1.3)
	Yard.did("hit")
	if not boss:
		recoil = (position-g.hero.position).normalized()*(5 if strong else 2)
		if strong or mode!="wind": stun(0.34)
	if hp<=0:
		_clear()
		collision_layer = 0
		timer = 1.8
		hp = 0
		mode = "dead"
		alert = false
		if bar: bar.hide()
		_play("die")
		g.felled(self)
	elif boss and phase==0 and hp<=full*0.5:
		phase = 1
		cycle = 0
		stun(0.72)
		FX.wave(g,position,7,0.85,Color("ff6635"))
		Yard.did("boss phase")
		if not seen_phase:
			Yard.gain(0.06,title+" roused")
			seen_phase = true

func _windup(delta:Vector3):
	var list: Array = PATTERNS[id][phase] if boss else (["bite"] if id==3 else (["cut","falling bell"] if id==6 else ["cut"]))
	strike = list[cycle%list.size()]
	if delta.length()>MOVES[strike][1]*0.83 and strike not in ["call","leap"]:
		if boss and delta.length()<10 and id!=1 and delta.length()>5 and cycle%2==0:
			strike = "leap"
		else: return
	if strike=="leap" and delta.length()>10: return
	cycle+=1
	mode = "wind"
	var m: Array = MOVES[strike]
	wind = m[0]*(1.12-0.39*Yard.hard-0.08*phase)
	timer = wind
	aim = g.flat(delta).normalized()
	rotation.y = atan2(-aim.x,-aim.z)
	landing = position
	dealt = false
	if strike=="leap": landing = g.land.on(g.hero.position)
	var col := Color("ff3d31") if unblockable() else Color("ffb041")
	marker = FX.ground(g,"circle" if m[2]==360 else "cone",landing,rotation.y,maxf(1.4,m[1]),m[2],col)
	_play("guard_idle" if strike!="call" else "cast")
	if model: FX.glow(model,col,0.35)

func unblockable() -> bool:
	return strike in ["seize","falling bell","leap"]

func _release():
	if strike!="breath": _clear()
	if model: FX.glow(model,Color.WHITE,0)
	var m: Array = MOVES[strike]
	_play(m[4],1.35)
	if strike in ["falling bell","reap"]: g.jostle(position,m[1])
	if boss:
		g._sound("blow",-3,0.69)
		if g.display and strike in ["sweep","falling bell","reap"]:
			g.display.slash(self,m[1],true,phase==1)
	mode = "rest"
	timer = (1.26-0.55*Yard.hard-0.19*phase) if boss else 1.04
	match strike:
		"call": g.summon(self)
		"leap":
			velocity = (landing-position)/0.50
			velocity.y += 6.2
			mode = "leaping"
			timer = 0.50
		"breath":
			timer = 0.95
			mode = "breathe"
		_:
			_impact()
			if m[2]==360: FX.wave(g,position,m[1],0.34)

func _impact():
	var m: Array = MOVES[strike]
	var diff: Vector3 = g.hero.position-position
	if dealt or absf(diff.y)>2.4 or g.flat(diff).length()>m[1]: return
	if aim.dot(g.flat(diff).normalized())<cos(deg_to_rad(m[2]*0.5)): return
	if not g.clear(position,g.hero.position): return
	dealt = true
	g.damage(m[3]*(0.62+Yard.hard*0.93)*(1.0+phase*0.12),self)

func advance(dt:float):
	if mode=="dead":
		if timer>0:
			timer -= dt
			if model and id==0: model.rotation.x = minf(1.5,(1.8-timer)*2.8)
			if timer<=0: hide()
		return
	var diff: Vector3 = g.hero.position-position
	var dist := diff.length()
	if animator and animator.active!=(dist<26): animator.active = dist<26
	if dist>34 and not alert:
		rest_tick = (rest_tick+1)%12
		if rest_tick==0 and not boss and not hidden_ambush and not guarding:
			position = g.land.on(home+Vector3(cos(offset),0,sin(offset))*sin(g.clock*0.56+offset)*2.6)
		return
	var walk := Vector3.ZERO
	timer -= dt
	if not alert:
		var front: bool = -basis.z.dot(diff.normalized())>0.05
		var ear := 1.1 if g.sneak else (9.0 if g.riding else 5.5)
		var sight := 14.0 if boss else (9.0+Yard.hard*4)
		if dist<sight and (front or dist<ear or boss) and g.clear(position,g.hero.position):
			_wake()
		elif not boss and not hidden_ambush and not guarding:
			var seek := home+Vector3(cos(offset),0,sin(offset))*sin(g.clock*0.56+offset)*2.6
			walk = g.flat(seek-position).limit_length(1.65)
	if alert and mode=="hunt":
		if dist<18 and g.clear(position,g.hero.position):
			last_seen = g.hero.position
			patience = 4.2
			_windup(diff)
		else: patience -= dt
		if patience<=0 or home.distance_to(position)>23:
			mode = "return"
			alert = false
			Yard.did("shake off")
		elif mode=="hunt":
			walk = g.flat(last_seen-position).normalized()*(3.1+Yard.hard*1.4+phase*0.9+(1 if id==3 else 0))
	if mode=="return":
		walk = g.flat(home-position).limit_length(4)
		if walk.length()<0.6: mode = "patrol"
	if mode=="wind":
		if marker:
			marker.fill = 1.0-timer/wind
			if strike!="leap" and timer<0.36: _play(MOVES[strike][4],1.35)
		if timer<=0: _release()
	elif mode=="leaping" and timer<=0:
		g.jostle(position,3.6)
		_impact()
		FX.wave(g,position,3.6,0.33)
		mode = "rest"
		timer = 1.15-Yard.hard*0.42
	elif mode=="breathe":
		_impact()
		if model and int(timer*60)%4==0:
			FX.burst(g,position+Vector3.UP+aim*(1.0+8*(1.0-timer)),"magic",2.0,Color("83ffb0"))
		if timer<=0:
			_clear()
			mode = "rest"
			timer = 0.7
	elif mode in ["stun","rest"] and timer<=0: mode = "hunt"
	if mode in ["hunt","patrol","return"]:
		if walk.length()>0.18:
			rotation.y = rotate_toward(rotation.y,atan2(-walk.x,-walk.z),dt*6)
			_play("run" if alert else "walk")
		else: _play("idle")
	if mode!="leaping":
		velocity.x = walk.x+recoil.x
		velocity.z = walk.z+recoil.z
	recoil = recoil.move_toward(Vector3.ZERO,dt*15)
	if is_on_floor() and velocity.is_zero_approx() and mode!="leaping": return
	velocity.y -= dt*24
	move_and_slide()
	if position.y< -17: reset()

