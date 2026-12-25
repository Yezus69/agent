extends "res://yard/game.gd"

const Runner := preload("res://play/last_one/runner.gd")
const Island := preload("res://play/last_one/island.gd")
const Marks := preload("res://kit/marks.gd")
const U := Vector3.UP
const NAMES := ["Kite","Thistle","Cinder","Mallow","Bracken","Sparrow","Gale","Mica","Clove","Flint","Oriel","Ash","Pike","Aster","Tallow","Quill","Vesper","Drift","Copper","Bramble","Ember","Sedge","Finch","Gull"]
const WEAPONS := ["Fists","Spear","Hammer","Bow","Crossbow","Pistol","Scattergun","Carbine"]
const AMMO := [0,0,0,28,22,36,20,64]
const POWER := [17,41,59,43,58,30,61,32]
const REACH := [2.0,3.55,2.65,50.0,62.0,41.0,18.0,70.0]
const DELAY := [0.43,0.56,0.83,0.72,1.1,0.38,0.89,0.25]
const RINGS := [189.0,128.0,87.0,57.0,33.0,15.0,2.0]
var island: Island
var me: Runner
var cam := Camera3D.new()
var fighters: Array[Runner] = []
var loot: Array[Node3D] = []
var bolts := []
var ai
var hud
var elapsed := 0.0
var ticks := 0
var alive := 0
var centers := PackedVector3Array()
var phase := 0
var period := 64.0
var radius := 189.0
var center := Vector3.ZERO
var next := Vector3.ZERO
var closing := false
var remains := 0.0
var storm_tick := 0.0
var yaw := 0.0
var pitch := -0.55
var aim := false
var spring := 8.0
var recoil := 0.0
var damage_at := -1.0
var damage_dir := Vector3.ZERO
var hit_until := 0.0
var hit_text := ""
var notice := ""
var notice_until := 0.0
var logbook := []
var seal := false
var studied := false
var stamp_at := 0.0
var fitted := false
var just_dove := false
var skidding := false
var fresh := true
var was_hunted := false
var pushed := false
var geared := false
var last_pick := -1.0
var current_loot: Node3D
var current_door := {}
var scout := Vector3.ZERO
var route_id := 0
var roam_until := 0.0
var desired: Node3D
var goal := Vector3.ZERO
var objective := ""
var trail := Vector3.ZERO
var trail_name := ""
var watch := -1
var scenery
var sound

func about() -> Dictionary:
	return {
		"title":"Last One · Kestrel Shoals",
		"manual":"Be the last survivor on the island. Steer your wing with the left stick. Look and aim with the right. Open gold chests and collect packs from defeated rivals. Weapons come with ammunition, blue shields absorb hits, and bandages heal you. Carry two weapons. Taking another swaps out the one in hand. Read the lock at the gold mast, fetch its matching brass seal from a chest, then come back to fit it. Turn the key after ring two for a carbine and fresh armor. Shove dropped cargo for cover. Listen for shots and footsteps. Crouch in tall grass to hide. Shoot from cover, aim high with a bow and lead runners. A headshot hurts more. The white ring is the next safe ground. Purple storm strips health even through armor. One life.",
		"buttons":{"zr":"Attack or keep firing","x":"Loot or slide door","y":"Swap weapons","b":"Bandage","a":"Jump","zl":"Sight down weapon","l":"Crouch and creep","r":"Sprint or dive"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":8
	}

func build(r: RandomNumberGenerator):
	island = Island.new()
	add_child(island)
	island.build(self,r)
	scenery = island.scenery
	ai = preload("res://play/last_one/rivals.gd").new()
	ai.g = self
	period = 78.0-3*Yard.hard
	centers.append(Vector3.ZERO)
	var m := island.mast*Vector3(1,0,1)
	centers.append(m*0.6)
	centers.append(m+island.polar(r.randf()*TAU,15))
	centers.append(m+island.polar(r.randf()*TAU,11))
	for i in range(3,6):
		var c := centers[-1]+island.polar(r.randf()*TAU,(RINGS[i]-RINGS[i+1])*r.randf_range(0.55,0.92))
		while island.grid.is_point_solid(island.cell(c)):
			c = centers[-1]+island.polar(r.randf()*TAU,r.randf_range(1,RINGS[i]-RINGS[i+1]))
		centers.append(c)
	next = centers[1]
	alive = 17+roundi(6*Yard.hard)
	for i in alive:
		var f := Runner.new()
		f.nick = NAMES[i]
		f.number = i
		f.skill = clampf(0.06+Yard.hard*0.5+r.randf_range(-0.08,0.53),0.05,1.0)
		f.daring = r.randf()
		f.collision_layer = 2 if i == 0 else 4
		f.collision_mask = 1
		f.floor_snap_length = 0.55
		f.floor_max_angle = 0.97
		var shape := CapsuleShape3D.new()
		shape.radius = 0.35
		shape.height = 1.7
		var col := CollisionShape3D.new()
		col.shape = shape
		col.position.y = 0.85
		f.add_child(col)
		add_child(f)
		fighters.append(f)
		if i == 0:
			me = f
			Yard.me = me
			Yard.tall = 1.7
			var to_center := (-island.start).normalized()
			yaw = atan2(-to_center.x,-to_center.z)
			me.position = island.start-to_center*20+U*43
			me.velocity = to_center*4.8
		else:
			var p := island.polar(i*2.39996, sqrt(0.12+0.88*float(i)/alive)*144)
			if i%4 == 1:
				f.daring = 0.15
				p = p.normalized()*138.0
			if p.distance_to(island.start)<44:
				p = -p
			f.dest = p.round()
			f.position = f.dest+island.polar(r.randf()*TAU,27)+U*r.randf_range(38,57)
			f.face = atan2(f.position.x-f.dest.x,f.position.z-f.dest.z)
			Yard.thing(f,"rival "+f.nick,{"hurts":true,"size":Vector3(0.8,1.75,0.8)})
		if scenery:
			scenery.dress(f)
	add_child(cam)
	cam.near = 0.065
	cam.far = 630
	cam.current = true
	camera(0)
	if not Lib.dark:
		sound = preload("res://play/last_one/sounds.gd").new()
		add_child(sound)
		hud = preload("res://play/last_one/hud.gd").new()
		hud.g = self
		add_child(hud)
	decide()

func cache(p: Vector3,tier: int,w := -1,ammo := -1,shield := -1.0,meds := -1) -> Node3D:
	var n := Node3D.new()
	n.position = p
	add_child(n)
	if w < 0:
		var choices = [[1,2,3,5,6],[3,4,5,5,6,7],[7]][tier]
		w = choices[island.r.randi()%choices.size()]
	n.set_meta("gear",[w,AMMO[w] if ammo < 0 else ammo,[16,40,85][tier] if shield < 0 else shield,[0,1,2][tier] if meds < 0 else meds,tier])
	loot.append(n)
	Yard.thing(n,["supplies","chest","mast cache","fallen pack"][tier],{"good":true,"use":true,"size":Vector3(1,0.85,0.9)})
	if scenery:
		scenery.treasure(n)
	return n

func _physics_process(dt: float):
	if Yard.ended:
		return
	elapsed += dt
	ticks += 1
	storm()
	if Yard.ended:
		return
	player(dt)
	ai.step()
	if bolts:
		arrows(dt)
	if ticks%6 == 0:
		decide()
	if scenery:
		if ticks%6 == 0:
			sound.footsteps(self)
		scenery.frame(dt)
		hud.queue_redraw()

func storm():
	var stage := mini(5,int(elapsed/period))
	if stage != phase:
		phase = stage
		if phase == 2:
			message("MAST CACHE  /  UNLOCKED")
	var t := elapsed/period-phase
	var k := clampf((t-0.46)/0.54,0,1)
	closing = k > 0
	remains = maxf(0,period*((1.0 if closing else 0.46)-t))
	next = centers[phase+1]
	center = centers[phase].lerp(next,k)
	radius = lerpf(RINGS[phase],RINGS[phase+1],k)
	if elapsed >= storm_tick:
		storm_tick = elapsed+0.5
		for f in fighters:
			if f.hp > 0 and not f.gliding and (flat(f.position-center).length()>radius or t>1.0):
				harm(f,null,(2.5+phase*1.1+Yard.hard*2.0) if t<=1 else 12.0,false)
				if Yard.ended:
					return

func flat(v: Vector3) -> Vector3:
	return Vector3(v.x,0,v.z)

func ray(p: Vector3,q: Vector3) -> Dictionary:
	if p.distance_squared_to(q)<0.00001:
		return {}
	return get_world_3d().direct_space_state.intersect_ray(PhysicsRayQueryParameters3D.create(p,q,1))

func seen(a: Runner,b: Runner) -> bool:
	return not b.gliding and b.hp>0 and (not b.hidden_in_grass or a.position.distance_squared_to(b.position)<36 or elapsed-b.reported<2) and ray(a.eye(),b.eye()).is_empty()

func update_grass(f: Runner):
	f.hidden_in_grass = false
	if f.low:
		for p in island.grass:
			if f.position.distance_squared_to(p)<6.25:
				f.hidden_in_grass = true
				return

func camera(dt: float):
	var view := Basis.from_euler(Vector3(pitch+recoil,yaw,0))
	var shoulder := (0.85 if aim else 0.64)
	var origin := me.position+U*(1.32 if me.low else 1.8)
	var dist := 2.05 if aim else 3.8
	if me.gliding:
		origin.y += 0.5
		dist = 8.2
		shoulder = 1.65
	var boom := view.z*dist+view.x*shoulder
	var hit := ray(origin,origin+boom)
	var length := maxf(0.12,origin.distance_to(hit.position)-0.21) if hit else boom.length()
	spring = minf(spring+dt*9,length)
	cam.transform = Transform3D(view,origin+boom.normalized()*spring)
	cam.fov = lerpf(cam.fov,46 if aim else (68 if me.gliding else 61),0.22)
	recoil = move_toward(recoil,0,dt*0.2)

func player(dt: float):
	var look := Input.get_vector("look_left","look_right","look_up","look_down")
	var move := Input.get_vector("left","right","forward","back")
	aim = Input.is_action_pressed("zl") and not me.gliding
	yaw -= look.x*dt*(2.1 if aim else 3.95)
	pitch = clampf(pitch-look.y*dt*(1.6 if aim else 2.9),-1.15 if me.gliding or aim else -0.68,0.82)
	var v := Vector3(move.x,0,move.y).rotated(U,yaw)
	var running := Input.is_action_pressed("r")
	me.low = Input.is_action_pressed("l") and not me.gliding
	if me.gliding:
		if running and not just_dove:
			just_dove = true
			Yard.did("dive")
		var dir := v*9.8
		if v.is_zero_approx():
			dir = Vector3.FORWARD.rotated(U,yaw)*2.18
		me.velocity = me.velocity.move_toward(dir-U*(9 if running else 5),19*dt)
	else:
		var speed := 2.0 if me.low else (3.0 if aim else (8.4 if running else 5.7))
		if me.position.y<0.05 or me.healing>0:
			speed *= 0.53
		var y := me.velocity.y
		var sliding := me.is_on_floor() and flat(me.velocity).dot(v)<-4.65
		if sliding and not skidding:
			Yard.did("skid")
			Marks.burst(self,me.position,"dust",0.57)
		skidding = sliding
		me.velocity = flat(me.velocity).move_toward(v*speed,dt*((19 if sliding else 30) if me.is_on_floor() else 11))
		me.velocity.y = 7.9 if Input.is_action_just_pressed("a") and me.is_on_floor() else y-22*dt
	me.move_and_slide()
	if me.position.y < -8:
		Yard.hurt(1.0,"lost at sea")
		Yard.died("lost at sea")
		Yard.over(false)
		return
	for j in me.get_slide_collision_count():
		var collision := me.get_slide_collision(j)
		var body := collision.get_collider() as RigidBody3D
		if body and absf(collision.get_normal().y)<0.35 and v.length_squared()>0.15:
			body.apply_central_impulse(-flat(collision.get_normal())*1.35)
			if not pushed:
				Yard.did("push")
				pushed = true
	if me.gliding and me.is_on_floor():
		Yard.did("glide")
		me.gliding = false
		pitch = -0.19
		me.act("land",elapsed+0.27)
		Marks.burst(self,me.position,"dust")
	if flat(me.position).length()>179:
		me.position = flat(me.position).normalized()*179+U*me.position.y
	var face := yaw
	if not aim and not Input.is_action_pressed("zr") and v.length_squared()>0.01:
		face = atan2(-v.x,-v.z)
	me.face = lerp_angle(me.face,face,0.29)
	me.rotation.y = me.face
	camera(dt)
	if me.gliding:
		return
	if ticks%6==1:
		var hid := me.hidden_in_grass
		update_grass(me)
		if me.low and move.length()>0.4 and not hid:
			Yard.did("sneak")
		if not hid and me.hidden_in_grass:
			Yard.did("hide")
	if Input.is_action_just_pressed("y") and me.spare:
		me.exchange()
		me.ready_at = elapsed+0.15
	if Input.is_action_pressed("b") and me.hp<99 and me.dressings>0 and not me.healing:
		me.healing = elapsed+1.65
	if me.healing:
		if elapsed >= me.healing:
			heal(me)
		else:
			return
	if Input.is_action_pressed("x") and elapsed-last_pick>0.48:
		nearby()
		if current_loot and (current_loot.get_meta("gear")[4]!=3 or Input.is_action_just_pressed("x")):
			take(me,current_loot)
			last_pick = elapsed
		elif current_door and (not current_door.open or Input.is_action_just_pressed("x")):
			island.slide(current_door)
			if current_door.open:
				Yard.did("open")
			last_pick = elapsed
	if Input.is_action_pressed("zr") and elapsed >= me.ready_at:
		trigger()

func nearby():
	current_loot = null
	current_door = {}
	var best := 2.55
	for n in loot:
		var d := n.position.distance_squared_to(me.position)
		if d<best*best and ray(me.eye(),n.position+U*0.44).is_empty():
			current_loot = n
			best = sqrt(d)
	best = 2.4
	for door in island.doors:
		var d := me.position.distance_to(door.p)
		if d<best:
			best = d
			current_door = door

func take(f: Runner,n: Node3D):
	if n not in loot:
		return
	var a: Array = n.get_meta("gear")
	var w: int = a[0]
	if a[4] == 2:
		if f != me:
			return
		if not studied:
			studied = true
			stamp_at = elapsed
			desired = null
			Yard.did("code")
			Yard.gain(0.04,"read the mast lock")
			message("SUN SEAL   /   SEARCH CHESTS")
			f.act("interact",elapsed+0.55)
			return
		if not seal and not fitted:
			message("NEED SUN SEAL")
			return
		if seal:
			seal = false
			fitted = true
			Yard.did("come back with it")
			Yard.did("tool on obstacle")
			Yard.gain(0.055,"returned and fitted the seal")
			message("SEAL SET   /   TURN TO OPEN")
			f.act("interact",elapsed+0.59)
			Marks.burst(self,n.position+U,"stars",1.5)
			return
		if phase<2:
			message("OPENS AFTER RING 2")
			return
		Yard.did("turn knob")
		Yard.gain(0.055,"unlocked the storm cache")
	var same := f.hand == w
	if same:
		f.ammo += a[1]
	elif f.spare == w:
		f.spare_ammo += a[1]
		if w>f.hand:
			f.exchange()
	elif w:
		if f.hand and not f.spare:
			f.exchange()
		if f.hand and f == me:
			cache(n.position,3,f.hand,f.ammo,0,0)
		f.hand = w
		f.ammo = a[1]
	f.armor = minf(100,f.armor+a[2])
	f.dressings = mini(5,f.dressings+a[3])
	if f == me:
		if not geared:
			Yard.gain(0.12,"armed")
			geared = true
		elif a[4]!=3 or a[2]>0 or a[3]>0:
			Yard.treat("supplies")
		Yard.did("take")
		if a[4]==1:
			Yard.did("chest")
		if a[4]==2:
			Yard.did("unlock")
		if a[4] == 1 and studied and not seal and not fitted:
			seal = true
			Yard.gain(0.04,"recovered the sun seal")
		if fresh and me.hand and me.spare and me.armor>0:
			Yard.did("prepare")
			fresh = false
		message(WEAPONS[w].to_upper()+("   + SEAL" if a[4]==1 and seal else ("   + SHIELD" if a[2] else "")))
	if sound:
		sound.play_at("pickup",n.position)
	f.act("pick",elapsed+0.38)
	Marks.burst(self,n.position+U*0.6,"stars",1.3)
	loot.erase(n)
	Yard.forget(n)
	n.queue_free()
	if n == desired:
		desired = null
	if n == current_loot:
		current_loot = null

func heal(f: Runner):
	if sound:
		sound.play_at("mend",f.eye())
	var amount := minf(48,100-f.hp)
	if f == me:
		Yard.heal(amount*0.01,"bandage")
		if elapsed-damage_at<6:
			Yard.did("heal in danger")
		message("+%d   HEALED"%roundi(amount))
	f.hp += amount
	f.dressings -= 1
	f.healing = 0
	Marks.burst(self,f.eye(),"magic",0.65,Color.AQUAMARINE)

func trigger():
	var w := me.hand
	if w >= 3 and me.ammo <= 0:
		if me.spare and (me.spare_ammo>0 or me.spare<3):
			me.exchange()
		else:
			w = 0
		if w != 0:
			w = me.hand
	var forward := -cam.basis.z
	var wall := ray(cam.position,cam.position+forward*REACH[w])
	var point: Vector3 = wall.position if wall else cam.position+forward*REACH[w]
	var score := 0.999 if aim else (0.912 if w>=3 else 0.63)
	var chosen: Runner
	for f in fighters:
		if f == me or f.hp<=0 or f.gliding or f.position.distance_squared_to(me.position) > pow(REACH[w]+0.5,2):
			continue
		var t := f.eye()-cam.position
		var dot := forward.dot(t.normalized())
		if dot > score and seen(me,f):
			chosen = f
			score = dot
	if chosen:
		var head := chosen.eye()+U*0.18
		var miss := Geometry3D.get_closest_point_to_segment(head,cam.position,cam.position+forward*90)
		point = head if miss.distance_to(head)<0.26 else chosen.eye()-U*0.29
	fire(me,point,w)

func fire(f: Runner,point: Vector3,w: int):
	f.reported = elapsed
	if sound:
		sound.play_at("report" if w>=5 else ("loose" if w>=3 else "strike"),f.eye(),0.0 if w>=5 else -4.0)
	f.act(["punch","attack1","heavy","bow_shoot","shoot","rifle_shoot","rifle_shoot","rifle_shoot"][w],elapsed+minf(0.61,DELAY[w]))
	f.ready_at = elapsed+DELAY[w]
	var p := f.eye()-U*0.12
	if f == me and w >= 3:
		Yard.did("shoot")
	if w<3:
		for enemy in fighters:
			if enemy == f or enemy.hp <=0 or p.distance_to(enemy.eye())>REACH[w] or not seen(f,enemy):
				continue
			if (point-p).normalized().dot((enemy.eye()-p).normalized())>0.3:
				if f==me and w==2:
					Yard.did("heavy strike")
				harm(enemy,f,POWER[w],false)
		return
	f.ammo -= 1
	if f == me:
		recoil = 0.036 if w >= 5 else 0.017
	var dir := p.direction_to(point)
	if w in [3,4]:
		var arrow := {"p":p,"v":dir*(39 if w==3 else 62),"w":w,"f":f,"end":elapsed+1.55,"model":null}
		if scenery:
			arrow.model = Lib.make("ultimaterpg/arrow")
			add_child(arrow.model)
		bolts.append(arrow)
	else:
		trace(f,p,p+dir*REACH[w],w)

func trace(f: Runner,p: Vector3,q: Vector3,w: int) -> bool:
	var hit := ray(p,q)
	if hit:
		q = hit.position
	var victim: Runner
	var head := false
	for e in fighters:
		if e.hp<=0 or e == f or e.gliding:
			continue
		var eye := e.eye()
		var top := eye+U*0.18
		var t := Geometry3D.get_closest_point_to_segment(top,p,q)
		var b := Geometry3D.get_closest_point_to_segment(eye-U*0.47,p,q)
		var r := 0.48 if w == 6 else 0.34
		if t.distance_squared_to(top) < r*r:
			victim = e
			q = t
			head = true
		elif b.distance_squared_to(eye-U*0.47) < r*r+0.086:
			victim = e
			q = b
			head = false
	if victim:
		harm(victim,f,POWER[w],head)
	elif hit:
		Marks.burst(self,q,"dust",0.42)
	if scenery and w >= 5:
		scenery.streak(p,q)
	return victim != null or not hit.is_empty()

func arrows(dt: float):
	for i in range(bolts.size()-1,-1,-1):
		var a: Dictionary = bolts[i]
		a.v.y -= 10*dt
		var end: Vector3 = a.p+a.v*dt
		if elapsed>a.end or trace(a.f,a.p,end,a.w):
			if a.model:
				a.model.queue_free()
			bolts.remove_at(i)
		else:
			a.p = end
			if a.model:
				a.model.position = end
				a.model.basis = Basis.looking_at(a.v)*Basis(Vector3.RIGHT,-PI/2)

func harm(f: Runner,by: Runner,raw: float,head: bool):
	if f.hp <= 0 or Yard.ended:
		return
	var points = raw*(1.72 if head else 1)
	var why := "storm"
	if by:
		why = by.nick
		if by != me:
			points *= 0.39 + 0.53*Yard.hard
		var stopped := minf(f.armor,points)
		f.armor -= stopped
		points -= stopped
		f.memory = by.position
		f.search_until = elapsed+5
		f.healing = 0
		if by == me:
			Yard.did("hit")
			if head:
				Yard.did("headshot")
			if f.velocity.length()>1.5:
				Yard.did("moving target")
			hit_text = ("HEAD   " if head else "")+str(roundi(points+stopped))
			hit_until = elapsed+0.55
		if f == me:
			damage_dir = by.position-me.position
			damage_at = elapsed
		Marks.burst(self,f.eye(),"sparks",0.7,Color.SKY_BLUE if stopped else Color.ORANGE)
		if scenery:
			sound.play_at("ding" if stopped else "strike",f.eye())
			Marks.flash(f.model)
		f.act("hit",elapsed+0.18)
	f.hp -= points
	if f == me and points>0:
		Yard.hurt(points*0.01,why)
		f.hp = Yard.health*100.0
	if f.hp > 0:
		return
	alive -= 1
	f.at_death = elapsed
	f.collision_layer = 0
	if by:
		by.kills += 1
	logbook.push_front([elapsed,why,f.nick])
	if f == me:
		Yard.died(why)
		Yard.over(false,"placed #%d"%(alive+1))
		return
	Yard.forget(f)
	if f.hand:
		cache(island.ground(f.position),3,f.hand,maxi(f.ammo,AMMO[f.hand]/4),0,f.dressings)
	if by == me:
		Yard.did("down a foe")
		Yard.treat("elimination")
		message("OUT   /   "+f.nick.to_upper())
	if alive == 1:
		Yard.gain(1.0-Yard.progress,"last one standing")
		Yard.over(true)
	else:
		Yard.gain(0.62/(fighters.size()-1),"outlasted "+f.nick)

func message(s: String):
	notice = s
	notice_until = elapsed+2.2


func decide():
	nearby()
	var urgent := flat(me.position-center).length() > radius-1.4
	var at_risk = flat(me.position-next).length() > RINGS[phase+1]*0.86
	var closest := minf(24.0,maxf(9,REACH[me.hand]))
	var foe := -1
	for f in fighters:
		if not f.number or f.hp<=0:
			continue
		var d := f.position.distance_to(me.position)
		if d<closest and seen(me,f):
			closest = d
			foe = f.number
	watch = foe
	var hunted := false
	for enemy in fighters:
		if enemy.number>0 and enemy.hp>0 and enemy.focus==0 and enemy.velocity.length_squared()>1:
			hunted = true
			break
	if hunted and not was_hunted:
		Yard.did("chased")
	was_hunted = hunted
	if me.gliding:
		objective = "land"
		goal = island.start
	elif foe>=0 and (not urgent or closest<6) and (me.hand or closest<2.6):
		objective = "duel"
		goal = fighters[watch].position
	elif urgent or (at_risk and closing and remains<23):
		objective = "escape storm"
		goal = island.ground(next)
	elif me.dressings and (me.hp<68 or me.healing):
		objective = "heal"
		goal = me.position
	elif is_instance_valid(island.vault) and me.hand and (not studied or (phase>=2 and (seal or fitted))) and flat(island.mast-center).length()<radius-2:
		objective = "mast cache"
		desired = island.vault
		goal = desired.position
	else:
		if is_instance_valid(desired) and (desired == island.vault or desired not in loot or flat(desired.position-center).length()>radius-3):
			desired = null
		if not is_instance_valid(desired) and (not me.hand or me.armor<80 or me.ammo<8 or not me.spare or not seal and phase<2):
			var need_seal := studied and not seal and not fitted
			var cost := 240.0 if not me.hand or need_seal else 64.0
			for n in loot:
				if n == island.vault or flat(n.position-center).length()>radius-3:
					continue
				var a: Array = n.get_meta("gear")
				if need_seal and a[4]!=1:
					continue
				if me.hand>=3 and (a[0]<3 or a[4]==3 and me.ammo>6):
					continue
				var d := me.position.distance_to(n.position)
				if a[4]==1:
					d *= 0.53
				if d < cost:
					cost = d
					desired = n
		if is_instance_valid(desired):
			objective = "gear"
			goal = desired.position
		else:
			objective = "scout"
			if elapsed>roam_until or me.position.distance_to(scout)<2:
				route_id += 1
				roam_until = elapsed+17
				var dist := maxf(1.0,minf(64,RINGS[phase+1]*0.6))
				var c := island.free_cell(next+island.polar(elapsed*1.17,dist))
				scout = island.ground(Vector3(c.x,0,c.y))
			goal = scout
	if objective in ["duel","land","heal"]:
		if not Yard.spots.is_empty():
			Yard.spots.clear()
			Yard.here = ""
		trail_name = ""
	elif trail_name!=objective or trail.distance_to(goal)>2 or ticks%120==0:
		trail_name = objective
		trail = goal
		var route := island.path(me.position,goal)
		Yard.spots.clear()
		Yard.here = ""
		Yard.spot("here",me.position,1.3)
		var last := "here"
		for i in route.size():
			var key := "bend%d"%i
			Yard.spot(key,route[i],1.35)
			Yard.road(last,key)
			last = key

func wants() -> Array:
	if Yard.ended:
		return []
	if objective=="duel" and watch>=0:
		var f := fighters[watch]
		return [{"what":"fight "+f.nick,"verb":"attack","at":f,"press":"zr","far":func():
			return maxf(0,me.position.distance_to(f.position)-minf(REACH[me.hand]*0.72,13))+(maxf(0,f.hp)+f.armor)*0.16}]
	if objective=="heal":
		return [{"what":"heal","verb":"heal","at":me,"press":"b","far":func():return maxf(0,me.healing-elapsed) if me.healing else 2.0}]
	if objective in ["gear","mast cache"] and is_instance_valid(desired):
		return [{"what":"take "+str(desired.position),"verb":"open","at":desired,"radius":1.5,"press":"x" if me.position.distance_to(goal)<2.5 or current_door and not current_door.open else ""}]
	return [{"what":objective+str(route_id),"verb":"go","at":goal,"radius":1.0,"press":"x" if current_door and not current_door.open else ""}]


func outside() -> bool:
	return flat(me.position-center).length()>radius
