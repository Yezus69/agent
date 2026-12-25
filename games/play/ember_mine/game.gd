extends "res://yard/game.gd"

const Mountain = preload("mountain.gd")
const Survey = preload("survey.gd")
const S := 2.3
const D := Vector2i.DOWN
const U := Vector2i.UP
var chips := preload("shards.gd").new()
var deep := preload("depths.gd").new()
var bombs := 0
var torches := 4
var cooldown := 0.0
var scar := 0.0
var mine := Mountain.new()
var survey := Survey.new()
class Miner extends Node3D:
	var velocity := Vector3.ZERO
	var supported := true
	func is_on_floor():
		return supported

var miner := Miner.new()
var camera := Camera3D.new()
var lift := Node3D.new()
var forge := Node3D.new()
var shrines := []
var cell := Vector2i.ZERO
var dest := Vector2i.ZERO
var aim := Vector2i.ZERO
var face := 1
var mode := ""
var time := 0.0
var duration := 1.0
var clock := 0.0
var speed := 0.0
var fall := 0
var air := 1.0
var oil := 1.0
var grade := 0
var count := 0
var bag := 0
var metal := 0
var heat := 0.0
var upgrade := 0
var shell := 0
var wick := 0
var trails := {}
var reading := false
var music
var jam := 0
var flash := 0.0
var deepest := 0.0
var jams := []
var vision
var alert := ""
var alert_time := 0.0
var invincible := 0.0
var ending := false
var lift_lock := false
var resting := 0.0

func about() -> Dictionary:
	return {
		"title":"Ember Mine • The Bell Below",
		"manual":"Bring four fire hearts to the forge. Move left or right, hold B to cut the wall or hit a beast. Y digs down. R cuts overhead and sets a ladder to climb. L lays a plank ahead and props the roof. Use X on the hoist, in a heart shrine or at the forge. Bring gold and sunstones too. X melts your load, B hammers the hot metal. Go deeper with the new pick. Strike in the gold band for a bonus. Hammer with L to reinforce armour, R for a brighter lamp or B for charges. ZR sets a delayed charge one block ahead. Back up at least two blocks. ZL places a torch and restores oil. Select shows explored galleries. Pan with the right stick. A vaults gaps. Gold is worth one, a blue gem three. Long drops, hot lava, loose ceilings, diving bats and worms drawn by noise can kill. Water saps air. Refill on the ridge. Race home after the fourth heart. Hit B twice to shock the Maw and free jammed cables. The last race has no rescues.",
		"buttons":{"b":"pick or strike","x":"use","y":"dig down","r":"ladder up","l":"brace and bridge","a":"vault a gap","zl":"light torch","zr":"plant dynamite","select":"survey trails"},
		"steer":"camera","skills":[1,2,3,4,5,6,7,8,9,10],"minutes":6
	}

func world(p: Vector2i) -> Vector3:
	return Vector3(p.x * S,-p.y * S,0)

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	mine.create(r)
	cell = Vector2i(signi(mine.shop.x)*2,0)
	face = -signi(cell.x)
	add_child(miner)
	miner.position = world(cell)
	Yard.me = miner
	Yard.tall = 1.75
	add_child(camera)
	camera.projection = Camera3D.PROJECTION_ORTHOGONAL
	camera.size = 13.8
	camera.position = miner.position + Vector3(0,2.42,20)
	camera.rotation.x = -0.068
	camera.current = true
	add_child(forge)
	forge.position = world(mine.shop)
	Yard.thing(forge,"Ridge forge",{"use":true,"size":Vector3(4,3,2)})
	add_child(lift)
	Yard.thing(lift,"Winding cage",{"use":true,"size":Vector3(S,S,S)})
	Yard.spot("Hoist",Vector3.ZERO)
	Yard.spot("Smithy",forge.position)
	Yard.road("Hoist","Smithy")
	for i in 4:
		var n = Node3D.new()
		add_child(n)
		shrines.append(n)
		n.position = world(mine.hearts[i])
		Yard.thing(n,"Fire heart %d"%(i+1),{"use":true,"good":true})
		var station = mine.ZONES[i]
		Yard.spot(station,world(Vector2i(0,mine.depths[i])))
		Yard.spot("Altar "+station,n.position)
		Yard.road("Hoist",station,"ride",func(): return grade == i and mode != "lift" and jam==0)
	miner.rotation.y = -face * PI/2
	deep.build(self)
	add_child(chips)
	if not Lib.dark:
		vision = preload("view.gd").new()
		add_child(vision)
		vision.setup(self,r)
		var layer=CanvasLayer.new()
		add_child(layer)
		var panel=preload("panel.gd").new()
		layer.add_child(panel)
		panel.setup(self)
		if AudioServer.get_driver_name()!="Dummy":
			music=preload("sound.gd").new()
			add_child(music)

func _process(dt):
	if vision:
		vision.update(dt)
	if music:
		music.tick(self)

func wants():
	return survey.plan(self)

func fight_near():
	return deep.close(self)

func price():
	return 2 + grade

func returning():
	return count > grade

func last():
	return count == 4

func fraction() -> float:
	return clampf(time/duration,0.0,1.0)

func tell(line: String, seconds := 1.5):
	alert = line
	alert_time = seconds

func do_for(kind:String, seconds:float):
	mode = kind
	duration = seconds
	time = 0

func move(p:Vector2i, seconds:float):
	dest = p
	do_for("move",seconds)

func _physics_process(dt):
	if ending:
		return
	clock += dt
	flash = maxf(0,flash-dt)
	deepest = maxf(deepest,-miner.position.y)
	cooldown -= dt
	scar = maxf(0,scar-dt)
	if Input.is_action_just_pressed("select"):
		Yard.did("map")
	reading = held("select")
	deep.tick(self,dt)
	chips.tick(dt,miner.position+Vector3(0,.9,.3))
	if ending: return
	alert_time -= dt
	invincible -= dt
	heat = maxf(0, heat-dt)
	if mode != "lift" and not held("x"):
		lift_lock = false
	var old = miner.position
	if mode == "":
		act()
	if mode != "":
		advance(dt)
	miner.velocity = (miner.position-old)/dt
	miner.supported = mode != "leap" and not (mode=="move" and dest.y!=cell.y) and mine.holds(cell)
	miner.rotation.y = -face * PI/2
	var look = Input.get_vector("look_left","look_right","look_up","look_down")
	var pull = Vector3(look.x*3.2,2.42-look.y*2.45,20)
	if last():
		var trail = (deep.boss.position-miner.position).limit_length(22)
		camera.size=move_toward(camera.size,clampf(12.5+.47*trail.length(),16.6,21.5),dt*5)
		pull.x=pull.x*.4+trail.x*.41
		pull.y=2.42-look.y*.8+clampf(trail.y*.32,-4.1,4.1)
	camera.position = camera.position.lerp(miner.position+pull,dt*8)
	if cell.y == 0:
		air = minf(1,air+dt)
		oil = minf(1,oil+dt)
		resting += dt
		if resting >= 1 and Yard.health < 1:
			Yard.heal(0.25,"Rest on the ridge")
			resting = 0
	else:
		resting = 0
	if miner.position.y < -S*(mine.top+3):
		die("Lost in the abyss")

func held(key):
	return Input.is_action_pressed(key)

func act():
	var stick = Input.get_axis("left","right")
	var walking = absf(stick)>0.28
	if walking:
		if signf(stick) != face and speed > 0.8:
			Yard.did("skid")
			speed = 0.15
		face = int(signf(stick))
	else:
		speed = 0
	var front = cell + Vector2i(face,0)
	if not mine.holds(cell):
		fall += 1
		move(cell + D,0.31/sqrt(float(fall)))
		return
	if fall >= 4:
		Yard.did("hard landing")
		hurt(minf(0.6,fall*0.06),"Long fall")
	fall = 0
	if mode == "dead": return
	if held("x") and use():
		return
	if cell == mine.shop and heat > 0 and (held("b") or held("r") or held("l")):
		finish_tool()
		return
	if held("zl") and torches>0 and cell.y>0 and not mine.lamps.has(cell):
		mine.lamps[cell] = true
		oil = minf(1,oil+.38)
		torches -= 1
		do_for("place",.24)
		Yard.did("light")
		return
	if held("zr") and bombs>0 and cooldown<=0 and cell.y>0 and cell.x:
		var place = front if mine.hp(front,grade)<1000 and front.x else cell
		deep.fuses[place]=1.65
		cooldown=2
		bombs -= 1
		do_for("place",.17)
		tell("Fuse lit   •   Get clear!",1.5)
		return
	if held("a") and walking and mine.tile(cell+U)==0 and mine.tile(front+U)==0:
		var far = front + Vector2i(face,0)
		if mine.tile(front)!=0:
			move(front+U,.49)
			Yard.did("ledge grab")
		elif mine.tile(far)==0 and mine.tile(far+U)==0:
			move(far,.62)
			Yard.did("long jump")
		else:
			move(front,.43)
		mode="leap"
		return
	if held("r") and cell.y > 0:
		if mine.tile(cell+U):
			swing(cell+U)
		else:
			if not mine.stairs.has(cell):
				mine.stairs[cell] = true
				Yard.did("ladder")
			mine.stairs[cell+U] = true
			Yard.did("climb")
			move(cell+U,0.57)
		return
	if held("y") and cell.x == 0 and cell.y < mine.depths[grade]:
		move(cell+D,.38)
		return
	if held("y") and cell.x != 0 and (cell.y>0 or mine.tile(cell+D)!=mine.RUIN):
		if mine.tile(cell+D):
			swing(cell+D)
		else:
			move(cell+D,0.35)
		return
	if held("l") and (mine.tile(front)==0 and not mine.boards.has(front) and front.x or cell in deep.warning and not cell in mine.boards):
		if mine.tile(front) == 0 and front.x:
			mine.boards[front] = true
		if cell.x:
			mine.boards[cell] = true
		Yard.did("put down")
		do_for("place",0.23)
		return
	if held("b") and (mine.tile(front) or fight_near() or not walking):
		swing(front)
		return
	if walking and mine.tile(front) == 0:
		speed = minf(absf(stick), speed + 0.68)
		move(front, 0.39 / maxf(0.38,speed) + (0.14 if mine.water.has(front) else 0.0))

func advance(dt):
	time += dt
	if mode in ["move","leap"]:
		miner.position = world(cell).lerp(world(dest), fraction())
		if mode == "leap":
			miner.position.y += 2.1 * 4 * fraction() * (1-fraction())
	elif mode == "lift":
		var y = lerpf(cell.y,dest.y,fraction())
		if last() and not jams.is_empty() and y <= jams.front():
			jams.pop_front()
			jam = 2
			mode = "jam"
			tell("CABLE JAM   •   B  STRIKE")
		miner.position = Vector3(0,-y*S,0)
		lift.position = miner.position
	elif mode == "jam":
		time -= dt
		if held("b"):
			if jam==2:
				flash=.38
				deep.stun=.30
				deep.mark("jolt",miner.position+Vector3.DOWN)
				Yard.did("stun")
			jam -= 1
			Yard.did("break")
			if jam == 0:
				mode = "lift"
			else:
				mode = "wedged"
				invincible = 0.34
		return
	elif mode == "wedged":
		time -= dt
		if invincible <= 0:
			mode = "jam"
		return
	if time < duration:
		return
	match mode:
		"move","leap","lift":
			cell = dest
			trails[cell]=true
			miner.position = world(cell)
			if cell.x == 0:
				lift.position = miner.position
			if mode == "lift":
				Yard.did("ride")
				if cell.y==0:
					air=1
					oil=1
					torches=4
					bombs=maxi(bombs,grade)
				tell("Ring the bell!" if last() else ("Rested   •   Supplies full" if cell.y==0 else "Seek the heart"))
		"swing":
			strike()
		"dead":
			cell = Vector2i.ZERO
			miner.position = world(cell)
			lift.position = miner.position
			air = 1
			oil = 1
			fall = 0
			invincible = 2
	mode = ""

func swing(p):
	aim = p
	speed = 0
	do_for("swing",0.39 - grade*0.024)

func strike():
	deep.noise(self,miner.position)
	if deep.hit(self,miner.position):
		return
	deep.mark("sparks",miner.position.lerp(world(aim),.5)+Vector3.UP)
	if not mine.tile(aim):
		return
	if mine.hp(aim,grade) >= 1000:
		tell("Sealed   •   Upgrade at the forge" if mine.zone(aim.y)>grade else mine.NAMES[mine.tile(aim)])
		return
	mine.damage[aim] = mine.damage.get(aim,0) + 1
	if mine.hp(aim,grade) <= 0:
		dig(aim)

func dig(p):
	var t = mine.tile(p)
	if t == mine.ORE or t == mine.GEM:
		mine.ores.erase(p)
		if bag < 6:
			var value = 3 if t == mine.GEM else 1
			bag += 1
			metal += value
			chips.scatter(world(p)+Vector3.UP, -face)
			Yard.did("take")
			Yard.treat(mine.NAMES[t])
			tell("+%d   %s" % [value,mine.NAMES[t]])
		else:
			tell("Bag full")
	mine.damage.erase(p)
	mine.tiles[p] = mine.AIR
	Yard.did("dig")
	deep.mark("dig",world(p)+Vector3.UP)
	deep.open(self,p)
	if t == mine.ROCK:
		Yard.did("tool on obstacle")

func use():
	if cell.x == 0 and not lift_lock:
		lift_lock = true
		dest = Vector2i(0, mine.depths[grade] if cell.y == 0 else 0)
		do_for("lift",absf(dest.y-cell.y)*0.18 + 0.5)
		lift.position = miner.position
		Yard.did("lift")
		Yard.did("lever")
		return true
	if cell == mine.hearts[grade] and not returning():
		count += 1
		Yard.gain(0.12, "Fire heart %d"%count)
		shrines[grade].hide()
		Yard.did("take")
		Yard.did("find hidden")
		deep.mark("heart",miner.position+Vector3.UP)
		do_for("claim",0.45)
		if last():
			deep.wake(self)
			jams = [mine.depths[2],mine.depths[1]]
			Yard.did("race")
			tell("RUN   •   The Maw is awake!",3)
		else:
			tell("Heart found   •   Back to the forge",2)
		return true
	if cell == mine.shop and returning():
		if last():
			Yard.gain(0.16,"Rang the bell")
			Yard.did("in time")
			deep.mark("smith",miner.position+Vector3.UP)
			Yard.over(true,"The forge sings again")
			ending = true
			return true
		if metal >= price() and heat <= 0:
			heat = 6.0 - Yard.hard*2
			Yard.did("pour")
			Yard.did("come back with it")
			do_for("smelt",0.85)
			tell("Hot billet   •   B  HAMMER",2)
			return true
	return false

func finish_tool():
	var perfect = heat>2.0 and heat<3.25
	var boost = 1 + int(perfect) + int(metal>price())
	var addition = "Charges"
	if held("l"):
		shell += boost
		addition = "Armour"
	elif held("r"):
		wick += boost
		addition = "Lamp"
	else:
		upgrade += boost
	if perfect:
		Yard.did("in time")
		Yard.treat("Perfect temper")
	deep.mark("smith",miner.position+Vector3.UP)
	metal = 0
	bag = 0
	grade += 1
	heat = 0
	mine.extend(grade)
	bombs = mini(5,grade+upgrade)
	Yard.did("prepare")
	Yard.gain(0.12,"Forged pick grade %d"%(grade+1))
	Yard.did("craft")
	Yard.did("unlock")
	Yard.did("checkpoint")
	do_for("smith",0.6)
	tell("Pick %d   •   %s +%d   •   Lift extended"%[grade+1,addition,boost],2.6)

func hurt(amount,why):
	if invincible > 0 or mode == "dead":
		return
	Yard.hurt(amount * (1.0 - minf(.47,.10*grade+.06*shell)),why)
	scar = .52
	tell(why,1.0)
	invincible = 1
	if Yard.health <= 0:
		die(why)

func die(why):
	Yard.died(why)
	tell(why,1.6)
	do_for("dead",1.6)
	if Yard.deaths >= 3 or last():
		ending = true
		Yard.over(false,why)

