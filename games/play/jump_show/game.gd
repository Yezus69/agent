extends "res://yard/game.gd"

const Course = preload("res://play/jump_show/course.gd")
const Runner = preload("res://play/jump_show/runner.gd")
const Art = preload("res://play/jump_show/art.gd")
var body := Runner.new()
var bumpers := preload("res://play/jump_show/bumpers.gd").new()
var c: Course
var draw := []
var round_no := 0
var score := 0
var medals := 0
var gen: RandomNumberGenerator
var effects
var waiting := 0.0
var clear := false
var reason := ""

func about() -> Dictionary:
	return {"title":"Breaker Bay • High Tide Cup",
		"manual":"Win every heat and climb the great beacon for the Cup! Left stick runs relative to the view, right stick looks around. A jumps, again in air for a double. Run then B for a long jump. Push into a lip to pull up or a rope, pole or net to climb. Jump into an arrow wall and press A to kick up. ZL slides under shutters. Swim with the stick on low water courses. Dodge red machinery. Beat all three runners on race day. Grab gold, hunt for a secret medal each heat. A spill costs a heart and restarts the heat. Hearts, ten coins or kicking a ball through the finish mend one. In Power Play find the battery and X to fit it back at the dock. Land inside the finish arch.",
		"buttons":{"a":"jump / double","b":"running long jump","zl":"duck / slide","x":"fit battery"},
		"minutes":7,"skills":[1,2,3,4,5,6,7,8,9,10],"steer":"camera"}

func build(r: RandomNumberGenerator):
	Lib.style = "toon"
	gen = r
	var eyes := gen.randi()%4
	add_child(body)
	add_child(bumpers)
	body.create(gen.randi()%3,eyes)
	draw = preload("res://play/jump_show/programme.gd").schedule(gen)
	next_heat()

func next_heat():
	if c:
		Yard.things.clear()
		Yard.spots.clear()
		Yard.here = ""
		c.free()
	c = Course.new()
	add_child(c)
	c.make(gen,draw[round_no],Yard.hard)
	bumpers.reset(c.end)
	body.reset(c)
	waiting = 0
	clear = false
	if not Lib.dark:
		if effects == null:
			effects = Art.new()
			add_child(effects)
		effects.dress(self)

func wants() -> Array:
	if waiting>0 or Yard.ended: return []
	if c.relay==1:
		return [{"what":"fetch battery","at":c.cell,"verb":"take","radius":1.0}]
	if c.relay==2:
		var want := {"what":"power the dock","at":c.socket,"verb":"use","radius":1.3}
		if body.position.distance_to(c.socket.global_position)<2.2: want.press = "x"
		return [want]
	return [{"what":c.title+" tape","at":c.gate,"radius":1.6}]

func _physics_process(dt: float):
	if not c or Yard.ended: return
	bumpers.roll(body)
	if waiting>0:
		waiting -= dt
		if waiting<=0:
			if clear:
				round_no += 1
				next_heat()
			else:
				c.reset()
				body.reset(c)
		return
	c.advance(dt,body)
	body.move(c,dt)
	c.machines(body,dt)
	body.camera(c,dt)
	body.animate()
	for item in c.items:
		var n: Node3D = item[0]
		if not n.visible: continue
		var off := n.global_position-body.position
		if absf(off.y-0.64)>1.5 or Vector2(off.x,off.z).length()> (1.55 if item[1] in ["socket","battery"] else 0.95): continue
		match item[1]:
			"coin":
				score += 1
				Yard.treat("coin")
				if score%10==0 and Yard.health<0.99: Yard.heal(0.2,"ten coins")
			"heart":
				if Yard.health>0.99: continue
				Yard.heal(0.2,"heart")
			"medal":
				medals += 1
				Yard.treat("medal")
				Yard.did("find hidden")
			"battery":
				c.relay = 2
				Yard.did("take")
				Yard.did("carry")
				if not c.earned_cell:
					c.earned_cell = true
					Yard.gain(0.25/draw.size(),"battery")
			"socket":
				if c.relay != 2 or not Input.is_action_pressed("x"): continue
				c.relay = 3
				Yard.did("put down")
				Yard.did("come back with it")
				Yard.did("unlock")
				Yard.gain(0.25/draw.size(),"power restored")
		if effects:
			effects.music.cue("bell" if item[1]=="coin" else "heal")
			preload("res://kit/items_make.gd").sparkle(c,n.global_position+Vector3.UP*.4,Color("ffde31") if item[1]=="coin" else Color("ff7291"),.8)
		n.hide()
		Yard.forget(n)
	if Yard.health<.01:
		Yard.died("out of hearts")
		Yard.over(false,"out of hearts")
		return
	if body.floor_deck == c.end and body.position.distance_to(c.end.position)<2.1 and c.relay in [0,3]:
		Yard.gain((0.5 if c.relay else 1.0)/draw.size(),c.title)
		Yard.did("checkpoint")
		if c.limit>0: Yard.did("in time")
		if c.rivals:
			Yard.did("race")
			Yard.did("outplay")
		clear = true
		waiting = 1.0
		if round_no == draw.size()-1: Yard.over(true,"High Tide champion")
	elif c.race_lost:
		spill("Outpaced!")
	elif (not c.water and (body.position.y<c.sea or body.position.y<nearest_deck_height()-5.0)) or (c.water and (absf(body.position.x)>17 or body.position.z>5 or body.position.z<c.end.position.z-7)):
		spill("Splash!")
	elif c.limit>0 and c.clock>=c.limit:
		spill("Time up")

func nearest_deck_height() -> float:
	var nearby := INF
	var y: float = c.sea
	for d in c.decks:
		var dist: float = d.position.distance_squared_to(body.position)
		if dist<nearby:
			nearby = dist
			y = d.position.y
	return y

func spill(why: String):
	if c.relay==2:
		c.relay = 1
		c.cell.show()
		Yard.thing(c.cell,"battery",{"good":true})
	if body.hit<=0: Yard.hurt(0.2,why)
	reason = why
	waiting = 0.88
	if Yard.health<0.01:
		Yard.died("out of hearts")
		Yard.over(false,"out of hearts")

