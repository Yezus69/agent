extends "res://play/new_house/house.gd"

const Jobs = preload("res://play/new_house/jobs.gd")
const ITEMS := {
	"pot":["kitchen_objects/saucepan007",.4],
	"tomato":["restaurant_bits/food_ingredient_tomato",.17],"potato":["restaurant_bits/food_ingredient_potato",.17],
	"bread":["kitchen_objects/sandwichbread005",.17],"dough":["ultimatefood/pancake",.26],
	"bacon":["ultimatefood/bacon_uncooked",.2],"cheese":["restaurant_bits/food_ingredient_cheese",.14],
	"flour":["kitchen_objects/flourbag009",.24],"honey":["kitchen_objects/honeybottle001",.24],"milk":["holiday_bits/milk",.2],
	"sandwich":["kitchen_objects/sandwichbread005",.18],"raw pizza":["ultimatefood/pizza",.25],
	"pancakes":["kitchen_objects/pancakes001",.19],"grilled cheese":["kitchen_objects/sandwichbread005",.18],
	"tomato soup":["soup/low_poly_vegetable_soup_d83903da",.25],"breakfast hash":["restaurant_bits/food_ingredient_potato_chopped",.23],
	"crispy bacon":["ultimatefood/bacon_cooked",.21],"egg toast":["toast/egg_bread_c37f571b",.2],"cheese pizza":["ultimatefood/pizza",.26],
	"grounds":["kitchen_objects/flourbag009",.22],"tea tin":["food_and_utensils/jam_1",.18],"kettle":["kitchen_objects/kettle004",.26],
	"apple":["ultimatefood/apple",.15],"banana":["ultimatefood/banana",.21],"orange":["ultimatefood/orange",.17],"cocoa":["kitchen_objects/flourbag009",.21],
	"bowl":["restaurant_bits/bowl",.24],"old mug":["adventurers_1.0/mug_empty",.16],"used plate":["restaurant_bits/plate_small",.27],
	"jam":["food_and_utensils/jam_1",.17],"toast":["kitchen_objects/sandwichbread005",.18],"cookies":["junkfood/cookie",.2],
	"cake":["cake/cake_bd2b824c",.29],"slice":["cake/cake_bd2b824c",.14],"rubbish":["containers_storage/trashbag",.36],
	"bulb":["lighting/lightbulb_01",.15],"sponge":["food_and_utensils/sponge_1",.17],"shoe":["@shoe",.28],
	"shirt":["@shirt",.29],"wet shirt":["@shirt",.29],"folded shirt":["@shirt",.29],"quilt":["@quilt",.29],
	"pillow":["furniture_bits/pillow_a",.31],"cushion":["furniture_bits/pillow_a",.31],
	"blue book":["@book",.24],"red book":["@book",.24],"reader":["furniture_bits/book_single",.25],"story":["furniture_bits/book_single",.27],
	"driver":["rpg_tools_bits/screwdriver_a_long",.24],"specs":["glasses/nerd_glasses_ebd73da0",.2],"parcel":["toonshootergamekit/cardboard_boxes",.32],
	"pencils":["@pens",.21],"radio":["survival/radio",.24],"vase":["modular_dungeon/vase",.27],"flowers":["mixed_bag_1/flax_flower_a",.3],
	"kibble":["kitchen_objects/flourbag009",.21],"jug":["kitchen_objects/kettle004",.23],"ball":["platformer/ball_blue",.2],
	"bear":["teddy_bear/teddy_bear_db618e3f",.3],"car":["toy/toy_car_8225fc44",.28],"card":["office_stationery/postcard_set_01_01",.19],
	"pan":["ultimatefood/fryingpan",.45],"eggs":["ultimatefood/egg_whole",.12],"whisk":["whisk/whisk_a40a8583",.29],
	"butter":["restaurant_bits/food_ingredient_cheese",.13],"plate":["restaurant_bits/plate_small",.29],"omelette":["ultimatefood/egg_fried",.24],
	"mug":["adventurers_1.0/mug_empty",.17],"coffee":["adventurers_1.0/mug_full",.17],"hot coffee":["adventurers_1.0/mug_full",.18],
	"fish":["animated_fish/fish1",.23],"can":["watering_can/watering_can_8e397c30",.32],"mail":["office_stationery/postcard_set_01_01",.24]
}
var tasks := Jobs.new()
var jobs := []
var active := 0
var total := 0
var completed := 0
var lines := 0
var focus := {}
var speed := 2.55
var reach := 1.36
var tall := 1.46
var inertia := 13.0
var springs := 4.8
var yaw := 0.0
var pitch := -.13
var delay := 0.0
var loadout := 0
var hud
var message := ""
var until := 0.0
var limit := 480.0
var reading := .0
var bob := 0.0
var aiming := Vector2.ZERO

func about() -> Dictionary:
	return {
		"title":"Half Past Honey",
		"manual":"Give a new family a good morning. Read the note on the refrigerator. Complete every job before the chime and sign the note. Left stick moves, right looks. Walk close and face what you need. X opens or operates fixtures. ZL and ZR take or use the item in the left or right hand. Hold B to drop. Hold R to examine spare supplies, then a trigger to pick up or set down that hand's item. Use a cabinet handle to search inside. Bring the right food to the labeled pet bowl. Hold Select for the list, then tap Y to pick another job. A hops. Leave room for people and pets. Breaking dishes, burning food or frightening the family costs trust. At zero trust your shift ends.",
		"buttons":{"x":"open or operate","zl":"left hand","zr":"right hand","a":"hop","y":"change job","b":"drop","select":"list","r":"inspect or move other supplies"},
		"steer":"camera","skills":[1,2,3,4,5,7,8,9,10],"minutes":8
	}

func build(random: RandomNumberGenerator) -> void:
	house(random)
	robot()
	residents()
	tasks.build(self)
	jobs = tasks.jobs
	for j in jobs: total += j.steps.size()
	for i in tasks.cargo.size():
		create_piece(i,tasks.cargo[i])
	prep_house()
	me = CharacterBody3D.new()
	me.collision_layer = 2
	me.collision_mask = 1
	add_child(me)
	me.position = start
	var c := CollisionShape3D.new()
	var cap := CapsuleShape3D.new()
	cap.radius = .265
	cap.height = tall+.08
	c.shape = cap
	c.position.y = cap.height*.5
	me.add_child(c)
	cam = Camera3D.new()
	me.add_child(cam)
	cam.position.y = tall
	cam.near = .035
	cam.fov = BODIES[loadout][7]+Yard.feel.get("fov",0)
	cam.current = true
	var d: Vector3 = sites.fridge.pos-start
	yaw = atan2(-d.x,-d.z)
	me.rotation.y = yaw
	cam.rotation.x = pitch
	Yard.me = me
	Yard.tall = tall+.08
	limit = 600.0-Yard.hard*270
	if not blind:
		sound=preload("res://play/new_house/tones.gd").new()
		add_child(sound)
		hands_view()
		var lens=ColorRect.new()
		lens.size=Vector2(640,480)
		lens.mouse_filter=Control.MOUSE_FILTER_IGNORE
		lens.material=ShaderMaterial.new()
		lens.material.shader=preload("res://play/new_house/lens.gdshader")
		lens.material.set_shader_parameter("mode",theme)
		add_child(lens)
		hud=preload("res://play/new_house/display.gd").new()
		hud.init(self)
		add_child(hud)
	update_focus()

func create_piece(i,p):
	var s = sites[p.site]
	var b := RigidBody3D.new()
	b.collision_layer = 0
	b.collision_mask = 1
	b.freeze = true
	add_child(b)
	var spec = ITEMS["hot coffee"] if p.name in Jobs.DRINKS else ITEMS[p.name]
	var span: float = spec[1]
	p.id = i
	p.body = b
	p.holder = -1
	p.state = "new" if p.spawn else "stored"
	p.filled = false
	p.h = span*.7
	p.site = s.id
	if not blind:
		var n = handmade(p.name,spec[0]) if spec[0].begins_with("@") else Lib.make(spec[0])
		var size = Lib.size(n)
		n.scale = Vector3.ONE*span/maxf(.001,maxf(size.x,maxf(size.y,size.z)))
		b.add_child(n)
		n.rotation.y = PI
		if p.name in ["pan","pot"]:n.position.z=.052
		if p.name in Jobs.MEALS and p.name!="tomato soup":
			n.position.y=.026
			model(b,"restaurant_bits/plate_small",Vector3.ZERO,.035,PI,.31,.31)
	if p.name in ["eggs","ball","apple"]:
		var c := CollisionShape3D.new()
		c.shape = SphereShape3D.new()
		c.shape.radius = span*.47
		c.position.y = span*.47
		b.add_child(c)
	else:
		collision(b,U*p.h*.5,Vector3(span,p.h,span)*.84)
	pieces[i] = p
	b.visible = false
	b.position = s.pos
	if not p.spawn:
		s.stock.append(i)
		arrange(s)
	Yard.thing(b,p.name,{"use":true,"good":true,"size":Vector3.ONE*span})

func arrange(s):
	var k := 0
	for i in s.stock:
		var p = pieces[i]
		if p.state=="done" and p.get("put_at","")==s.id:
			p.body.visible=s.open
		if p.state!="stored":continue
		var x := .0
		var y := .0
		if s.type=="entry":y=.084-s.h
		elif s.type in ["cupboard","fridge"]:
			y = .64+floori(k/2.0)*.34-s.h
			if s.h+y>s.h-.07:y=.085-s.h
			x = .2*(1 if k%2 else -1)
		elif s.type=="drawer":
			y = -.31
			if p.name=="whisk":y+=.002
			x = .24*((k+1)%3-1)
		else:
			x = .24*((k+1)%3-1)
		if s.type=="entry":x=.03
		p.body.rotation.y=s.t.basis.get_euler().y
		p.body.position = s.t*Vector3(x,s.h+y,-.23+(.46*s.progress if s.type=="drawer" else 0.0))
		p.body.visible = s.open
		k+=1

func step_now():
	var j = jobs[active]
	return j.steps[j.i]

func current():
	var j = jobs[active]
	var a = step_now()
	var s = sites[a.site]
	var act = a.op
	var text = a.verb
	var hand := -1
	var where = s.pos
	if s.type in ["entry","cupboard","fridge"]:where=s.t*Vector3(0,1.17,0)
	if a.item>=0:
		var p = pieces[a.item]
		if p.holder<0:
			if p.state=="stored" and a.op!="take":
				act="recover"
				text="Take spare "+p.name
			if p.state=="loose":
				where = p.body.position + U*.08
				act = "recover"
				text = "Recover "+p.name
				s = {"id":p.name,"room":zone(where),"pos":where,"type":"floor","t":Transform3D.IDENTITY}
			else:
				s = sites[p.site]
				where = p.body.position+U*.06
			if p.state=="stored" and s.type in ["cupboard","drawer"] and not s.get("searched",false):
				s=search_next(s,a)
			if p.state=="new" and s.type=="entry":where=s.t*Vector3(0,1.15,-.15)
			if j.due>day:
				act="wait"
			elif not s.get("open",true):
				text = ("Find "+p.name) if s.type in ["cupboard","drawer"] and not s.get("searched",false) else ("Open "+s.id)
				act = "open"
				where = s.t*Vector3(0,minf(s.h,1.21),0)
			else:
				hand = hands.find(null)
				if hand<0:
					act = "drop"
					text = "Free one hand"
		else:
			hand = p.holder
			if a.op=="take":
				act="confirm"
				text="Use "+p.name
				where=cam.global_position-cam.global_basis.z*.63
				s={"id":p.name,"type":"held","room":here,"t":Transform3D.IDENTITY}
			elif not s.open:
				text = "Open "+s.id
				act = "open"
				hand = -1
	elif act=="use" and j.due>day:
		act = "wait"
	if s.type=="stove" and act!="take":where=s.t*Vector3(.18,.97,-.19)
	if act=="open":where=s.t*Vector3(0,minf(1.25,s.h),0)
	if s.id=="fridge" and act in ["open","use"]:
		where = s.t*Vector3(0,1.31,.05)
	if act not in ["take","open","recover","drop"]:
		where += s.t.basis*a.offset
	var key = "x" if hand<0 else ["zl","zr"][hand]
	if act=="drop": key="b"
	if act=="wait":key=""
	return {"site":s,"pos":where,"verb":text,"op":act,"button":key,"hand":hand,"a":a}

func route(goal: String):
	if goal==here:return null
	var queue = [goal]
	var found = {goal:true}
	for k in queue:
		for other in rooms[k].links:
			if other==here:return rooms[k].links[other]
			if not found.has(other):
				found[other]=true
				queue.append(other)
	return null

func update_focus():
	focus = current()
	var gate = route(focus.site.room)
	if gate!=null:
		var toward: Vector3 = (rooms[gate.b if gate.a==here else gate.a].p-rooms[here].p).normalized()
		if not gate.open:
			focus = {"site":gate,"pos":gate.pos,"verb":"Open door","op":"open","button":"x","hand":-1}
		else:
			focus["via"] = gate.pos + toward*.78
			focus["way"] = gate.id

func distance_to_work(p: Vector3) -> float:
	var gap: Vector3 = p - me.position
	var aim: Vector3 = (p-cam.global_position).normalized()
	return Vector2(gap.x,gap.z).length()+maxf(0,.93+aim.dot(cam.global_basis.z))*1.05

func wants() -> Array:
	if Yard.ended or focus.is_empty():return []
	var p: Vector3 = focus.get("via",focus.pos)
	var wish = {"what":focus.get("way","")+" "+str(active)+" "+focus.verb+" "+focus.site.id,"verb":focus.verb,"at":p,"radius":.24}
	if not focus.has("via"):
		wish.far = distance_to_work.bind(p)
		if focus.get("ready",false) and delay<=.14:
			wish.press = focus.button
	return [wish]

func close_to(q: Vector3) -> bool:
	var p: Vector3 = cam.global_position
	var d = q-p
	var gap := Vector2(d.x,d.z).length()
	if gap>reach or absf(d.y)>1.8:return false
	if -cam.global_basis.z.dot(d.normalized())<.68+Yard.hard*.11:return false
	var shoulder = p-U*clampf(-d.y,.16,.73)
	return shoulder.distance_to(q)<reach+.08

func walk(dt):
	var turn = Input.get_vector("look_left","look_right","look_up","look_down")
	aiming = aiming.lerp(turn,minf(1.0,dt*response))
	yaw -= aiming.x*dt*3.75
	pitch = clampf(pitch-aiming.y*dt*2.8,-1.34,1.24)
	me.rotation.y = yaw
	var move := Input.get_vector("left","right","forward","back")
	var v = me.global_basis*Vector3(move.x,0,move.y)*speed
	for s in friends:
		if s.room!=here:continue
		var towards=s.feet-me.position
		towards.y=0
		var dist=towards.length()
		if dist>1.35 or me.position.y>s.h:continue
		var dir=towards.normalized()
		var rate=v.dot(dir)
		if rate>0 and dist<.54 and s.flee<=day:
			if rate>speed*.92 and me.velocity.dot(dir)>speed*.8 and s.rest<day:
				hurt(.085+Yard.hard*.064,s.id+" got a fright!")
				s.flee=day+2.4
			v-=dir*rate
			v+=Vector3(-dir.z,0,dir.x)*rate*.78
		elif dist<.81 and rate>.5 and rate<speed*.67:
			Yard.did("sneak")
	var before = me.velocity*Vector3(1,0,1)
	var run = before.move_toward(v,inertia*dt)
	if v.dot(before)<-speed*speed*.81:Yard.did("skid")
	me.velocity = run + U*(me.velocity.y-17*dt)
	if me.is_on_floor() and Input.is_action_just_pressed("a"):me.velocity.y=springs
	me.move_and_slide()
	bob+=run.length()*dt*4.5
	cam.position.y = tall + sin(bob)*.013*move.length()
	cam.rotation.x = pitch
	var room=zone(me.position)
	if room!=here:rooms[here].left=true
	here=room
	if not blind and me.is_on_floor() and bob>stride:
		stride=bob+3.48
		sound.ring("walk",.88+speed*.09)
	if me.position.y< -3: fail("Fell out")

func toggle(s):
	s.open = not s.open
	if s.type!="door":s.panel.show()
	s.searched=true
	if not blind:sound.ring("clack",1.3 if s.open else .8)
	if s.type=="door":
		s.block.collision_layer = 1
	else: arrange(s)
	if s not in motions:motions.append(s)
	if s.open:
		if s.type in ["drawer","cupboard"]:
			var contents=[]
			for id in s.stock:
				var p=pieces[id]
				if p.state=="stored" and p.name not in contents:contents.append(p.name)
			say("No supplies here" if contents.is_empty() else "Found  "+", ".join(contents))
		Yard.did("open drawer" if s.type=="drawer" else "open")
		if s.type=="cupboard":Yard.did("chest")
	delay=.36

func animate(dt):
	for h in 2:impulse[h]=maxf(.0,impulse[h]-dt*2.6)
	for s in motions.duplicate():
		s.progress = move_toward(s.progress,float(s.open),dt*3.7)
		var k = smoothstep(.0,1.0,s.progress)
		if s.type=="door":
			s.node.position = s.t*(X*1.72*k)
			s.block.position=s.node.position
			if s.progress>=1.0:s.block.collision_layer=0
		elif s.type=="drawer":
			s.panel.position = s.t*(F*.46*k)
			arrange(s)
		elif s.type=="dishwasher":s.panel.transform=s.t.rotated_local(X,k*1.4)
		else:
			var hinge=-1 if s.type!="fridge" or (rooms.Kitchen.faces[0].t.affine_inverse()*s.t.origin).x<0 else 1
			s.panel.transform=s.t.translated_local(X*hinge*s.width*.5).rotated_local(U,hinge*k*1.68).translated_local(-X*hinge*s.width*.5)
		if s.progress==float(s.open):motions.erase(s)
	for h in 2:
		if hands[h]!=null:
			var b = hands[h].body
			var shift = sin(PI*impulse[h])
			var wide = tan(deg_to_rad(cam.fov*.5))
			b.position = cam.global_transform*Vector3((h*2-1)*(.442-.17*shift)*wide,(-.313+.09*shift)*wide,-.56-.13*shift)
			if carrying[h] and impulse[h]>0:
				var t=smoothstep(.0,.68,impulse[h])
				b.position=b.position.lerp(touch[h],t)+U*(.33*t*(1.0-t))
			elif impulse[h]>0:
				b.position=b.position.lerp(touch[h],shift*.81)
			b.rotation = Vector3(0,yaw+PI,0)
	if transfer:
		var u=1.0-smoothstep(.32,1.0,impulse[transfer.hand])
		var b=transfer.body
		b.position=transfer.from.lerp(transfer.to,u)+U*(.5*u*(1-u))
		if u>=1.0:
			b.visible=transfer.show
			transfer={}

func fail(why):
	Yard.died(why)
	Yard.over(false,why)
	if not blind:hud.queue_redraw()

func hurt(share,why):
	Yard.hurt(share,why)
	if not blind:sound.ring("alarm")
	say(why)
	if Yard.health<=0:fail(why)

func say(text):
	message = text
	until = day+2.4

func hold(p,hand):
	p.state = "held"
	p.holder = hand
	p.body.freeze = true
	p.body.collision_layer = 0
	p.body.visible = true
	loose.erase(p.id)
	hands[hand] = p
	Yard.did("carry")

func drop(h):
	if hands[h]==null:return
	var p = hands[h]
	p.holder = -1
	p.state = "loose"
	loose.append(p.id)
	hands[h] = null
	var b = p.body
	p.dropped = day
	b.position = me.position+U*.85
	b.freeze = false
	b.collision_layer = 8
	b.linear_velocity = me.velocity*.41 - me.global_basis.z*.89
	b.angular_velocity = me.global_basis.x*(-2.0)
	Yard.did("put down")
	if not blind:sound.ring("drop")
	delay=.36

func perform(c,hand):
	var wrist=hand if hand>=0 else maxi(0,hands.find(null))
	impulse[wrist]=1.0
	touch[wrist]=c.pos
	carrying[wrist]=c.op in ["take","recover"]
	if active==0:note_until=day+1.85
	var s = c.site
	if c.op=="open":
		toggle(s)
		return
	var a = c.a
	var source=hands[hand].body.position if hand>=0 and hands[hand]!=null else Vector3.ZERO
	if c.op=="confirm":
		if hand!=pieces[a.item].holder:return
	elif c.op in ["take","recover"]:
		var p = pieces[a.item]
		if hands[hand]!=null:return
		hold(p,hand)
		if c.op=="recover" and a.op!="take":
			delay=.36
			return
		if a.op=="take" and not p.spawn and s.type in ["drawer","cupboard","fridge"]:
			Yard.did("find hidden")
	elif a.item>=0:
		var p = pieces[a.item]
		if p.holder!=hand:return
		if a.op!="keep":
			hands[hand] = null
			p.holder = -1
			p.state = "done"
			p.body.position = s.pos + s.t.basis*(a.offset-F*.21)
			p.body.rotation = Vector3(0,s.t.basis.get_euler().y,0)
			p.body.visible = a.op=="place"
			if s.room!=sites[p.site].room and rooms[s.room].get("left",false):Yard.did("come back with it")
		elif s.type=="sink":p.filled = true
	if c.op!="confirm":change(s,a)
	if a.op in ["consume","place"]:
		var b=pieces[a.item].body
		if b.freeze:
			transfer={"hand":wrist,"from":source,"to":b.position,"body":b,"show":b.visible}
			b.position=source
			b.visible=true
	if not blind:
		var cue={"take":"take","pour":"pour","wash":"pour","crack":"clack","serve":"done","talk":"read","turn knob":"turn","put down":"drop","stir":"bubble"}.get(a.did,"tap")
		sound.ring("read" if active==0 else cue)
	if a.did:Yard.did(a.did)
	Make.sparkle(self,c.pos+U*.09,gold,.45)
	var j = jobs[active]
	j.due = day+a.wait
	j.burn = j.due+6.0-Yard.hard*3.0 if a.hot else -1.0
	delay=.41
	j.i+=1
	if not a.has("retry"):
		lines+=1
		Yard.gain(1.0/total,j.title+" / "+a.verb)
	if j.i==j.steps.size():
		say(j.title+"  -  done")
		if not blind:sound.ring("win" if lines==total else "done")
		if active>0 and active<jobs.size()-1:
			completed+=1
			if not blind:
				j.paper.modulate=Color("548561")
				var stroke=Make.new()
				stroke.color=Color("548561")
				stroke.box("paint",Vector3(0,1.286-active*.039,.076),Vector3(.362,.004,.003))
				sites.fridge.panel.add_child(stroke.node())
		if lines==total:
			if not blind:hud.queue_redraw()
			Yard.over(true,"Everyone ready")
			return
		next_job()
		if active==tasks.ask and not spoken:say("Gran wants a word!")
		if jobs[active].title=="Beat the rain":rain_deadline=day+66.0-24*Yard.hard

func next_job():
	for k in range(1,jobs.size()+1):
		var idx = (active+k)%jobs.size()
		if idx==jobs.size()-1 and completed<jobs.size()-2:continue
		if jobs[idx].i<jobs[idx].steps.size():
			active=idx
			return

func interact():
	if delay>0:return
	if release>=.4 or (focus.op=="drop" and Input.is_action_just_pressed("b")):
		release=.0
		drop(1 if hands[1]!=null else 0)
		return
	if reading>.4 and Input.is_action_just_pressed("y") and active>0:
		Yard.did("choose the way")
		next_job()
		delay=.27
		return
	var x = Input.is_action_just_pressed("x")
	var hand = 0 if Input.is_action_just_pressed("zl") else (1 if Input.is_action_just_pressed("zr") else -1)
	if not x and hand<0:return
	if hand>=0 and Input.is_action_pressed("r") and away>.29 and not focus.ready:
		handle_spare(hand)
		return
	if hand>=0 and hands[hand]!=null and hands[hand].name in ["fish","kibble"]:
		var wrong=sites["dog bowl" if hands[hand].name=="fish" else "cat bowl"]
		if here==wrong.room and close_to(wrong.pos):
			hurt(.14,"Wrong food for this pet")
			delay=.64
			return
	if focus.ready and focus.op not in ["wait","drop"]:
		if (focus.hand<0 and x) or (focus.hand>=0 and hand>=0):
			perform(focus,hand)
			return
	if x and focus.get("ready",false) and focus.op=="wait":
		say("Give it time")
		return
	if x:
		for s in sites.values():
			if s.room!=here:continue
			var p = s.pos
			if s.type=="fridge":p=s.t*Vector3(0,1.35,.08)
			if not close_to(p) or -cam.global_basis.z.dot((p-cam.global_position).normalized())<.8:continue
			if s.has("panel"):
				toggle(s)
				return
			if s.type in ["switch","sink","stove","pane"]:
				set_power(s,not s.on)
				delay=.35
				return
		for s in doors:
			if s.panel and (s.a==here or s.b==here) and close_to(s.pos) and absf((s.t.affine_inverse()*me.position).z)>.43:
				toggle(s)
				return

func _physics_process(dt):
	if Yard.ended:return
	day+=dt
	release = release+dt if Input.is_action_pressed("b") else .0
	reading = reading+dt if Input.is_action_pressed("select") else .0
	away = away+dt if Input.is_action_pressed("r") else .0
	tick+=1
	delay-=dt
	walk(dt)
	if Yard.ended:return
	animate(dt)
	if tick%3==0:family_tick(dt*3)
	everyday(dt)
	for j in jobs:
		if j.burn>0 and day>j.burn:
			Yard.did("burn")
			hurt(.23,"Burnt! Cutoff tripped")
			active=jobs.find(j)
			var retry = j.steps[j.i].duplicate()
			retry.verb="Restart with spare"
			retry.did="turn knob"
			retry.wait=3.5
			retry.hot=true
			retry.retry=true
			if j==jobs[1]:set_power(sites.range,false)
			j.steps.insert(j.i,retry)
			if not blind and j==jobs[1]:char_food()
			j.due=day+.5
			j.burn=-1.0
	if day>=limit:fail("Morning chime")
	if Yard.ended:return
	if tick%3==0 or delay<=0:
		update_focus()
		focus.ready = not focus.has("via") and close_to(focus.pos)
		if away>.29:
			var spare=spare_in_reach()
			inspect="Grip  /  "+spare.name if spare!=null else "Aim to set down"
		else:inspect=""
		interact()
		if delay>.3 and not Yard.ended:
			update_focus()
	if not blind and (tick%2==0 or Yard.ended):
		for s in sites.values():
			if not s.has("panel") or not s.open:continue
			var eye=s.panel.to_local(cam.global_position)
			s.panel.visible=absf(eye.z)>.18 or absf(eye.x)>s.width*.63 or eye.y>s.h+.1
		pose()
		hud.queue_redraw()


const BODIES = [
	["Satsuma","fc8642",1.34,2.23,12.5,4.6,1.35,74],
	["Teacup","38c5b6",1.22,2.43,15.8,5.1,1.31,78],
	["Pelican","e0e3ea",1.62,1.96,9.2,4.1,1.49,68],
	["Gumdrop","f6a9a6",1.42,2.35,13.2,5.0,1.33,72],
	["Hickory","ae7551",1.52,2.07,9.9,4.3,1.46,70],
	["Bumble","edb536",1.27,2.51,15.2,5.3,1.37,80],
	["Ferry","699ed7",1.56,2.18,11.2,4.5,1.42,74],
	["Pesto","89af4c",1.38,2.3,12.4,4.8,1.39,76]
]
var touch := [Vector3.ZERO,Vector3.ZERO]
var carrying := [false,false]
var transfer := {}
var note_until := .0
var response := 1.0
var release := .0

func robot():
	loadout = r.randi()%8
	var b=BODIES[loadout]
	chassis=Color(b[1])
	tall=b[2]+clampf(Yard.feel.get("height",.0),-.05,.12)
	speed=b[3]*Yard.feel.get("run",1.0)
	inertia=b[4]*clampf(Yard.feel.get("brake",1.0),.8,1.4)
	springs=b[5]*sqrt(Yard.feel.get("jump",1.0))
	reach=b[6]
	response=r.randf_range(11.0,27.0)/clampf(Yard.feel.get("lag",1.0),.85,1.4)

func hands_view():
	for i in 2:
		var side=i*2-1
		var m=Make.new()
		m.color=ink
		m.tube("metal",F*.04,F*.28,.057,16,.088)
		m.ball("metal",F*.034,.063)
		m.color=chassis
		m.tube("paint",F*.072,F*.22,.071,16,.093)
		m.box("paint",Vector3.ZERO,Vector3(.134,.084,.125),.031)
		m.color=cream
		m.tube("paint",F*.088,F*.103,.078,16,.08)
		m.box("paint",U*.042,Vector3(.084,.018,.077),.008)
		m.color=ink
		m.box("metal",U*.053,Vector3(.064,.009,.054),.003)
		m.color=Color("74f9cb")
		m.box("glow",U*.06,Vector3(.035,.007,.019))
		var wrist=node(cam)
		var shell=m.node()
		shell.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		wrist.add_child(shell)
		var fingers=[]
		for k in 4:
			var seg=Make.new()
			seg.color=ink
			seg.ball("metal",Vector3.ZERO,.019)
			seg.tube("metal",Vector3.ZERO,-F*.06,.016)
			seg.color=cream
			seg.box("paint",-F*.033,Vector3(.037,.038,.05),.013)
			seg.color=ink
			seg.ball("metal",-F*.063,.017)
			seg.color=chassis
			seg.tube("paint",-F*.06,-F*.095-U*.017,.018)
			seg.color=ink
			seg.ball("paint",-F*.095-U*.017,.017)
			var n=seg.node()
			n.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			wrist.add_child(n)
			n.position=Vector3((k-1)*.043,0,-.06) if k<3 else Vector3(-side*.057,-.019,-.013)
			fingers.append(n)
		var arm=Make.new()
		arm.color=ink
		arm.tube("metal",Vector3.ZERO,F,.054)
		arm.color=chassis
		arm.tube("paint",F*.47,F*.96,.073,16,.092)
		arm.color=gold
		arm.tube("metal",F*.53,F*.55,.077)
		var link=arm.node()
		link.cast_shadow=GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		cam.add_child(link)
		grips.append([wrist,fingers,link])

func pose():
	for i in 2:
		var side=i*2-1
		var wrist=grips[i][0]
		var a=sin(PI*impulse[i])
		var holding=hands[i]!=null
		var b=tan(deg_to_rad(cam.fov*.5))
		wrist.position=Vector3(side*(.348-.12*a)*b,(-.287+.012*side*sin(bob)+.08*a)*b,-.43-a*.17)
		wrist.rotation=Vector3(.35+.4*a,side*.48,-side*(.29+.23*a) if not holding else side*1.83)
		if holding:
			wrist.position+=Vector3(side*.054,-.017,-.026)
			wrist.rotation.x+=.25
		var link=grips[i][2]
		link.visible=impulse[i]>.02
		if link.visible:
			var site=cam.to_local(touch[i])
			if site.z<-.15:
				var place=site+Vector3(side*.044,.015,.117)
				var out=smoothstep(.0,.36,1-impulse[i])*smoothstep(.0,.54,impulse[i])
				wrist.position=wrist.position.lerp(place,out)
			var shoulder=Vector3(side*.26,-.34,.01)
			var axis=shoulder-wrist.position
			var back=Basis.looking_at(-axis.normalized(),U)
			wrist.basis=wrist.basis.slerp(back,a*.68)
			link.transform=Transform3D(back.scaled_local(Vector3(1,1,maxf(.01,axis.length()-.128))),wrist.position+axis.normalized()*.128)
		for k in 4:
			var curl=.58 if holding else .35+a*.4
			grips[i][1][k].rotation = Vector3(-curl,0,0) if k!=3 else Vector3(.18,-side*(.79-.4*curl),side*.4)


var cooking
var flip_time := .0
var spill_marks := []
var open_windows := []
var stumble := .0
var sound
var stride := .0
var inspect := ""
var away := .0
var wet_warning := .0
var warn := ""
var spoken := false
var was_room: String
var scene_request := .0
var rain_deadline := -1.0

func prep_house():
	if "windows" not in tasks.selected:open_windows.append(sites["Kitchen window"])
	if "wake" in tasks.selected:
		set_power(sites["Nursery light"],true)
		sites.Pip.rest=10000
	if "spill" in tasks.selected:
		puddle(sites.spill.pos)
	if "windows" in tasks.selected:
		for j in jobs:
			for a in j.steps:
				if a.site.ends_with(" window"):
					var w=sites[a.site]
					if w not in open_windows:open_windows.append(w)
	for id in sites:
		var s=sites[id]
		if s.type=="pane":set_power(s,s in open_windows)
	if not blind:
		workshop(tasks)
		for i in range(1,jobs.size()-1):
			var f=plaque(sites.fridge.panel,jobs[i].title,Vector3(0,1.286-i*.039,.071),.034,ink)
			f.font=Lib.font("fonts/patrickhand-regular")
			jobs[i].paper=f
		for j in jobs:
			for a in j.steps:
				var s=sites[a.site]
				if s.type=="plant" and a.did=="pour":
					s.dry=plaque(s.node,"DRY",Vector3(0,.5,.02),.12,Color("ff9943"))
					s.dry.outline_size=13
					s.dry.billboard=BaseMaterial3D.BILLBOARD_ENABLED
		if "lamp" in tasks.selected:night_light.hide()

func set_power(s,on):
	s.on=on
	match s.type:
		"switch":
			light_on[s.room]=not on
			if not blind:
				lamps[s.room].visible=not on
				switches[s.room].rotation.x=.42 if on else -.42
		"sink":
			s.until=day+6.0 if on else .0
			if not blind:s.flow.visible=on
		"stove":
			s.until=day+12 if on else .0
			if not blind:
				s.heat.visible=on
				s.glow.visible=on
		"pane":
			if not blind:
				var sash=windows.get(s.room)
				if sash:sash.position.y=.39 if on else 0.0
				s.handle.rotation.z=.61 if on else 0.0

func plate_position(s,a,p):
	var rel=a.offset-F*.21
	match s.type:
		"stove":
			rel=Vector3(.19,.012,-.19) if p.name in ["pan","pot"] else Vector3(-.225,.012,-.21)
		"cupboard","drawer":
			if s.type=="cupboard":rel.y=.635-s.h
			elif s.id=="end table" and p.name in Jobs.DRINKS:rel.z=-.37
		"sink":rel=Vector3(-.31,-.14,-.37)
		"line":rel=Vector3(0,-.23,-.02)
		"bed":rel.y+=.015
		"bowl":rel.y=-.05
		"coffee":
			if p.name=="mug":rel=Vector3(.16,.005,-.18)
		"board":rel.y=.035
		"sofa":rel.y=.016
	return s.t*(rel+U*s.h)

func change(s,a):
	var j=jobs[active]
	var p=pieces.get(a.item)
	if s.type=="person":
		s.rest=day+2.3
		if a.verb=="Hear Gran out":
			j.title=tasks.extra_title
			if not blind:j.paper.text=j.title
			scene_request=day+4
			spoken=true
			say("Gran: "+j.title)
		else:say(s.id+" says thanks")
	if s.type=="stove":
		if a.hot:set_power(s,true)
		if a.did=="cook":set_power(s,false)
		if a.did=="flip":flip_time=.58
		if not blind:
			if a.op=="consume" and cooking==null:
				cooking=meal_model(tasks.meal)
			if a.did=="cook" or a.hot:
				if not cooking:cooking=meal_model(tasks.meal)
				cooking.visible=true
			if a.did=="put down" and cooking:cooking.position=Vector3(-.225,.961,-.21)
			if a.op=="take" and cooking:cooking.hide()
	if s.type=="sink":
		set_power(s,true)
		s.until=day+1.73
		if p!=null:p.filled=p.name in ["can","kettle","jug","vase"]
	if s.type=="pane":set_power(s,false)
	if s.type=="switch":set_power(s,a.verb=="Switch off first")
	if s.type in ["washer","dishwasher","entry"]:
		if a.verb.begins_with("Shut") or a.verb.begins_with("Close"):
			if s.open:toggle(s)
		elif a.did=="open" and not s.open:toggle(s)
		elif a.did=="wash":s.on=true
		if not blind and s.type!="entry":
			s.pilot.visible=s.on
	if s.type=="lamp" and not blind:night_light.show()
	if s.type=="spill":
		for spill in spill_marks:
			if spill.pos.distance_to(s.pos)<1.0:
				spill.active=false
				spill.node.hide()
	if s.type=="plant" and not blind:
		if s.has("dry"):s.dry.hide()
		model(s.node,"mixed_bag_1/flax_flower_b",Vector3(.08,.12,-.18),.46)
	if s.type=="bowl":
		if a.did=="command":
			var pet=sites.Fig if s.id=="cat bowl" else sites.Milo
			pet.rest=0.0
			pet.destination=s.pos+s.t.basis.z*.47-U*s.h
			pet.requested=true
		if not blind and a.did in ["pour","serve"]:
			var m=Make.new()
			m.color=Color("6bcbea") if a.did=="pour" else Color("bd6337")
			m.ball("paint",-U*.04-F*.235,.142,.19)
			s.node.add_child(m.node())
	if p!=null:
		if a.op=="take":
			if p.spawn:
				for other in pieces.values():
					if other.state=="done" and other.get("put_at","")==s.id and other.name in ["plate","bowl","mug","bread","dough","shirt","cake"]:
						other.body.hide()
			if s.type=="drawer" and s.open:toggle(s)
			if s.type in ["fridge","cupboard"] and s.open:
				if j.i+1==j.steps.size() or j.steps[j.i+1].site!=s.id:toggle(s)
		elif a.op=="place":
			p.put_at=s.id
			p.body.position=plate_position(s,a,p)
			if p.name=="ball" and a.did=="roll a ball":
				p.body.freeze=false
				p.body.collision_layer=8
				p.body.linear_velocity=s.t.basis.z*2.4
				p.body.angular_velocity=s.t.basis.x*14.0
			if s.type=="cupboard":
				if p.id not in s.stock:s.stock.append(p.id)
				if s.open:toggle(s)
				p.body.hide()
			if not blind:
				if p.name=="quilt":p.body.get_child(0).scale*=Vector3(6.4,1.2,5.6)
				if p.name=="wet shirt":p.body.get_child(0).rotation.x=PI*.5
				if p.name=="shirt" and s.type=="iron":
					p.body.get_child(0).scale*=Vector3(1.85,1,1.54)
		elif a.op=="consume" and p.name=="flowers" and not blind:
			model(s.node,"mixed_bag_1/flax_flower_b",Vector3(0,.16,-1.07),.39)
	if a.did=="wash" and s.type=="washer":s.on=true
	if a.site=="iron" and not blind:
		s.hot.visible=a.hot
		s.tool.position.x=-.18 if a.hot else .39
	if s.type=="coffee" and not blind:
		s.lit.visible=a.wait>0
	if j.i+1<j.steps.size():
		var following = j.steps[j.i+1]
		if following.op=="take":
			var out=pieces[following.item]
			if out.spawn:
				var to=sites[following.site]
				out.body.position=to.pos-to.t.basis.z*.21
				if to.type=="stove":out.body.position=to.t*Vector3(-.225,.924,-.21)
				if to.type=="washer":out.body.position=to.t*Vector3(0,.36,-.08)
				if to.type=="coffee":out.body.position=to.t*Vector3(.16,.91,-.18)
				if to.type=="board":out.body.position.y+=.04
				if to.type=="iron":out.body.position.y+=.01
				out.body.visible=to.type not in ["stove","coffee"]
				if to.type=="board": 
					for base in pieces.values():
						if base.get("put_at","")==to.id and base.name in ["bread","cake","dough"]:base.body.hide()

func meal_model(id):
	var n=node(node(self,sites.range.t))
	n.position=Vector3(.19,1.028 if id=="tomato soup" else .955,-.19)
	if id not in ["omelette","tomato soup"]:
		var f = Lib.make(ITEMS[id][0])
		var extent=Lib.size(f)
		f.scale=Vector3.ONE*.205/extent[extent.max_axis_index()]
		n.add_child(f)
		return n
	var m=Make.new()
	var col=Color("f4b841") if id!="tomato soup" else Color("cb5e2e")
	m.color=col
	m.ball("paint",Vector3.ZERO,.106,.15)
	m.color=cream
	for i in 4:
		m.ball("paint",Vector3(.065*cos(i*1.7),.009,.065*sin(i*1.7)),.022,.3)
	m.color=Color("5c8b43")
	for i in 5:m.box("paint",Vector3(.038*cos(i*1.25),.018,.037*sin(i*1.25)),Vector3(.017,.009,.027))
	n.add_child(m.node())
	return n

func char_food():
	if cooking:cooking.hide()
	cooking=null
	Make.puff(self,sites.range.pos+U*.15,Color("594139"),.8)

func puddle(at):
	var n=node(self)
	n.position=Vector3(at.x,.009,at.z)
	if not blind:
		var m=Make.new()
		m.color=Color("df712d")
		for i in 7:
			m.ball("shiny",Vector3(.28*cos(i*2.1)*i/6,.0,.22*sin(i*2.1)),.33-i*.036,.017)
		n.add_child(m.node())
	spill_marks.append({"node":n,"pos":n.position,"active":true})
	Yard.thing(n,"spill",{"hurts":true,"use":true,"size":Vector3(.63,.02,.59)})

func everyday(dt):
	if flip_time>0:
		flip_time=maxf(.0,flip_time-dt)
		if not blind and cooking:
			var t=flip_time/.58
			cooking.position.y=.955+.31*4.0*t*(1-t)
			cooking.rotation.x=t*TAU
	if tick%5!=0:return
	if not blind and was_room!=here:
		if lamps.has(was_room):lamps[was_room].shadow_enabled=false
		lamps[here].shadow_enabled=true
		was_room=here
	warn=""
	for h in hands:
		if h and (h.name in Jobs.DRINKS or h.filled):
			if me.velocity.y>2.0 and wet_warning<day:
				puddle(me.position)
				hurt(.082,"Spilled while jumping")
				wet_warning=day+3.0
	for key in ["tap","basin","range"]:
		var s=sites[key]
		if not s.on:continue
		if day>s.until:
			set_power(s,false)
			if key!="range":
				puddle(s.pos+s.t.basis.z*.57)
				hurt(.09,"Tap overflowed")
			elif not jobs[1].burn>0:hurt(.12,"Unattended hob")
	if "windows" in tasks.selected and rain_deadline>0:
		if not open_windows.any(func(w):return w.on):rain_deadline=-1
		elif day>rain_deadline:
			hurt(.19,"Rain through the window")
			rain_deadline=-1
	for s in spill_marks:
		if s.active and s.pos.distance_to(me.position)<.5 and me.velocity.length()>1.45 and stumble<day:
			stumble=day+2.5
			me.velocity*=1.46
			hurt(.065,"Skidded on a spill")
	for i in loose.duplicate():
		var p=pieces[i]
		var b=p.body
		if b.position.y< -1.0 or (b.position.y<.22 and day>p.dropped+.2 and p.name in ["eggs","plate","mug","old mug","used plate","bowl","vase","bulb"]+Jobs.DRINKS):
			b.freeze=true
			b.collision_layer=0
			p.state="stored"
			b.rotation=Vector3.ZERO
			loose.erase(i)
			Yard.did("break")
			Make.bits(self,b.position,cream,.48)
			hurt(.13,"Broken! Fetch a spare")
			var s=sites[p.site]
			if i not in s.stock:s.stock.append(i)
			arrange(s)
	for s in friends:
		if day>3.0 and s.room==here and me.position.distance_to(s.feet)<1.7:
			warn="Slow near "+s.id
	if rain_deadline>day:warn="Rain in %d s" % ceili(rain_deadline-day)
	for j in jobs:
		if j.burn>0 and j!=jobs[active]:
			warn="HEAT   %d s" % ceili(j.burn-day)
	if not blind and tick%16==0 and sites.range.on:
		Make.puff(self,sites.range.t*Vector3(.19,1.06,-.19),cream,.149)


func search_next(s,a):
	if a.has("search"):
		var previous=sites[a.search]
		if not previous.get("searched",false):return previous
	var best=s
	var dist=INF
	for t in sites.values():
		if t.room!=s.room or t.type!=s.type or t.get("searched",false):continue
		var d=me.position.distance_squared_to(t.pos)
		if d<dist:
			dist=d
			best=t
	a.search=best.id
	return best

func spare_in_reach():
	var best=null
	var score=.87
	for p in pieces.values():
		if p.state not in ["loose","stored"] or (p.state=="stored" and not sites[p.site].open):continue
		var to=p.body.position+U*.067
		if zone(to)!=here or not close_to(to):continue
		var angle=-cam.global_basis.z.dot((to-cam.global_position).normalized())
		if angle>score:
			best=p
			score=angle
	return best

func handle_spare(h):
	var p=hands[h]
	if p==null:
		p=spare_in_reach()
		if not p:return
		hold(p,h)
		Yard.did("take")
		if not blind:sound.ring("take")
	else:
		var from=cam.global_position
		var q=PhysicsRayQueryParameters3D.create(from,from-cam.global_basis.z*(reach+.15),1)
		var hit=get_world_3d().direct_space_state.intersect_ray(q)
		if hit.is_empty() or hit.normal.y<.85:
			say("Aim at a flat surface")
			return
		hands[h]=null
		p.state="loose"
		p.holder=-1
		p.dropped=day
		p.body.position=hit.position+U*.036
		p.body.rotation=Vector3(0,yaw+PI,0)
		p.body.collision_layer=8
		p.body.linear_velocity=Vector3.ZERO
		p.body.angular_velocity=Vector3.ZERO
		p.body.freeze=false
		loose.append(p.id)
		Yard.did("put down")
		if not blind:sound.ring("drop")
	impulse[h]=1
	carrying[h]=hands[h]!=null
	touch[h]=p.body.position
	delay=.41

