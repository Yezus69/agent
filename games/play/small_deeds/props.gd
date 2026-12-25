extends RefCounted

const MODELS = {
	"piggy":["piggy_bank/money_pig_ac2136e1",0.6], "coop":["bird_house/final_birdhouse_26643044",0.85],
	"helm":["ship wheel", 1.25],
	"lever":["platformer/lever_floor_base_red", 0.9],
	"chest":["dungeon_remastered/chest_gold", 0.82],
	"drum":["drum/drum_9860c003", 1.0],
	"pump":["tools_equipment/tire_pump", 1.2],
	"mug":["adventurers_2.0/mug_empty", 0.47],
	"duck":["mini_game_variety/duck", 0.74],
	"bolt":["bolt", 1.0],
	"grate":["fantasy_props_megakit/cage_small", 1.35],
	"fox":["ultimate_modular_ruins/statue_fox", 1.83],
	"door":["prototype_bits/door_a", 2.2],
	"cake":["junkfood/cake", 0.67],
	"hatch":["hatch", 1.9],
	"apple":["ultimatefood/apple", 0.33],
	"crow":["crow/low_poly_crow_2e24c954", 0.87],
	"knobs":["knobs", 1.0],
	"plate":["plate", 0.1],
	"relay":["platformer/lever_floor_base_blue", 0.93],
	"stamp":["gift/gift_box_0dedd3a8", 0.72],
	"valve":["valve/bronze_valve_4f0c61a3", 0.72],
	"towel":["towel/cole_hardware_dishtowel_bluewhite", 0.22],
	"radio":["radio/radio_9702c1f4", 0.65],
	"pan":["restaurant_bits/pan_b", 0.21],
	"anchor":["anchor/anchor_1629fdc6", 1.08],
	"rod":["fishing_rod/fishing_rod_2da0c2b9", 1.56],
	"ding":["bell/desk_bell_mqtt_ringer_e20f8582", 0.54],
	"keys":["xylophone/oval_xylophone", 0.32],
	"gift":["gift/gift_167f7a55", 0.85],
	"lute":["mixed_bag_1/guitar_a", 1.1],
	"clock":["electronics_appliances/mantel_clock_01", 0.83],
	"egg":["ultimatefood/egg_whole", 0.47],
	"drawer":["drawer", 1.0],
	"pup":["mini_game_variety/dog", 1.01],
	"horn":["horn/viking_horn_stylized_43413df1", 0.42],
	"coin":["dungeon_remastered/coin", 0.62],
	"kettle":["food_and_utensils/teapot_11", 0.59],
	"scope":["telescope/telescope_5c5bc5a4", 1.81],
	"flag":["medieval_hexagon/flag_red", 2.33],
	"camera":["mixed_bag_1/instantcamera", 0.67],
	"till":["electronics_appliances/cashregister_01", 0.75],
	"bear":["mini_game_variety/bear", 1.34],
	"sluice":["platformer/lever_floor_base_yellow", 1.0],
	"hearth":["survival/bonfire", 0.53],
	"book":["adventurers_2.0/spellbook_open", 0.32],
	"ball":["mini_game_variety/ball_teamred", 0.65],
	"train":["toy_train/happy_engine", 0.65],
	"pot":["ultimate_modular_ruins/pot1", 0.76],
	"chime":["holiday_bits/bell_decorated", 0.75],
	"locks":["lock/padlock_808d6f53", 0.7],
	"robot":["toy_robot/build_a_robot", 0.85],
	"chick":["chicken/chicken_walkcycle_17a2a56e", 0.76],
	"car":["toy/toy_car_8225fc44", 0.72],
	"post":["mailbox/week_9_5_mailbox_45204976", 1.55],
	"jar":["fantasy_props_megakit/pot_1_lid", 0.67],
	"toast":["kitchen_fixtures/toaster001", 0.57],
	"juice":["ultimatefood/apple_green", 0.51],
	"echo":["drum/medieval_drum_free_cec0126b", 0.91],
	"piano":["piano/piano_aafcb756", 0.21],
	"boat":["toy_boat/speed_boat", 0.54],
	"stack":["toy/toy_tower_e8cd528c", 0.9],
	"plant":["ultimatehomeinterior/houseplant_1", 0.83],
	"can":["watering_can/watering_can_8e397c30", 0.55],
	"plank":["resource_bits/wood_plank_a", 0.18],
	"saw":["rpg_tools_bits/saw", 0.35],
	"lock":["lock/padlock_15da0ec3", 0.73],
	"key":["modular_platformer/key", 0.29],
	"fire":["survival/bonfire", 0.49],
	"torch":["dungeon_remastered/torch_lit", 0.88],
	"gong":["holiday_bits/bell", 0.92],
	"stone":["stylized_nature_megakit/pebble_round_1", 0.34],
	"leaves":["leaves", 0.3],
	"broom":["tools_equipment/wooden_broom", 1.18],
	"cleat":["toy_boat/coast_guard_boat", 0.65],
	"rope":["rpg_tools_bits/rope_bundle_a", 0.32],
	"coil":["rpg_tools_bits/rope_bundle_b", 0.44],
	"hook":["anchor/anchor_1629fdc6", 0.64],
	"house":["bird_house/final_birdhouse_26643044", 0.82],
	"hammer":["rpg_tools_bits/hammer", 0.64],
	"baker":["adventurers_2.0/ranger", 1.6],
	"milk":["holiday_bits/milk", 0.59],
	"rabbit":["sushirestaurantkit/rabbit", 1.04],
	"carrot":["restaurant_bits/food_ingredient_carrot", 0.57],
	"vase":["fantasy_props_megakit/vase_2", 0.77],
	"flower":["mixed_bag_1/flax_flower_a", 0.72],
	"soup":["restaurant_bits/pot_a", 0.39],
	"spoon":["kitchen_objects/woodenspoon001", 0.52],
	"sign":["sign", 1.0],
	"brush":["paint_brush/paint_brush_from_poly_by_google_6c370816", 0.57],
	"dish":["dungeon_remastered/plate", 0.16],
	"sponge":["food_and_utensils/sponge_1", 0.24],
	"lamp":["furniture_bits/lamp_table", 0.9],
	"bulb":["lighting/lightbulb_led", 0.49],
	"pizza":["ultimatefood/pizza", 0.12],
	"cheese":["restaurant_bits/food_ingredient_cheese", 0.36],
	"cannon":["ultimate_platformer/cannon", 0.79],
	"shot":["ultimate_platformer/cannonball", 0.47],
	"cup":["ultimaterpg/chalice", 0.54],
	"teapot":["food_and_utensils/teapot_10", 0.46],
	"pumpkin":["halloween_bits/pumpkin_orange", 0.73],
	"knife":["rpg_tools_bits/knife", 0.56],
	"stag":["ultimate_modular_ruins/statue_stag", 1.93],
	"crown":["ultimaterpg/crown2", 0.39],
	"tuner":["radio/radio_9702c1f4", 0.64],
	"wrench":["rpg_tools_bits/wrench_a", 0.66],
	"stew":["restaurant_bits/pot_large", 0.45],
	"spice":["dungeon_remastered/bottle_a_brown", 0.53],
	"pond":["mini_game_variety/duck", 0.78],
	"bread":["ultimatefood/bread", 0.44],
	"basket":["containers_storage/wicker_basket_01", 0.4],
	"fruit":["ultimatefood/apple", 0.47],
	"grill":["restaurant_bits/pan_b", 0.25],
	"tongs":["rpg_tools_bits/tongs", 0.64],
	"coals":["survival/bonfire", 0.5],
	"pail":["rpg_tools_bits/bucket_metal", 0.62],
	"bowl":["restaurant_bits/pot_b", 0.42],
	"whisk":["kitchen_objects/whisk001", 0.68],
	"snare":["ultimate_animated_animals/fox", 0.98],
	"pliers":["tools_equipment/pliers", 0.56],
	"dig":["dig", 0.35],
	"shovel":["rpg_tools_bits/shovel", 1.1]
}

const Make = preload("res://kit/items_make.gd")
const Marks = preload("res://kit/marks.gd")
const FLOOR = ["plate","grate","door","hatch","baker","rabbit","bear","pup","chick","fox","stag","scope","post","flag","snare","leaves","dig","pond","anchor","cleat","hearth","fire","coals","drawer","bolt"]
const STAND = ["helm","pump","lever","locks","sluice","relay","lock","gong","valve","chime","knobs","lamp","duck","crow","drum","echo","house","till","coin","camera","rod","bell","chest","pot","boat","ball","car","lute","robot","jar","vase","plant","sign","horn","star"]
const WOOD = Color("9b4c31")
const IRON = Color("334161")
const GOLD = Color("ffb730")
const CREAM = Color("ffeaaa")
const RED = Color("ee4553")
const BLUE = Color("15a5ba")

static func build(scene,desk,what,up:=0.97):
	var holder = scene.group(desk,Vector3.UP*up)
	var info = MODELS.get(what,["mini_game_variety/star",0.6])
	var m = Make.new()
	var fixed = Make.new()
	var item

	match what:
		"helm":
			fixed.color = WOOD
			fixed.box("wood",Vector3(0,0.37,-0.24),Vector3(0.22,0.8,0.28))
			fixed.color = GOLD
			fixed.tube("gold",Vector3(0,0.72,-0.42),Vector3(0,0.72,0.21),0.16)
			holder.position.y += 0.72
			m.color = WOOD
			m.ring("wood",Transform3D(Basis(Vector3.RIGHT,PI/2),Vector3.ZERO),0.49,0.078)
			for j in 8:
				var axis := Vector3(sin(j*PI/4),cos(j*PI/4),0)
				m.color = WOOD if j!=0 else RED
				m.tube("wood",Vector3.ZERO,axis*0.72,0.05,8)
				m.color = GOLD
				m.ball("gold",axis*0.61,0.063,1,8)
				m.ball("gold",axis*0.49+Vector3.BACK*0.086,0.032,1,6)
		"lever","sluice","relay":
			fixed.color = IRON
			fixed.box("metal",Vector3(0,0.1,0),Vector3(0.64,0.2,0.74))
			fixed.color = GOLD
			fixed.tube("gold",Vector3(-0.22,0.2,0),Vector3(0.22,0.2,0),0.16)
			m.color = CREAM
			m.tube("metal",Vector3(0,0.18,0),Vector3(0,0.9,0),0.067)
			m.color = RED if what=="lever" else BLUE
			m.ball("shiny",Vector3(0,0.93,0),0.19)
			holder.rotation.x = -0.4
		"plate":
			m.color = BLUE
			m.turned("metal",Vector3.ZERO,[[0,0],[0.89,0],[0.79,0.1],[0,0.1]])
			m.color = GOLD
			m.ring("glow",Vector3.UP*0.11,0.72,0.056)
			m.cut("glow",Transform3D(Basis(Vector3.RIGHT,-PI/2),Vector3.UP*0.12),Make.star(0.56,0.7,9),0.02)
		"knobs","sign":
			fixed.color = WOOD
			fixed.box("wood",Vector3(0,0.44,-0.14),Vector3(1.59,0.83,0.23))
			fixed.color = CREAM
			fixed.box("paint",Vector3(0,0.44,0),Vector3(1.47,0.7,0.09))
			if what=="knobs":
				for j in 3:
					m.color = [BLUE,RED,GOLD][j]
					m.tube("shiny",Vector3((j-1)*0.45,0.44,0),Vector3((j-1)*0.45,0.44,0.21),0.18)
			else:
				m.color = RED
				m.cut("paint",Vector3(0,0.43,0.055),Make.heart(0.28),0.035)
				holder.scale.x = 0.01
		"bolt","hatch","door":
			for x in [-0.84,0.84]:
				fixed.color = IRON
				fixed.box("wood",Vector3(x,1.12,0),Vector3(0.17,2.24,0.32))
				fixed.color = GOLD
				fixed.ball("gold",Vector3(x,2.28,0),0.12)
			fixed.color = RED
			fixed.box("wood",Vector3(0,2.09,0),Vector3(2.04,0.24,0.38))
			if what=="bolt":
				fixed.color = BLUE
				fixed.planks(Vector3(0,1,0),1.55,2,0.16,7)
				for x in [-0.52,0,0.52]:
					fixed.color = IRON
					fixed.box("metal",Vector3(x,1.04,0.24),Vector3(0.18,0.35,0.24))
				m.color = GOLD
				m.box("gold",Vector3(0,1.04,0.21),Vector3(1.35,0.15,0.12))
				m.tube("gold",Vector3(-0.25,1.04,0.22),Vector3(-0.25,1.04,0.55),0.069)
			else:
				m.color = BLUE
				holder.position.x = -0.76
				m.planks(Vector3(0.76,0.97,0),1.46,1.92,0.15,6)
				m.color = GOLD
				m.ball("gold",Vector3(1.31,1,0.16),0.11)
				m.color = CREAM
				m.cut("paint",Vector3(0.76,1.28,0.12),Make.star(0.35,0.7,8),0.05)
				if what=="hatch":
					var hen = scene.model_at(desk,"chicken/chicken_walkcycle_17a2a56e",Vector3(0,0,-0.75),0.8,PI)
					holder.set_meta("hen",hen)
		"chest":
			fixed.color = WOOD
			fixed.box("wood",Vector3(0,0.26,0),Vector3(1.33,0.52,0.88))
			fixed.color = GOLD
			for x in [-0.49,0.49]:
				fixed.box("gold",Vector3(x,0.26,0),Vector3(0.1,0.55,0.95))
			fixed.cut("gold",Vector3(0,0.29,0.47),Make.heart(0.17),0.04)
			holder.position += Vector3(0,0.56,-0.43)
			m.color = RED
			m.box("wood",Vector3(0,0.15,0.43),Vector3(1.36,0.31,0.95),0.11)
			m.color = GOLD
			for x in [-0.49,0.49]:
				m.box("gold",Vector3(x,0.15,0.43),Vector3(0.11,0.37,0.99))
		"drawer":
			fixed.color = RED
			fixed.box("wood",Vector3(0,0.62,0),Vector3(1.49,1.24,0.8))
			for y in [0.25,0.63,1.01]:
				var q = m if y>1 else fixed
				q.color = WOOD
				q.box("wood",Vector3(0,y,0.23),Vector3(1.35,0.34,0.54))
				q.color = GOLD
				q.ball("gold",Vector3(0,y,0.59),0.088)
		"leaves","dig":
			for j in 21:
				var v := Vector3(sin(j*2.4)*0.58,0.03+0.025*(j%3),cos(1.45*j)*0.44)
				m.color = [GOLD,RED,Color("bc7131")][j%3] if what=="leaves" else WOOD
				m.ball("clay",v,0.14 if what=="leaves" else 0.25,0.22 if what=="leaves" else 0.79,6)
		_:
			item = scene.model_at(holder,info[0],Vector3.ZERO,info[1],PI)
			var s := Lib.size(item)
			var span := maxf(s.x,s.z)
			var cap: float = {"can":0.8,"stone":0.5,"rope":0.78,"spoon":0.8,"whisk":0.81,"sponge":0.53,"teapot":0.68}.get(what,1.52 if up<1 else 1.1)
			if span>cap:
				item.scale *= cap/span
			if what in ["plank","keys","piano","saw","brush","tongs","whisk","spoon"] and s.z>s.x:
				item.rotation.y = PI/2
			if what in ["bear","chick","baker","pup","duck","crow","rabbit","pond","snare"]:
				Lib.play(item,"idle")
				holder.set_meta("actor",item)
			if what in ["gong","apple"]:
				fixed.color = WOOD
				for x in [-0.68,0.68]:
					fixed.tube("wood",Vector3(x,0,-0.12),Vector3(x,1.43,-0.12),0.065,8)
				fixed.color = BLUE
				fixed.box("paint",Vector3(0,1.44,-0.12),Vector3(1.68,0.16,0.24))
				fixed.color = GOLD
				fixed.tube("gold",Vector3(0,1.44,-0.12),Vector3(0,1.11,0),0.036)
				holder.position.y += 1.12-info[1]
			if what in ["pan","grill"]:
				var food = scene.model_at(desk,"ultimatefood/pancake" if what=="pan" else "restaurant_bits/food_ingredient_burger_cooked",Vector3(0,up+0.17,0.13),0.097)
				holder.set_meta("food",food)
			if what=="mug":
				fixed.color = GOLD
				fixed.tube("gold",Vector3(0,0,-0.43),Vector3(0,0.91,-0.43),0.082)
				fixed.tube("gold",Vector3(0,0.9,-0.43),Vector3(0,0.9,0),0.08)
				fixed.tube("gold",Vector3(0,0.9,0),Vector3(0,0.77,0),0.084)
			if what in ["bowl","stew","soup","mug"]:
				m.color = Color("ff9126" if what!="mug" else "54cdff")
				m.tube("paint",Vector3.UP*info[1]*0.78,Vector3.UP*info[1]*0.82,0.166 if what=="mug" else 0.36)
			if what=="pumpkin":
				for x in [-0.18,0.18]:
					var eye = Make.new()
					eye.color = Color("ffc647")
					eye.cut("glow",Vector3(x,0.42,0.45),Make.circle(0.13,3),0.13)
					var cut = eye.node()
					holder.add_child(cut)
					cut.visible = false
					holder.set_meta("left" if x<0 else "right",cut)
			if what=="juice":
				fixed.color = BLUE
				fixed.turned("clay",Vector3.ZERO,[[0,0.024],[0.43,0.024],[0.53,0.19],[0.47,0.19],[0.38,0.06],[0,0.06]])
				holder.position.y += 0.06
			if what in ["coals","cake"]:
				var wick = scene.group(holder,Vector3.UP*(0.48 if what=="cake" else 0.09))
				holder.set_meta("flame",Marks.flame(wick,0.69))
			if what in ["chime","grate"]:
				var top := 1.64 if what=="chime" else 2.3
				fixed.color = WOOD
				for side in [-1,1]:
					fixed.tube("wood",Vector3(side*0.8,0,-0.25),Vector3(side*0.8,top,-0.25),0.073,8)
				fixed.color = RED
				fixed.box("paint",Vector3(0,top,-0.2),Vector3(1.97,0.14,0.52))
				fixed.color = GOLD
				fixed.tube("gold",Vector3(0,top,0),Vector3(0,top-0.23,0),0.04,8)
			if what in ["gift","egg"]:
				var prize = scene.model_at(desk,"mini_game_variety/star" if what!="egg" else "ultimatefood/pancake",Vector3(0,up,0),0.39 if what!="egg" else 0.095,PI)
				prize.visible = false
				holder.set_meta("prize",prize)
			if what=="pup":
				Lib.play(item,"sleep")
	if what in ["dig","chest"]:
		var star = scene.model_at(desk,"mini_game_variety/star",Vector3.UP*(up+(0.49 if what=="chest" else 0.02)),0.43,PI)
		star.visible = false
		holder.set_meta("prize",star)
	if not m.parts.is_empty():
		holder.add_child(m.node())
	if not fixed.parts.is_empty():
		var base = fixed.node()
		desk.add_child(base)
		base.position.y = up
	holder.set_meta("origin",holder.position)
	return holder

static func react(scene,d):
	var g = scene.g
	var a = g.port
	var node = a.piece2 if g.other else a.prop
	var kind: String = g.job[2]
	var f: float = clampf(g.h.fraction(),0,1)
	var done: float = 1.0-clampf(g.linger/0.56,0,1) if g.pending else 0.0
	var t: float = g.time
	var swing: float = g.h.glow*4
	var motion: Vector2 = g.control if g.working else Vector2.ZERO
	var p: Vector3 = node.get_meta("origin")
	if g.working and g.h.glow>0.23 and g.h.last in ["2","B","Y","1","3"]:
		Marks.burst(scene,g.subject+Vector3.UP*1.48,"sparks",0.45)
	if kind=="chick" and g.other:
		var point: Vector3 = g.hero.position
		point.y = a.p.y
		if a.prop.global_position.distance_to(point)>1:
			a.prop.global_position = a.prop.global_position.move_toward(point,d*5)
			a.prop.look_at(point,Vector3.UP)
			Lib.play(a.prop.get_meta("actor"),"walk")
		else:
			Lib.play(a.prop.get_meta("actor"),"idle")
	if g.working or g.pending:
		if node.has_meta("prize"):
			node.get_meta("prize").visible = f>0.79
		match kind:
			"lever","sluice","relay": node.rotation.x = -0.4+f*1.3
			"helm": node.rotation.z = -TAU*f
			"fox","scope","valve","jar","locks","lock","robot","radio","pot","tuner","clock": node.rotation.y = f*1.92
			"grate","chime": node.position.y = p.y+f*0.82
			"bolt": node.position.x = p.x+0.64*f
			"door","hatch":
				node.rotation.y = -1.58*minf(1,f*1.48)
				if kind=="hatch":
					var hen = node.get_meta("hen")
					hen.position.z = -0.75+2.6*maxf(0,(f-0.47)/0.53)
					Lib.play(hen,"walk")
			"sign": node.scale.x = maxf(0.01,f)
			"drawer": node.position.z = p.z+0.52*f
			"leaves","dig": node.scale = Vector3.ONE*(1.0-0.96*f)
			"towel": node.scale.x = 1-f*0.62
			"chest": node.rotation.x = -f*1.6
			"pump": node.scale.y = 1.0-0.23*absf(sin(t*12.0)) if g.working else 1.0
			"apple":
				if g.pending:
					node.visible = false
				elif g.h.action == "1":
					node.position.y = p.y-0.74*minf(1.0,g.h.value*1.4)
			"drum","echo","ding","stamp": node.scale.y = 1.0-0.18*swing
			"juice": node.scale = Vector3(1+f*0.39,1.0-f*0.78,1)
			"pumpkin":
				node.get_meta("left").visible = g.h.index>=3
				node.get_meta("right").visible = g.h.index>=5
			"stack": node.rotation.z = sin(8*t)*0.27*(1.0-f)
			"house": node.position.y = p.y+0.1*swing
			"book": node.rotation.y = sin(PI*f)*1.3
			"gong": node.rotation.z = sin(done*TAU*1.5)*0.4
			"cup","mug":
				node.position.x = p.x - 0.16*(1-f) if kind=="cup" else p.x
			"flag": node.rotation.y = f*1.45
			"post": node.rotation.y = f*0.65
			"horn": node.rotation.z = 0.1*sin(9*t)
			"rod": node.rotation.x = -0.56*sin(PI*f)
			"ball":
				node.rotation.x = done*7
				node.position.x = done*1.38
				node.position.y = p.y-minf(p.y,3.4*pow(maxf(0,done-0.31),2))
			"boat","cleat": node.rotation.z = 0.15*sin(f*TAU)
			"vase","basket","soup","bowl","stew":
				node.rotation.y = 0.12*sin(f*TAU)

			"duck","crow","car","train":
				if kind=="crow":
					node.position = p+Vector3(done*2.72,done*1.8,0)
					Lib.play(node.get_meta("actor"),"fly")
					node.visible = done<0.97
				else:
					node.position = p+Vector3(0.29*sin(done*PI),0,0)
				node.rotation.y = done*PI/2+sin(f*TAU)*0.35
			"gift","egg","plank":
				node.scale.y = 1.0-done*0.92
				node.visible = done<0.95
			"anchor": node.rotation.y = -done*PI*0.46
			"lute","camera","knobs","keys","piano": node.rotation.z = 0.18*swing*sin(t*18)
			"grill","pan","coin":
				var target = node.get_meta("food",node)
				var arc := 4*done*(1.0-done)
				target.rotation.x = done*TAU
				target.position.y = p.y+(0.17 if kind!="coin" else 0.0)+0.93*arc
			"bear","pup","baker","rabbit","snare","pond":
				Lib.play(node.get_meta("actor"),"cheer" if g.pending else "wave")
		if is_instance_valid(scene.tool):
			var offset := Vector3(0.46,0.39,0.46)
			if kind in ["plant","cup","stew","coals"]:
				offset.y += 0.34
			if kind in ["dish","plank","leaves","pizza","bowl","soup","dig"]:
				offset = Vector3(0.1,0.21,0.12)
			offset += Vector3(motion.x,-motion.y,0)*0.3
			scene.tool.position = scene.tool.position.lerp(p+offset,d*13)
			scene.tool.rotation.z = 0.38+f*0.66 + sin(t*17)*swing*0.23
