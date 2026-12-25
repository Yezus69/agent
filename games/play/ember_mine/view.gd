extends Node3D

const Make = preload("res://kit/items_make.gd")
const Rock = preload("seam.gdshader")
const MODELS = ["stone_dark","dirt","stone","stone_with_gold","stone_with_gold","lava","stone_dark","bricks_a","dirt_with_grass","gravel"]
const SOILS = ["b76442","80716d","a15e78","914440"]
const STONES = ["9292a1","6b90b1","8881b3","966674"]
const FLOUR = ["a4f6f4","36eaff","cb68ff","ff682c"]
var g
var m
var model
var pick
var lamp
var sun
var block_mesh := []
var mat := []
var heap_size := 0
var pool := []
var grid := {}
var r = RandomNumberGenerator.new()
var last := Vector2i(-100,-100)
var ladders := {}
var lever
var gear
var shade_layer := ShaderMaterial.new()
var trim = preload("trim.gd").new()
var wet := {}
var torches := {}
var bugs := []
var tails := {}
var water_state = -1
var pick_band
var last_grade = -1
var pop := -1
var tide := ShaderMaterial.new()
var jaw
var crystals := {}

func place(parent,node,pos:Vector3):
	parent.add_child(node)
	node.position = pos
	return node

func prop(id,pos,h,yaw=0.0):
	var n=place(self,Lib.make(id,h),pos)
	n.rotation.y = yaw
	return n

func setup(game,rng):
	g = game
	m = g.mine
	r.seed = rng.randi()
	var shadow_screen = ColorRect.new()
	shade_layer.shader = preload("shadows.gdshader")
	shadow_screen.material = shade_layer
	shadow_screen.mouse_filter = Control.MOUSE_FILTER_IGNORE
	shadow_screen.size=Vector2(640,480)
	add_child(shadow_screen)
	var env = Environment.new()
	env.background_mode = Environment.BG_COLOR
	env.background_color = Color("8addf8")
	env.ambient_light_source = Environment.AMBIENT_SOURCE_COLOR
	env.ambient_light_color = Color("b9cfff")
	env.ambient_light_energy = 0.36
	env.tonemap_mode = Environment.TONE_MAPPER_FILMIC
	env.tonemap_exposure = 1.0
	env.glow_enabled = true
	env.glow_intensity = 0.84
	env.glow_bloom = 0.08
	env.glow_hdr_threshold = 1.1
	env.ssao_enabled = true
	env.ssao_radius = 1.15
	env.ssao_intensity = 2.6
	g.camera.environment = env
	sun = DirectionalLight3D.new()
	add_child(sun)
	sun.rotation_degrees = Vector3(-43,-33,0)
	sun.light_color = Color("ffe3b4")
	sun.light_energy = 1.55
	sun.shadow_enabled = true
	sun.directional_shadow_max_distance = 45
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_ORTHOGONAL
	for id in MODELS:
		var proto=Lib.make("block_bits/"+id)
		var n = proto.find_children("*","MeshInstance3D",true,false)[0]
		block_mesh.append(n.mesh)
		var shade = ShaderMaterial.new()
		shade.shader = Rock
		shade.set_shader_parameter("atlas",n.get_active_material(0).albedo_texture)
		mat.append(shade)
		proto.free()
	for i in 170:
		var tile = MeshInstance3D.new()
		add_child(tile)
		tile.visible = false
		pool.append(tile)
	tide.shader = preload("tide.gdshader")
	land()
	machinery()
	galleries()
	dwellers()
	trim.make(self)
	model = place(g.miner,Lib.make("ultimate_animated_characters/worker_male",1.82),Vector3.ZERO)
	model.scale=Vector3(1.23,1.01,1.28)
	pick = place(self,Lib.make("rpg_tools_bits/pickaxe",1.32),Vector3.ZERO)
	lamp = Make.lamp(self,Vector3.ZERO,Color("ffcc73"),7.3,4)
	lamp.omni_attenuation = 1.35
	var lens = Make.new()
	lens.color = Color("ff8e27")
	lens.tube("gold",Vector3(0,1.59,-0.38),Vector3(0,1.59,-0.51),.19)
	lens.color = Color("fff598")
	lens.ball("glow",Vector3(0,1.59,-0.53),.135)
	lens.color = Color("bb3124")
	lens.box("cloth",Vector3(0,0.77,0.31),Vector3(.53,.62,.32),.11)
	lens.color = Color("ffc052")
	lens.box("paint",Vector3(0,.82,.49),Vector3(.48,.12,.04))
	g.miner.add_child(lens.node())
	update(0)

func show_block(p):
	if grid.has(p):
		pool.append(grid[p])
		grid[p].visible = false
		grid.erase(p)
	var k = m.tile(p)
	if k == 0 or p.y<=0 and absi(p.x)<=m.W or pool.is_empty():
		return
	var n = pool.pop_back()
	grid[p]=n
	n.mesh = block_mesh[k]
	n.material_override = mat[k]
	n.visible = true
	var b = hash(p) & 65535
	var zone = m.zone(p.y)
	var col = Color(STONES[zone])
	if k in [m.SOIL,m.GRASS,m.RUBBLE]:
		col = Color(SOILS[zone])
	if k == m.WALL:
		col = Color("403854")
	if k == m.RUIN:
		col = Color("dc9169")
	col *= .78 + (b%200)*.002
	n.position = g.world(p) + Vector3(0,g.S/2,-(b%8)*.024)
	n.scale = Vector3.ONE * (g.S*.496)
	n.rotation = Vector3(0,(b%4)*PI/2,0)
	if k not in [m.RUIN,m.GRASS]:
		n.rotation = Vector3(PI/2*((b/8)%4),0,PI/2*((b/4)%4))
	n.set_instance_shader_parameter("kind",float(k))
	n.set_instance_shader_parameter("pigment",col)
	n.set_instance_shader_parameter("chip",0.0)

func fill(center):
	var wide = 7 if g.last() else 6
	var high = 5 if g.last() else 4
	for p in grid.keys():
		if absi(p.x-center.x)>wide or absi(p.y-center.y)>high or m.tile(p)==0:
			pool.append(grid[p])
			grid[p].visible = false
			grid.erase(p)
	for x in range(center.x-wide,center.x+wide+1):
		for y in range(center.y-high,center.y+high+1):
			var p=Vector2i(x,y)
			if not grid.has(p):
				show_block(p)
	for p in crystals:
		var below=m.tile(p+Vector2i.DOWN)
		crystals[p].visible=below!=0 and below!=m.LAVA
	trim.dress(self,center)
	last = center

func update(dt):
	if g.miner.position.y > -12.0:
		trim.flicker(self)
	var pos: Vector3 = g.miner.position
	var focus:Vector3 = g.camera.position-Vector3(0,2.42,20) if g.last() else pos
	var here = Vector2i(roundi(focus.x/g.S),roundi(-focus.y/g.S))
	if here != last or (pop!=g.deep.serial and g.deep.event in ["fall","dig","boom"]):
		fill(here)
	for p in m.damage:
		if grid.has(p):
			grid[p].set_instance_shader_parameter("chip",m.damage[p]/float(m.HP[m.tile(p)]))
	var depth = clampf(-pos.y/8,0,1)
	shade_layer.set_shader_parameter("depth",depth)
	shade_layer.set_shader_parameter("head",g.camera.unproject_position(pos+Vector3.UP)/Vector2(640,480))
	shade_layer.set_shader_parameter("heat",float(g.last()))
	shade_layer.set_shader_parameter("fuel",clampf(g.oil*3,0,1))
	shade_layer.set_shader_parameter("shock",g.deep.rumble)
	sun.light_energy = lerpf(1.15,0.24,depth)
	if sun.shadow_enabled != (depth<1.0):
		sun.shadow_enabled = depth<1.0
	g.camera.environment.ambient_light_energy = lerpf(.43,.23,depth)
	lamp.position = pos + Vector3(g.face*0.43,1.55,2.45)
	lamp.omni_range=7.3+g.wick*.6
	lamp.light_energy = (2.64+sin(g.clock*6)*.05) * clampf(g.oil*5,.12,1.) * depth
	var anim = "idle"
	var rate = 1.0
	var swing = 0.0
	match g.mode:
		"leap":
			anim = "jump"
		"move":
			anim = "run" if g.dest.y==g.cell.y else ("climb" if g.dest.y<g.cell.y else "fall")
			rate = 1.6 if anim=="run" else 1.2
		"swing","smith","wedged":
			anim = "chop"
			rate = 2.4
			swing = sin(PI*(g.fraction()-.26))
		"claim","smelt","place":
			anim = "pick"
		"dead":
			anim = "die"
	Lib.play(model,anim,0.07,rate)
	model.rotation.y = -.36*g.face
	pick.visible = g.mode!="dead"
	pick.position = pos + Vector3(g.face*.42,.68,.37)
	var extra = 0.0
	if g.mode=="swing":
		extra = (g.aim.y-g.cell.y)*.97
	pick.rotation.z = -g.face*(.37 + swing*1.35 + extra)
	pick.scale = Vector3.ONE * (1+g.grade*.06)
	gear.rotation.z = g.lift.position.y
	lever.rotation.z = lerpf(lever.rotation.z,.68 if g.mode=="lift" else -.68,clampf(dt*12,0,1))
	for i in 4:
		if g.shrines[i].position.distance_squared_to(pos)>220: continue
		g.shrines[i].rotation.y = .42 * sin(g.clock*2)
		for v in g.shrines[i].get_children():
			if v is MeshInstance3D:
				v.position.y = 1.63 + sin(g.clock*3)*.14 + .88*clampf(1.0-g.shrines[i].position.distance_to(pos)/2.,0,1)
	if heap_size!=m.stairs.size()+m.boards.size():
		heap_size=m.stairs.size()+m.boards.size()
		structures()
	motion(pos)

func structures():
	for p in m.stairs:
		if ladders.has(p): continue
		var a=Make.new()
		a.color = Color("aa4c29")
		for x in [-.49,.49]:
			a.box("wood",Vector3(x,1.15,-.66),Vector3(.14,2.35,.2))
		a.color = Color("f8bb62")
		for y in 5:
			a.box("wood",Vector3(0,.22+.46*y,-.57),Vector3(1.2,.11,.22))
		ladders[p] = place(self,a.node(),g.world(p))
	for p in m.boards:
		if p.x==0 or ladders.has(str(p)): continue
		var a=Make.new()
		a.color=Color("b9683e")
		for z in 4:
			a.box("wood",Vector3(0,.03,z*.53-.8),Vector3(2.3,.16,.5))
		ladders[str(p)] = place(self,a.node(),g.world(p))

func land():
	var skyplane = MeshInstance3D.new()
	skyplane.mesh = QuadMesh.new()
	skyplane.mesh.size = Vector2(200,42)
	var sky = ShaderMaterial.new()
	sky.shader = preload("dawn.gdshader")
	sky.set_shader_parameter("shift",r.randf()*12)
	sky.set_shader_parameter("noon",Color("4383ba") if r.randf()>.5 else Color("75559d"))
	skyplane.material_override=sky
	place(self,skyplane,Vector3(0,5,-26))
	var h = Make.new()
	h.color = Color("426970")
	h.box("stone",Vector3(0,-.97,-8),Vector3(126,1.9,13))
	add_child(h.node())
	for i in range(-13,14):
		prop("pine_tree/low_poly_pine_107e3eab",Vector3(i*3.6,-.2,-r.randf_range(6.5,13)),r.randf_range(2.6,6.7),r.randf()*6)
	for i in range(-12,13):
		prop("stylized_nature_megakit/fern_1",Vector3(i*2.9,-.02,-2.6),r.randf_range(.45,1.2),r.randf()*6)
	prop("medieval_hexagon/building_blacksmith_red",g.forge.position+Vector3(0,0,-4.45),5.2,PI)
	prop("fantasy_props_megakit/anvil_log",g.forge.position + Vector3(.68,.0,-.8),1.22,.27)
	Make.fire(self,g.forge.position+Vector3(.68,1.2,-.78),.74)
	Make.lamp(self,g.forge.position+Vector3(0,2,.4),Color("ff792b"),5,2.3)
	var a=Make.new()
	a.color=Color("191a32")
	var caves = MeshInstance3D.new()
	caves.mesh=QuadMesh.new()
	caves.mesh.size=Vector2(142,146)
	var wall=ShaderMaterial.new()
	wall.shader=preload("fault.gdshader")
	caves.material_override=wall
	place(self,caves,Vector3(0,-73.24,-4.5))

func machinery():
	var a=Make.new()
	a.color = Color("985234")
	for side in [-1,1]:
		a.box("wood",Vector3(side*.96,1.9,-.66),Vector3(.28,4,.32))
		a.tube("wood",Vector3(side*1.82,0,-.8),Vector3(side*.96,2.8,-.66),.12)
		a.color=Color("39405a")
		a.box("metal",Vector3(side*.91,-m.top*g.S/2,-1.23),Vector3(.12,m.top*g.S,.17))
		a.color=Color("985234")
	a.box("wood",Vector3(0,3.28,-.7),Vector3(3.25,.34,.49))
	for i in m.top:
		a.box("wood",Vector3(0,-g.S*i,-1.47),Vector3(2.4,.22,.24))
		a.tube("wood",Vector3(-1.14,-g.S*i,-1.58),Vector3(1.14,-g.S*(i+1),-1.58),.13)
	a.color=Color("393045")
	a.tube("metal",Vector3(0,3.56,-.4),Vector3(0,-m.top*g.S,-.4),.065)
	add_child(a.node())
	a=Make.new()
	a.color=Color("58495b")
	a.cut("metal",Vector3.ZERO,Make.gear(.78,12),.36)
	a.color=Color("e89629")
	a.tube("gold",Vector3.ZERO,Vector3(0,0,.28),.46)
	a.color=Color("3d3550")
	a.tube("metal",Vector3.ZERO,Vector3(0,0,.37),.18,6)
	gear=place(self,a.node(),Vector3(0,3.46,-.26))
	a=Make.new()
	a.color = Color("46546a")
	a.box("metal",Vector3(0,-.12,0),Vector3(2.28,.21,2.22))
	a.box("metal",Vector3(0,2.14,0),Vector3(2.25,.16,2.08))
	for x in [-1,1]:
		a.box("metal",Vector3(x,1.04,-.8),Vector3(.13,2.15,.21))
		a.color=Color("ffb330")
		a.box("paint",Vector3(x,1.04,.85),Vector3(.115,2.15,.13))
		a.color=Color("384357")
	for i in 7:
		a.color = Color("ffbc34") if i%2==0 else Color("231930")
		a.box("paint",Vector3(i*.32-.96,-.095,1.15),Vector3(.32,.19,.055))
	g.lift.add_child(a.node())
	a=Make.new()
	a.color=Color("363244")
	a.tube("metal",Vector3.ZERO,Vector3.UP*.46,.047,7)
	a.color=Color("eb3629")
	a.ball("paint",Vector3.UP*.46,.125)
	lever=place(g.lift,a.node(),Vector3(-.68,.67,.19))
	Make.lamp(g.lift,Vector3(.52,1.85,-.4),Color("ffad42"),3.8,2.5)

func galleries():
	for c in m.caverns:
		var p=g.world(c)
		crystals[c]=prop("crystal/stylized_crystal_0a0c75da",p+Vector3(0,-.17,-.98),r.randf_range(1.2,2.13))
		Make.lamp(self,p + Vector3(0,1,-.78),Color(FLOUR[m.zone(c.y)]),5.6,3.35)
	for i in 4:
		var p=g.world(m.hearts[i])
		prop("stone_arch/stone_arch_e9d3c7d0",p+Vector3(0,-.27,-2.6),4.5)
		var a=Make.new()
		a.color=Color("ff4523")
		a.cut("glow",Vector3.ZERO,Make.heart(.82),.32)
		a.color=Color("ffd354")
		a.cut("glow",Vector3(0,0,.2),Make.heart(.49),.15)
		g.shrines[i].add_child(a.node())
		Make.lamp(g.shrines[i],Vector3(0,1.8,.75),Color("ff4015"),6,3.6)
		for side in [-1,1]:
			var at = p+Vector3(3.65*side,0,-1.25)
			prop("medieval_dungeon/column_broken2",at,1.4)
			Make.fire(self,at+Vector3(0,1.34,0),.88)


func jaws(big):
	var a=Make.new()
	a.color=Color("652547")
	a.ball("paint",Vector3(0,0,-.13),.77,.92)
	a.color=Color("25132c")
	a.tube("stone",Vector3.ZERO,Vector3(0,0,.7),.56,10)
	for j in 12:
		var v=Vector3(cos(j*PI/6),sin(j*PI/6),0)
		a.color=Color("ec592d") if j%2 else Color("c53936")
		a.ball("paint",v*.61+Vector3(0,0,.41),.18,1,7)
		a.color=Color("ffdfa3")
		a.tube("stone",v*.57+Vector3(0,0,.67),v*.30+Vector3(0,0,.81),.109,5,0.008)
		if big:
			a.color=Color("ff4825")
			a.tube("glow",v*.77,v*1.08+Vector3(0,0,.43),.123,5,.01)
			a.color=Color("fff67d")
			a.tube("glow",v*.30+Vector3(0,0,.7),v*.21+Vector3(0,0,.82),.048,4,.005)
	a.color=Color("ff280c")
	a.ball("glow",Vector3(0,0,.7),.15)
	return a.node()

func dwellers():
	var worm = jaws(false)
	var curl=Make.new()
	curl.color=Color("77314d")
	curl.ball("paint",Vector3.ZERO,.55,1.,8)
	curl.color=Color("e36b44")
	curl.turned("paint",Vector3.ZERO,[[.49,-.15],[.61,-.09],[.61,.09],[.49,.15]],10)
	curl.color=Color("ffb042")
	curl.tube("glow",Vector3(0,.39,0),Vector3(0,.83,0),.14,5,.01)
	var link=curl.mesh()
	for f in g.deep.beasts:
		var n=place(f.node,worm.duplicate() if f.worm else Lib.make("cute_monsters/bat",.94),Vector3.UP*.52)
		if not f.worm:
			Lib.play(n,"fly")
			n.scale=Vector3.ONE*1.12
		else:
			var parts=[]
			for j in 4:
				var tip=MeshInstance3D.new()
				tip.mesh=link
				tip.rotation.z=1.57
				parts.append(place(f.node,tip,Vector3.ZERO))
			tails[bugs.size()]=parts
		bugs.append(n)
	worm.free()
	jaw=place(g.deep.boss,jaws(true),Vector3(0,1,1.9))
	Make.lamp(g.deep.boss,Vector3(0,1,4),Color("ff4219"),11,12)

func motion(pos):
	var t=g.clock
	if g.ending and Yard.ended==2:
		g.deep.boss.hide()
	for i in bugs.size():
		var f=g.deep.beasts[i]
		var n=bugs[i]
		if f.hp<=0 or f.node.position.distance_squared_to(pos)>205:
			if not n.visible: continue
			n.visible=false
			n.process_mode=Node.PROCESS_MODE_DISABLED
			if i in tails:
				for tip in tails[i]: tip.visible=false
			continue
		var wind=f.kind=="wind"
		if not n.visible:
			n.visible=true
			n.process_mode=Node.PROCESS_MODE_INHERIT
		if f.worm:
			n.visible=f.kind!="idle"
			n.rotation.z = t*3
			var back=signf(f.node.position.x-pos.x)
			for j in 4:
				var tip=tails[i][j]
				tip.visible=n.visible
				tip.position=Vector3(back*(.68+j*.41),.92+.27*sin(t*6.-j*.8),1.11-.086*j)
				tip.scale=Vector3.ONE*(.73-.118*j)
			n.position.z = 1.48 if wind or f.kind=="bite" else 1.19
			n.position.y=.83+.21*sin(t*6)
			n.scale=Vector3.ONE*(1.04 if wind else (.88 if f.kind=="bite" else .68))
		else:
			n.position.y=.42+.2*sin(t*7)
			n.position.z=.55
			n.rotation.y=PI+sin(t*2)*.43 -.56*signf(pos.x-f.node.position.x)
			n.scale=Vector3.ONE*(1.22 if wind else 1.0)
			Lib.play(n,"attack1" if wind else ("hit" if f.kind=="hurt" else "fly"),.08)
	if last_grade!=g.grade:
		last_grade=g.grade
		var band=Make.new()
		band.color=[Color("824d36"),Color("aaacb9"),Color("ffaf2b"),Color("42f7f9")][g.grade]
		band.tube("metal" if g.grade<3 else "glow", Vector3(0,.79,0),Vector3(0,1.1,0),.076,7)
		if pick_band: pick_band.queue_free()
		pick_band=place(pick,band.node(),Vector3.ZERO)
	jaw.rotation.z = t*1.7
	jaw.scale=Vector3.ONE*(3.36+.37*sin(t*9))
	for p in m.lamps:
		if p in torches: continue
		var a = Make.new()
		a.color = Color("b56844")
		a.tube("wood",Vector3(-.77,.51,-.6),Vector3(-.77,1.41,-.6),.076)
		torches[p] = place(self,a.node(),g.world(p))
		Make.fire(torches[p],Vector3(-.77,1.41,-.6),.71)
	var state=hash(m.water)
	if state!=water_state:
		water_state=state
		draw_water()
	if pop==g.deep.serial: return
	pop = g.deep.serial
	var at = g.deep.mote+Vector3(0,0,.87)
	match g.deep.event:
		"jolt": Make.sparkle(self,at,Color("5cfaff"),2.25)
		"heart","smith": Make.sparkle(self,at,Color("ffbe35"),2.3)
		"blood": Make.sparkle(self,at,Color("ff4534"),1.5)
		"dig","fall":
			Make.puff(self,at,Color("c77952"),.95)
			Make.bits(self,at,Color("ba7654"),1.16)
		"sparks": Make.sparkle(self,at,Color("ffaa36"),.7)
		"boom":
			Make.puff(self,at,Color("fe5319"),2.65)
			Make.sparkle(self,at,Color("ffb13a"),2.95)


func draw_water():
	for p in m.water:
		if not wet.has(p):
			var n=MeshInstance3D.new()
			n.mesh=PlaneMesh.new()
			n.mesh.size=Vector2(2.31,1.67)
			n.mesh.subdivide_width=10
			n.mesh.orientation=PlaneMesh.FACE_Z
			n.material_override=tide
			wet[p]=place(self,n,g.world(p)+Vector3(0,.78,1.08))
		var high=2.38 if p+Vector2i.UP in m.water else 2.04*m.water[p]/4.
		wet[p].position.y=g.world(p).y+high*.5-.05
		wet[p].scale.y=high/1.67
		wet[p].set_instance_shader_parameter("covered",1.0 if p+Vector2i.UP in m.water else 0.0)
	for p in wet.keys():
		if not p in m.water:
			wet[p].queue_free()
			wet.erase(p)
