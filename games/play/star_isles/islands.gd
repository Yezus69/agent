extends "res://kit/place.gd"

const UP := Vector3.UP
const ORIGIN := Vector3(420,0,0)
const CREAM := "plaster #fff0b7"
const GOLD := "wood #ffb839"
const NAVY := "planks #28406a"
const WOOD := "planks #b56949"
const GREEN := "grass #99ce58"
const LIME := "grass #c6df62"
const RED := "planks #ed494b"
const BLUE := "planks #278ad8"
const PINK := "grass #ffb893"
const STONE := "paving #ecd297"
const TREE := "forest_nature/tree_1_c_color1"
const BLOOM := "cherry_blossom_tree/cherry_blossoms_7d8cb01c"
const PALM := "pirate_kit/environment_palmtree_2"
const HOUSE := "medieval_hexagon/building_home_b_"
const MILL := "medieval_hexagon/building_windmill_"
const TOWER := "medieval_hexagon/building_tower_b_"
const COLOURS := ["red","blue","yellow","green"]
const BADGE := ["ed494b","278ad8","ffb839","46cc97"]
const THEMES := [
	["Whistle Ridge", GREEN, "holiday_bits/train_locomotive", 5.0],
	["Ink Lagoon","mosaic tiles #62c0be","ultimate_modular_ruins/bookcase_full",4.1],
	["Tumble Works","checkered floor #ffd3a5","toy_train/happy_engine",1.55],
	["Rime Run","snow #c6ecff",HOUSE+"blue",6.6],
	["Pip Orchard",LIME,"apple_tree/orangetree_8c74f92f",5.1],
	["Salt Hollows","rocky ground #c8bfe3","crystal/blue_crystals_2a7c720e",6.5],
	["Beacon Rock","sand #ffdc88","lighthouse/low_poly_lighthouse_c8699147",11.0],
	["Comb Hall","tiles #ffbc45","bee_hive/beehive_7a8fd57e",5.0],
	["Dapple Market",STONE,"fantasy_props_megakit/stall_empty",3.5],
	["Gale Prairie",GREEN,MILL+"yellow",8.0],
	["The Long Nap","mosaic tiles #83ced9",PALM,5.2],
	["Hook Quarry","gravel #eba35d","crane/building_crane_low_poly_3b445aa9",9.4],
	["Orbit Abbey","marble #aaa6dc","telescope/telescope_5c5bc5a4",4.4],
	["Keel Garden","planks #d28b5d","pirate_kit/ship_large",7.0],
	["Vinewalk","grass #59bd7b","tree_house/a_tree_house_7c3f11c4",7.0],
	["Petal Tea Club",PINK,"temple/japanese_temple_9e296178",8.0],
	["Three Veils","grass #64d4a9","waterfall/waterfall_from_poly_by_google_345de7df",8.2],
	["Kite Quarter","roof tiles #ff8a66",TOWER+"green",9.0],
]
var world := -1
var peak := 0
var nodes := []
var lanes := []
var radii := []
var ports := []
var signs := []
var pennants := {}
var landing := Vector3.ZERO
var trim := RED
var turf := GREEN

static func ray(a: float) -> Vector3:
	return Vector3(sin(a),0,cos(a))

func disc(at: Vector3, radius: float, surface_, high := 0.4, solid := false):
	turned(at,[[radius,-high],[radius,0.0]],surface_,32,solid)

func rim(at: Vector3, radius: float, wide: float, s, n := 32):
	if seen:
		for i in n:
			var a := ray(TAU*i/n)
			var b := ray(TAU*(i+1)/n)
			quad(s, at+a*(radius-wide), at+a*radius, at+b*radius, at+b*(radius-wide))

func isle(at: Vector3, rad: float, top, solid := true):
	disc(at,rad,top,2.1,solid)
	if not seen:
		return
	turned(at, [[rad*0.81,-2.2],[rad+0.06,-0.68],[rad+0.05,-0.37],[rad,-0.12]], "rock cliff #936154",24,false,false)
	turned(at, [[rad+0.06,-0.62],[rad+0.1,-0.47],[rad+0.1,-0.34],[rad,-0.18]], GOLD,24,false,false)
	turned(at, [[rad*0.12,-rad*1.1-3],[rad*0.52,-rad*0.74-1],[rad*0.9,-2.0]], "rock cliff #754964",9,false,false)
	for i in 12:
		var v := ray(i*TAU/12.0)
		var h := q.randf_range(0.29,0.67)*rad
		turned(at+v*rad*0.68,[[0.04,-h-1.9],[rad*0.27,-2.0],[rad*0.23,-1.2]],"rock cliff #a86551",5,false)
	rim(at+UP*0.009,rad-0.09,0.17,CREAM)

func tag(at: Vector3, words: String, hue: Color, small := false) -> Label3D:
	if not seen:
		return null
	var t := Label3D.new()
	t.font = Lib.font("lilita one")
	t.font_size = 46
	t.pixel_size = 0.013 if small else 0.016
	t.position = at
	t.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	t.modulate = hue
	t.outline_modulate = Color("1b203b")
	t.outline_size = 14
	t.text = words
	t.visibility_range_end = 33.0 if small else 42.0
	add_child(t)
	return t

func hedge(at: Vector3, h: float):
	prop("forest_nature/bush_1_b_color1",at,q.randf()*TAU,h,"none")
	for i in 3:
		prop("stylized_nature_megakit/flower_%s_group"%[3+i%2],at+ray(i*2.1)*h*0.84,q.randf()*TAU,0.48,"none")

func sky(at: Vector3):
	if not seen:
		return
	for i in 60:
		var pos := at+ray(i*2.4)*q.randf_range(35,131)+UP*q.randf_range(-40,-19)
		prop("medieval_hexagon/cloud_big",pos,0, [7,11,15][i%3],"none")
	for i in 18:
		var pos := at+ray(i*2.4)*q.randf_range(83,146)+UP*q.randf_range(-8,30)
		prop("medieval_hexagon/cloud_small",pos,0,[6,10][i%2],"none")
	for i in 9:
		var pos := at+ray(i*TAU/9)*q.randf_range(90,123)+UP*q.randf_range(-22,14)
		isle(pos,7+2*(i%4),GREEN,false)
		prop([MILL,HOUSE,TOWER][i%3]+COLOURS[i%4],pos,i*0.7,[15,12,18][i%3],"none")
		prop(TREE,pos+Vector3(5,0,3),0,7,"none")

func garden():
	landing = Vector3(0,0,6)
	isle(Vector3.ZERO,16.5,GREEN)
	disc(UP*0.014,10.2,STONE)
	disc(UP*0.028,5.4,"mosaic tiles #ffae64")
	rim(UP*0.036,5.4,0.32,CREAM)
	rim(UP*0.025,9.8,0.2,GOLD)
	var bands := [[0,1,2,1,2,1,0,0],[0,0,1,2,1,2,0,1],[0,2,1,0,2,0,1,1]][r.randi()%3] as Array
	for i in 8:
		var a := PI + TAU*(i if i < 4 else i+1)/9.0+r.randf_range(-0.057,0.057)
		var v := ray(a)
		var f := v.cross(UP)
		var ix: int = bands[i]
		var dist := r.randf_range(14.2,16.5)
		var pt := v*dist
		ports.append({"at":pt, "band":ix})
		beam(v*7.8-UP*0.14,v*(dist+1.9)-UP*0.14,4.6,0.38,WOOD,true)
		for side in [-1,1]:
			var off = f*side*2.1
			beam(v*7.8+off+UP*0.06,v*(dist+1.9)+off+UP*0.06,0.12,0.06,CREAM)
			lamp_post(pt+off-v*1.8,2.4,Color("ffda7a"),false)
		disc(pt+UP*0.08,1.94,[RED,BLUE,GOLD][ix])
		rim(pt+UP*0.09,1.85,0.13,CREAM)
		prop(["hot_air_balloon/hot_air_balloon_7dc8c30e","hot_air_balloon/hot_air_balloon_c7ebf5a3","hot_air_balloon/balloon_7dab0b93"][ix],pt+v*2.6+UP*0.3,a,10,"none")
		var between := ray(a+PI/9)
		if i!=3:
			var tree := r.randi()%3
			prop([HOUSE+COLOURS[i%4],TREE,BLOOM][tree],between*13.6,a+0.2,5.2,"trunk" if tree else "box")
			hedge(between*11.2,1.2)
	crown(Vector3(0,0,12))
	station_art()
	sky(Vector3.ZERO)
	done()

func crown(at: Vector3):
	disc(at+UP*0.06,2.8,NAVY)
	rim(at+UP*0.072,2.7,0.35,GOLD)
	for i in [-1,1]:
		pillar(at+Vector3(2*i,0,0.6),4.0,0.46,GOLD)
	beam(at+Vector3(-2.6,4,0.6),at+Vector3(2.6,4,0.6),0.72,0.44,RED)
	prop("mini_game_variety/star",at+Vector3(0,4,0.6),0,2,"none")

func arena():
	landing = ORIGIN+Vector3(0,0,12)
	isle(ORIGIN,18,"mosaic tiles #716dae")
	for i in 24:
		var p := ORIGIN+ray(i*PI/12)*17.4
		if i%3==0:
			pillar(p,5,0.8,CREAM)
			prop("mini_game_variety/star",p+UP*5,i*PI/12,1.9,"none")
		else:
			lamp_post(p,3.5)
	for radius in [5.0,12.0,16.0]:
		rim(ORIGIN+UP*0.01,radius,0.26,GOLD)
	if seen:
		var mid := ORIGIN+UP*0.017
		rim(mid,11.84,1.4,"mosaic tiles #97558b")
		rim(mid,10.43,0.11,CREAM)
		rim(mid,4.56,0.17,CREAM)
		for i in 16:
			var v := ray(i*PI/8)
			var right := UP.cross(v)
			var tip := mid+v*(9.75 if i%2==0 else 7.45)
			var base := mid+v*3.0
			var side := mid+v*5.07+UP*0.007
			tri("mosaic tiles #e4955b",base,tip,side+right*0.82)
			tri("mosaic tiles #ffdc97",base,side-right*0.82,tip)
			var jewel := mid+v*11.19+UP*0.015
			quad(GOLD,jewel-right*0.57,jewel+v*0.54,jewel+right*0.57,jewel-v*0.54)
			var c := mid+v*14
			rim(c,1.03,0.12,GOLD)
			rim(c,0.55,0.1,CREAM)
		rim(mid,2.15,0.21,GOLD)
		rim(mid,1.8,0.17,CREAM)
		lamp(ORIGIN+UP*6,Color("ffbda0"),8.1,16)
	sky(ORIGIN)
	done()

func islands(kind: int):
	world = kind
	turf = THEMES[kind][1]
	trim = [RED,BLUE,GOLD,NAVY][r.randi()%4]
	var grid := [Vector2i.ZERO,Vector2i.UP,Vector2i(-1,-1),Vector2i(1,-1),Vector2i(0,-2)]
	var extra := [Vector2i(-1,-2),Vector2i(1,-2),Vector2i(-1,0),Vector2i(1,0),Vector2i(0,-3),Vector2i(2,-1),Vector2i(-2,-1)]
	for i in 4:
		grid.append(extra.pop_at(r.randi()%extra.size()))
	var rise := r.randf_range(1.45,3.2)
	var side := 1 if r.randf()<0.5 else -1
	for i in grid.size():
		var g: Vector2i = grid[i]
		var level: float = -g.y+abs(g.x)*0.4
		if kind in [1,3,10,13]:
			level = absf(g.x)*0.7-g.y*0.24
		elif kind in [5,11,16]:
			level = absf(g.x)*1.1+g.y*0.94
		elif kind in [7,14,17]:
			level = -g.y+sin(g.x*1.8)*0.85
		var point := ORIGIN + Vector3(g.x*22*side,level*rise,g.y*22)
		if i:
			point += Vector3(r.randf_range(-1,1),r.randf_range(-0.45,0.45),r.randf_range(-1,1))
		nodes.append(point)
		radii.append(r.randf_range(7.3,9.5))
		if i==4 and peak==1:
			call("pool",point,radii[i])
		else:
			isle(point,radii[i],turf)
		if i==4:
			for k in 8:
				var foot := point+ray(k*PI/4)*6.24
				spot("rim"+str(k),foot,1.98)
				if k%2==0:
					road("rim"+str(k),"deep" if peak==1 else "top",["jump","swim","ride","ride","jump","climb"][peak])
			for k in 8:
				road("rim"+str(k),"rim"+str((k+1)%8))
		else:
			spot("hill"+str(i),point,2.65)
		if i>0:
			for j in i:
				if grid[i].distance_to(grid[j]) < 1.1:
					crossing(j,i)
	landing = nodes[0]+Vector3.BACK*3
	for i in grid.size():
		signs.append(1 if r.randf()<0.5 else -1)
	for i in grid.size():
		district(i)
	sky(ORIGIN+Vector3.FORWARD*22)

func crossing(a: int,b: int):
	var x: Vector3 = nodes[a]
	var y: Vector3 = nodes[b]
	lanes.append([a,b])
	var v := (y-x).slide(UP).normalized()
	var from: Vector3 = x + v * (radii[a]-0.62)
	var to: Vector3 = y - v * (radii[b]-0.62)
	var name_ := "%d-%d"%[a,b]
	var width := r.randf_range(4.1,5.3)-Yard.hard
	var f := v.cross(UP)
	var middle := (from+to)*0.5
	var step := b==4 or (b>1 and r.randf()<0.34)
	step = step and absf(to.y-from.y) < (to-from).slide(UP).length()*0.76
	if absf(to.y-from.y) > (to-from).slide(UP).length()*0.76:
		from -= v*1.6
		to += v*1.6
		step = false
	if step:
		var delta := (0.62+Yard.hard*0.6)*v
		deck(from,middle-delta,width,f)
		deck(middle+delta,to,width,f)
	else:
		deck(from,to,width,f)
	if seen:
		for v2 in [[x,from],[y,to]]:
			if not (peak==1 and v2[0]==nodes[4]):
				trail(v2[0],v2[1])
		if b%3==1:
			gateway(from,v,width)
	spot(name_+"a",from,1.7)
	spot(name_+"b",to,1.7)
	road(base(a,v),name_+"a")
	road(name_+"a",name_+"b","jump" if step else "walk")
	road(name_+"b",base(b,-v))

func base(i: int,dir: Vector3) -> String:
	if i==4:
		return "rim"+str(posmod(roundi(atan2(dir.x,dir.z)*2/PI)*2,8))
	return "hill"+str(i)

func deck(a: Vector3,b: Vector3,w: float,f: Vector3):
	beam(a-UP*0.14,b-UP*0.14,w,0.32,WOOD,true)
	if not seen:
		return
	for i in [-1,1]:
		var v = f*(w*0.5-0.09)*i
		beam(a+v,b+v,0.2,0.15,trim)
		for p in [a+v,b+v]:
			beam(p-UP*0.63,p+UP*0.65,0.23,0.23,NAVY)
			beam(p+UP*0.58,p+UP*0.72,0.28,0.28,GOLD)
		beam(a+v+UP*0.4,b+v+UP*0.4,0.07,0.07,CREAM)
	var n := ceili(a.distance_to(b)/0.55)
	for i in n:
		var pt := a.lerp(b,(i+0.5)/n)+UP*0.048
		beam(pt+f*(w*0.5-0.17),pt-f*(w*0.5-0.17),0.04,0.045,CREAM)

func trail(a: Vector3,b: Vector3):
	var dir := (b-a).normalized()
	var side := dir.cross(UP)
	var path: String = ["planks #a25940",CREAM,"tiles #64bcdd",BLUE,"sand #f0c060","rocky ground #957eaf",STONE,"tiles #c97529",RED,"dirt #db9c46",BLUE,WOOD,NAVY,CREAM,WOOD,"wood floor #fae1bc",STONE,BLUE][world]
	var n := maxi(3,roundi(a.distance_to(b)-1.9))
	for i in n:
		var p := a+dir*(2.1+i*0.96)+UP*0.018
		var w := 1.04+q.randf_range(-0.1,0.1)
		beam(p-side*w,p+side*w,0.86,0.028,path)
		for s in [-1,1]:
			var c: Vector3 = p+side*s*1.36
			beam(c-dir*0.38,c+dir*0.38,0.13,0.03,CREAM)
	if world==0:
		for s in [-1,1]:
			var v: Vector3 = side*s*0.76+UP*0.086
			beam(a+dir*2+v,b+v,0.10,0.12,NAVY)

func gateway(p: Vector3,dir: Vector3,width: float):
	var f := dir.cross(UP)*(width*0.5+0.14)
	var cap := p+UP*4.7
	for j in [-1,1]:
		var off: Vector3 = f*j
		beam(p+off,cap+off,0.18,0.18,NAVY)
		beam(cap+off-UP*0.4,cap+off+UP*0.45,0.23,0.23,GOLD)
		beam(p+off, p+off+UP*0.85,0.32,0.32,trim)
	flags(cap-f,cap+f)
	if world in [1,8,15,17]:
		beam(cap-f*1.3,cap+f*1.3,1.15,0.32,trim)

func flags(a: Vector3,b: Vector3):
	if not seen:
		return
	if pennants.is_empty():
		var shader := Shader.new()
		shader.code = """shader_type spatial;
render_mode cull_disabled;
uniform vec3 dye: source_color;
void fragment(){
	float fade = smoothstep(1.6,4.1,length(VERTEX));
	vec2 cell = floor(FRAGCOORD.xy);
	if(fade < fract(dot(cell, vec2(0.7549,0.56984)))) discard;
	ALBEDO = dye * (0.94+0.045*sin(126.0*UV.x)*cos(149.0*UV.y));
	ROUGHNESS = 0.9;
	EMISSION = dye * 0.18;
}"""
		for i in 4:
			var m := ShaderMaterial.new()
			m.shader = shader
			m.set_shader_parameter("dye",Color(["f62f46","ffb126","fff7d0","16a6e5"][i]))
			pennants[i] = m
	var n := ceili(a.distance_to(b)/0.8)
	var prev := a
	for j in n:
		var f := (j+1.0)/n
		var p := a.lerp(b,f)-UP*(0.55*sin(f*PI))
		beam(prev,p,0.035,0.045,WOOD)
		var tip := (prev+p)/2-UP*0.78
		tri(pennants[j%4],prev,p,tip)
		prev = p

func seal(p: Vector3,radius: float,mat):
	rim(p,radius,0.10,mat)
	rim(p,radius-0.24,0.037,mat)
	for i in 12:
		var v := ray(i*PI/6)
		var c := p+v*(radius-0.4)
		tri(mat,c-v*0.31,c+v*0.09-v.cross(UP)*0.15,c+v*0.09+v.cross(UP)*0.15)

func station_art():
	if not seen:
		return
	seal(UP*0.045,4.9,CREAM)
	seal(UP*0.044,8.4,WOOD)
	for i in 3:
		var post := Vector3([0,-3,3][i],0.052,[1.7,0,0][i])
		disc(post,1.25,[RED,BLUE,GOLD][i],0.02)
		rim(post+UP*0.01,1.22,0.09,CREAM)
	for i in 8:
		var p: Vector3 = ports[i].at
		var v := p.normalized()
		var f := v.cross(UP)*2.28
		var cap := p-v*1.26+UP*4.4
		for j in [-1,1]:
			var off: Vector3 = f*j
			beam(p-v*1.26+off,cap+off,0.14,0.14,WOOD)
			beam(cap+off-UP*0.12,cap+off+UP*0.31,0.20,0.20,GOLD)
		flags(cap-f,cap+f)
		for j in 5:
			var k := v*(6.0+j*0.68)+UP*0.023
			var side := f.normalized()
			beam(k-side*0.95,k+side*0.95,0.56,0.014,"paving #f9dfb2")
		for side in [-1,1]:
			var off: Vector3 = v*10.6+f*1.25*side
			prop("forest_nature/bush_1_b_color1",off,0,0.82,"none")
			for j in 3:
				prop("stylized_nature_megakit/flower_3_group",off-v*(1.55-j*0.34)+f*(j-1)*0.19,1,0.67,"none")
		var hill := v*44+Vector3.DOWN*(3+i%4)
		isle(hill,8.6,GREEN,false)
		prop([HOUSE,TOWER,MILL][i%3]+COLOURS[i%4],hill,atan2(v.x,v.z),11.0,"none")
		prop(TREE,hill+f*2,0,6,"none")
		prop(BLOOM,hill-f*2,0,6,"none")

func district(i: int):
	var p: Vector3 = nodes[i]
	if i==4:
		return
	var sign_: int = signs[i]
	var v := Vector3(sign_,0,-1).normalized()
	var side := v.cross(UP)
	var rad: float = radii[i]
	var yaw := atan2(v.x,v.z)
	var at := p+v*(rad-2.22)
	var item: String = THEMES[world][2]
	var tall: float = THEMES[world][3]
	if i%2==0 or world in [1,4,5,7,8,9,14]:
		var solid := "box" if world in [1,3,8,12,15,17] else "trunk"
		prop(item,at,yaw,tall,solid)
	else:
		prop([HOUSE+"red",BLOOM,TREE,PALM][(world+i*2)%4],at,yaw,5.6,"trunk")
	var tree: String = [TREE,BLOOM, TREE,TREE,"apple_tree/orangetree_8c74f92f",CRYSTAL_TREE,PALM,TREE,BLOOM,TREE,PALM,CRYSTAL_TREE,BLOOM,PALM,PALM,BLOOM,TREE,BLOOM][world]
	var patch := p-v*(rad-1.8)
	if i%3!=0:
		prop(tree,patch,i,4.0 if tree!=CRYSTAL_TREE else 2.5,"trunk")
	hedge(patch+side*1.25,1.0)
	hedge(p+side*(rad-1.2),1.21)
	lamp_post(p-side*(rad-1.2),3.4)
	if seen:
		seal(p+UP*0.014,2.45,CREAM)
		for j in 4:
			var d := ray(PI*(j*0.5+0.25))
			var bank := p+d*(rad-1.35)
			var f := d.cross(UP)
			var paint: String = [LIME,STONE,"grass #6ba74a","sand #df8a4a"][(world+j%2)%4]
			disc(bank-d*0.69+UP*0.007,1.95,paint,0.13)
			for k in 5:
				var pos := bank+f*q.randf_range(-1.68,1.68)-d*q.randf_range(0,2.15)
				prop("stylized_nature_megakit/flower_%d_group"%(3+k%2),pos,k,[0.41,0.55,0.64][k%3],"none")
			for k in 2:
				var pos := bank+f*(2*k-1)*1.67
				prop("forest_nature/bush_1_b_color1",pos,i,0.8,"none")
		if i%2:
			rail(p,rad,v)
		if i==0:
			prop("mini_game_variety/flag_teamred",p+Vector3(-2,0,3),0,2.7,"none")

const CRYSTAL_TREE := "crystal/blue_crystals_2a7c720e"

func rail(p: Vector3,rad: float,v: Vector3):
	var last := Vector3.ZERO
	for i in 4:
		var pos := p+v.rotated(UP,(i-1.5)*0.22)*(rad-0.32)
		beam(pos,pos+UP*1.15,0.18,0.18,WOOD)
		beam(pos+UP*1.03,pos+UP*1.28,0.23,0.21,GOLD)
		if i:
			beam(last+UP*0.83,pos+UP*0.83,0.1,0.15,WOOD)
			beam(last+UP*0.36,pos+UP*0.36,0.12,0.16,CREAM)
		last = pos
