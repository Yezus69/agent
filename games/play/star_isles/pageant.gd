extends "res://play/star_isles/machines.gd"

const WATER := preload("res://kit/place_water.gdshader")
const PINE := "stylized_nature_megakit/pine_2"
const CLOCK := "resource_bits/parts_cog"
const MOUNTAIN := "medieval_hexagon/mountain_b_grass_trees"
const GAS := "hot_air_balloon/hot_air_balloon_7dc8c30e"
const SEA := "plaster #35c3da"
const HONEY := "tiles #f89822"
var actors := []
var orbits := []
var vanes := []
var mist: Material

func _heap(s, at: Vector3) -> Heap:
	return super(s,at*0.31)

func _process(_d):
	if not visible or not seen:
		return
	for a in actors:
		var n: Node3D = a[0]
		var t: float = elapsed*a[3]+a[4]
		var loc: Vector3 = a[1]+ray(t)*a[2]
		loc.y += sin(t*3)*a[5]
		n.position = loc
		n.rotation.y = t-PI/2
	for n in vanes:
		n.rotate_z(_d*0.68)
	for a in orbits:
		var t: float = elapsed*a[4]+a[1]
		a[0].position = a[2]+a[3]*sin(t)
		a[0].rotation.y = a[1]+(PI if cos(t)<0 else 0.0)

func parade(id: String,pt: Vector3,h: float,radius: float,rate: float,dip: float,anim: String):
	var n := Lib.make(id,h)
	add_child(n)
	n.position = pt
	Lib.play(n,anim)
	actors.append([n,pt,radius,rate,q.randf()*TAU,dip])

func sky(at: Vector3):
	if not seen:
		return
	super(at)
	if world<0:
		for j in 6:
			var e := at+ray(j*PI/3+1.1)*q.randf_range(46,85)+UP*q.randf_range(12,32)
			prop(GAS,e,0,8 if j%2 else 12,"none")
		return
	var beyond := at+Vector3.FORWARD*63
	match world:
		0,5,11,16:
			for j in 7:
				var pt := beyond+Vector3((j-3)*26,-22-4*(j%2),-15*(j%2))
				prop(MOUNTAIN if world!=5 else "medieval_hexagon/mountain_b",pt,j,43.0+13*(j%3),"none")
				if world==5:
					prop(CRYSTAL_TREE,pt+UP*31,j,28,"none")
		1,3,6,10,13:
			mist = ShaderMaterial.new()
			mist.shader = WATER
			mist.set_shader_parameter("deep",Color("276bc4"))
			mist.set_shader_parameter("shallow",Color("46d8e5"))
			var sea := at-UP*17.3
			quad(mist,sea+Vector3(-160,0,-160),sea+Vector3(-160,0,160),sea+Vector3(160,0,160),sea+Vector3(160,0,-160))
			if world==10:
				parade("whale/whale_c6e739fc",at+UP*2,18,62,0.055,8,"swim")
				for i in 4:
					parade("animated_fish/whale",at+UP*(9+i*2),4.2,46+i*3,0.12,6,"swim")
			else:
				for j in 7:
					var p := sea+ray(j*2.42)*q.randf_range(51,68)
					prop("pirate_kit/ship_large",p-UP*1.3,j*0.7,16,"none")
		7:
			for j in 9:
				parade("ultimate_monsters/armabee",at+UP*(4+j%3*3),2.2,12+j*3,0.25,2.1,"fly")
		12:
			var sun := beyond+Vector3(-5,16,-8)
			orrery(sun,0,12)
		14,15,17:
			for i in 4:
				parade("bird/simple_bird_0257796e",at+UP*(10+i*2),1.4,29+i*2,0.29,3,"fly")
		_:
			for j in 8:
				var p := at+ray(j*2.4)*q.randf_range(52,74)+UP*q.randf_range(6,27)
				prop("hot_air_balloon/hot_air_balloon_c7ebf5a3",p,0,11,"none")

func district(i: int):
	super(i)
	if not seen:
		return
	var p: Vector3 = nodes[i]
	var v := Vector3(signs[i],0,-1).normalized()
	var f := v.cross(UP)
	var rad: float = radii[i]
	var a := atan2(f.x,f.z)
	var edge := p+f*(rad-0.8)
	var opposite := p-v*(rad-1.7)
	if i==4:
		for j in 4:
			var jv := ray(PI*(0.25+j*0.5))
			var b := p+jv*(rad-0.91)
			if peak==1:
				b -= UP*0.25
			prop("medieval_hexagon/flag_yellow",b,j*PI/2,3.1,"none")
			hedge(b-jv.cross(UP)*0.72,0.78)
		if world==12:
			orrery(p+UP*12,0,3.4)
		return
	match world:
		0:
			prop(PINE,edge-v,0,5,"none")
			if i%2==1:
				prop(HOUSE+COLOURS[i%4],p+v*(rad-0.6)+f*2.9,a,4.4,"none")
			if i==0 or i==6:
				viaduct(p,f)
		1:
			for j in range(-1,2):
				var b := p+f*(rad-1.46)+v*2.6*j
				prop("ultimate_modular_ruins/bookcase_full",b,a,3.24,"none")
				beam(b+UP*3.3-v*1.3,b+UP*3.3+v*1.3,1.1,0.24,WOOD)
			prop("adventurers_2.0/spellbook_open",opposite+f*1.67,a,0.55,"none")
		2:
			for j in 3:
				var t := edge-v*1.6+UP*1.33*j
				prop("medieval_hexagon/crate_b_big",t,a+j*0.05,1.33,"none")
			prop("teddy_bear/plush_toy_304f8773",edge-v*1.6+UP*3.99,a,2,"none")
			orrery(edge+v+UP*3,a,1.4)
		3:
			prop("holiday_bits/snowman_b",edge-v*1.52,a,2.0,"none")
			if i%2==0:
				parade("cute_monsters/penguin",p+UP*0.04,0.96,4.3,0.94,0.02,"walk")
			prop(PINE,edge+v*1.7,1,6.8,"none")
		4,9:
			var id := "medieval_hexagon/wheelbarrow" if world==4 else "ultimatecrops/wheat_3"
			if world==4:
				prop(id,edge-v*1.86,a+1.1,1.15,"none")
				for j in 3:
					prop("ultimatefood/apple",edge-v*1.86+UP*0.81+ray(j*2)*0.26,0,0.46,"none")
			else:
				for j in 18:
					var wheat := edge+v*q.randf_range(-2.3,2.3)-f*q.randf_range(0.2,1.8)
					prop(id,wheat,0,1.16,"none")
		5,11:
			prop("ultimate_modular_ruins/cart",edge-v*1.65,a,1.23,"none")
			prop(CRYSTAL_TREE,edge-v*1.65+UP*0.52,a,1.48,"none")
			if i%2==1:
				var t := edge+UP*11
				beam(edge,t,0.48,0.55,NAVY)
				beam(t,t-f*8,0.6,0.37,GOLD)
				beam(t-UP*2,t-f*2,0.17,0.17,GOLD)
				beam(t-f*7,t-f*7-UP*2.8,0.055,0.055,NAVY)
				prop("medieval_hexagon/crate_b_big",t-f*7-UP*4.25,a,1.45,"none")
		6,13:
			prop("fantasy_props_megakit/barrel_holder",edge-v*1.86,a,1.55,"none")
			if i%2==1:
				prop("pirate_kit/prop_cannon",edge+v*1.86,a,1.37,"none")
			if world==6 and i%2==0:
				lamp(p+v*(rad-2.22)+UP*9.7,Color("ffcf7b"),15,15)
		7:
			for j in 3:
				var center := edge+v*(j-1)*1.89+UP*(2.3 if j==1 else 1.22)
				var prev := center
				for k in 7:
					var b := center+(v*cos(k*PI/3)+UP*sin(k*PI/3))*1.24
					if k:
						beam(prev,b,0.4,0.35,HONEY)
					prev = b
				if j==1:
					prop("bee_hive/beehive_7a8fd57e",center-UP*1.06,a,1.8,"none")
		8,15:
			awning(p+f*(rad-2.0),f,i)
			if world==8:
				var stall := p+v*(rad-2.22)
				var x := v.cross(UP)
				for k in 3:
					prop("ultimatefood/apple",stall-v*0.4+x*(k-1)*0.45+UP*1.26,0,0.43,"none")
		12:
			orrery(edge-v*1.4+UP*4.1,a,1.28)
			beam(edge-v*1.4,edge-v*1.4+UP*4.1,0.2,0.2,NAVY)
		14:
			for j in [-1,1]:
				prop(PALM,edge+v*float(j)*1.65,j,7.4,"none")
			flags(edge-v*1.65+UP*4.96,opposite+UP*3.5)
		16:
			if i in [0,2,6]:
				cascade(edge,f)
		17:
			for j in 3:
				var kite := edge+UP*(9.5+j*2.1)+v*(j-1)*3.0
				prop("kite/minimal_71164451",kite,a,2.74,"none")
				beam(edge,kite,0.025,0.025,CREAM)

func awning(p: Vector3,v: Vector3,index: int):
	var f := v.cross(UP)
	for s in [-1,1]:
		var foot: Vector3 = p+f*2.27*s
		beam(foot,foot+UP*4.55,0.15,0.15,WOOD)
	var shade: String = [RED,GOLD,BLUE][index%3]
	for j in 8:
		var start := p+f*(j-3.5)*0.62+UP*4.47
		var tip := start-v*1.88-UP*0.43
		var c: String = shade if j%2 else CREAM
		beam(start+v*0.91,tip,0.62,0.08,c)
		beam(tip,tip-UP*0.27,0.62,0.1,c)
	var market := "medieval_hexagon/crate_long_a" if world==8 else "food_and_utensils/teapot_10"
	prop(market,p-v,atan2(v.x,v.z),0.9,"none")

func viaduct(p: Vector3, v: Vector3):
	var f := v.cross(UP)
	var start := p+v*6.8+UP*6.3
	var end := start-v*13.6
	beam(start,end,2.05,0.52,WOOD)
	for off in [-0.67,0.67]:
		beam(start+UP*0.32+f*float(off),end+UP*0.32+f*float(off),0.16,0.16,NAVY)
	for j in [-1,1]:
		var foot: Vector3 = p+v*5.7*j
		beam(foot,foot+UP*6.3,1.0,1.12,WOOD)
		beam(foot+UP*4.3,foot+UP*6.05-v*2.1*j,0.49,0.41,GOLD)
	var n := Lib.make("holiday_bits/train_locomotive",2.85)
	add_child(n)
	n.position = p+UP*6.69
	orbits.append([n,atan2(v.x,v.z),n.position,v*4.6,0.72])

func orrery(p: Vector3,a: float,size: float):
	var m := Make.new()
	m.color = Color("ec9e42")
	m.ring("gold",Vector3.ZERO,size,0.08*size)
	m.ring("gold",Transform3D(Basis(Vector3.RIGHT,1.04),Vector3.ZERO),0.81*size,0.053*size)
	m.color = Color("ffd954")
	m.cut("glow",Vector3.ZERO,Make.star(0.56*size),0.12*size)
	var n := m.node()
	add_child(n)
	n.position = p
	n.rotation = Vector3(0.4,a,0.32)
	vanes.append(n)

func cascade(p: Vector3,f: Vector3):
	for j in 7:
		var v := f.cross(UP)*0.38*(j-3)
		var a := p+v+UP*0.08
		var b := p+v+f*2.25-UP*0.51
		var c: String = [SEA,"plaster #80f8ff",SEA,"plaster #affbff"][j%4]
		beam(a-f*2,b,0.47,0.2,c)
		beam(b,b-UP*23+f,0.46,0.3,c)
		prop("medieval_hexagon/cloud_small",b-UP*23+f,0,2.4,"none")
func gondola() -> Node3D:
	var m := Make.new()
	m.color = Color("905136")
	m.turned("wood",Vector3.ZERO,[[0.92,-0.22],[1.06,0.0]],20)
	for i in 20:
		var loc := ray(i*PI/10)
		m.color = Color("bf6036") if i%2 else Color("d98744")
		m.tube("wood",loc*0.86-UP*0.17,loc*1.01+UP*0.47,0.17,7)
		if i%5==0:
			m.color = Color("713436")
			m.tube("wood",loc*1.02,loc*1.4+UP*4.4,0.041,6)
	m.color = Color("ffd445")
	m.ring("gold",UP*0.47,1.02,0.093)
	m.color = Color("ea3444")
	m.ring("cloth",UP*0.26,1.09,0.073)
	var n := m.node()
	n.position = Yard.me.position
	add_child(n)
	return n

func isle(at: Vector3,rad: float,top,solid:=true):
	if not solid or rad<6 or world not in [0,1,2,5,7,8,11,12,15,17]:
		super(at,rad,top,solid)
		return
	var corner := 0.74*rad
	var outline := []
	if world in [0,1,2,8,11,15,17]:
		for j in 4:
			var v := ray(j*PI/2)
			var x := UP.cross(v)
			outline.append(v*rad-x*corner)
			outline.append(v*rad+x*corner)
	else:
		var n := 6 if world==7 else 10
		for j in n:
			outline.append(ray(j*TAU/n)*(rad/cos(PI/n)))
	var shape_ := ConvexPolygonShape3D.new()
	var pts := PackedVector3Array()
	for v in outline:
		pts.append(v)
		pts.append(v-UP*3)
	shape_.points = pts
	shape(shape_,Transform3D(Basis(),at-UP*0.002))
	if not seen:
		return
	var wall_ := HONEY if world==7 else "brick wall #ab5c4a" if world in [0,8,11] else "stone wall #685274"
	for i in outline.size():
		var a: Vector3 = at+outline[i]
		var b: Vector3 = at+outline[(i+1)%outline.size()]
		var v := ((a+b)*0.5-at).normalized()
		var f := (b-a).normalized()
		tri(top,at,a,b)
		quad(wall_,a-UP*6,b-UP*6,b,a,0.47,1)
		tri(NAVY,a-UP*6,at-UP*13,b-UP*6)
		beam(a-UP*0.17,b-UP*0.17,0.31,0.36,trim)
		beam(a-UP*0.46,b-UP*0.46,0.38,0.22,GOLD)
		beam(a-UP*5.81,b-UP*5.81,0.38,0.32,NAVY)
		beam(a-UP*5.76,a-UP*0.44,0.36,0.52,CREAM)
		if a.distance_to(b)<5:
			continue
		for j in 3:
			var win := a.lerp(b,(j+0.5)/3.0)+v*0.14-UP*2.4
			beam(win-f*0.86,win+f*0.86,0.18,2.22,NAVY)
			beam(win-f*0.74+v*0.08,win+f*0.74+v*0.08,0.10,1.99,CREAM)
			beam(win-UP*1.17+v*0.18,win+UP*1.17+v*0.18,0.09,0.1,WOOD)
			beam(win-f*0.79+v*0.17,win+f*0.79+v*0.17,0.09,0.1,WOOD)
			beam(win-f*1.0-UP*1.32,win+f*1.0-UP*1.32,0.58,0.21,trim)

func many(mesh: Mesh,m: Material,list: Array,shadow:=true,far:=0.0,colours:=PackedColorArray()) -> void:
	if list.size()>26 or not colours.is_empty() or not seen:
		super(mesh,m,list,shadow,far,colours)
		return
	var grouped := []
	for t: Transform3D in list:
		var size := (t*mesh.get_aabb()).get_longest_axis_size()
		if size<2.8 or size>13.9:
			grouped.append(t)
			continue
		var n := MeshInstance3D.new()
		n.mesh = mesh
		n.material_override = m
		n.transform = t
		add_child(n)
	super(mesh,m,grouped,shadow,far,colours)

