extends RefCounted

const Make = preload("res://kit/items_make.gd")
const U = Vector3.UP

static func pack(hero):
	if Lib.dark or not hero.look.model:return
	var n = hero.look.model
	var bones = n.find_children("*","Skeleton3D",true,false)[0]
	for mesh in n.find_children("*Cape","MeshInstance3D",true,false):mesh.hide()
	var mount = BoneAttachment3D.new()
	bones.add_child(mount)
	mount.bone_idx = bones.find_bone("spine")
	var m = Make.new()
	m.color = Color("632d28")
	m.box("cloth",Vector3(0,0.08,-0.406),Vector3(0.62,0.52,0.22),0.09)
	m.color = Color("ec652f")
	m.box("cloth",Vector3(0,0.075,-0.516),Vector3(0.55,0.41,0.1),0.06)
	m.color = Color("ffb644")
	m.box("cloth",Vector3(0,0.19,-0.56),Vector3(0.58,0.21,0.08),0.035)
	m.color = Color("833521")
	m.box("wood",Vector3(0,0.12,-0.59),Vector3(0.16,0.25,0.038))
	m.color = Color("fff6a2")
	m.cut("gold",Vector3(0,0.091,-0.63),Make.star(0.103,0.55),0.04,0.008)
	m.color = Color("2e9692")
	m.tube("cloth",Vector3(-0.35,0.36,-0.435),Vector3(0.35,0.36,-0.435),0.096)
	for s in [-1,1]:
		m.color = Color("743020")
		m.tube("wood",Vector3(s*0.177,0.36,-0.435),Vector3(s*0.238,0.36,-0.435),0.103)
	mount.add_child(m.node())

static func garland(p,a,b,colors):
	var d=(b-a).normalized()
	var last=a
	var count=max(5,roundi(a.distance_to(b)/0.72))
	for i in count:
		var k=float(i+1)/count
		var v=a.lerp(b,k)-U*(2.6*k*(1-k))
		var middle=(v+last)/2
		var left=middle-d*0.24
		var right=middle+d*0.24
		var bottom=middle-U*0.57
		p.beam(v,last,0.024,0.024,"wood #693529")
		p.tri(colors[i%colors.size()],left,right,bottom)
		p.tri(colors[i%colors.size()],right,left,bottom)
		last=v

static func feast(g):
	if Lib.dark:return
	var table = g.things.table
	var base = table.home+U*(table.size.y+0.006)
	var m = Make.new()
	m.color = Color("c6354b")
	m.box("cloth",base,Vector3(0.54,0.019,1.72),0.005)
	for side in [-1,1]:
		m.box("cloth",base+Vector3(0,-0.13,side*0.856),Vector3(0.54,0.28,0.021),0.004)
		m.color=Color("f8c451")
		m.box("cloth",base+Vector3(0,-0.2,side*0.858),Vector3(0.54,0.043,0.027),0.003)
		m.color=Color("c6354b")
		m.box("cloth",base+Vector3(0,-0.2,side*0.858),Vector3(0.54,0.01,0.031),0.003)
	for side in [-1,1]:
		m.color=Color("e8ffe8")
		m.turned("clay",base+Vector3(0.42*side,0,0),[[0.24,0],[0.36,0.038],[0.35,0.05],[0.21,0.017]])
		m.color=Color("e7a734")
		m.turned("gold",base+Vector3(0.42*side,0,0),[[0.35,0.04],[0.36,0.056],[0.35,0.052]])
	g.add_child(m.node())
