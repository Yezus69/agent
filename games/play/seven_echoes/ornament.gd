extends "res://play/seven_echoes/atelier.gd"

var world
const LAVA = Color("ff582a")

func emblem(r):
	var theme = r.motif
	var h = r.height
	var origin = base
	for i in range(8):
		base = origin*Transform3D(Basis(UP,PI*i/4),Vector3.ZERO)
		var a = Vector3(0,h-0.88,1.95)
		var b = Vector3(0,4.68 if theme=="choir" else 5.97,6)
		bar("gold",WHITE,a,b,0.18)
		if theme == "works" or theme=="kiln":
			for s in [-1,1]:
				bar("gold",LIT,a+X*s*0.37,b+X*s*0.37,0.14)
				bar("black",WHITE,b+X*s*0.37,b+X*s*0.37+UP*1.52,0.29)
		if theme == "garden" and i%2==1:
			prop("medieval_village_megakit/prop_vine6",2.42,b-UP*2.1)
		if i%2==1:
			match theme:
				"pool","garden":
					var pos = Vector3(0,-0.026,4.92)
					disk("water",WHITE,pos,1.87,0.086,48)
					ring("gold",WHITE,pos+UP*0.04,1.93,"thin")
					for j in 3:
						var v = pos+Vector3((j-1)*0.72,0.04,-0.93+sin(float(j))*0.24)
						prop("medieval_hexagon/waterlily_a",0.078+j*0.017,v,2.26*j+i)
				"kiln":
					for j in 9:
						var pos = Vector3(0,0.01,3.34+j*0.26)
						block("black",Color.WHITE,pos,Vector3(2.26,0.03,0.26))
						block("lit",LAVA,pos+UP*0.02,Vector3(1.92,0.03,0.057))
					lamp(Vector3(0,0.65,3.6),LAVA,2.5,4.1)
				"choir":
					for j in range(-2,3):
						var tube = Vector3(0.42*j,0,5.65)
						var high = 3.45-abs(j)*0.4
						disk("gold",WHITE,tube+UP*high/2,0.19,high)
						ring("lit",r.ink,tube+UP*high,0.21,"rim")
						disk("black",Color.WHITE,tube+UP*high,0.17,0.08)
				"sky":
					var at = Vector3(0,0.024,4.43)
					ring("gold",WHITE,at,0.94,"thin")
					for j in 2:
						block("gold",WHITE,at,Vector3(0.12,0.025,1.74),Basis(UP,PI/2*j+0.34*i))
		elif theme=="archive" or theme=="choir":
			bar("gold",WHITE,Vector3(-3.2,5.98,-5.7),Vector3(3.2,5.98,-5.7),0.21)
			bar("gold",WHITE,Vector3(-3.2,6.72,-5.7),Vector3(3.2,6.72,-5.7),0.1)
			for j in range(-6,7):
				block("gold",WHITE,Vector3(0.49*j,6.37,-5.7),Vector3(0.054,0.78,0.054))
	base = origin
	if theme=="sky":
		var globe = Vector3(0,minf(5.93,h-1.24),0)
		for tilt in [-0.78,0.51,1.24]:
			ring("gold",WHITE,globe,1.65,"thin",Basis(X,tilt))
		ring("lit",MINT,globe,0.8,"hoop",Basis(X,0.5*PI))
		bar("gold",WHITE,globe,UP*h,0.064)
	elif theme=="choir":
		var height = 2.7 if r.id==24 else 1.79
		prop("bell/bell_528a4d85",height,UP*4.8)
		bar("gold",WHITE,UP*(4.65+height),UP*h,0.18)

func mural(theme,r,k,ink):
	var at = Vector3(0,1.17,-5.96)
	var p = UP*3.5-Z*6.39
	match theme:
		"works","kiln":
			block("black",WHITE,p,Vector3(7.96,4.85,0.34))
			for i in [-3,-2,-1,0,1,2,3]:
				block("gold",LIT,p+X*i,Vector3(0.6,4.64,0.5))
				block("lit",LAVA if r.hot else MINT,p+X*i+Z*0.272,Vector3(0.16,3.76,0.06))
			for j in [-1,1]:
				prop("gear/simple_gear_48c52f2e",3.12,at+X*j*1.58+Z*0.31+UP*0.72,PI)
		"archive":
			for j in [-1,0,1]:
				for i in 2:
					prop("ultimate_modular_ruins/bookcase_full",2.59,at+X*2.36*j+UP*i*2.59,PI)
			for j in [-1,1]:
				bar("gold",WHITE,at+X*j*1.18,at+X*j*1.18+UP*5.28,0.12)
		"garden":
			prop("cherry_blossom_tree/cherry_blossoms_7d8cb01c",4.45,at+Z*0.72,0.5*PI)
			for i in [-1,1]:
				prop("stylized_nature_megakit/fern_1",1.1,at+Vector3(2.45*i,0,0.17))
		"choir":
			for i in range(-6,7):
				var d = abs(i)
				var h = 4.89-0.38*d
				var a = at+X*0.59*i
				disk("gold",WHITE,a+UP*(h*0.5),0.24,h)
				disk("black",WHITE,a+UP*(h-0.46),0.27,0.36)
				disk("lit",ink,a+UP*(h-0.82),0.27,0.14)
		_:
			return
	block("mosaic",ink,Vector3(0,0.57,-6.02),Vector3(8.6,1.15,1.26))
	block("gold",WHITE,Vector3(0,1.13,-5.88),Vector3(8.56,0.14,1.56))

func threshold_trim(r,k,ink):
	var what = r.motif
	match what:
		"garden":
			for s in [-1,1]:
				prop("medieval_village_megakit/prop_vine1",2.44,Vector3(s*2.62,3.51,-5.99),PI)
				prop("stylized_nature_megakit/fern_1",0.76,Vector3(s*3.17,0,-5.23))
		"pool":
			for s in [-1,1]:
				prop("coral/coral_3f051742",1.32,Vector3(s*3.36,0,-5.76))
			for i in 12:
				var angle = PI*i/11.0
				var pos = Vector3(2.79*cos(angle),3.54+2.74*sin(angle),-6.32)
				block("gold",WHITE,pos,Vector3(0.5,0.82,0.65),Basis(Z,angle))
		"choir","sky":
			for s in [-1,1]:
				for i in 4:
					bar("gold",WHITE,Vector3(s*(1.05+i*0.34),4.71,-6.25),Vector3(s*2.8,3.0+i*0.41,-6.25),0.095)
		"kiln","works":
			for s in [-1,1]:
				for j in 6:
					block("black",WHITE,Vector3(s*2.8,1.2+j*0.52,-6.18),Vector3(0.54,0.25,0.27),Basis(Z,s*0.29))
		"archive":
			for s in [-1,1]:
				prop("mixed_bag_1/chain_hanging_a",2.67,Vector3(2.13*s,2.09,-6.44))

func inscription(r,k):
	var lines = []
	if r.id==0:
		lines = ["Five tools · Two voices","The Pearl must come home"]
	elif r.hot:
		lines = ["The kilns still breathe","Do not linger"]
	elif r.prize in [5,6]:
		lines = ["The fist bares its heart" if r.prize==5 else "Break the singer's anchor",r.title]
	else:
		var pick = (k+2*r.id)%5
		var item = world.plan.TOOLS[world.plan.tools[pick]]
		lines = [item+" slept in",world.rooms[world.plan.prizes[pick]].title]
	block("black",WHITE,Vector3(0,2.35,-5.17),Vector3(3.77,1.16,0.18))
	for y in [1.74,2.98]:
		block("gold",WHITE,Vector3(0,y,-5.17),Vector3(3.89,0.095,0.27))
	for i in [-1,1]:
		block("gold",WHITE,Vector3(i*1.78,1.52,-5.19),Vector3(0.09,3,0.18))
	label(lines[0],Vector3(0,2.59,-5.059),0.254)
	label(lines[1],Vector3(0,2.13,-5.059),0.31,LIT)

