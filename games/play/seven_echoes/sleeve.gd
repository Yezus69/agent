extends "res://play/seven_echoes/atelier.gd"

var gun
var shadow
var arc_light

func dress(temple,g):
	meshes = temple.meshes
	mats = temple.mats
	if g.plan.helmet:
		gun = Node3D.new()
		g.hero.camera.add_child(gun)
		start(gun)
		var rot = Basis(X,PI*0.5)
		var arm = Color("bd6239")
		disk("paint",arm,Vector3.ZERO,0.073,0.33,8,rot)
		for k in [-1,1]:
			disk("black",WHITE,Z*k*0.134,0.081,0.073,8,rot)
			disk("gold",LIT,Z*k*0.15,0.084,0.02,8,rot)
			disk("lit",MINT,Z*k*0.12,0.083,0.012,8,rot)
		disk("paint",DARK,-Z*0.21,0.059,0.18,8,rot)
		disk("gold",WHITE,-Z*0.27,0.067,0.062,8,rot)
		ring("gold",LIT,-Z*0.29,0.074,"rim",rot)
		for k in [-1,0,1]:
			block("gold",WHITE,Vector3(0.032*k,0.069-abs(k)*0.009,0),Vector3(0.018,0.017,0.19))
		disk("black",WHITE,Vector3(0,0.088,0),0.056,0.04)
		ring("gold",WHITE,UP*0.106,0.059,"rim")
		disk("lit",MINT,UP*0.108,0.037,0.007)
		finish()
		gun.position = Vector3(0.23,-0.27,-0.38)
		arc_light = OmniLight3D.new()
		arc_light.omni_range = 1.4
		arc_light.light_energy = 0.29
		arc_light.position = Vector3(0.047,0.03,-0.24)
		g.hero.camera.add_child(arc_light)
	else:
		shadow = MeshInstance3D.new()
		shadow.mesh = PlaneMesh.new()
		shadow.mesh.size = Vector2(1.68,1.44)
		var shade = ShaderMaterial.new()
		shade.shader = preload("res://play/seven_echoes/shade.gdshader")
		shadow.material_override = shade
		shadow.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		g.add_child(shadow)

func pose(g):
	var hero = g.hero
	if gun:
		var a = hero.walking*PI/1.05
		var recoil = clampf(hero.swing,0,0.36)
		var guard = Input.is_action_pressed("zl")
		gun.position = Vector3(0.23,-0.285+0.006*sin(a),-0.37+0.012*cos(a)+recoil*0.16)
		gun.rotation = Vector3(0.27+recoil*0.3,0.18,0.3)
		if guard:
			gun.position += Vector3(-0.1,0.12,0)
			gun.rotation.y += 0.56
		if hero.mini: gun.hide()
		else: gun.show()
	elif shadow:
		var p = hero.position
		var ray = PhysicsRayQueryParameters3D.create(p+UP*0.3,p-UP*4.0,1)
		var hit = g.get_world_3d().direct_space_state.intersect_ray(ray)
		shadow.visible = hit and hit.normal.y>0.58
		if shadow.visible:
			shadow.position = hit.position+UP*0.064
			shadow.basis = Basis(Quaternion(UP,hit.normal))

