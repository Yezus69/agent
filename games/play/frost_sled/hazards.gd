extends RefCounted
## Winter expedition hazards, loose physics props, interactive stations, and custom animated White Bear visual.

const Marks := preload("res://kit/marks.gd")
const Make := preload("res://kit/items_make.gd")
const Look := preload("res://kit/look.gd")


## A loose RigidBody3D prop (firewood, medicine case, supply crate, barrel, snow-boulder).
class LooseItem extends RigidBody3D:
	var kind := ""
	var state := ""
	var what := ""
	var reach := 1.8
	var carryable := false
	var home_pos := Vector3.ZERO
	var visual: Node3D
	var glow_ring: Node3D

	func setup(kind_: String, model_words: String, tall_: float, mass_: float, can_carry: bool, box_size: Vector3, tint := Color.WHITE) -> void:
		kind = kind_
		what = kind_
		carryable = can_carry
		mass = mass_
		collision_layer = 8
		collision_mask = 1 | 2 | 4 | 8
		linear_damp = 1.2
		angular_damp = 2.0
		var col := CollisionShape3D.new()
		var shape := BoxShape3D.new()
		shape.size = box_size
		col.shape = shape
		col.position.y = box_size.y * 0.5
		add_child(col)
		if Marks.seen:
			var n := Lib.make(model_words, tall_)
			if n:
				visual = n
				if tint != Color.WHITE:
					for mi in n.find_children("*", "MeshInstance3D", true, false):
						var mesh: Mesh = mi.mesh
						if mesh == null:
							continue
						for s in mesh.get_surface_count():
							var orig: Material = mi.get_active_material(s)
							var mat: StandardMaterial3D = orig.duplicate() if orig is StandardMaterial3D else StandardMaterial3D.new()
							mat.albedo_color = mat.albedo_color * tint
							mi.set_surface_override_material(s, mat)
				add_child(visual)
		if carryable:
			add_to_group("carry")
			add_to_group("loose")
			Yard.thing(self, what, {"good": true, "use": true, "size": box_size})

	func set_highlight(on: bool, col := Color(1.0, 0.82, 0.3)) -> void:
		if not Marks.seen:
			return
		if on and not is_instance_valid(glow_ring):
			glow_ring = Look.ring(self, col, 0.55)
		elif not on and is_instance_valid(glow_ring):
			glow_ring.queue_free()
			glow_ring = null

	func hint() -> String:
		return "Pick up " + what

	func picked(_by) -> void:
		set_highlight(false)
		Yard.did("take")
		Yard.did("carry")


## Interactive stand/station/object (Map Table, Wood Stove, Ice-Axe Rack, Glider Launch, Brazier, Cargo Rack).
class Interactable extends Node3D:
	var what := "use"
	var verb := "use"
	var label_hint := "Use"
	var reach := 2.2
	var on_use: Callable
	var on_take: Callable
	var glow_ring: Node3D
	var done := false

	func setup(name_: String, hint_: String, reach_: float, use_cb: Callable, take_cb := Callable()) -> void:
		what = name_
		label_hint = hint_
		reach = reach_
		on_use = use_cb
		on_take = take_cb
		add_to_group("use")
		add_to_group("usable")
		Yard.thing(self, what, {"use": true, "good": true, "size": Vector3(1.2, 1.2, 1.2)})

	func set_ring(on: bool, col := Color(1.0, 0.85, 0.35), rad := 0.85) -> void:
		if not Marks.seen:
			return
		if on and not is_instance_valid(glow_ring):
			glow_ring = Look.ring(self, col, rad)
		elif not on and is_instance_valid(glow_ring):
			glow_ring.queue_free()
			glow_ring = null

	func hint() -> String:
		return label_hint

	func use(by: Node = null) -> bool:
		if on_use.is_valid():
			return bool(on_use.call(by))
		return false

	func take(by: Node, thing: Node) -> bool:
		if on_take.is_valid():
			return bool(on_take.call(by, thing))
		return false


## Thin lake ice slab: visibly cracks under weight and shatters into freezing water if lingering or overloaded.
class ThinIcePatch extends Node3D:
	var radius := 4.0
	var crack := 0.0  # 0 intact -> 1 shattered
	var broken := false
	var respawn_t := 0.0
	var thaw_mult := 1.0
	var crack_rate := 0.55
	var slab_mesh: MeshInstance3D
	var crack_mesh: MeshInstance3D
	var hole_mesh: MeshInstance3D
	var water_y := 0.0
	var game_ref: Node

	func setup(at: Vector3, rad: float, thaw_m: float, game_: Node) -> void:
		position = at
		radius = rad
		thaw_mult = thaw_m
		water_y = at.y
		game_ref = game_
		crack_rate = lerpf(0.32, 0.82, Yard.hard) * thaw_mult
		Yard.thing(self, "thin ice", {"hurts": true, "size": Vector3(rad * 2.0, 0.3, rad * 2.0)})
		if Marks.seen:
			_build_visual()

	func _build_visual() -> void:
		var cyl := CylinderMesh.new()
		cyl.top_radius = radius
		cyl.bottom_radius = radius * 1.03
		cyl.height = 0.08
		cyl.radial_segments = 18
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.14, 0.36, 0.58, 0.88)
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.roughness = 0.08
		mat.metallic = 0.14
		slab_mesh = MeshInstance3D.new()
		slab_mesh.mesh = cyl
		slab_mesh.material_override = mat
		slab_mesh.position.y = 0.045
		slab_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(slab_mesh)

		# Radiating fracture spokes drawn as a single light mesh that scales up as crack grows
		var m := Make.new()
		m.color = Color(0.92, 0.98, 1.0)
		for i in 7:
			var a := TAU * i / 7.0 + 0.25 * (i % 3)
			var p0 := Vector3(cos(a) * 0.2, 0.095, sin(a) * 0.2)
			var p1 := Vector3(cos(a + 0.18) * radius * 0.55, 0.095, sin(a + 0.18) * radius * 0.55)
			var p2 := Vector3(cos(a - 0.1) * radius * 0.92, 0.095, sin(a - 0.1) * radius * 0.92)
			m.tube("paint", p0, p1, 0.045, 4)
			m.tube("paint", p1, p2, 0.03, 4)
		var cracks_node := m.node()
		cracks_node.scale = Vector3(0.01, 1.0, 0.01)
		cracks_node.visible = false
		add_child(cracks_node)
		crack_mesh = cracks_node.get_child(0) if cracks_node.get_child_count() > 0 and cracks_node.get_child(0) is MeshInstance3D else null
		if crack_mesh == null:
			crack_mesh = MeshInstance3D.new()
			add_child(crack_mesh)
		cracks_node.name = "Cracks"

		var hole := CylinderMesh.new()
		hole.top_radius = radius * 0.94
		hole.bottom_radius = radius * 0.94
		hole.height = 0.07
		hole.radial_segments = 18
		var hmat := StandardMaterial3D.new()
		hmat.albedo_color = Color(0.04, 0.12, 0.22, 0.96)
		hmat.roughness = 0.12
		hole_mesh = MeshInstance3D.new()
		hole_mesh.mesh = hole
		hole_mesh.material_override = hmat
		hole_mesh.position.y = 0.05
		hole_mesh.visible = false
		hole_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(hole_mesh)

	func _physics_process(d: float) -> void:
		if not is_instance_valid(Yard.me):
			return
		var p := Yard.me.global_position
		var dist := Vector2(p.x - global_position.x, p.z - global_position.z).length()
		var on_me := dist < radius and absf(p.y - global_position.y) < 1.8
		if broken:
			respawn_t -= d
			if on_me and is_instance_valid(game_ref) and game_ref.has_method("hit_freezing_water"):
				game_ref.hit_freezing_water(global_position, radius)
			if respawn_t <= 0.0 and not on_me:
				broken = false
				crack = 0.0
				_sync_visual()
			return
		if on_me:
			var weight_m := 1.0
			if is_instance_valid(game_ref) and "load_kind" in game_ref and game_ref.load_kind == "warm":
				weight_m = 1.45
			var spd := 0.0
			if "velocity" in Yard.me:
				spd = Vector2(Yard.me.velocity.x, Yard.me.velocity.z).length()
			# Fast sled crosses cleanly; slow or heavy sled cracks rapidly
			var pace_m := clampf(1.45 - spd * 0.075, 0.42, 1.5)
			var prev := crack
			crack = minf(1.0, crack + d * crack_rate * weight_m * pace_m)
			if prev < 0.25 and crack >= 0.25:
				Marks.burst(get_parent(), p + Vector3(0, 0.15, 0), "splash", 0.7, Color(0.85, 0.96, 1.0))
				Yard.did("crack")
			if crack >= 1.0:
				broken = true
				respawn_t = 18.0
				Marks.burst(get_parent(), global_position + Vector3(0, 0.3, 0), "splash", 2.2, Color(0.65, 0.88, 1.0))
				Yard.did("break")
				if is_instance_valid(game_ref) and game_ref.has_method("hit_freezing_water"):
					game_ref.hit_freezing_water(global_position, radius)
			_sync_visual()
		elif crack > 0.0:
			crack = maxf(0.0, crack - d * 0.08)
			_sync_visual()

	func _sync_visual() -> void:
		if not Marks.seen:
			return
		if is_instance_valid(slab_mesh):
			slab_mesh.visible = not broken
		if is_instance_valid(hole_mesh):
			hole_mesh.visible = broken
		var cn := get_node_or_null("Cracks")
		if cn:
			cn.visible = not broken and crack > 0.08
			var sc := clampf(crack, 0.05, 1.0)
			cn.scale = Vector3(sc, 1.0, sc)


## Avalanche chute: rumbles with snow dust warning then releases real RigidBody3D boulders down the slope.
class AvalancheChute extends Node3D:
	var dir := Vector3.BACK
	var length := 22.0
	var width := 5.5
	var period := 7.0
	var warn_secs := 1.6
	var timer := 2.0
	var boulders := []  # RigidBody3D pool created at build time
	var warn_mark: Node3D
	var hit_cool := 0.0
	var active_t := 0.0

	func setup(top_at: Vector3, roll_dir: Vector3, len_: float, wide_: float, pool_size: int) -> void:
		position = top_at
		dir = roll_dir.normalized()
		length = len_
		width = wide_
		period = lerpf(7.5, 4.5, Yard.hard)
		timer = 1.6
		for i in pool_size:
			var b := RigidBody3D.new()
			b.mass = 45.0
			b.collision_layer = 8
			b.collision_mask = 1 | 2 | 4 | 8
			b.physics_material_override = PhysicsMaterial.new()
			b.physics_material_override.bounce = 0.25
			b.physics_material_override.friction = 0.3
			var col := CollisionShape3D.new()
			var sph := SphereShape3D.new()
			sph.radius = 0.72
			col.shape = sph
			b.add_child(col)
			if Marks.seen:
				var m := Lib.make("ultimatenature/rock_4", 1.45)
				if m:
					m.position.y = -0.72
					b.add_child(m)
			var park := Vector3((i - (pool_size - 1) * 0.5) * 1.9, 1.0, 0.0)
			b.position = park
			b.freeze = true
			add_child(b)
			boulders.append({"body": b, "park": park, "live": false, "age": 0.0})
			Yard.thing(b, "avalanche boulder", {"hurts": true, "size": Vector3(1.5, 1.5, 1.5)})

	func _physics_process(d: float) -> void:
		if not is_instance_valid(Yard.me):
			return
		hit_cool = maxf(0.0, hit_cool - d)
		var dist := Yard.me.global_position.distance_to(global_position + dir * length * 0.45)
		if dist > 65.0:
			return
		timer -= d
		if timer <= warn_secs and timer > 0.0:
			if warn_mark == null and Marks.seen:
				var yaw := atan2(-dir.x, -dir.z)
				warn_mark = Marks.ground(get_parent(), "lane", global_position + Vector3(0, -0.5, 0), yaw, length, width, Color(0.82, 0.92, 1.0))
			if warn_mark:
				warn_mark.fill = clampf(1.0 - timer / warn_secs, 0.0, 1.0)
			if Engine.get_physics_frames() % 18 == 0:
				Marks.burst(get_parent(), global_position, "smoke", 1.4, Color(0.92, 0.96, 1.0))
		if timer <= 0.0:
			timer = period
			if is_instance_valid(warn_mark):
				warn_mark.queue_free()
				warn_mark = null
			_release()
		for slot in boulders:
			if not slot.live:
				continue
			slot.age += d
			var b: RigidBody3D = slot.body
			if hit_cool <= 0.0 and b.global_position.distance_to(Yard.me.global_position + Vector3(0, 0.8, 0)) < 1.55:
				hit_cool = 1.1
				if Yard.me.has_method("take_hit"):
					Yard.me.take_hit(lerpf(0.14, 0.28, Yard.hard), b.global_position, "struck by avalanche", 7.0)
				else:
					Yard.hurt(lerpf(0.14, 0.28, Yard.hard), "struck by avalanche")
				Marks.burst(get_parent(), b.global_position, "dust", 1.5, Color(0.95, 0.98, 1.0))
			if slot.age > 5.5:
				slot.live = false
				b.linear_velocity *= 0.2
				b.angular_velocity *= 0.2

	func _release() -> void:
		Marks.burst(get_parent(), global_position, "dust", 2.4, Color(0.95, 0.98, 1.0))
		var side := dir.cross(Vector3.UP).normalized()
		for i in boulders.size():
			var slot: Dictionary = boulders[i]
			var b: RigidBody3D = slot.body
			slot.live = true
			slot.age = 0.0
			b.freeze = false
			b.sleeping = false
			var off := (i - (boulders.size() - 1) * 0.5) * (width * 0.34)
			b.position = side * off + Vector3(0, 1.2 + i * 0.3, 0)
			b.linear_velocity = dir * (9.0 + i * 1.4) + Vector3(0, -1.5, 0)
			b.angular_velocity = side * 5.0


## Brittle crystal-ice barrier inside the Blue Ice Cave: shatters when struck with the ice axes.
class IceBarrier extends StaticBody3D:
	var hp := 4
	var broken := false
	var on_break: Callable
	var wall_node: Node3D
	var what := "ice barrier"

	func setup(at: Vector3, yaw: float, wide: float, tall_: float, cb: Callable) -> void:
		position = at
		rotation.y = yaw
		on_break = cb
		collision_layer = 1 | 8
		collision_mask = 0
		var col := CollisionShape3D.new()
		var box := BoxShape3D.new()
		box.size = Vector3(wide, tall_, 0.9)
		col.shape = box
		col.position.y = tall_ * 0.5
		add_child(col)
		add_to_group("breakable")
		Yard.thing(self, "ice barrier", {"use": true, "size": Vector3(wide, tall_, 0.9)})
		if Marks.seen:
			wall_node = Node3D.new()
			add_child(wall_node)
			var n_crystals := maxi(3, int(wide / 1.1))
			for i in n_crystals:
				var c := Lib.make("crystal/blue_crystals_2a7c720e" if i % 2 == 0 else "crystal/magical_glowing_crystals_76f78731", tall_ * (0.85 + 0.2 * (i % 2)))
				if c:
					c.position = Vector3((i - (n_crystals - 1) * 0.5) * (wide / n_crystals), 0.0, 0.0)
					c.rotation.y = i * 1.1
					wall_node.add_child(c)

	func take_hit(_share := 0.25, _from = null, _why := "", _push := 0.0) -> bool:
		if broken:
			return false
		hp -= 1
		Marks.burst(get_parent(), global_position + Vector3(0, 1.3, 0), "splash", 1.3, Color(0.55, 0.9, 1.0))
		if hp <= 0:
			broken = true
			collision_layer = 0
			visible = false
			Yard.did("break")
			Yard.did("tool on obstacle")
			Yard.forget(self)
			Marks.burst(get_parent(), global_position + Vector3(0, 1.5, 0), "stars", 1.8, Color(0.6, 0.95, 1.0))
			if on_break.is_valid():
				on_break.call()
			queue_free()
		return true


## Swirling warm-air geothermal updraft column for Leg 3 glider flight.
class ThermalUpdraft extends Node3D:
	var radius := 8.5
	var top_h := 38.0
	var lift := 8.5
	var rings := []
	var clock := 0.0

	func setup(base_at: Vector3, rad: float, height: float, lift_spd: float) -> void:
		position = base_at
		radius = rad
		top_h = height
		lift = lift_spd
		Yard.thing(self, "thermal updraft", {"good": true, "size": Vector3(rad * 1.5, height, rad * 1.5)})
		if Marks.seen:
			_build_visual()

	func _build_visual() -> void:
		var mat := StandardMaterial3D.new()
		mat.albedo_color = Color(0.75, 0.95, 1.0, 0.34)
		mat.emission_enabled = true
		mat.emission = Color(0.55, 0.88, 1.0)
		mat.emission_energy_multiplier = 1.6
		mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		mat.cull_mode = BaseMaterial3D.CULL_DISABLED

		# Soft glowing central shaft
		var shaft := MeshInstance3D.new()
		var cm := CylinderMesh.new()
		cm.top_radius = radius * 0.45
		cm.bottom_radius = radius * 0.25
		cm.height = top_h
		cm.cap_top = false
		cm.cap_bottom = false
		cm.radial_segments = 16
		shaft.mesh = cm
		var smat: StandardMaterial3D = mat.duplicate()
		smat.albedo_color = Color(0.68, 0.92, 1.0, 0.14)
		shaft.material_override = smat
		shaft.position.y = top_h * 0.5
		shaft.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(shaft)

		# Rising wind hoops
		var tm := TorusMesh.new()
		tm.inner_radius = radius * 0.58
		tm.outer_radius = radius * 0.68
		tm.rings = 18
		tm.ring_segments = 8
		for i in 5:
			var r := MeshInstance3D.new()
			r.mesh = tm
			r.material_override = mat
			r.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			r.position.y = (float(i) / 5.0) * top_h
			add_child(r)
			rings.append(r)

	func _process(d: float) -> void:
		if not Marks.seen:
			return
		clock += d
		for i in rings.size():
			var r: MeshInstance3D = rings[i]
			var phase := fposmod(clock * 0.35 + float(i) / float(rings.size()), 1.0)
			r.position.y = phase * top_h
			var s := 0.55 + 0.55 * sin(phase * PI)
			r.scale = Vector3(s, 1.0, s)
			r.rotation.y = clock * 2.2 + i

	func contains(p: Vector3) -> bool:
		var flat := Vector2(p.x - global_position.x, p.z - global_position.z).length()
		return flat <= radius and p.y >= global_position.y - 2.0 and p.y <= global_position.y + top_h + 6.0


## Animated frost-white polar bear visual wrapper for kit/boss.gd (drives the single walk clip + rear-up/swipe poses).
class WhiteBearVisual extends Node3D:
	var model: Node3D
	var anim: AnimationPlayer
	var boss_ref: Node3D
	var t := 0.0

	func setup(tall_: float, boss_: Node3D) -> void:
		boss_ref = boss_
		if not Marks.seen:
			return
		model = Lib.make("bear/bear_walk_ffd55e32", tall_)
		if model == null:
			model = Lib.make("polar_bear/polar_bear_d59974c6", tall_)
		if model:
			add_child(model)
			# Tint coat crisp arctic polar-white while keeping shading depth
			for mi in model.find_children("*", "MeshInstance3D", true, false):
				var mesh: Mesh = mi.mesh
				if mesh == null:
					continue
				for s in mesh.get_surface_count():
					var orig: Material = mi.get_active_material(s)
					var m: StandardMaterial3D = orig.duplicate() if orig is StandardMaterial3D else StandardMaterial3D.new()
					m.albedo_color = Color(0.84, 0.89, 0.95)
					m.roughness = 0.86
					mi.set_surface_override_material(s, m)
			var aps := model.find_children("*", "AnimationPlayer", true, false)
			if aps:
				anim = aps[0]
				var list := anim.get_animation_list()
				if list.size() > 0:
					var a_name: String = list[0]
					var a := anim.get_animation(a_name)
					if a:
						a.loop_mode = Animation.LOOP_LINEAR
					anim.play(a_name)

	func _process(d: float) -> void:
		if not Marks.seen or model == null or not is_instance_valid(boss_ref):
			return
		t += d
		var mode: String = boss_ref.get("mode") if "mode" in boss_ref else "calm"
		var spd := Vector2(boss_ref.velocity.x, boss_ref.velocity.z).length() if "velocity" in boss_ref else 0.0
		if anim:
			if mode == "dead":
				anim.speed_scale = 0.0
			elif spd > 0.4:
				anim.speed_scale = clampf(spd * 0.42, 0.6, 2.8)
			else:
				anim.speed_scale = 0.12
		var want_pitch := 0.0
		var want_roll := 0.0
		if mode in ["roar", "wind"]:
			want_pitch = 0.42 + 0.08 * sin(t * 14.0)
		elif mode == "hit":
			want_pitch = -0.22
		elif mode == "open":
			want_roll = 0.16 * sin(t * 9.0)
		elif mode == "dead":
			want_roll = 1.45
		model.rotation.x = lerpf(model.rotation.x, want_pitch, minf(1.0, 9.0 * d))
		model.rotation.z = lerpf(model.rotation.z, want_roll, minf(1.0, 8.0 * d))


## 100% deterministic expedition fire / brazier / hearth flame (uses place_flame.gdshader, zero CPUParticles3D -> zero RNG desync!).
class CampFire extends Node3D:
	signal happened(by)
	var what := "camp fire"
	var kind := "camp fire"
	var lit := true
	var reach := 2.2
	var done := false
	var flame_node: Node3D
	var light_node: OmniLight3D
	var use_light := true

	func setup(name_: String, kind_: String, lit_: bool, light_on := true) -> void:
		what = name_
		kind = kind_
		lit = lit_
		use_light = light_on
		done = lit_ and kind_ == "brazier"
		if kind_ != "flame_only":
			add_to_group("use")
			add_to_group("usable")
			Yard.thing(self, what, {"good": true, "use": true, "size": Vector3(1.1, 1.0, 1.1)})
		if Marks.seen:
			if kind_ != "flame_only":
				_build_base()
			if lit:
				_show_flame()

	func _build_base() -> void:
		var m := Make.new()
		if kind == "brazier":
			m.color = Color("3f434d")
			for i in 3:
				var a := TAU * i / 3.0
				m.tube("metal", Vector3(cos(a) * 0.36, 0, sin(a) * 0.36), Vector3(cos(a) * 0.2, 0.85, sin(a) * 0.2), 0.036, 8)
			m.turned("metal", Vector3(0, 0.72, 0), [[0, 0], [0.16, 0], [0.38, 0.26], [0.40, 0.3], [0.32, 0.28], [0, 0.12]], 14)
			m.color = Color("261e1a")
			for i in 5:
				m.ball("stone", Vector3(0.14 * cos(i * 1.3), 0.93, 0.14 * sin(i * 1.3)), 0.1, 0.8, 6)
		elif kind == "camp fire":
			for i in 8:
				var a := TAU * i / 8.0
				m.color = Color("7e7870").lightened(0.05 * (i % 3))
				m.ball("stone", Transform3D(Basis(Vector3.UP, a), Vector3(cos(a) * 0.55, 0.09, sin(a) * 0.55)), 0.17, 0.75, 6)
			for i in 5:
				var a := TAU * i / 5.0
				m.color = Color("5d3d22").lightened(0.05 * (i % 2))
				m.tube("wood", Vector3(cos(a) * 0.44, 0.06, sin(a) * 0.44), Vector3(-cos(a) * 0.08, 0.42, -sin(a) * 0.08), 0.055, 6)
		add_child(m.node())

	func _show_flame() -> void:
		if not Marks.seen or is_instance_valid(flame_node):
			return
		var fy := 0.98 if kind == "brazier" else (0.0 if kind == "flame_only" else 0.25)
		var fsize := 1.15 if kind == "camp fire" else 0.95
		flame_node = Node3D.new()
		flame_node.position = Vector3(0, fy, 0)
		var mat := ShaderMaterial.new()
		mat.shader = preload("res://kit/place_flame.gdshader")
		var qm := QuadMesh.new()
		qm.size = Vector2(fsize, fsize * 1.3)
		for ang in [0.0, PI * 0.5]:
			var mi := MeshInstance3D.new()
			mi.mesh = qm
			mi.material_override = mat
			mi.position.y = fsize * 0.5
			mi.rotation.y = ang
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			flame_node.add_child(mi)
		add_child(flame_node)
		if use_light:
			light_node = OmniLight3D.new()
			light_node.light_color = Color(1.0, 0.62, 0.24)
			light_node.light_energy = 2.6
			light_node.omni_range = 10.5
			light_node.distance_fade_enabled = true
			light_node.distance_fade_begin = 26.0
			light_node.distance_fade_length = 10.0
			light_node.position = Vector3(0, fy + 0.7, 0)
			add_child(light_node)

	func hint() -> String:
		return "Light Brazier" if not lit else "Warm Up"

	func use(by: Node = null) -> bool:
		if not lit:
			lit = true
			done = true
			_show_flame()
			Marks.burst(get_parent(), global_position + Vector3(0, 1.1, 0), "sparks", 1.5, Color(1.0, 0.65, 0.2))
			happened.emit(by)
			return true
		if by and by.has_method("heal"):
			by.heal(1.0, "warmed by fire")
		else:
			Yard.heal(1.0, "warmed by fire")
		Marks.burst(get_parent(), global_position + Vector3(0, 0.9, 0), "stars", 1.1, Color(1.0, 0.75, 0.35))
		happened.emit(by)
		return true

	func want() -> Dictionary:
		return {"what": what, "verb": "light" if not lit else "warm", "at": self, "radius": 1.8,
			"far": func(): return global_position.distance_to(Yard.me.global_position) + (0.0 if lit else 4.0)}

