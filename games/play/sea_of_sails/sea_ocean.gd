extends Node3D
## Dynamic Ocean, Turning Wind, Tide Cycle, Storm Squalls, Waterspouts, and Fog Bank with Ringing Fog-Bell Buoys.
## Everything that decides gameplay runs deterministically in step(d); visuals update alongside when not headless.

const OCEAN_SHADER := preload("res://play/sea_of_sails/ocean.gdshader")
const WATER_RADIUS := 420.0
const PLAY_LIMIT := 152.0
const TIDE_PERIOD := 44.0

var seen := DisplayServer.get_name() != "headless"
var sim_time := 0.0

# Wind state
var wind_angle := 0.4
var wind_base_angle := 0.4
var wind_veer_rate := 0.05
var wind_dir := Vector3(0.4, 0.0, -0.9).normalized()
var wind_strength := 1.0  # 0.7..1.8

# Tide state (-0.85 low tide to +0.55 high tide; low tide opens the Tidal Grotto!)
var tide_phase := 0.0
var tide_level := 0.0
var is_low_tide := false

# Weather / Storm state
var storm_cycle := 0.0
var storm_period := 78.0
var storm_mix := 0.0  # 0 calm/breeze .. 1 full squall
var wave_amp := 0.42

# Fog bank (moves slowly or guards a channel; steered through by ringing bell buoys)
var fog_center := Vector3(60.0, 0.0, -40.0)
var fog_radius := 44.0
var in_fog := false
var fog_bells := []  # [{"node": Node3D, "pos": Vector3, "ring_t": float, "rings": MeshInstance3D}]

# Waterspouts (roaming storm funnels that pull/spin ships & risk leaks)
var spouts := []  # [{"node": Node3D, "pos": Vector3, "vel": Vector3, "radius": float, "active": bool, "phase": float}]

# Visual nodes
var ocean_mesh: MeshInstance3D
var ocean_mat: ShaderMaterial
var water_zone: Area3D
var ribbon_mm: MultiMeshInstance3D
var ribbon_data := []
var fog_mesh: MeshInstance3D
var rain_mm: MultiMeshInstance3D
var rain_data := []
var _env: Environment
var _base_fog_density := 0.0025
var _base_fog_color := Color(0.75, 0.84, 0.92)
var _rng := RandomNumberGenerator.new()
var _vis_rng := RandomNumberGenerator.new()
var _vtick := 0


func setup(r: RandomNumberGenerator, fog_pos: Vector3, bell_positions: Array, hard: float, palette: Dictionary) -> void:
	_rng.seed = r.randi()
	_vis_rng.seed = _rng.randi()
	wind_base_angle = r.randf_range(-PI, PI)
	wind_angle = wind_base_angle
	wind_veer_rate = r.randf_range(0.032, 0.068) * (1.0 if r.randf() < 0.5 else -1.0)
	tide_phase = r.randf_range(0.0, TAU)
	storm_period = lerpf(92.0, 62.0, hard)
	storm_cycle = r.randf_range(12.0, 32.0)  # start with nice weather, squall comes later
	fog_center = fog_pos
	fog_radius = lerpf(36.0, 48.0, hard)
	_update_wind_and_tide(0.0)
	_build_water_zone()
	if seen:
		_build_ocean_mesh(palette)
		_build_wind_ribbons()
		_build_fog_bank()
		_build_rain_sheet()
	_build_fog_bells(bell_positions)
	_build_waterspouts(r, hard)


func attach_environment(env: Environment) -> void:
	_env = env
	if _env:
		_base_fog_density = _env.fog_density
		_base_fog_color = _env.fog_light_color


func _build_water_zone() -> void:
	water_zone = Area3D.new()
	water_zone.name = "OceanWaterZone"
	water_zone.collision_layer = 16
	water_zone.collision_mask = 0
	water_zone.monitoring = false
	water_zone.monitorable = true
	water_zone.add_to_group("zone")
	water_zone.set_meta("kind", "water")
	water_zone.set_meta("top", 0.0)
	var col := CollisionShape3D.new()
	var box := BoxShape3D.new()
	box.size = Vector3(WATER_RADIUS * 2.2, 42.0, WATER_RADIUS * 2.2)
	col.shape = box
	col.position = Vector3(0.0, -21.0, 0.0)
	water_zone.add_child(col)
	add_child(water_zone)
	# Unconditional deep seabed collider so drawn & headless twins have identical underwater floors!
	var floor_body := StaticBody3D.new()
	floor_body.name = "Seabed"
	floor_body.collision_layer = 1
	floor_body.collision_mask = 0
	var fcol := CollisionShape3D.new()
	var fbox := BoxShape3D.new()
	fbox.size = Vector3(WATER_RADIUS * 2.0, 2.0, WATER_RADIUS * 2.0)
	fcol.shape = fbox
	fcol.position = Vector3(0.0, -16.0, 0.0)
	floor_body.add_child(fcol)
	if seen:
		var fmesh := MeshInstance3D.new()
		var fp := PlaneMesh.new()
		fp.size = Vector2(WATER_RADIUS * 2.0, WATER_RADIUS * 2.0)
		fmesh.mesh = fp
		fmesh.position = Vector3(0.0, -15.0, 0.0)
		var fmat := StandardMaterial3D.new()
		fmat.albedo_color = Color(0.05, 0.12, 0.18)
		fmat.roughness = 1.0
		fmesh.material_override = fmat
		floor_body.add_child(fmesh)
	add_child(floor_body)


func _build_ocean_mesh(palette: Dictionary) -> void:
	ocean_mesh = MeshInstance3D.new()
	ocean_mesh.name = "OceanSurface"
	var plane := PlaneMesh.new()
	plane.size = Vector2(WATER_RADIUS * 2.0, WATER_RADIUS * 2.0)
	plane.subdivide_width = 64
	plane.subdivide_depth = 64
	ocean_mesh.mesh = plane
	ocean_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	ocean_mat = ShaderMaterial.new()
	ocean_mat.shader = OCEAN_SHADER
	ocean_mat.set_shader_parameter("deep_color", palette.get("deep", Color(0.03, 0.17, 0.30)))
	ocean_mat.set_shader_parameter("shallow_color", palette.get("shallow", Color(0.11, 0.56, 0.56)))
	ocean_mat.set_shader_parameter("foam_color", Color(0.93, 0.97, 0.99))
	ocean_mesh.material_override = ocean_mat
	add_child(ocean_mesh)


func _build_wind_ribbons() -> void:
	# 36 lightweight translucent air streaks streaming in the wind around the camera/ship
	ribbon_mm = MultiMeshInstance3D.new()
	ribbon_mm.name = "WindRibbons"
	ribbon_mm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.instance_count = 36
	var box := BoxMesh.new()
	box.size = Vector3(0.06, 0.04, 5.5)
	mm.mesh = box
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.95, 0.98, 1.0, 0.28)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	mat.cull_mode = BaseMaterial3D.CULL_DISABLED
	ribbon_mm.material_override = mat
	ribbon_mm.multimesh = mm
	add_child(ribbon_mm)
	for i in 36:
		ribbon_data.append({
			"off": Vector3(_vis_rng.randf_range(-42.0, 42.0), _vis_rng.randf_range(2.2, 13.0), _vis_rng.randf_range(-42.0, 42.0)),
			"phase": _vis_rng.randf_range(0.0, TAU),
			"speed": _vis_rng.randf_range(12.0, 20.0),
		})


func _build_rain_sheet() -> void:
	rain_mm = MultiMeshInstance3D.new()
	rain_mm.name = "SquallRain"
	rain_mm.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	rain_mm.visible = false
	var mm := MultiMesh.new()
	mm.transform_format = MultiMesh.TRANSFORM_3D
	mm.instance_count = 140
	var b := BoxMesh.new()
	b.size = Vector3(0.025, 1.15, 0.025)
	mm.mesh = b
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.80, 0.88, 0.96, 0.42)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	rain_mm.material_override = mat
	rain_mm.multimesh = mm
	add_child(rain_mm)
	for i in 140:
		rain_data.append(Vector3(_vis_rng.randf_range(-24.0, 24.0), _vis_rng.randf_range(0.0, 18.0), _vis_rng.randf_range(-24.0, 24.0)))


func _build_fog_bank() -> void:
	# Low-lying mist ring on the water marking the Fog-Bell sector without washing out the camera!
	fog_mesh = MeshInstance3D.new()
	fog_mesh.name = "FogBankVisual"
	fog_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var tor := TorusMesh.new()
	tor.inner_radius = fog_radius * 0.72
	tor.outer_radius = fog_radius * 1.02
	tor.rings = 28
	tor.ring_segments = 8
	fog_mesh.mesh = tor
	fog_mesh.position = fog_center + Vector3(0.0, 1.2, 0.0)
	fog_mesh.scale = Vector3(1.0, 0.25, 1.0)
	var mat := StandardMaterial3D.new()
	mat.albedo_color = Color(0.86, 0.91, 0.95, 0.22)
	mat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
	mat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
	fog_mesh.material_override = mat
	add_child(fog_mesh)


func _build_fog_bells(positions: Array) -> void:
	for i in positions.size():
		var p: Vector3 = positions[i]
		var root := Node3D.new()
		root.name = "FogBell_%d" % i
		root.position = Vector3(p.x, 0.0, p.z)
		add_child(root)
		var ring_mesh: MeshInstance3D = null
		if seen:
			# Floating timber raft + steel cage + gleaming brass bell + warm lantern
			var base := MeshInstance3D.new()
			var c := CylinderMesh.new()
			c.top_radius = 1.45
			c.bottom_radius = 1.65
			c.height = 0.7
			c.radial_segments = 12
			base.mesh = c
			base.material_override = Lib.surface("wood planks", _vis_rng, 2.0)
			root.add_child(base)
			var arch_mat := StandardMaterial3D.new()
			arch_mat.albedo_color = Color(0.24, 0.27, 0.30)
			arch_mat.metallic = 0.65
			arch_mat.roughness = 0.45
			for s in [-1.0, 1.0]:
				var post := MeshInstance3D.new()
				var pb := BoxMesh.new()
				pb.size = Vector3(0.18, 3.6, 0.18)
				post.mesh = pb
				post.position = Vector3(s * 0.95, 1.9, 0.0)
				post.material_override = arch_mat
				root.add_child(post)
			var bar := MeshInstance3D.new()
			var bb := BoxMesh.new()
			bb.size = Vector3(2.2, 0.2, 0.2)
			bar.mesh = bb
			bar.position = Vector3(0.0, 3.65, 0.0)
			bar.material_override = arch_mat
			root.add_child(bar)
			var bell := Lib.make("bell/bell_528a4d85", 1.1)
			bell.position = Vector3(0.0, 2.45, 0.0)
			root.add_child(bell)
			var light := OmniLight3D.new()
			light.position = Vector3(0.0, 4.1, 0.0)
			light.light_color = Color(1.0, 0.85, 0.45)
			light.light_energy = 2.6
			light.omni_range = 16.0
			root.add_child(light)
			# Expanding golden acoustic chime ring so you navigate the fog by bell!
			ring_mesh = MeshInstance3D.new()
			var torus := TorusMesh.new()
			torus.inner_radius = 0.86
			torus.outer_radius = 1.0
			torus.rings = 24
			torus.ring_segments = 8
			ring_mesh.mesh = torus
			ring_mesh.position = Vector3(0.0, 3.2, 0.0)
			ring_mesh.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			var rmat := StandardMaterial3D.new()
			rmat.albedo_color = Color(1.0, 0.88, 0.45, 0.75)
			rmat.emission_enabled = true
			rmat.emission = Color(1.0, 0.82, 0.35)
			rmat.emission_energy_multiplier = 2.2
			rmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			rmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			ring_mesh.material_override = rmat
			root.add_child(ring_mesh)
		fog_bells.append({"node": root, "pos": Vector3(p.x, 0.0, p.z), "ring_t": float(i) * 1.1, "ring": ring_mesh})
		Yard.thing(root, "fog bell", {"use": false, "size": Vector3(2.8, 4.2, 2.8)})


func _build_waterspouts(r: RandomNumberGenerator, hard: float) -> void:
	var count := 2 if hard < 0.55 else 3
	for i in count:
		var ang := r.randf_range(0.0, TAU)
		var dist := r.randf_range(58.0, 118.0)
		var p := Vector3(cos(ang) * dist, 0.0, sin(ang) * dist)
		var root := Node3D.new()
		root.name = "Waterspout_%d" % i
		root.position = p
		add_child(root)
		if seen:
			# Swirling layered tornado-funnel of ocean spray
			var fmat := StandardMaterial3D.new()
			fmat.albedo_color = Color(0.68, 0.84, 0.92, 0.52)
			fmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			fmat.roughness = 0.35
			fmat.cull_mode = BaseMaterial3D.CULL_DISABLED
			var lower := MeshInstance3D.new()
			var c1 := CylinderMesh.new()
			c1.bottom_radius = 4.6
			c1.top_radius = 1.7
			c1.height = 10.0
			c1.radial_segments = 18
			lower.mesh = c1
			lower.position.y = 4.5
			lower.material_override = fmat
			root.add_child(lower)
			var upper := MeshInstance3D.new()
			var c2 := CylinderMesh.new()
			c2.bottom_radius = 1.7
			c2.top_radius = 6.2
			c2.height = 18.0
			c2.radial_segments = 18
			upper.mesh = c2
			upper.position.y = 18.0
			upper.material_override = fmat
			root.add_child(upper)
			var foam_ring := MeshInstance3D.new()
			var tr := TorusMesh.new()
			tr.inner_radius = 2.6
			tr.outer_radius = 5.4
			tr.rings = 18
			tr.ring_segments = 8
			foam_ring.mesh = tr
			foam_ring.position.y = 0.4
			var rmat := StandardMaterial3D.new()
			rmat.albedo_color = Color(0.92, 0.97, 1.0, 0.78)
			rmat.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
			rmat.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
			foam_ring.material_override = rmat
			root.add_child(foam_ring)
		spouts.append({
			"node": root,
			"pos": p,
			"orbit_r": dist,
			"orbit_a": ang,
			"orbit_w": r.randf_range(0.055, 0.095) * (1.0 if i % 2 == 0 else -1.0),
			"radius": 9.5,
			"phase": float(i) * 2.1,
			"active": false,
		})
		Yard.thing(root, "waterspout", {"hurts": true, "size": Vector3(7.0, 22.0, 7.0)})


func wave_height(x: float, z: float) -> float:
	var d1 := Vector2(wind_dir.x, wind_dir.z).normalized()
	var d2 := Vector2(-d1.y, d1.x) * 0.65 + d1 * 0.76
	var w1 := sin((x * d1.x + z * d1.y) * 0.16 - sim_time * 1.45)
	var w2 := sin((x * d2.x + z * d2.y) * 0.27 - sim_time * 1.95 + 1.3) * 0.55
	var w3 := sin((x * 0.11 - z * 0.13) + sim_time * 1.1) * 0.35
	var fade := 1.0 - smoothstep(140.0, 320.0, Vector2(x, z).length())
	return tide_level * 0.35 + (w1 + w2 + w3) * 0.52 * wave_amp * fade


func _update_wind_and_tide(d: float) -> void:
	sim_time += d
	wind_angle = wrapf(wind_base_angle + sin(sim_time * wind_veer_rate) * 0.95 + sim_time * wind_veer_rate * 0.28, -PI, PI)
	wind_dir = Vector3(sin(wind_angle), 0.0, -cos(wind_angle)).normalized()
	# Storm cycle: periodic squall lasting ~22 seconds every storm_period
	storm_cycle = fposmod(storm_cycle + d, storm_period)
	var target_storm := 0.0
	if storm_cycle > storm_period - 24.0:
		var u := (storm_cycle - (storm_period - 24.0)) / 24.0
		target_storm = sin(u * PI)
	storm_mix = move_toward(storm_mix, target_storm, d * 0.25)
	wind_strength = lerpf(0.95, 1.75, storm_mix) + 0.12 * sin(sim_time * 0.37)
	wave_amp = lerpf(0.36, 0.92, storm_mix)
	# Deterministic tide cycle: 44 seconds full cycle; low tide when sin < -0.15 (~45% of time)
	var tp := tide_phase + sim_time * (TAU / TIDE_PERIOD)
	tide_level = sin(tp)
	is_low_tide = tide_level < -0.12


func step(d: float, focus_pos: Vector3, island_centers: Array, force_storm := 0.0) -> void:
	_update_wind_and_tide(d)
	if force_storm > storm_mix:
		storm_mix = move_toward(storm_mix, force_storm, d * 0.5)
		wave_amp = lerpf(0.36, 0.95, storm_mix)
		wind_strength = lerpf(0.95, 1.85, storm_mix)
	# Update water zone top smoothly with tide
	if water_zone:
		water_zone.set_meta("top", tide_level * 0.35)
	# Check fog bank proximity
	var fdist := Vector2(focus_pos.x - fog_center.x, focus_pos.z - fog_center.z).length()
	in_fog = fdist < fog_radius
	# Update fog bells
	for b in fog_bells:
		b.ring_t = fposmod(b.ring_t + d, 2.6)
		var wh := wave_height(b.pos.x, b.pos.z)
		b.node.position.y = wh
		if seen:
			b.node.rotation.z = sin(sim_time * 2.1 + b.pos.x * 0.1) * 0.14
			b.node.rotation.x = cos(sim_time * 1.7 + b.pos.z * 0.1) * 0.10
			if b.ring:
				var k: float = b.ring_t / 2.6
				var sc := lerpf(1.2, 16.0, k)
				b.ring.scale = Vector3(sc, 1.0, sc)
				var rm: StandardMaterial3D = b.ring.material_override
				rm.albedo_color.a = (1.0 - k) * (0.85 if in_fog else 0.45)
	# Update waterspouts (visible & active whenever storm_mix > 0.25 or permanently roaming gently on outer sea!)
	for s in spouts:
		s.orbit_a += s.orbit_w * d * lerpf(0.75, 1.45, storm_mix)
		var target_p := Vector3(cos(s.orbit_a) * s.orbit_r, 0.0, sin(s.orbit_a) * s.orbit_r)
		# Gently steer waterspouts around islands so they stay on open water
		for ic in island_centers:
			var away := Vector2(target_p.x - ic.pos.x, target_p.z - ic.pos.z)
			var min_d: float = ic.radius + 14.0
			if away.length() < min_d and away.length() > 0.1:
				var push := away.normalized() * min_d
				target_p.x = ic.pos.x + push.x
				target_p.z = ic.pos.z + push.y
		s.pos = s.pos.lerp(target_p, clampf(d * 1.8, 0.0, 1.0))
		s.active = storm_mix > 0.18 or s.phase < 1.0  # at least 1 outer waterspout always roams the deep sea!
		s.node.position = Vector3(s.pos.x, wave_height(s.pos.x, s.pos.z) - 0.5, s.pos.z)
		s.node.visible = s.active
		if seen and s.active:
			s.node.rotation.y += d * 4.8
			var sc := lerpf(0.75, 1.15, storm_mix)
			s.node.scale = Vector3(sc, sc, sc)
	if not seen:
		return
	_vtick += 1
	# Update ocean shader uniforms
	if ocean_mat:
		ocean_mat.set_shader_parameter("sim_time", sim_time)
		ocean_mat.set_shader_parameter("wind_dir", Vector2(wind_dir.x, wind_dir.z))
		ocean_mat.set_shader_parameter("wave_amp", wave_amp)
		ocean_mat.set_shader_parameter("storm_mix", storm_mix)
		ocean_mesh.position.y = tide_level * 0.35
	if _vtick % 2 != 0:
		return
	var vd := d * 2.0
	# Update dynamic atmospheric fog inside fog bank & squalls
	if _env:
		var fog_k := clampf(1.0 - (fdist - fog_radius * 0.55) / (fog_radius * 0.55), 0.0, 1.0)
		var target_dens := maxf(_base_fog_density + storm_mix * 0.005, lerpf(_base_fog_density, 0.017, fog_k))
		_env.fog_density = lerpf(_env.fog_density, target_dens, clampf(vd * 3.0, 0.0, 1.0))
		var target_col := _base_fog_color.lerp(Color(0.45, 0.52, 0.58), storm_mix * 0.55).lerp(Color(0.84, 0.89, 0.92), fog_k * 0.65)
		_env.fog_light_color = _env.fog_light_color.lerp(target_col, clampf(vd * 3.0, 0.0, 1.0))
	# Update wind ribbons around focus_pos (30 Hz visual update)
	if ribbon_mm:
		var wyaw := atan2(-wind_dir.x, -wind_dir.z)
		var rbasis := Basis(Vector3.UP, wyaw)
		var mm := ribbon_mm.multimesh
		for i in ribbon_data.size():
			var rd: Dictionary = ribbon_data[i]
			rd.off += wind_dir * rd.speed * wind_strength * vd
			if rd.off.x > 42.0: rd.off.x -= 84.0
			elif rd.off.x < -42.0: rd.off.x += 84.0
			if rd.off.z > 42.0: rd.off.z -= 84.0
			elif rd.off.z < -42.0: rd.off.z += 84.0
			var p := Vector3(focus_pos.x + rd.off.x, rd.off.y + sin(sim_time * 2.5 + rd.phase) * 0.5, focus_pos.z + rd.off.z)
			var pulse := 0.55 + 0.45 * sin(sim_time * 3.2 + rd.phase)
			mm.set_instance_transform(i, Transform3D(rbasis * Basis.from_scale(Vector3(1.0, 1.0, pulse * wind_strength)), p))
	# Update squall rain sheet
	if rain_mm:
		rain_mm.visible = storm_mix > 0.2
		if rain_mm.visible:
			var mm := rain_mm.multimesh
			var rbasis := Basis.from_euler(Vector3(0.22 * wind_dir.z, 0.0, -0.22 * wind_dir.x))
			for i in rain_data.size():
				var p: Vector3 = rain_data[i]
				p.y -= 24.0 * vd
				p += wind_dir * 7.0 * vd
				if p.y < 0.0: p.y += 18.0
				if p.x > 24.0: p.x -= 48.0
				elif p.x < -24.0: p.x += 48.0
				if p.z > 24.0: p.z -= 48.0
				elif p.z < -24.0: p.z += 48.0
				rain_data[i] = p
				mm.set_instance_transform(i, Transform3D(rbasis, Vector3(focus_pos.x + p.x, p.y, focus_pos.z + p.z)))


func waterspout_force(ship_pos: Vector3) -> Dictionary:
	for s in spouts:
		if not s.active:
			continue
		var diff := Vector3(s.pos.x - ship_pos.x, 0.0, s.pos.z - ship_pos.z)
		var dist := diff.length()
		if dist < s.radius * 2.2 and dist > 0.2:
			var k: float = 1.0 - dist / (float(s.radius) * 2.2)
			var toward := diff / dist
			var swirl := Vector3(-toward.z, 0.0, toward.x)
			return {
				"hit": dist < s.radius * 0.9,
				"force": (toward * 7.0 + swirl * 11.0) * k,
				"spin": 2.4 * k,
			}
	return {"hit": false, "force": Vector3.ZERO, "spin": 0.0}
