extends Node3D
## Maritime weapons (carry 2 slots), ballistic shots with recoil & drop, smoke clouds, flares,
## weighted nets, weapon pickup caches, and hand-loaded/hand-aimed Coastal Cannons!

const Make := preload("res://kit/items_make.gd")
const Marks := preload("res://kit/marks.gd")
const MIST_SHADER := preload("res://play/storm_island/storm_mist.gdshader")

const DEFS := {
	"cutlass": {
		"name": "Cutlass", "kind": "melee", "model": "weapons/wooden_handle_saber",
		"dmg": 0.28, "reach": 2.35, "rate": 0.42, "clip": 0, "reload": 0.0,
		"recoil": 0.0, "drop": 0.0, "speed": 0.0, "loud": 6.0, "color": Color("c8d4dc"),
		"desc": "Swift curved blade; slashes nets & walls",
	},
	"harpoon": {
		"name": "Harpoon", "kind": "ranged", "model": "spear/spear_f3f8ae18",
		"dmg": 0.42, "rate": 0.95, "clip": 3, "reload": 1.6,
		"recoil": 0.095, "drop": 9.5, "speed": 34.0, "loud": 14.0, "pierce_wall": true,
		"color": Color("90b8cc"), "desc": "Heavy barbed spear; staggers foes & Kraken",
	},
	"blunderbuss": {
		"name": "Blunderbuss", "kind": "pellet", "model": "gun/low_poly_pirate_blunderbuss_gun_075bb97c",
		"dmg": 0.14, "pellets": 6, "spread": 0.11, "rate": 1.05, "clip": 4, "reload": 1.8,
		"recoil": 0.14, "drop": 6.0, "speed": 32.0, "loud": 42.0, "push": 9.5,
		"color": Color("d89a4a"), "desc": "Close-range blast; knocks foes & breaks walls",
	},
	"crossbow": {
		"name": "Crossbow", "kind": "ranged", "model": "crossbow/crossbow_42d9d427",
		"dmg": 0.36, "rate": 0.72, "clip": 5, "reload": 1.4,
		"recoil": 0.045, "drop": 7.5, "speed": 42.0, "loud": 4.0, "headshot": 1.9,
		"color": Color("82c08a"), "desc": "Silent precise bolt; never startles gulls",
	},
	"flare_gun": {
		"name": "Flare Gun", "kind": "flare", "model": "survival/flaregun",
		"dmg": 0.24, "rate": 1.2, "clip": 3, "reload": 1.7,
		"recoil": 0.07, "drop": 10.5, "speed": 26.0, "loud": 38.0,
		"color": Color("ff5a3a"), "desc": "Lights fog & dark; sets targets smoking",
	},
	"net": {
		"name": "Weighted Net", "kind": "net", "model": "fantasy_props_megakit/rope_1",
		"dmg": 0.08, "rate": 1.1, "clip": 3, "reload": 1.8,
		"recoil": 0.03, "drop": 15.0, "speed": 19.0, "loud": 8.0,
		"color": Color("d6be86"), "desc": "Tangles & roots foes for 3.5 seconds",
	},
	"smoke_pot": {
		"name": "Smoke Pot", "kind": "smoke", "model": "pirate_kit/prop_bomb",
		"dmg": 0.05, "rate": 1.2, "clip": 3, "reload": 2.0,
		"recoil": 0.03, "drop": 15.5, "speed": 18.0, "loud": 14.0,
		"color": Color("7d8b96"), "desc": "Thick sea-smoke cloud breaks enemy sight",
	},
}
const RANGED_POOL := ["harpoon", "blunderbuss", "crossbow", "flare_gun", "net", "smoke_pot"]

var seen := DisplayServer.get_name() != "headless"
var game: Node3D
var projectiles := []
var smoke_clouds := []   # {pos, radius, left, node}
var flares := []         # {pos, left, node}
var pickups := []        # Array of WeaponPickup
var cannons := []        # Array of CoastalCannon
var ammo_props := []     # Loose RigidBody3D powder kegs & cannonballs
var _smoke_mat: ShaderMaterial


func setup(g: Node3D) -> void:
	game = g
	if seen:
		_smoke_mat = ShaderMaterial.new()
		_smoke_mat.shader = MIST_SHADER
		_smoke_mat.set_shader_parameter("tint", Color(0.36, 0.42, 0.48, 0.56))
		_smoke_mat.set_shader_parameter("soft_edge", 1.7)
		_smoke_mat.set_shader_parameter("scroll", 0.35)


func _physics_process(d: float) -> void:
	# Update projectiles
	for i in range(projectiles.size() - 1, -1, -1):
		var p: Dictionary = projectiles[i]
		p.life -= d
		if p.life <= 0.0:
			_end_proj(p, p.pos, Vector3.UP, null)
			projectiles.remove_at(i)
			continue
		var prev: Vector3 = p.pos
		p.vel.y -= p.drop * d
		var next: Vector3 = prev + p.vel * d
		var hit := _sweep_proj(prev, next, p)
		if not hit.is_empty():
			_end_proj(p, hit.pos, hit.normal, hit.who)
			projectiles.remove_at(i)
			continue
		p.pos = next
		if is_instance_valid(p.node):
			p.node.global_position = p.pos
			if p.vel.length_squared() > 0.1:
				p.node.look_at(p.pos + p.vel, Vector3.UP)
		# Splash on sea surface
		if game.sea and p.pos.y <= game.sea.sea_level:
			_end_proj(p, Vector3(p.pos.x, game.sea.sea_level, p.pos.z), Vector3.UP, null)
			projectiles.remove_at(i)

	# Update smoke clouds
	for i in range(smoke_clouds.size() - 1, -1, -1):
		var sc: Dictionary = smoke_clouds[i]
		sc.left -= d
		if is_instance_valid(sc.node):
			var k: float = clampf(sc.left / 1.5, 0.0, 1.0) * clampf((sc.total - sc.left) * 3.0, 0.25, 1.0)
			sc.node.scale = Vector3.ONE * k
		if sc.left <= 0.0:
			if is_instance_valid(sc.node):
				sc.node.queue_free()
			smoke_clouds.remove_at(i)

	# Update burning flares
	for i in range(flares.size() - 1, -1, -1):
		var fl: Dictionary = flares[i]
		fl.left -= d
		if fl.left <= 0.0:
			if is_instance_valid(fl.node):
				fl.node.queue_free()
			flares.remove_at(i)


func in_smoke(p: Vector3) -> bool:
	for sc in smoke_clouds:
		if p.distance_to(sc.pos) < sc.radius:
			return true
	return false


func sight_blocked_by_smoke(a: Vector3, b: Vector3) -> bool:
	var ab := b - a
	var len_sq := ab.length_squared()
	if len_sq < 0.01:
		return false
	for sc in smoke_clouds:
		var t: float = clampf((sc.pos - a).dot(ab) / len_sq, 0.0, 1.0)
		var closest := a + ab * t
		if closest.distance_to(sc.pos) < sc.radius * 0.85:
			return true
	return false


func fire_weapon(wid: String, by: Node3D, side: String, origin: Vector3, dir: Vector3, dmg_scale := 1.0) -> void:
	var def: Dictionary = DEFS[wid]
	if def.loud >= 14.0 and game.has_method("emit_sound"):
		game.emit_sound(def.name + " Shot", origin, def.loud, side)
	match def.kind:
		"pellet":
			var n: int = def.pellets
			for k in n:
				var spr: Vector3 = Vector3(Yard.r.randf_range(-1.0, 1.0), Yard.r.randf_range(-0.7, 0.7), Yard.r.randf_range(-1.0, 1.0)) * def.spread
				var v: Vector3 = (dir + spr).normalized() * def.speed
				_spawn_proj(wid, by, side, origin, v, def.drop, def.dmg * dmg_scale, def.get("push", 5.0), 1.4, "pellet")
			if seen:
				Marks.burst(self, origin + dir * 0.6, "smoke", 1.1, Color(0.75, 0.72, 0.68))
				Marks.burst(self, origin + dir * 0.5, "sparks", 1.0, Color(1.0, 0.75, 0.3))
		"ranged":
			_spawn_proj(wid, by, side, origin, dir.normalized() * def.speed, def.drop, def.dmg * dmg_scale, 3.8 if wid == "harpoon" else 2.2, 3.0, wid)
		"flare":
			_spawn_proj(wid, by, side, origin, dir.normalized() * def.speed, def.drop, def.dmg * dmg_scale, 2.5, 3.5, "flare")
			if by == Yard.me:
				Yard.did("light")
		"net":
			_spawn_proj(wid, by, side, origin, (dir.normalized() + Vector3(0.0, 0.22, 0.0)).normalized() * def.speed, def.drop, def.dmg, 1.0, 3.0, "net")
		"smoke":
			_spawn_proj(wid, by, side, origin, (dir.normalized() + Vector3(0.0, 0.24, 0.0)).normalized() * def.speed, def.drop, def.dmg, 0.5, 3.0, "smoke")


func fire_cannonball(by: Node3D, side: String, origin: Vector3, vel: Vector3) -> void:
	_spawn_proj("cannon", by, side, origin, vel, 18.0, 0.72, 13.0, 4.5, "cannon")
	if game.has_method("emit_sound"):
		game.emit_sound("Cannon Boom", origin, 85.0, side)
	if seen:
		Marks.burst(self, origin, "smoke", 2.6, Color(0.55, 0.55, 0.58))
		Marks.burst(self, origin, "sparks", 2.2, Color(1.0, 0.65, 0.2))


func _spawn_proj(wid: String, by: Node3D, side: String, pos: Vector3, vel: Vector3, drop: float, dmg: float, push: float, life: float, style_k: String) -> void:
	var vis: Node3D = null
	if seen:
		var m := Make.new()
		match style_k:
			"harpoon":
				m.color = Color("b4c2cc")
				m.tube("metal", Vector3(0, 0, 0.5), Vector3(0, 0, -0.6), 0.028, 6)
				m.color = Color("d8b272")
				m.tube("wood", Vector3(0, 0, 0.0), Vector3(0, 0, 0.7), 0.022, 6)
			"crossbow":
				m.color = Color("d9c08a")
				m.tube("wood", Vector3(0, 0, 0.25), Vector3(0, 0, -0.3), 0.018, 5)
				m.color = Color("cfd8e0")
				m.ball("metal", Vector3(0, 0, -0.32), 0.032, 1.0, 6)
			"flare":
				m.color = Color("ff4c28")
				m.ball("glow", Vector3.ZERO, 0.14, 1.0, 8)
			"net":
				m.color = Color("ccb47d")
				m.ball("cloth", Vector3.ZERO, 0.22, 0.7, 8)
			"smoke":
				m.color = Color("464e56")
				m.ball("clay", Vector3.ZERO, 0.16, 1.0, 8)
			"cannon":
				m.color = Color("262930")
				m.ball("metal", Vector3.ZERO, 0.24, 1.0, 10)
			_:
				m.color = Color("ffbc5c")
				m.ball("glow", Vector3.ZERO, 0.055, 1.0, 6)
		vis = m.node()
		add_child(vis)
		vis.global_position = pos
		if vel.length_squared() > 0.1:
			vis.look_at(pos + vel, Vector3.UP)
	projectiles.append({
		"wid": wid, "by": by, "side": side, "pos": pos, "vel": vel,
		"drop": drop, "dmg": dmg, "push": push, "life": life, "style": style_k, "node": vis,
	})


func _sweep_proj(prev: Vector3, next: Vector3, p: Dictionary) -> Dictionary:
	# 1. Check fighters directly (cheap segment-capsule test, works reliably regardless of physics layer quirks)
	var ab := next - prev
	var len_sq := maxf(ab.length_squared(), 1e-6)
	var best_t := 1.01
	var hit_who: Node3D = null
	var hit_pos := next
	for f in game.all_fighters():
		if not is_instance_valid(f) or f == p.by:
			continue
		if f.get("side") == p.side or f.get("eliminated") == true:
			continue
		if f.get("downed") == true:
			continue
		var fpos: Vector3 = f.global_position
		var center := fpos + Vector3(0.0, 0.95, 0.0)
		var t := clampf((center - prev).dot(ab) / len_sq, 0.0, 1.0)
		var q := prev + ab * t
		var flat := Vector2(q.x - fpos.x, q.z - fpos.z).length()
		var rad := 0.72 if p.style in ["net", "cannon", "flare"] else 0.56
		if flat < rad and q.y >= fpos.y - 0.15 and q.y <= fpos.y + 1.95 and t < best_t:
			best_t = t
			hit_who = f
			hit_pos = q
	# 2. Check Kraken arms
	for k in game.sea.krakens:
		if not is_instance_valid(k) or not k.visible or k.state in ["submerged", "retreat"]:
			continue
		var kp: Vector3 = k.global_position + Vector3(0.0, 3.2, 0.0)
		var t := clampf((kp - prev).dot(ab) / len_sq, 0.0, 1.0)
		var q := prev + ab * t
		if q.distance_to(kp) < 2.2 and t < best_t:
			best_t = t
			hit_who = k
			hit_pos = q
	# 3. Raycast world & destructibles
	var ray := PhysicsRayQueryParameters3D.create(prev, next, 1 | 8)
	if is_instance_valid(p.by) and p.by is CollisionObject3D:
		ray.exclude = [p.by.get_rid()]
	var world_hit := get_world_3d().direct_space_state.intersect_ray(ray)
	if not world_hit.is_empty():
		var wt: float = prev.distance_to(world_hit.position) / sqrt(len_sq)
		if wt < best_t:
			return {"pos": world_hit.position, "normal": world_hit.normal, "who": world_hit.collider}
	if hit_who != null:
		return {"pos": hit_pos, "normal": -ab.normalized(), "who": hit_who}
	return {}


func _end_proj(p: Dictionary, at: Vector3, normal: Vector3, who: Object) -> void:
	if is_instance_valid(p.node):
		p.node.queue_free()
	var by_me: bool = p.by == Yard.me
	match p.style:
		"smoke":
			_spawn_smoke(at, by_me)
			if by_me:
				Yard.did("throw at")
			return
		"net":
			_spawn_net_burst(at, p.side, by_me)
			if by_me:
				Yard.did("throw at")
			return
		"flare":
			_spawn_flare(at, p.side, p.by)
		"cannon":
			_cannon_explosion(at, p.side, p.by)
			return

	# Standard hit handling
	if who != null and is_instance_valid(who):
		var target := _resolve_hittable(who)
		if target != null and target != p.by:
			var dmg: float = p.dmg
			var head := false
			if target is CharacterBody3D and at.y > target.global_position.y + 1.38:
				head = true
				dmg *= DEFS.get(p.wid, {}).get("headshot", 1.35)
			if target.get_script() and "KrakenArm" in str(target) and p.wid == "harpoon":
				dmg *= 1.8
			if target.has_method("take_hit"):
				var dealt: bool = target.take_hit(dmg, p.by, "struck by " + DEFS.get(p.wid, {}).get("name", "shot"), p.push)
				if dealt and by_me:
					Yard.did("shoot")
					if head:
						Yard.did("headshot")
					if target is CharacterBody3D and target.velocity.length() > 1.2:
						Yard.did("moving target")
					if p.wid == "blunderbuss":
						Yard.did("knocked back")
		elif who is RigidBody3D:
			who.apply_impulse(p.vel.normalized() * 6.0, at - who.global_position)
			if by_me:
				Yard.did("push")
	if seen:
		var burst_k := "splash" if game.sea and at.y <= game.sea.sea_level + 0.15 else "sparks"
		Marks.burst(self, at + normal * 0.1, burst_k, 0.9, Color(0.85, 0.9, 0.95) if burst_k == "splash" else Color(1.0, 0.82, 0.45))


func _resolve_hittable(n: Object) -> Node3D:
	var cur := n
	while cur is Node3D:
		if cur.has_method("take_hit"):
			return cur
		cur = cur.get_parent()
	return null


func _spawn_smoke(at: Vector3, by_me: bool) -> void:
	var n: Node3D = null
	if seen:
		var root := Node3D.new()
		var sph := SphereMesh.new()
		sph.radius = 2.6
		sph.height = 3.2
		sph.radial_segments = 10
		sph.rings = 5
		for i in 5:
			var a := TAU * float(i) / 5.0
			var mi := MeshInstance3D.new()
			mi.mesh = sph
			mi.material_override = _smoke_mat
			mi.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
			mi.position = Vector3(cos(a) * 2.0, 1.4 + float(i % 2) * 0.7, sin(a) * 2.0) if i > 0 else Vector3(0.0, 1.8, 0.0)
			root.add_child(mi)
		add_child(root)
		root.global_position = at
		n = root
		Marks.burst(self, at + Vector3(0.0, 1.0, 0.0), "smoke", 2.2, Color(0.55, 0.60, 0.66))
	smoke_clouds.append({"pos": at + Vector3(0.0, 1.2, 0.0), "radius": 6.8, "left": 10.0, "total": 10.0, "node": n})
	if by_me:
		Yard.did("hide")


func _spawn_net_burst(at: Vector3, side: String, by_me: bool) -> void:
	if seen:
		Marks.wave(self, at + Vector3(0.0, 0.15, 0.0), 3.6, 0.45)
		Marks.burst(self, at + Vector3(0.0, 0.4, 0.0), "dust", 1.2, Color("d2b882"))
	var caught_any := false
	for f in game.all_fighters():
		if not is_instance_valid(f) or f.get("side") == side:
			continue
		if f.global_position.distance_to(at) < 3.6:
			if f.has_method("entangle"):
				f.entangle(3.5)
				caught_any = true
			elif f == Yard.me:
				game.player_entangle(2.5)
				caught_any = true
	if caught_any and by_me:
		Yard.did("stun")


func _spawn_flare(at: Vector3, side: String, by: Node3D) -> void:
	var n: Node3D = null
	if seen:
		n = Node3D.new()
		add_child(n)
		n.global_position = at + Vector3(0.0, 0.35, 0.0)
		var m := Make.new()
		m.color = Color(1.0, 0.48, 0.22)
		m.ball("glow", Vector3.ZERO, 0.32, 1.0, 8)
		m.color = Color(1.0, 0.85, 0.52)
		m.tube("glow", Vector3.ZERO, Vector3(0.0, 2.2, 0.0), 0.08, 6)
		n.add_child(m.node())
		Marks.burst(self, at + Vector3(0.0, 0.4, 0.0), "sparks", 2.2, Color(1.0, 0.45, 0.18))
	flares.append({"pos": at, "left": 8.5, "node": n})
	# Burn/reveal nearby foes & ignite wooden builds
	for f in game.all_fighters():
		if is_instance_valid(f) and f.get("side") != side and f.global_position.distance_to(at) < 3.8:
			if f.has_method("take_hit"):
				f.take_hit(0.16, by, "scorched by a signal flare", 2.0)
			if by == Yard.me:
				Yard.did("burn")
	for bp in game.sea.builds:
		if is_instance_valid(bp) and bp.global_position.distance_to(at) < 3.5:
			bp.take_hit(0.45, by, "flare", 0.0)


func _cannon_explosion(at: Vector3, side: String, by: Node3D) -> void:
	if seen:
		Marks.burst(self, at + Vector3(0.0, 0.6, 0.0), "smoke", 3.4, Color(0.48, 0.46, 0.45))
		Marks.burst(self, at + Vector3(0.0, 0.6, 0.0), "sparks", 2.8, Color(1.0, 0.68, 0.22))
		Marks.wave(self, at + Vector3(0.0, 0.2, 0.0), 7.5, 0.5)
		if game.cam:
			var dist: float = game.cam.global_position.distance_to(at)
			if dist < 45.0:
				game.cam.shake(clampf(1.0 - dist / 45.0, 0.15, 0.7))
	if by == Yard.me:
		Yard.did("blow up")
	for f in game.all_fighters():
		if not is_instance_valid(f) or f.get("side") == side:
			continue
		var dist: float = f.global_position.distance_to(at)
		if dist < 6.8 and f.has_method("take_hit"):
			var k := 1.0 - dist / 6.8
			f.take_hit(0.75 * k + 0.18, by, "blasted by a coastal cannon", 12.0 * k + 4.0)
	for bp in game.sea.builds.duplicate():
		if is_instance_valid(bp) and bp.global_position.distance_to(at) < 6.5:
			bp.take_hit(2.0, by, "cannon", 0.0)
	for k in game.sea.krakens:
		if is_instance_valid(k) and k.global_position.distance_to(at) < 7.5:
			k.take_hit(1.2, by, "cannon", 0.0)
	# Impulse loose RigidBody3Ds near blast
	for prop in ammo_props + game.world.loose_props:
		if is_instance_valid(prop) and prop is RigidBody3D:
			var d_vec: Vector3 = prop.global_position - at
			if d_vec.length() < 8.0:
				prop.apply_impulse((d_vec.normalized() + Vector3(0.0, 0.7, 0.0)) * 12.0)


# ===================================================================================================
# WEAPON PICKUP CACHES
# ===================================================================================================
func spawn_pickup(wid: String, at: Vector3) -> Node3D:
	var pk := WeaponPickup.new()
	pk.wid = wid
	pk.weapons = self
	pk.position = at
	add_child(pk)
	pickups.append(pk)
	Yard.thing(pk, DEFS[wid].name.to_lower(), {"good": true, "use": true, "size": Vector3(0.8, 0.7, 0.8)})
	return pk


class WeaponPickup extends Node3D:
	var wid := "crossbow"
	var weapons: Node3D
	var taken := false
	var vis: Node3D
	var t := 0.0

	func _ready() -> void:
		add_to_group("use")
		add_to_group("weapon_pickup")
		if weapons.seen:
			var def: Dictionary = DEFS[wid]
			var pedestal := Make.new()
			pedestal.color = def.color
			pedestal.ball("glow", Vector3(0.0, 0.08, 0.0), 0.34, 0.18, 12)
			add_child(pedestal.node())
			vis = Lib.make(def.model, 0.55 if wid != "harpoon" else 1.25)
			vis.position = Vector3(0.0, 0.55, 0.0)
			if wid == "harpoon":
				vis.rotation = Vector3(0.0, 0.0, 1.1)
			add_child(vis)

	func hint() -> String:
		return "Take " + DEFS[wid].name

	func use(by: Node = null) -> bool:
		if taken or by == null:
			return false
		if by == Yard.me and weapons.game.has_method("player_take_weapon"):
			if weapons.game.player_take_weapon(wid, self):
				take_it()
				return true
		elif by.has_method("take_weapon"):
			by.take_weapon(wid)
			take_it()
			return true
		return false

	func take_it() -> void:
		taken = true
		Yard.forget(self)
		if weapons.seen:
			Marks.burst(weapons, global_position + Vector3(0.0, 0.5, 0.0), "stars", 0.9, DEFS[wid].color)
		queue_free()

	func _process(d: float) -> void:
		t += d
		if vis:
			vis.rotation.y += 1.4 * d
			vis.position.y = 0.58 + sin(t * 2.8) * 0.08


# ===================================================================================================
# COASTAL CANNON (HAND-LOADED WITH POWDER KEG & CANNONBALL, HAND-AIMED BY SWIVEL WHEEL!)
# ===================================================================================================
func spawn_cannon(at: Vector3, yaw: float, island_id: int) -> Node3D:
	var c := CoastalCannon.new()
	c.weapons = self
	c.island_id = island_id
	c.position = at
	c.rotation.y = yaw
	add_child(c)
	cannons.append(c)
	Yard.thing(c, "coastal cannon", {"use": true, "good": true, "size": Vector3(1.6, 1.3, 2.2)})

	# Spawn loose RigidBody3D Powder Keg and Iron Cannonball nearby (memory + carry + load!)
	var side_dir := Vector3(cos(yaw), 0.0, -sin(yaw))
	var back_dir := Vector3(sin(yaw), 0.0, cos(yaw))
	var keg_p := at + side_dir * 3.8 + back_dir * 2.2
	var ball_p := at - side_dir * 3.8 + back_dir * 2.4
	if game.world:
		keg_p.y = game.world.height_at(keg_p.x, keg_p.z) + 0.08
		ball_p.y = game.world.height_at(ball_p.x, ball_p.z) + 0.08
	c.powder_keg = _spawn_ammo_prop("powder_keg", keg_p)
	c.cannon_ball = _spawn_ammo_prop("cannonball", ball_p)
	return c


func _spawn_ammo_prop(kind: String, at: Vector3) -> RigidBody3D:
	var rb := CannonSupply.new()
	rb.kind = kind
	rb.weapons = self
	rb.position = at
	add_child(rb)
	ammo_props.append(rb)
	Yard.thing(rb, "powder keg" if kind == "powder_keg" else "cannonball", {"use": true, "good": true, "size": Vector3(0.6, 0.7, 0.6)})
	return rb


class CannonSupply extends RigidBody3D:
	var kind := "powder_keg"   # "powder_keg" | "cannonball"
	var weapons: Node3D
	var held_by: Node3D = null
	var used_up := false

	var vis: Node3D = null

	func _ready() -> void:
		mass = 14.0 if kind == "powder_keg" else 18.0
		collision_layer = 8
		collision_mask = 1 | 8
		add_to_group("carry")
		add_to_group("use")
		var cs := CollisionShape3D.new()
		if kind == "powder_keg":
			var cyl := CylinderShape3D.new()
			cyl.radius = 0.28
			cyl.height = 0.62
			cs.shape = cyl
			cs.position.y = 0.31
		else:
			var sph := SphereShape3D.new()
			sph.radius = 0.22
			cs.shape = sph
			cs.position.y = 0.22
		add_child(cs)
		if weapons.seen:
			vis = Node3D.new()
			add_child(vis)
			if kind == "powder_keg":
				var m_vis := Lib.make("containers_storage/wine_barrel_01", 0.64)
				vis.add_child(m_vis)
				var band := Make.new()
				band.color = Color("d8432b")
				band.tube("paint", Vector3(0, 0.28, 0), Vector3(0, 0.36, 0), 0.285, 10)
				vis.add_child(band.node())
			else:
				var m := Make.new()
				m.color = Color("2b3038")
				m.ball("metal", Vector3(0.0, 0.22, 0.0), 0.22, 1.0, 12)
				vis.add_child(m.node())

	func hint() -> String:
		if held_by != null:
			return ""
		return "Carry Powder Keg" if kind == "powder_keg" else "Carry Cannonball"

	func use(by: Node = null) -> bool:
		if by == Yard.me and not used_up and held_by == null:
			if weapons.game.has_method("player_carry_supply"):
				return weapons.game.player_carry_supply(self)
		return false


class CoastalCannon extends StaticBody3D:
	var weapons: Node3D
	var island_id := 0
	var state := "empty"   # "empty" -> "powdered" -> "loaded"
	var powder_keg: RigidBody3D
	var cannon_ball: RigidBody3D
	var gunner: Node3D = null
	var swivel_yaw := 0.0
	var elev := 0.26
	var base_yaw := 0.0
	var barrel_piv: Node3D
	var arc_dots := []
	var cool := 0.0
	var fired_once := false

	func _ready() -> void:
		base_yaw = rotation.y
		collision_layer = 1 | 8
		collision_mask = 0
		add_to_group("use")
		add_to_group("cannon")
		var cs := CollisionShape3D.new()
		var b := BoxShape3D.new()
		b.size = Vector3(1.3, 1.15, 1.9)
		cs.shape = b
		cs.position = Vector3(0.0, 0.58, 0.0)
		add_child(cs)
		barrel_piv = Node3D.new()
		add_child(barrel_piv)
		if weapons.seen:
			var vis := Lib.make("cannon/cannon_84d7315b", 1.15)
			vis.rotation.y = PI
			barrel_piv.add_child(vis)
			# Ballistic sight dots (only visible while aiming)
			for i in 10:
				var m := Make.new()
				m.color = Color(1.0, 0.78, 0.28)
				m.ball("glow", Vector3.ZERO, 0.14, 1.0, 6)
				var dnode := m.node()
				dnode.visible = false
				dnode.top_level = true
				add_child(dnode)
				arc_dots.append(dnode)

	func hint() -> String:
		if gunner == Yard.me:
			return "Aim & Fire (ZR) / Step Off (A)"
		match state:
			"empty":
				return "Pour Powder Keg (carry keg here)"
			"powdered":
				return "Load Cannonball (carry shot here)"
			"loaded":
				return "Aim & Fire Cannon"
		return "Cannon"

	func use(by: Node = null) -> bool:
		if by != Yard.me:
			return false
		var g: Node3D = weapons.game
		if gunner == Yard.me:
			leave_cannon()
			return true
		# Check if player carries the needed supply
		var carried = g.carried_supply
		if state == "empty":
			if is_instance_valid(carried) and carried.kind == "powder_keg":
				g.consume_carried_supply()
				state = "powdered"
				Yard.did("pour")
				Yard.did("put down")
				Yard.did("come back with it")
				if g.ui:
					g.ui.announce("Powder rammed! Now carry an iron cannonball.")
				return true
			if g.ui:
				g.ui.announce("Bring a Powder Keg to load the cannon first!")
			return false
		if state == "powdered":
			if is_instance_valid(carried) and carried.kind == "cannonball":
				g.consume_carried_supply()
				state = "loaded"
				Yard.did("put down")
				if g.ui:
					g.ui.announce("Cannon loaded! Press X to aim and ZR to fire!")
				return true
			if g.ui:
				g.ui.announce("Bring an Iron Cannonball to load the barrel!")
			return false
		if state == "loaded" and cool <= 0.0:
			gunner = Yard.me
			Yard.me.stop(true)
			# Pre-turn slightly toward the nearest rival enemy so aiming feels natural
			var foe: Node3D = g.nearest_hostile(global_position)
			if foe != null:
				var to: Vector3 = foe.global_position - global_position
				var want_y := atan2(-to.x, -to.z)
				swivel_yaw = clampf(wrapf(want_y - base_yaw, -PI, PI), -1.35, 1.35)
			return true
		return false

	func leave_cannon() -> void:
		if gunner == Yard.me and is_instance_valid(Yard.me):
			Yard.me.stop(false)
		gunner = null
		for dn in arc_dots:
			if is_instance_valid(dn):
				dn.visible = false

	func muzzle_pos() -> Vector3:
		return global_position + Vector3(0.0, 1.05, 0.0) + muzzle_dir() * 1.45

	func muzzle_dir() -> Vector3:
		var y_ang := base_yaw + swivel_yaw
		var horiz := Vector3(-sin(y_ang), 0.0, -cos(y_ang))
		return (horiz * cos(elev) + Vector3.UP * sin(elev)).normalized()

	func _physics_process(d: float) -> void:
		cool = maxf(0.0, cool - d)
		if gunner == Yard.me and is_instance_valid(Yard.me):
			var st := Input.get_vector("left", "right", "forward", "back")
			var lk := Input.get_vector("look_left", "look_right", "look_up", "look_down")
			var turn_in := st.x + lk.x
			var elev_in := -st.y - lk.y
			if absf(turn_in) > 0.1 or absf(elev_in) > 0.1:
				swivel_yaw = clampf(swivel_yaw - turn_in * 1.4 * d, -1.45, 1.45)
				elev = clampf(elev + elev_in * 0.85 * d, 0.08, 0.62)
				Yard.did("turn knob")
			barrel_piv.rotation.y = swivel_yaw
			var back := Vector3(sin(base_yaw + swivel_yaw), 0.0, cos(base_yaw + swivel_yaw))
			Yard.me.global_position = global_position + back * 1.45
			Yard.me.face = base_yaw + swivel_yaw
			if weapons.seen:
				var p0 := muzzle_pos()
				var v0 := muzzle_dir() * 32.0
				for i in arc_dots.size():
					var t := 0.12 * float(i + 1)
					arc_dots[i].visible = true
					arc_dots[i].global_position = p0 + v0 * t - Vector3(0.0, 9.0 * t * t, 0.0)
			if Input.is_action_just_pressed("zr") or Input.is_action_just_pressed("b"):
				weapons.fire_cannonball(Yard.me, "me", muzzle_pos(), muzzle_dir() * 32.0)
				state = "empty"
				cool = 1.2
				fired_once = true
				# Respawn fresh keg & ball so the cannon can be reloaded again
				_restock()
				leave_cannon()
				if weapons.game.has_method("on_player_fired_cannon"):
					weapons.game.on_player_fired_cannon(self)
			elif Input.is_action_just_pressed("a"):
				leave_cannon()
		else:
			barrel_piv.rotation.y = swivel_yaw

	func _restock() -> void:
		var side_dir := Vector3(cos(base_yaw), 0.0, -sin(base_yaw))
		var back_dir := Vector3(sin(base_yaw), 0.0, cos(base_yaw))
		var kp := global_position + side_dir * 3.8 + back_dir * 2.2
		var bp := global_position - side_dir * 3.8 + back_dir * 2.4
		if weapons.game.world:
			kp.y = weapons.game.world.height_at(kp.x, kp.z) + 0.08
			bp.y = weapons.game.world.height_at(bp.x, bp.z) + 0.08
		if not is_instance_valid(powder_keg) or powder_keg.used_up:
			powder_keg = weapons._spawn_ammo_prop("powder_keg", kp)
		if not is_instance_valid(cannon_ball) or cannon_ball.used_up:
			cannon_ball = weapons._spawn_ammo_prop("cannonball", bp)
