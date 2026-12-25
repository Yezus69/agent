extends SkeletonModifier3D
## Puts hands and feet where they belong on top of any movement of any model: on the rungs of a ladder, on a ledge, under a carried
## crate, on the handles of a glider, on a gun. It finds the bones by their usual names. Only looks. Made by hero_look.gd.

var hero: CharacterBody3D
var bones: Skeleton3D
var parts := {}  # "l" and "r" -> {"arm": [upper, lower, hand], "leg": [...]}
var spine := -1
var _at := {}  # where each hand and foot is now, so that it travels instead of jumping
var _much := {}
var gun: Node3D  # what is held while aiming; it hangs where the shot starts and the hands reach for it


func _ready() -> void:
	bones = get_skeleton()
	for side in ["l", "r"]:
		var arm := [_find(["upperarm", "upper_arm", "arm"], side, ["fore", "lower", "hand"]), _find(["lowerarm", "lower_arm", "forearm"], side, []), _find(["hand", "wrist"], side, ["slot"])]
		var leg := [_find(["upperleg", "upper_leg", "thigh", "upleg"], side, []), _find(["lowerleg", "lower_leg", "shin", "calf", "leg"], side, ["up", "thigh"]), _find(["foot", "ankle"], side, [])]
		parts[side] = {"arm": arm if -1 not in arm else [], "leg": leg if -1 not in leg else []}
	for i in bones.get_bone_count():
		var n := bones.get_bone_name(i).to_lower()
		if spine < 0 and ("spine" in n or "chest" in n or "torso" in n):
			spine = i


func _find(words: Array, side: String, not_: Array) -> int:
	for w in words:
		for i in bones.get_bone_count():
			var n := bones.get_bone_name(i).to_lower()
			if w not in n or "ik" in n or "roll" in n or not_.any(func(x): return x in n):
				continue
			if n.ends_with("." + side) or n.ends_with("_" + side) or n.ends_with("-" + side) or ("left" if side == "l" else "right") in n:
				return i
	return -1


func _process_modification_with_delta(d: float) -> void:
	if hero == null or hero.look == null:
		return
	var goals := {}
	var t: float = hero.s.tall
	var p: Vector3 = hero.global_position + Vector3.UP * hero.soft
	var right := Vector3.UP.cross(hero.forward()) * -1.0
	var up := Vector3.UP
	var f: Vector3 = hero.forward()
	match hero.mode:
		"climb":
			if not hero.look._knows("climb"):
				var face: Vector3 = p + f * (hero.s.wide + 0.03)
				for side in ["l", "r"]:
					var x := -1.0 if side == "l" else 1.0
					var off := 0.5 if side == "l" else 0.0
					var hand := (floorf((p.y + 1.12 * t) / 0.6 - off) + off) * 0.6
					var foot := (floorf((p.y + 0.42 * t) / 0.6 - off - 0.5) + off + 0.5) * 0.6
					goals["arm" + side] = Vector3(face.x, hand, face.z) + right * 0.15 * x
					goals["leg" + side] = Vector3(face.x, foot, face.z) + right * 0.12 * x - f * 0.05
		"ledge", "pull":
			if hero.hold.has("at") and is_instance_valid(hero.hold.body) and (hero.mode == "ledge" or hero.time < 0.3):
				var at: Vector3 = hero._world(hero.hold.at)
				for side in ["l", "r"]:
					goals["arm" + side] = at + right * (-0.2 if side == "l" else 0.2) + up * 0.02 + f * 0.05
		"swing":
			if is_instance_valid(hero.hold.get("rope")):
				var rope = hero.hold.rope
				for side in ["l", "r"]:
					goals["arm" + side] = rope.global_position + rope.at * (hero.hold.down + (0.12 if side == "l" else -0.06)) - f * 0.03
		"wall":
			goals["arml"] = p + f * -hero.s.wide + up * 0.85 * t - right * 0.15
		"air":
			if hero.gliding:
				goals["arml"] = p + up * 1.24 * t - right * 0.24
				goals["armr"] = p + up * 1.24 * t + right * 0.24
	if hero.pushing > 0.0 and hero.mode == "ground" and not hero.look._knows("push"):
		for side in ["l", "r"]:
			goals["arm" + side] = p + f * (hero.s.wide + 0.1) + up * 0.62 * t + right * (-0.18 if side == "l" else 0.18)
	var n: Node3D = hero.hands.holds if hero.hands else null
	if is_instance_valid(n) and hero.s.hands == "" and hero.hands._in > 0.3:
		var b: AABB = hero.hands._box(n)
		var c: Vector3 = n.global_transform * Vector3(b.get_center().x, b.position.y + 0.1 * b.size.y, b.get_center().z)
		var w: float = minf(0.5 * b.size.x * n.global_basis.get_scale().x, 0.45)
		goals["arml"] = c - right * w
		goals["armr"] = c + right * w
	var fight = hero.fight
	if fight and fight.aiming and gun and not hero.look.hidden:
		var way: Vector3 = fight.sight()[1]
		var at: Vector3 = fight.muzzle() - way * 0.12
		var bow: bool = hero.s.shoot == "bow"
		if not gun.top_level:
			gun.set_meta("size", gun.global_basis.get_scale())
			gun.top_level = true
		if bow:
			var hold: Vector3 = p + up * 0.86 * t + way * 0.37 * t - right * 0.05
			gun.global_transform = Transform3D(Basis.looking_at(way, up).scaled(gun.get_meta("size")), hold)
			goals["arml"] = hold - way * 0.05 * t - right * 0.02
			goals["armr"] = hold - way * (0.1 + 0.34 * fight.draw) * t + right * 0.03
		else:
			var grip := at - way * 0.25
			gun.global_transform = Transform3D((Basis.looking_at(way, up) * Basis(Vector3.RIGHT, -PI / 2)).scaled(gun.get_meta("size")), grip)
			goals["armr"] = grip - way * 0.07 * t / 1.7 - up * 0.04  # the wrists: a hand's length before what they hold
			goals["arml"] = grip + way * gun.get_meta("fore") - (right * 0.07 + up * 0.06) * t / 1.7
		if spine >= 0:
			var pose := bones.get_bone_global_pose(spine)
			var side_axis := (bones.global_basis.inverse() * right).normalized()
			pose.basis = Basis(side_axis, 0.6 * hero.view_up) * pose.basis
			bones.set_bone_global_pose(spine, pose)
	elif gun and gun.top_level:
		gun.top_level = false
		gun.transform = gun.get_meta("easy")
	for k in ["arml", "armr", "legl", "legr"]:
		_much[k] = move_toward(_much.get(k, 0.0), 1.0 if goals.has(k) else 0.0, 7.0 * maxf(d, 0.001))
		if goals.has(k):
			var was: Vector3 = _at.get(k, goals[k])
			var goal: Vector3 = goals[k]
			_at[k] = goal if was.distance_to(goal) > 1.5 or hero.mode != "climb" else was.move_toward(goal, 5.0 * d)
		if _much[k] > 0.01 and _at.has(k) and goals.has(k):
			var three: Array = parts[k[3]][k.left(3)]
			if three:
				_bend(three, _at[k], _much[k], (-up * 0.6 + right * (0.5 if k[3] == "r" else -0.5) - f * 0.4) if k.begins_with("arm") else f)


## Turn two bones so that the third comes to `goal`; the joint between them points toward `out`.
func _bend(three: Array, goal: Vector3, much: float, out: Vector3) -> void:
	var inv := bones.global_transform.affine_inverse()
	var g := inv * goal
	var a := bones.get_bone_global_pose(three[0]).origin
	var b := bones.get_bone_global_pose(three[1]).origin
	var c := bones.get_bone_global_pose(three[2]).origin
	var la := a.distance_to(b)
	var lb := b.distance_to(c)
	if la < 1e-5 or lb < 1e-5:
		return
	var way := g - a
	var far := clampf(way.length(), absf(la - lb) * 1.02 + 1e-4, (la + lb) * 0.995)
	way = way.normalized()
	var o := (inv.basis * out).normalized()
	var side := (o - way * o.dot(way)).normalized()
	var k := clampf((la * la + far * far - lb * lb) / (2.0 * la * far), -1.0, 1.0)
	var joint := a + way * la * k + side * la * sqrt(1.0 - k * k)
	_swing(three[0], b - a, joint - a, much)
	var b2 := bones.get_bone_global_pose(three[1]).origin
	var c2 := bones.get_bone_global_pose(three[2]).origin
	_swing(three[1], c2 - b2, a + way * far - b2, much)


func _swing(i: int, from: Vector3, to: Vector3, much: float) -> void:
	if from.length_squared() < 1e-9 or to.length_squared() < 1e-9:
		return
	var q := Quaternion(from.normalized(), to.normalized())
	var pose := bones.get_bone_global_pose(i)
	pose.basis = Basis(Quaternion.IDENTITY.slerp(q, much)) * pose.basis
	bones.set_bone_global_pose(i, pose)
