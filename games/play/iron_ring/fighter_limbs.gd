extends "res://kit/hero_limbs.gd"
## Beside what the kit does: the upper body keeps its guard and looks at the foe while the legs walk any way.

const UPPER := ["spine_02", "spine_03", "clavicle_l", "clavicle_r", "upperarm_l", "upperarm_r", "lowerarm_l", "lowerarm_r", "hand_l", "hand_r"]
var twist := 0.0
var poses := {}  # name of a movement -> {bone: turn}
var _much_of := {"guard_idle": 0.0, "block": 0.0}


func learn(k: String) -> void:
	if bones == null:
		bones = get_skeleton()
	poses[k] = {}
	for n in UPPER:
		var i := bones.find_bone(n)
		if i >= 0:
			poses[k][i] = bones.get_bone_pose_rotation(i)


func _process_modification_with_delta(d: float) -> void:
	if hero == null or hero.look == null or hero.look._player == null:
		return
	var free: bool = hero.mode == "ground" and hero.fight.now.is_empty() and hero.hands.holds == null and hero.look._once <= 0.0 and hero.sip <= 0.0
	var moving: bool = Vector2(hero.velocity.x, hero.velocity.z).length() > 0.12
	var want := {"guard_idle": 0.8 if free and moving and is_instance_valid(hero.foe) and not hero.sprinting else 0.0, "block": 1.0 if free and hero.fight.blocking else 0.0}
	for k in ["guard_idle", "block"]:
		_much_of[k] = move_toward(_much_of[k], want[k], 8.0 * maxf(d, 0.001))
		if _much_of[k] > 0.01 and poses.has(k):
			for i in poses[k]:
				bones.set_bone_pose_rotation(i, bones.get_bone_pose_rotation(i).slerp(poses[k][i], _much_of[k]))
	if absf(twist) > 0.02:
		var axis := (bones.global_basis.inverse() * Vector3.UP).normalized()
		var i := bones.find_bone("spine_02")
		if i >= 0:
			var pose := bones.get_bone_global_pose(i)
			pose.basis = Basis(axis, clampf(twist, -1.4, 1.4)) * pose.basis
			bones.set_bone_global_pose(i, pose)
	super(d)
