extends "res://kit/boss.gd"
## A foe that does not let go: it keeps turning to you and coming after you until its blow falls, however long it holds it back.
## Walking away from a raised weapon is no answer to it; knowing when it falls is.
## Some have a secret: hits count in full only where or when the secret says, otherwise nearly nothing.

const SECRETS := {
	"back": ["get behind it and strike its back", "its front is armoured, hit it from behind", "only its back can be hurt, go round it"],
	"after": ["strike only right after its blow", "it is armoured until it has struck, hit it afterwards", "wait for its blow, then attack at once"],
	"heavy": ["use heavy strikes", "light strikes bounce off, only the heavy strike hurts it", "hit it with the heavy strike"],
	"parry": ["raise the shield just before its blow lands, then strike", "parry its blow, then attack while it is dizzy", "catch the blow with the shield at the last moment, then hit it"],
}
var secret := ""
var landed := 0.0  ## what the last hit was worth: 1 in full


func _winding(d: float) -> void:
	if time >= 0.68 * now.wind and _fine(target):
		known = target.global_position
		_aim = known
		var to := _flat(known - global_position)
		face = rotate_toward(face, atan2(-to.x, -to.z), 1.5 * turn * d)
	super(d)
	if mode == "wind" and now.do in ["swing", "slam", "spin"] and _fine(target):
		var to := _flat(known - global_position)
		if to.length() > 0.7 * now.reach:
			wish = to.normalized() * run


func _worth(lose: float, at: Vector3) -> float:
	landed = 1.0
	match secret:
		"back":
			landed = 1.0 if forward().dot(_flat(at - global_position).normalized()) < -0.1 else 0.08
		"after":
			landed = 1.0 if mode in ["rest", "open"] else 0.08
		"heavy":
			landed = 1.0 if target and target.fight.now.get("play") in ["heavy", "spin"] else 0.08
		"parry":
			landed = 1.5 if mode == "open" else 0.08
	return lose * landed


func parried(by) -> void:
	if secret == "parry":
		stun(2.2)
	else:
		super(by)
