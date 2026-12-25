extends RigidBody3D

var last := -10.0

func take_hit(share:float,who,why:String,push:float) -> bool:
	if freeze or who!=Yard.me:return false
	var time:float=Yard.game.clock
	if time-last<.18:return false
	last=time
	var v:Vector3=global_position-who.global_position
	v.y=0.0
	if v.length()<.1:v=who.forward()
	var strength:=clampf(share*12.+push,5.2,13.)
	apply_impulse((v.normalized()+Vector3.UP*.56)*strength,Vector3(.1,.26,.14))
	Yard.did("push")
	return true
