extends AnimatableBody3D
## The storm bird's own body: whoever strikes it strikes the bird.
var boss


func take_hit(share: float, _from = null, why := "", _push := 0.0) -> bool:
	return boss.hurt(share, why)
