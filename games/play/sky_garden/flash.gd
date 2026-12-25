extends MeshInstance3D
## A flash of lightning: it flickers and is gone. Only seen.
var t := 0.0


func _ready() -> void:
	cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF


func _process(d: float) -> void:
	t += d
	visible = t < 0.12 or t > 0.16
	if t > 0.32:
		queue_free()
