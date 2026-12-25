extends "res://kit/hud.gd"
## The kit's screen. Short messages lie at the lower edge here: the kit lays them across the middle, right over the hero. And the bar of the
## great foe begins below the bar of the breath of the runner.

func _boss(under: float, over: float) -> void:
	super(maxf(under, 92.0 * k_), over)


func _news(over: float) -> void:
	var k := k_
	var y := high - over - 44.0 * k
	for i in range(news.size() - 1, -1, -1):
		var n: Array = news[i]
		var a := clampf(n[2] / 0.15, 0, 1) * clampf((2.6 - n[2]) / 0.4, 0, 1)
		var t := _caps(n[0])
		var z := _size(t, 22)
		var x := 34.0 * k if n[1] else 0.0
		var r := Rect2((wide - z.x - x) / 2 - 16 * k, y - 8 * k, z.x + x + 32 * k, z.y + 16 * k)
		r.position.y += (1.0 - a) * 12 * k
		if a > 0.4:
			_box(r)
			if x > 0.0:
				_icon(n[1], r.position + Vector2(28 * k, r.size.y / 2), 26 * k)
			_text(r.position + Vector2(16 * k + x, 8 * k), t, 22, c.box_ink, null, 0)
		y -= r.size.y + 6 * k
