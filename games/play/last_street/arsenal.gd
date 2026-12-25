extends RefCounted
const Make = preload("res://kit/items_make.gd")
const PAINT = ["0a172e", "07cddf", "f55866", "c78aff", "ff9c1e", "ffd03a", "50ffb2", "ffda56"]
const BLACK = Color("1b2036")
const WHITE = Color("f7f4df")
const TRIM = Color("6e7c9c")


static func gun(k: int, hands := false):
	return Make.once(str("comet", k, hands), func(m):
		var tint := Color(PAINT[k])
		var beam := 1.08 if k == 3 else (0.7 if k == 4 else 0.84)
		if hands:
			m.color = BLACK
			m.tube("cloth", Vector3(0.09, -0.3, 0.53), Vector3(0, -0.134, 0.06), 0.112, 10, 0.072)
			m.color = tint
			m.tube("paint", Vector3(0.045, -0.21, 0.276), Vector3(0.018, -0.18, 0.198), 0.105, 12)
			m.color = WHITE
			m.tube("paint", Vector3(0.029, -0.2, 0.225), Vector3(0.021, -0.19, 0.187), 0.107)
			m.color = BLACK
			m.box("clay", Vector3(-0.01, -0.12, 0.053), Vector3(0.155, 0.184, 0.22), 0.055)
			for j in 3:
				m.box("clay", Vector3(-0.066, -0.08 - j * 0.042, 0), Vector3(0.08, 0.04, 0.125), 0.018)
		if k == 0:
			return
		m.color = BLACK
		m.box("metal", Vector3(0, -0.092, 0), Vector3(0.092, 0.33, 0.118))
		m.box("paint", Vector3(0, 0, -0.19), Vector3(0.208, 0.215, 0.63), 0.047)
		m.tube("metal", Vector3(0, 0, -beam), Vector3(0, 0, -0.36), 0.074, 10)
		m.color = tint
		m.box("paint", Vector3(0, 0.016, -0.17), Vector3(0.232, 0.202, 0.42), 0.045)
		m.tube("paint", Vector3(0, 0, -beam + 0.03), Vector3(0, 0, -beam + 0.2), 0.097, 10)
		m.color = WHITE
		m.box("paint", Vector3(0, -0.021, -0.448), Vector3(0.214, 0.246, 0.18))
		m.box("paint", Vector3(0, 0.016, 0.025), Vector3(0.237, 0.223, 0.069), 0.022)
		m.color = BLACK
		m.box("metal", Vector3(0, 0.125, -0.24), Vector3(0.126, 0.035, 0.38), 0.007)
		for j in 3:
			m.box("metal", Vector3(0, 0.037, -0.196 - j * 0.051), Vector3(0.244, 0.071, 0.029), 0.009)
		m.color = tint.lightened(0.22)
		m.tube("glow", Vector3(0, 0, -beam + 0.094), Vector3(0, 0, -beam + 0.123), 0.099, 10)
		for j in 3:
			m.box("glow", Vector3((j - 1) * 0.038, 0.015, 0.129), Vector3(0.024, 0.060, 0.012), 0.004)
		if k == 3:
			m.color = BLACK
			m.tube("metal", Vector3(0, 0.2, -0.49), Vector3(0, 0.2, 0.026), 0.079)
			m.color = tint
			m.tube("glow", Vector3(0, 0.2, 0.027), Vector3(0, 0.2, 0.032), 0.059)
		elif k == 4:
			m.color = BLACK
			m.tube("metal", Vector3(0, 0, -0.72), Vector3(0, 0, -0.51), 0.139, 8, 0.106)
			m.color = tint
			m.tube("paint", Vector3(0, 0, -0.69), Vector3(0, 0, -0.55), 0.142, 8, 0.115)
		else:
			m.color = BLACK
			for side in [-1, 1]:
				m.box("metal", Vector3(side * 0.051, 0.154, -0.1), Vector3(0.028, 0.061, 0.082), 0.004)
			m.color = Color("ff7335")
			m.box("glow", Vector3(0, 0.169, -0.39), Vector3(0.02, 0.043, 0.023))
			if k == 2:
				m.color = TRIM
				m.tube("metal", Vector3(0, -0.08, -0.78), Vector3(0, -0.08, -0.46), 0.064, 8)
	)


static func podium(k):
	return Make.once("gear" + str(k), func(m):
		var c := Color(PAINT[k])
		m.color = BLACK
		m.turned("metal", Vector3.ZERO, [[0.47, 0.005], [0.51, 0.045], [0.44, 0.1], [0, 0.11]], 8)
		m.color = c
		m.ring("glow", Vector3.UP * 0.11, 0.38, 0.021, 8)
		m.ring("glow", Vector3.UP * 0.06, 0.5, 0.019, 8)
		for i in 6:
			var p := Vector3.RIGHT.rotated(Vector3.UP, i * TAU / 6) * 0.31
			m.tube("glow", p + Vector3.UP * 0.15, p + Vector3.UP * (0.23 + 0.07 * (i % 3)), 0.014, 5)
	)
