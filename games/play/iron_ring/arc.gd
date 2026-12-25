extends RefCounted
## A thick piece of a ring, lying in the xz plane.


static func arc(from: float, to: float, big: float, thick: float) -> ArrayMesh:
	var st := SurfaceTool.new()
	st.begin(Mesh.PRIMITIVE_TRIANGLES)
	var n := maxi(3, ceili((to - from) / 0.2))
	var m := 7
	for i in n + 1:
		var a := lerpf(from, to, float(i) / n)
		var out := Vector3(cos(a), 0, sin(a))
		for j in m + 1:
			var b := TAU * j / m
			var no := out * cos(b) + Vector3.UP * sin(b)
			st.set_normal(no)
			st.set_uv(Vector2(float(i) / n * 2.0, float(j) / m))
			st.add_vertex(out * big + no * thick)
	for i in n:
		for j in m:
			var k := i * (m + 1) + j
			for q in [k, k + m + 1, k + 1, k + 1, k + m + 1, k + m + 2]:
				st.add_index(q)
	for e in [0, n]:  # caps
		var a := lerpf(from, to, float(e) / n)
		var out := Vector3(cos(a), 0, sin(a))
		var no := Vector3(-sin(a), 0, cos(a)) * (-1.0 if e == 0 else 1.0)
		var mid := (n + 1) * (m + 1) + (0 if e == 0 else m + 2)
		st.set_normal(no)
		st.set_uv(Vector2.ZERO)
		st.add_vertex(out * big)
		for j in m + 1:
			var b := TAU * j / m
			st.set_normal(no)
			st.set_uv(Vector2.ZERO)
			st.add_vertex(out * big + (out * cos(b) + Vector3.UP * sin(b)) * thick)
		for j in m:
			if e == 0:
				for q in [mid, mid + j + 1, mid + j + 2]:
					st.add_index(q)
			else:
				for q in [mid, mid + j + 2, mid + j + 1]:
					st.add_index(q)
	return st.commit()
