extends RefCounted
## Plays lives once more from what was pressed in them, this time with pictures, and keeps the moments somebody asks for.
## --lives=FILE holds [{"seed", "hard", "late", "pads": [[stick x, y, look x, y, buttons], ...], "moments": [steps], "to": file}, ...]

var yard: Node
var lives := []
var now := {}
var wide := 320
var high := 240
var late := PackedFloat32Array()  # the pad that comes into force a little later in this step


func _init(y: Node) -> void:
	yard = y
	lives = JSON.parse_string(FileAccess.get_file_as_string(y.args.lives))


func tick() -> void:
	if now.is_empty():
		if lives.is_empty():
			yard.get_tree().quit()
			return
		now = lives.pop_front()
		now.out = FileAccess.open(now.to, FileAccess.WRITE)
		now.told = []
		yard.hard = now.hard
		yard.new_life(yard.games[0], int(now.seed))
		late = PackedFloat32Array()
		return
	yard.tick += 1
	if late and yard.tick == int(now.late):
		yard.go(late)
	if yard.tick < yard.EVERY:
		return
	yard.tick = 0
	yard.measure()
	var k: int = now.told.size()
	if float(k) in now.moments:
		RenderingServer.force_draw(false, yard.EVERY / 60.0)
		var im: Image = yard.get_viewport().get_texture().get_image()
		im.convert(Image.FORMAT_RGB8)
		im.resize(wide, high, Image.INTERPOLATE_BILINEAR)
		now.out.store_buffer(im.get_data())
	else:
		RenderingServer.force_draw(false, yard.EVERY / 60.0) if k % 10 == 0 else null
	now.told.append([snappedf(yard.health, 0.001), snappedf(yard.me.global_position.x, 0.01)])
	yard.now = {"gain": 0.0, "treat": 0.0, "hurt": 0.0, "died": 0}
	if k >= now.pads.size() or k >= now.moments.max():
		now.out.close()
		FileAccess.open(now.to + ".json", FileAccess.WRITE).store_string(JSON.stringify(now.told))
		now = {}
		return
	var p: Array = now.pads[k]
	late = PackedFloat32Array([p[0] / 127.0, p[1] / 127.0, p[2] / 127.0, p[3] / 127.0])
	for i in 14:
		late.append(float(int(p[4]) >> i & 1))
	if int(now.late) == 0:
		yard.go(late)
