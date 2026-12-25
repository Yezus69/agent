extends Node

const RATE = 22050
const LENGTH = [0.16, 0.17, 0.11, 0.42, 0.28, 0.48, 0.18, 0.42, 0.44, 0.63, 0.2, 0.34, 0.24, 1.6, 0.87]
var sounds: Array[AudioStreamWAV] = []
var pool: Array[AudioStreamPlayer3D] = []
var next := 0
var local: AudioStreamPlayer


func _ready():
	var rng := RandomNumberGenerator.new()
	rng.seed = 427
	for j in LENGTH.size():
		var wave := AudioStreamWAV.new()
		wave.format = AudioStreamWAV.FORMAT_16_BITS
		wave.mix_rate = RATE
		var n := int(LENGTH[j] * RATE)
		var samples := PackedByteArray()
		samples.resize(n * 2)
		var phi := 0.0
		var low := 0.0
		for i in n:
			var t := float(i) / RATE
			var q := float(i) / n
			var white := rng.randf_range(-1, 1)
			low = lerpf(low, white, 0.15)
			var f := 260.0
			var env := exp(-4.8 * q)
			var y := 0.0
			match j:
				0:
					f = 860 + 1520 * exp(-q * 15)
					y = white * env * 0.25
				1, 2, 3, 4:
					f = [0, 510, 740, 1190, 255][j] * exp(-q * 4.8) + 71.0
					y = (white - low) * 0.4 * env + sin(t * TAU * 94) * 0.22 * env
				5:
					f = 47 + 102 * exp(-q * 8.0)
					y = low * 1.6 * env + white * 0.18 * exp(-q * 9.1)
				6:
					f = 1220 - 710 * q
					y = white * 0.19 * env
				7, 8, 9, 13, 14:
					var scale: Array = {7:[587, 880, 1175], 8:[330, 494, 659], 9:[784, 988, 1175, 1568], 13:[392, 494, 587, 784, 988, 1175], 14:[392, 370, 294, 196]}[j]
					f = scale[int(q * scale.size())]
					env = sin(fmod(q * scale.size(), 1.0) * PI) * 0.59
					y = sin(2.0 * phi) * 0.07 * env
				10:
					f = 186 + 588 * q
					y = (white - low) * 0.28 * env
				11:
					f = 64 + 74 * exp(-q * 17)
					y = (white * 0.18 + low * 0.52) * env
				12:
					f = 200 + 140 * sin(q * PI)
					y = (white * 0.12 + low * 0.48) * env
			phi += TAU * f / RATE
			y += sin(phi) * env * 0.52
			samples.encode_s16(i * 2, clampi(int(y * minf(t * 1500, 1) * 28600), -32767, 32767))
		wave.data = samples
		sounds.append(wave)
	for i in 14:
		var emitter := AudioStreamPlayer3D.new()
		emitter.unit_size = 4.3
		emitter.max_distance = 34.0
		emitter.max_db = -3
		add_child(emitter)
		pool.append(emitter)
	local = AudioStreamPlayer.new()
	local.volume_db = -7
	add_child(local)


func play(k: int, p: Vector3, loud: float = -7.0):
	var bus := pool[next]
	next = (next + 1) % pool.size()
	bus.position = p
	bus.volume_db = loud
	bus.stream = sounds[k]
	bus.play()


func cue(k: int):
	local.stream = sounds[k]
	local.play()
