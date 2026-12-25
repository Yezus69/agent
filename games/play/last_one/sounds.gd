extends Node3D
const RATE := 16000
var bank := {}
var voices := []
var cursor := 0
var rng := RandomNumberGenerator.new()

func _ready():
	rng.seed = 71041
	for kind in ["report","loose","strike","step","bush","pickup","slide","mend","ding"]:
		bank[kind] = sample(kind)
	for i in 18:
		var v := AudioStreamPlayer3D.new()
		v.unit_size = 5.0
		v.max_distance = 70
		v.attenuation_filter_cutoff_hz = 6400
		v.max_db = -3
		add_child(v)
		voices.append(v)

func sample(kind: String) -> AudioStreamWAV:
	var wave := AudioStreamWAV.new()
	wave.mix_rate = RATE
	wave.format = AudioStreamWAV.FORMAT_16_BITS
	var length := 0.43 if kind in ["report","pickup","mend"] else 0.24
	var data := PackedByteArray()
	data.resize(roundi(length*RATE)*2)
	var last := 0.0
	var low := 0.0
	for i in data.size()/2:
		var t := float(i)/RATE
		var n := rng.randf_range(-1.0,1.0)
		var high := n-last
		last = n
		low = lerpf(low,n,0.16)
		var a := TAU*t
		var out := 0.0
		match kind:
			"report":
				out = (n*1.5+sin(a*(140-470*t)))*exp(-43*t)+low*1.8*exp(-8*t)
			"loose":
				out = (high*0.21+sin(a*(720-1300*t))*0.51)*exp(-25*t)
			"strike":
				out = (sin(a*(160-310*t))+low+0.24*n)*exp(-23*t)
			"step","bush":
				out = (low+(0.21*high if kind=="bush" else 0.0))*exp(-21*t)+0.34*sin(a*(98-255*t))*exp(-37*t)
			"pickup","mend":
				out = sin(a*622)*exp(-18*t)*0.42
				if t>0.082:
					out += sin((t-0.082)*TAU*(932 if kind=="pickup" else 1244))*exp(-10*(t-0.082))*0.33
			"slide":
				out = low*0.89+sin(a*118)*exp(-33*t)*0.5+0.14*sin(a*(660-670*t))
			"ding":
				out = (sin(a*1298)+sin(a*1850)*0.4)*exp(-22*t)*0.47
		out *= minf(1,t*1200)*minf(1,(length-t)*38)
		data.encode_s16(i*2,roundi(clampf(out,-1,1)*30200))
	wave.data = data
	return wave

func play_at(kind: String,p: Vector3,level := -4.0):
	var v: AudioStreamPlayer3D = voices[cursor]
	cursor = (cursor+1)%voices.size()
	v.stream = bank[kind]
	v.position = p
	v.volume_db = level
	v.pitch_scale = rng.randf_range(0.92,1.08)
	v.play()

func footsteps(g):
	for f in g.fighters:
		if f.gliding or f.hp<=0 or f.position.distance_squared_to(g.me.position)>625:
			continue
		if f==g.me and not f.is_on_floor():
			continue
		var speed: float = f.velocity.length()
		if speed<0.6:
			continue
		f.steps += clampf(speed,1.0,6.5)*0.1
		if f.steps >= (1.25 if f.low else 1.75):
			f.steps = 0
			var grass: bool = f.hidden_in_grass
			if not grass:
				for p in g.island.grass:
					if f.position.distance_squared_to(p)<8:
						grass = true
						break
			play_at("bush" if grass else "step",f.position,-21.0 if f.low else -8.0)

