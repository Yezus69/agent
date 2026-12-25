extends Node

var sounds := {}
var channels := []
var wind: AudioStreamPlayer
var pace := 0.0

func _ready():
	var rng := RandomNumberGenerator.new()
	rng.seed = 935
	for sound in ["cut","hurt","blow","roll","parry","fire","arc","brew","lose","steps","hooves","wind","cast"]:
		var music:bool = sound in ["arc","fire","lose"]
		var duration := 4.0 if sound=="wind" else (2.4 if music else 0.52)
		var wav := AudioStreamWAV.new()
		wav.format = AudioStreamWAV.FORMAT_16_BITS
		wav.mix_rate = 16000
		var n := int(wav.mix_rate*duration)
		var pcm := PackedByteArray()
		pcm.resize(n*2)
		var low := 0.0
		var middle := 0.0
		for i in n:
			var t := i/16000.0
			var noise := rng.randf_range(-1,1)
			low += (noise-low)*0.055
			middle += (noise-middle)*0.35
			var v := 0.0
			match sound:
				"wind": v = low*0.86+0.06*sin(345.5752*t)*sin(1.5708*t)
				"cut": v = (middle*0.35+low)*sin(11*t)*exp(-8*t)
				"parry": v = (sin(4100*t)+sin(7300*t)+sin(12040*t))*0.18*exp(-8*t)+middle*exp(-20*t)
				"hurt","blow": v = (low+0.43*sin(t*(520-320*t)))*exp(-11*t)+noise*0.42*exp(-28*t)
				"roll": v = (low+middle*0.3)*exp(-6*t)
				"cast","brew": v = (0.27*sin(t*(2400+1900*t))+low)*exp(-6*t)
				"steps","hooves":
					var j := fmod(t,0.13) if sound=="hooves" else t
					v = (low*1.3+0.29*sin((610-1300*j)*j))*exp(-42*j-8*t)
				_:
					var pitch := 110.0 if sound=="lose" else (220.0 if sound=="fire" else 330.0)
					for k in [1.0,1.5,2.01,3.01,4.2]:
						v += 0.29*sin(TAU*pitch*k*t)*exp(-t*(0.88+0.54*k))/k
			var sample := clampf(v*minf(1.0,minf(t*500,(duration-t)*30)),-1.0,1.0)
			pcm.encode_s16(i*2,int(sample*32760))
		wav.data = pcm
		sounds[sound] = wav
		if sound=="wind":
			wav.loop_mode = AudioStreamWAV.LOOP_FORWARD
			wav.loop_end = n
	wind = AudioStreamPlayer.new()
	wind.stream = sounds.wind
	wind.volume_db = -19
	add_child(wind)
	wind.play()
	for i in 8:
		var p := AudioStreamPlayer.new()
		add_child(p)
		channels.append(p)

func strike(sound:String,level:=0.0,tone:=1.0):
	var player:AudioStreamPlayer = channels.pop_front()
	player.stream = sounds[sound]
	player.volume_db = level-8
	player.pitch_scale = tone
	player.play()
	channels.append(player)

func walk(dt:float,hero:CharacterBody3D,riding:bool,rain:float):
	wind.volume_db = -19.0+rain*6
	pace -= dt
	if hero.is_on_floor() and hero.velocity.length()>1.25 and pace<0:
		strike("hooves" if riding else "steps",-9)
		pace = 0.34 if riding else 0.29

