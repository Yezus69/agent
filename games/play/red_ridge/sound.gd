extends Node

const RATE = 16000
var samples := {}
var channels := []
var next := 0
var rng := RandomNumberGenerator.new()

func _ready():
	rng.seed = 47
	for i in 10:
		var a := AudioStreamPlayer.new()
		add_child(a)
		channels.append(a)
	for kind in ["rifle","pump","rocket","blast","click","reload","damage","step","pickup","online","alarm"]:
		var data := PackedByteArray()
		var long:float = {"rifle":0.28,"pump":0.58,"blast":1.2,"rocket":0.46,"reload":0.72,"online":0.74}.get(kind,0.18)
		var n := int(long*RATE)
		data.resize(2*n)
		var rumble := 0.0
		var prev := 0.0
		for j in n:
			var t := float(j)/RATE
			var noise := rng.randf_range(-1.0,1.0)
			rumble = lerpf(rumble,noise,0.066)
			var grain := noise-prev
			prev = noise
			var wave := 0.0
			var u := t/long
			match kind:
				"pickup","online":
					var f := 554.4 if u<0.5 else 830.6
					if kind=="online": f *= 0.5
					wave = sin(TAU*t*f)*0.23*sin(2*PI*u)
				"alarm": wave = sin(t*TAU*(935-160*u))*sin(PI*u)*0.25
				"click","reload":
					var x := absf(t-0.05)
					if kind=="reload": x = minf(x,minf(absf(t-0.41),absf(t-0.57)))
					wave = (grain*0.44+sin(TAU*t*829)*0.23)*exp(-x*102)
				"step":
					wave = (rumble+grain*0.072)*sin(PI*u)
				"damage":
					wave = (rumble*2+sin(t*TAU*(192-130*u))*0.37)*exp(-4*u)
				_:
					var f := 82.0 if kind=="rifle" else (43.0 if kind=="blast" else 57.0)
					wave = grain*0.74*exp(-48*u)+rumble*3.4*exp(-4.4*u)
					wave += sin(t*TAU*f*(1.77-u))*exp(-10*u)*0.85
					if kind=="pump": wave += noise*0.26*exp(-absf(u-0.75)*38.0)
			data.encode_s16(j*2,int(clampf(wave,-1,1)*29000*minf(1,(1-u)*16)))
		var stream := AudioStreamWAV.new()
		stream.mix_rate = RATE
		stream.format = AudioStreamWAV.FORMAT_16_BITS
		stream.data = data
		samples[kind] = stream

func play(sound:String,volume:=0.0):
	var a:AudioStreamPlayer = channels[next]
	next = (next+1)%channels.size()
	a.stream = samples[sound]
	a.pitch_scale = rng.randf_range(0.94,1.04)
	a.volume_db = volume-5.0
	a.play()

