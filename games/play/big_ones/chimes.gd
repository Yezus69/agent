extends Node
const RATE = 16000
const VOICES = {
	"sun":[329.6,1.18,0.002,0.01,2.0],
	"clink":[830.6,0.36,0.18,0.11,2.83],
	"strike":[119.0,0.29,0.37,2.25,2.7],
	"wind":[212.0,0.26,0.62,0.7,1.8],
	"drum":[66.0,0.7,0.077,1.75,2.21],
	"brass":[146.8,0.95,0.03,-0.06,1.49],
	"roll":[87.0,0.28,0.32,0.0,2.0]
}
static var bank = {}
var voices = []
var next = 0
var beat = 0.0
var bar = 0
var last = ""
var health = 1.0
var rolling = false
var phase = 0

func _ready():
	for i in 8:
		var voice = AudioStreamPlayer.new()
		voices.append(voice)
		add_child(voice)
	if bank: return
	var rng = RandomNumberGenerator.new()
	rng.seed = 91
	for id in VOICES:
		var v = VOICES[id]
		var wave = AudioStreamWAV.new()
		wave.format = AudioStreamWAV.FORMAT_16_BITS
		wave.mix_rate = RATE
		var samples = PackedByteArray()
		var frames = int(v[1]*RATE)
		samples.resize(frames*2)
		var a = 0.0
		var noise = 0.0
		for i in frames:
			var t = float(i)/frames
			a += TAU*v[0]*(1.0+v[3]*exp(-13*t))/RATE
			var e = minf(1.0,t*98)*exp(-4.6*t)*(1-t*t)
			noise = 0.47*noise+0.53*rng.randf_range(-1,1)
			var q = 0.56*sin(a)+0.28*sin(a*v[4])+0.13*sin(a*4.16)
			samples.encode_s16(i*2,int(30000*e*lerpf(q,noise,v[2])))
		wave.data = samples
		bank[id] = wave

func play(id,pitch=1.0,db=-12):
	var voice = voices[next]
	next = (next+1)%voices.size()
	voice.stream = bank[id]
	voice.pitch_scale = pitch
	voice.volume_db = db
	voice.play()

func tick(g,dt):
	beat -= dt
	if beat<=0:
		beat = 0.41 if g.mode=="fight" and g.b.phase>1 else 0.51
		if bar%4==0: play("drum",0.8 if bar%8==0 else 1.04,-21)
		if bar%2==0 or g.mode!="fight":
			var note = [0,7,12,3,7,15,10,7,0,7,14,3,10,12,7,3][(bar+g.region*2)%16]
			play("sun",pow(2.0,(note-12)/12.0),-28)
		bar += 1
	if g.mode!=last:
		match g.mode:
			"cog","home","travel": play("sun",1.5,-9)
			"work": play("clink",0.8,-6)
			"dead": play("brass",0.55,-7)
			"finish":
				for note in [0.75,1.0,1.25,1.5]: play("sun",note,-13)
		last = g.mode
	if g.b.phase!=phase:
		phase = g.b.phase
		if phase>1: play("brass",1.5,-10)
	if g.h.roll>0 and not rolling: play("roll",1.3,-12)
	rolling = g.h.roll>0
	if g.b.flashed>0.09: play("clink",1.0+g.h.chain*0.2,-12)
	if health>Yard.health: play("strike",0.86,-4)
	elif health<Yard.health and g.mode!="dead": play("sun",1.33,-14)
	health = Yard.health
