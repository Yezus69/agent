extends RefCounted

const RATE=22050
var voices=[]
var sounds={}
var id=0

func setup(game):
	for i in 7:
		var voice=AudioStreamPlayer.new()
		game.add_child(voice)
		voices.append(voice)
	for cue in [
		["sun",294.0,2.1,0.08,0.0],["chord",440.0,1.4,0.0,0.0],
		["catch",560.0,0.36,0.0,230.0],["still",860.0,0.65,0.07,-95.0],
		["ice",1240.0,0.75,0.5,-660.0],["air",122.0,0.36,1.9,38.0],
		["warning",185.0,0.63,0.0,88.0],["blast",76.0,0.54,1.65,-64.0],
		["tap",130.0,0.103,1.5,-112.0]]:
		make(cue)

func make(cue):
	var n=int(cue[2]*RATE)
	var samples=PackedByteArray()
	samples.resize(n*2)
	var low=0.0
	var random=RandomNumberGenerator.new()
	random.seed=701
	for i in n:
		var t=float(i)/RATE
		var x=float(i)/n
		var a=TAU*t*(cue[1]+x*cue[4]*.5)
		var tone=sin(a)+0.36*sin(a*2.01)+0.24*sin(a*3.93)
		if cue[0]=="chord":tone+=0.55*sin(1.5*a)+0.42*sin(2*a)
		low=lerpf(low,random.randf_range(-1,1),0.23)
		var y=(tone+low*cue[3])*minf(t*160,1.)*exp(-x*5.4)*(1.-x)
		if cue[0]=="air":y=low*sin(PI*x)*2.6
		samples.encode_s16(2*i,clampi(int(y*10000),-32767,32767))
	var sound=AudioStreamWAV.new()
	sound.format=AudioStreamWAV.FORMAT_16_BITS
	sound.mix_rate=RATE
	sound.data=samples
	sounds[cue[0]]=sound

func play(key,pitch:=1.,db:=-9.):
	if voices.is_empty():return
	var player=voices[id]
	id=(id+1)%voices.size()
	player.stream=sounds[key]
	player.pitch_scale=pitch
	player.volume_db=db
	player.play()
