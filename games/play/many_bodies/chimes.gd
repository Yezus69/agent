extends Node

const SCALE := [0,2,4,7,9,12,14,16,19,21,24]
var notes := {}
var voices := []
var cursor := 0

func _ready():
	notes.ding = tone(.69,640.,.0,7.,.0)
	notes.jump = tone(.19,253.,460.,11.,.0)
	notes.swish = tone(.22,168.,-420.,14.,.24)
	notes.drum = tone(.42,137.,-275.,10.,.07)
	notes.warn = tone(.41,294.,-20.,5.,.04)
	notes.bell = tone(2.35,392.,0.,1.95,0.)
	for i in 7:
		var v := AudioStreamPlayer.new()
		add_child(v)
		voices.append(v)

func tone(duration: float,hz: float,bend: float,loss: float,grit: float) -> AudioStreamWAV:
	var data := PackedByteArray()
	var n := int(duration*22050)
	data.resize(n*2)
	var r := RandomNumberGenerator.new()
	r.seed = 1546
	for i in n:
		var t := float(i)/22050.
		var base := TAU*t*(hz+bend*.5*t)
		var u := sin(base)+.29*sin(2.01*base)+.16*exp(-10*t)*sin(4.13*base)
		if grit>0: u += grit*r.randf_range(-1.,1.)
		var envelope := minf(1.,t*280)*exp(-loss*t)*minf(1.,(duration-t)*40.)
		data.encode_s16(2*i,int(u*17500*envelope))
	var wave := AudioStreamWAV.new()
	wave.mix_rate = 22050
	wave.format = AudioStreamWAV.FORMAT_16_BITS
	wave.data = data
	return wave

func play(k: String,step := 0,vol := -9.):
	var v: AudioStreamPlayer = voices[cursor]
	cursor = (cursor+1)%voices.size()
	v.stream = notes[k]
	v.pitch_scale = pow(2.,float(step)/12.)
	v.volume_db = vol
	v.play()

func win(i: int,n: int):
	play("ding",SCALE[(i+n)%6],-9.)
	if n==0:
		play("bell",0,-7.)
		play("ding",7,-12.)

