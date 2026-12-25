extends Node

var samples:={}
var voices:=[]
var index:=0
var rng=RandomNumberGenerator.new()

func _ready():
	rng.seed=71
	for i in 9:
		var player=AudioStreamPlayer.new()
		add_child(player)
		voices.append(player)
	make("step",0.21,104,0.59,-63,0.17)
	make("swing",0.31,207,0.92,-148,0.11)
	make("iron",0.55,763,0.15,5,0.34)
	make("shield",1.35,1175,0.06,-12,0.24)
	make("hurt",0.45,116,0.34,-70,0.38)
	make("stone",1.4,76,0.26,-39,0.42)
	make("breath",0.59,181,0.59,56,0.13)
	make("salt",0.85,425,0.09,640,0.16)
	make("flask",0.85,596,0.035,479,0.24)
	make("toll",3.9,183.5,0.025,-1.3,0.37)
	make("glass",1.96,550,0.008,1.5,0.25)
	make("hymn",5.6,91.75,0.007,0,0.14)

func make(id,seconds,n,hiss,slide,vol):
	var clip=AudioStreamWAV.new()
	clip.mix_rate=12000
	clip.format=AudioStreamWAV.FORMAT_16_BITS
	var count=roundi(seconds*clip.mix_rate)
	var data=PackedByteArray()
	data.resize(count*2)
	var low=0.0
	for i in count:
		var t=float(i)/clip.mix_rate
		var u=t/seconds
		var env=exp(-5.6*u)*minf(t*180,1)
		var f=(n+slide*u*0.5)*TAU*t
		var x=sin(f)+0.45*sin(f*2.012)+0.33*sin(f*3.41)+0.21*sin(f*4.8)
		low=lerpf(low,rng.randf_range(-1,1),0.32)
		if id in ["breath","swing"]:env=sin(PI*u)
		if id=="hymn":
			env=sin(PI*u)*0.62
			x=sin(f)+sin(f*1.502)+sin(f*2.002)+sin(f*3.003)
		var value=(x*(1-hiss)+low*hiss*3.7)*env*vol
		data.encode_s16(i*2,clampi(roundi(value*29999),-32767,32767))
	clip.data=data
	samples[id]=clip

func play(id,pitch:=1.0):
	var voice=voices[index]
	voice.stream=samples[id]
	voice.pitch_scale=pitch
	voice.play()
	index=(index+1)%voices.size()
