extends Node
var clips={}
var channels=[]
var ix=0
var timer=0.0
var wet=false

func _ready():
	for i in 4:
		var player=AudioStreamPlayer.new()
		add_child(player)
		channels.append(player)
	for data in [["jump",335,.18,.01,176],["splash",97,.35,1,-46],["foot",118,.082,.65,-44],["sting",201,.36,.33,-95],["click",712,.19,.08,185],["lap",538,.85,.009,0],["bell",311,2.2,.005,0]]:
		var key=data[0]
		var clip=AudioStreamWAV.new()
		clip.format=AudioStreamWAV.FORMAT_16_BITS
		clip.mix_rate=16000
		var samples=PackedByteArray()
		var n=int(clip.mix_rate*data[2])
		samples.resize(n*2)
		var noise=RandomNumberGenerator.new()
		noise.seed=261
		var l=0.
		for k in n:
			var f=float(k)/n
			var t=f*data[2]
			var phase=t*TAU*(data[1]+data[4]*f)
			var note=sin(phase)+.54*sin(phase*2.01)+.28*sin(phase*3.024)
			if key=="bell":
				note+=.6*sin(phase*2.71)+.4*sin(phase*.5)
			if key=="lap" and t>.105:
				note+=.81*sin(phase*1.498)
			l=lerpf(l,noise.randf_range(-1,1),.32)
			var v=lerpf(note,l*3.0,data[3])*smoothstep(0,.006,t)*exp(-4*f)*(1.-f)
			samples.encode_s16(2*k,int(v*7300))
		clip.data=samples
		clips[key]=clip

func play_sound(key,volume=-6,pitch=1.0):
	var ch=channels[ix]
	ix=(ix+1)%4
	ch.stream=clips[key]
	ch.volume_db=volume
	ch.pitch_scale=pitch
	ch.play()

func movement(p,d):
	timer-=d
	if wet!=p.wet:
		play_sound("splash")
		wet=p.wet
		timer=.4
	if p.dead>0:return
	if timer<=0 and p.velocity.length()>1.8:
		if p.is_on_floor() and !p.wet:
			play_sound("foot",-11,.85+ix*.08)
			timer=.273
		elif p.wet:
			play_sound("splash",-15,1.48)
			timer=.58
		elif p.velocity.y>6.5:
			play_sound("jump",-13)
			timer=.2

