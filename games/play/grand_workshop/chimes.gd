extends Node

var clips={}
var voices=[]
var next=0
var before=""
var before_hand=-1
var steps=0
var clicks=0
var struck=false
var song=0
var power=true
var clang=0.
var old_slot=-1

func _ready():
	for i in 6:
		var a=AudioStreamPlayer.new()
		add_child(a)
		voices.append(a)
	sample("brass",670.,.61,.04,.16,4.7)
	sample("click",872.,.076,.52,.16,.96)
	sample("wood",135.,.18,.39,.24,1.93)
	sample("buzz",74.,.21,.22,.41,2.2)
	sample("rasp",176.,.16,.82,.22,1.4)
	sample("alarm",329.,.52,.1,.42,2.09)

func sample(id,hz,length,fuzz,level,ratio):
	var sound=AudioStreamWAV.new()
	sound.format=AudioStreamWAV.FORMAT_16_BITS
	sound.mix_rate=16000
	var data=PackedByteArray()
	var n=int(length*sound.mix_rate)
	data.resize(n*2)
	var rng=RandomNumberGenerator.new()
	rng.seed=312
	var prev=0.
	for i in n:
		var f=float(i)/n
		var t=TAU*hz*i/sound.mix_rate
		prev=lerpf(prev,rng.randf_range(-1.,1.),.65)
		var y=(1.-fuzz)*(.75*sin(t)+.35*sin(t*ratio)+.14*sin(t*2.01))+fuzz*prev
		data.encode_s16(2*i,int(30000*level*y*exp(-4.8*f)*minf(1.,i*.0625)))
	sound.data=data
	clips[id]=sound

func ring(id,pitch=1.,db=0.):
	var a=voices[next]
	next=(next+1)%voices.size()
	a.stream=clips[id]
	a.pitch_scale=pitch
	a.volume_db=db
	a.play()

func update(g,dt):
	if g.mode!=before:
		if g.mode=="plan": ring("rasp",.76)
		elif g.mode=="drawer":ring("wood",.71)
		elif g.mode in ["tool","cut","test"]:
			ring("click",.66)
			ring("brass",1.23)
		elif g.mode=="walk" and before in ["tool","cut","paint"]:ring("brass",1.5)
		before=g.mode
	if g.in_hand!=before_hand:
		if g.in_hand>=0:ring("brass",.79,-3.)
		before_hand=g.in_hand
	if g.mode=="drawer" and g.cursor!=old_slot:
		old_slot=g.cursor
		ring("click",1.+g.cursor*.13)
	if int(g.angle*26)!=clicks and g.turning():
		clicks=int(g.angle*26)
		ring("click",.92+g.angle*.3,-5.)
	if g.mode=="walk" and g.body.is_on_floor() and int(g.pace/2.4)!=steps:
		steps=int(g.pace/2.4)
		ring("wood",.67+.095*(steps%2),-10.)
	if g.outage==power:
		power=not g.outage
		ring("alarm" if g.outage else "brass",.69)
	if g.hurt_time>1.51 and not struck: ring("alarm",.61)
	struck=g.hurt_time>1.2
	clang-=dt
	if g.stroke>0 and Input.is_action_pressed("zr") and g.grip>.15 and clang<=0.:
		if g.mode=="cut" or g.mode=="paint": ring("rasp",1.23,-5.)
		elif g.mode=="tool" and g.job in [0,5]: ring("buzz",1.58,-8.)
		else: ring("click",.62)
		clang=.126
	if g.trial and song<10 and g.tested>=1.75+song*.28:
		ring("brass",pow(2.,[-12,-5,-1,2,4,7,4,2,7,12][song]/12.),-2.)
		song+=1

