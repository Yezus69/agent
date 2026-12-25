extends Node

const RATE = 22050
var sounds={}
var voices=[]
var index=0
var beat=0.
var drum=0.
var chord=0.
var ring=0.
var old={}
var last=0
var j=0
var last_beacon=-1
var gallop=0.
var phrase=[196.,246.94,293.66,440.,392.,293.66,246.94,220.,164.81,196.,293.66,369.99,329.63,220.,196.,146.83]

func create():
	var rng=RandomNumberGenerator.new()
	rng.seed=139
	for i in 12:
		var n=AudioStreamPlayer.new()
		voices.append(n)
		add_child(n)
	for s in ["wood","drum","wind","chime","whistle","bow","hit","horn","flame","steel"]:
		var data=PackedByteArray()
		var len={"wood":.16,"drum":1.1,"wind":2.4,"chime":1.95,"whistle":.51,"bow":.3,"hit":.27,"horn":2.2,"flame":1.2,"steel":.48}[s]
		data.resize(int(RATE*len)*2)
		var n1=0.
		var n2=0.
		for k in range(int(RATE*len)):
			var t=k/float(RATE)
			var u=t*TAU
			var x=rng.randf_range(-1,1)
			n1=lerpf(n1,x,.21)
			n2=lerpf(n2,n1,.048)
			var a=0.
			match s:
				"wood": a=(.48*sin(u*(385-1750*t))+.38*sin(u*642)+.41*x)*exp(-36*t)+n1*.64*exp(-12*t)
				"drum": a=(.54*sin(u*60-4*exp(-54*t))+.23*sin(u*104))*exp(-4*t)+n1*.9*exp(-25*t)
				"wind": a=(n2*.83+n1*.13)*sin(PI*t/len)
				"chime": a=(.36*sin(u*440)+.16*sin(u*889)+.1*sin(u*1567)+.14*sin(u*438))*exp(-2.9*t)
				"whistle": a=sin(u*(840+t*310+sin(t*45)*4))*sin(PI*t/len)*.45
				"bow": a=(sin(u*(344-470*t))*.44+x*.36)*exp(-15*t)
				"hit": a=(.57*sin(u*91)+.69*n1+.12*x)*exp(-14*t)
				"horn": a=(.36*sin(u*196)+.22*sin(u*392)+.16*sin(u*588)+.07*sin(u*785))*sin(PI*t/len)
				"flame": a=(n1*.5+n2+sin(u*68)*.19)*sin(PI*t/len)
				"steel": a=(.28*sin(u*897)+.17*sin(u*1231)+x*.23)*exp(-10*t)+n1*sin(PI*t/len)
			data.encode_s16(k*2,int(clampf(a*minf(t*400,1)*minf((len-t)*130,1),-1,1)*31500))
		var sample=AudioStreamWAV.new()
		sample.format=AudioStreamWAV.FORMAT_16_BITS
		sample.mix_rate=RATE
		sample.data=data
		sounds[s]=sample

func play(note,pitch=1.,db=-10):
	var n=voices[index]
	index=(index+1)%voices.size()
	n.stream=sounds[note]
	n.pitch_scale=pitch
	n.volume_db=db
	n.play()

func update(g,dt):
	var fast=g.body.velocity.length()
	gallop-=dt
	drum-=dt
	chord-=dt
	beat-=dt
	if gallop<=0 and fast>1 and g.body.grounded and not g.climb:
		gallop=(1.19/fast if g.ride else .29)*[.82,.8,1.04,1.3][j%4]
		play("wood",(.72 if g.ride else 1.3)+sin(j*3.8)*.13,-10 if j%4==0 else -16)
		j+=1
	if drum<=0:
		play("drum",1,-17+g.time/g.limit*10)
		drum=lerpf(3.4,.62,g.time/g.limit)
	if chord<=0:
		play("wind",.73,-9 if g.storm>0 else -17)
		chord=1.89
	if beat<=0:
		play("chime",phrase[last]/440.,-17)
		if last%4==0: play("horn",phrase[last]/392.,-18)
		last=(last+1)%phrase.size()
		beat=.45 if g.step_name=="duel" else (1.26 if last%4 else 2.52)
	var tests={"hit":g.flash,"steel":g.swing,"bow":g.shoot,"chime":g.ringing,"whistle":float(g.call),"flame":float(g.t.lit)}
	for k in tests:
		if tests[k]>0 and old.get(k,0.)<=0: play(k)
	old=tests
	if g.current!=last_beacon:
		play("horn",1 if g.current!=2 else .66)
		last_beacon=g.current

