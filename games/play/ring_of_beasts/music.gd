extends Node

const RATE = 22050
var bank:={}
var voices:=[]
var index:=0
var now:=0.
var beat:=0

func _ready():
	for i in 9:
		var player=AudioStreamPlayer.new()
		voices.append(player)
		add_child(player)
	for n in ["gong","bell","clang","cut","blunt","hurt","roll","wood","drum","bow","cheer","wind"]:
		var wav=AudioStreamWAV.new()
		wav.mix_rate=RATE
		wav.format=AudioStreamWAV.FORMAT_16_BITS
		wav.data=sound(n)
		bank[n]=wav

func sound(kind:String):
	var seconds:float={"gong":1.38,"bell":.62,"cheer":1.6,"drum":.39,"wood":.18,"cut":.23,"wind":.75}.get(kind,.32)
	var result:=PackedByteArray()
	result.resize(2*int(seconds*RATE))
	var r:=RandomNumberGenerator.new()
	r.seed=141
	var low:=0.
	var mid:=0.
	for i in result.size()/2:
		var t:=float(i)/RATE
		var k:=t/seconds
		var x:=TAU*t
		var noise:=r.randf_range(-1.,1.)
		low=lerpf(low,noise,.052)
		mid=lerpf(mid,noise,.36)
		var v:=0.
		match kind:
			"gong": v=.36*sin(x*148.)+.23*sin(x*298.2)+.21*sin(x*421.9)*exp(-6.*k)+.13*mid*exp(-45.*k)
			"bell": v=.45*sin(x*740.)+.21*sin(x*1493.)+.16*sin(x*1110.)
			"clang": v=.3*sin(x*1363.)+.13*sin(2612.*x)+.23*sin(x*1811.)+.46*mid
			"cut": v=(mid*.78-low)*sin(k*PI)
			"blunt": v=.49*sin(x*(164.-120.*k))+.73*mid*exp(-8.*k)+low
			"hurt": v=.45*signf(sin(x*(131.-63.*k)))+low*1.8
			"roll": v=low*2.1+noise*.14
			"wood": v=.46*sin(x*362.)+.23*sin(x*726.)+.31*mid
			"drum": v=.67*sin(x*(78.+48.*exp(-k*30.)))+mid*.23*exp(-10.*k)
			"bow": v=.42*sin(x*(550.-360.*k))+.37*mid
			"cheer": v=(mid+low)*sin(k*PI)*.88
			"wind": v=(low*1.55+.27*sin(x*(70.+78.*k)))*k
		var fade:float=(1.-k)*minf(1.,t*450.)*exp(-k*(.2 if kind in ["cheer","cut","wind"] else 3.))
		result.encode_s16(i*2,int(clampf(v*fade,-1.,1.)*28500))
	return result

func play(key:String,rate:=1.,gain:=-8.):
	var v:AudioStreamPlayer=voices[index]
	index=(index+1)%voices.size()
	v.stream=bank[key]
	v.pitch_scale=rate
	v.volume_db=gain
	v.play()

func pulse(dt:float,boss:bool):
	now-=dt
	if now>0: return
	now+=.235 if boss else .3125
	if beat%8 in [0,3,6]:
		play("drum",1. if beat%8==0 else 1.35,-14.)
	if beat%16 in [2,5,10,11,15]:
		play("wood",[.74,.87,1.1,.98][beat/4%4],-24.)
	if beat%16==0: play("gong",[.5,.667,.56,.75][beat/16%4],-23.)
	beat+=1
