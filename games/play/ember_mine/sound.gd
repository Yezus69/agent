extends Node

const RATE=22050
var bank={}
var channels=[]
var number=0
var serial=-1
var state=""
var step=0
var alive=0
var alarm=false

func _ready():
	for i in 8:
		var player=AudioStreamPlayer.new()
		add_child(player)
		channels.append(player)
	tone("tap",.27,1010,48,.36)
	tone("rock",.45,126,39,.68)
	tone("hit",.43,256,47,.45)
	tone("drop",.21,411,140,.21)
	tone("foot",.1,83,37,.5)
	tone("clank",.5,322,245,.13)
	tone("gem",.56,1050,1320,.015)
	tone("heart",1.37,440,440,0)
	tone("fall",1.2,109,17,.61)
	tone("roar",1.8,82,37,.34)
	tone("boom",1.25,175,16,.74)
	tone("cry",.41,1900,740,.05)
	tone("bell",2.25,588,588,.006)

func tone(id,length,base,tail,grit):
	var wave=AudioStreamWAV.new()
	wave.mix_rate=RATE
	wave.format=AudioStreamWAV.FORMAT_16_BITS
	var data=PackedByteArray()
	var n=int(length*RATE)
	data.resize(n*2)
	var phi=0.0
	var seedling=RandomNumberGenerator.new()
	seedling.seed=77
	var hiss=0.0
	for i in n:
		var t=float(i)/n
		phi+=TAU*lerpf(tail,base,exp(-t*6.0))/RATE
		hiss=lerpf(hiss,seedling.randf_range(-1,1),.42)
		var body=sin(phi)+.48*sin(phi*2.03)+.23*sin(phi*3.12)
		if id=="heart" or id=="bell":
			body=sin(phi)+.4*sin(phi*1.5)+.21*sin(phi*2)+.23*sin(phi*3.02)
			body+=.52*sin(phi*1.25)*smoothstep(.15,.23,t)
		var v=lerpf(.43*body,hiss,grit)*exp(-t*4)*minf(1,i/34.)*(1.-t)
		data.encode_s16(i*2,roundi(v*31600))
	wave.data=data
	bank[id]=wave

func play(which,rate=1.0,db=-8.0):
	var p=channels[number]
	number=(number+1)%channels.size()
	p.stream=bank[which]
	p.pitch_scale=rate
	p.volume_db=db
	p.play()

func tick(g):
	if g.ending:
		if not alarm:
			play("bell" if Yard.ended==2 else "roar",1,-2)
			alarm=true
		return
	if alive!=g.count:
		alive=g.count
		play("heart",1+alive*.12,-3)
	if serial!=g.deep.serial:
		serial=g.deep.serial
		match g.deep.event:
			"sparks":play("tap",.89+sin(g.clock)*.17)
			"dig":
				play("rock",1.05+cos(g.clock)*.13,-4)
				if g.alert_time>1.25 and g.alert.begins_with("+"): play("gem")
			"blood":play("hit")
			"jolt":play("clank",.9,-2)
			"boom","fall":play(g.deep.event,1,-1)
			"smith":play("bell",1.3)
	if g.mode!=state:
		state=g.mode
		match state:
			"smelt","lift","place","wedged":play("clank")
			"dead":play("roar",.66)
			"leap":play("drop")
	if int(g.clock*5)!=step:
		step=int(g.clock*5)
		if state=="move":play("foot",1.+.2*(step%2),-13)
		if state=="lift":play("clank",.47,-20)
		if g.deep.phase and step%9==0: play("roar",.92+sin(step)*.17,-5)
		if g.scar>.33: play("hit",.64)
		for f in g.deep.beasts:
			if f.kind=="wind" and f.wait>.44 and f.hp>0 and step%2==0:
				play("roar" if f.worm else "cry",1.2,-13)

