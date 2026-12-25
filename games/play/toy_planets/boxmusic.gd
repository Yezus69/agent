extends Node

const KEYS:=[0,4,7,11,14,7,4,2,-3,4,9,12,16,12,11,7,-5,2,7,9,11,7,9,14,-7,2,5,11,7,5,2,-1]
var voices:=[]
var sounds:=[]
var last:=0
var next_note:=0.0
var beat:=0
var game

func setup(g):
	game=g
	if Lib.dark:return
	for i in 10:
		var v:=AudioStreamPlayer.new()
		add_child(v)
		voices.append(v)
	for type in 4:
		var data:=PackedByteArray()
		var n:=[14000,4600,3600,8700][type] as int
		data.resize(2*n)
		var rng:=RandomNumberGenerator.new()
		rng.seed=17
		for j in n:
			var t:=float(j)/22050
			var y:=0.0
			match type:
				0:y=(sin(1644*t)+.38*sin(3288*t)+.19*sin(6690*t))*exp(-7.5*t)
				1:y=sin(1480*t+4400*t*t)*exp(-13*t)
				2:y=(sin(495*t+8*sin(31*t))+rng.randf_range(-.39,.39))*exp(-22*t)
				3:y=(sin(2110*t-1800*t*t)+.32*sin(1070*t))*exp(-9*t)
			data.encode_s16(j*2,int(y*18000.0*minf(1.,j*.012)*minf(1.,(n-j)*.008)))
		var clip:=AudioStreamWAV.new()
		clip.format=AudioStreamWAV.FORMAT_16_BITS
		clip.mix_rate=22050
		clip.data=data
		sounds.append(clip)
	g.hero.jumped.connect(func(_type):play(1,1.35,-12))
	g.hero.landed.connect(func(speed):
		if speed>8:play(2,1.28,-19))
	g.hero.hurt.connect(func(_amt,_why):play(3,.81,-6))
	g.hero.struck.connect(func(_thing,_loss):play(2,.89,-5))
	g.hero.picked.connect(func(_thing):play(0,1.51,-9))
	g.hero.died.connect(func(_why):play(3,.49,-5))

func play(index:int,pitch:float,db:float):
	if Lib.dark:return
	last=(last+1)%voices.size()
	var v=voices[last]
	v.volume_db=db
	v.stream=sounds[index]
	v.pitch_scale=pitch
	v.play()

func _physics_process(d):
	if Lib.dark:return
	next_note-=d
	if next_note>0:return
	var final:bool=game.final and game.finished<=0
	var key:int=KEYS[beat%KEYS.size()]
	key+=(-4 if final else game.active.kind-3 if game.active else 0)
	play(0,pow(2.,key/12.),-20 if beat%4 else -17)
	if beat%4==0:play(0,pow(2.,key/12.-1),-21)
	if final:play(2,.72 if beat%2 else .49,-15)
	beat+=1
	next_note+=.225 if final else .33 if game.active else .4
