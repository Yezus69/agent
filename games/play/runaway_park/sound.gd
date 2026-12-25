extends Node

var chimes := {}
var next := 0
var players := []
var song := [0,7,12,16,14,7,4,9,0,4,7,11,12,7,4,2]
var beat := 0
var delay := 0.0

func _ready():
	for j in 7:
		var voice := AudioStreamPlayer.new()
		add_child(voice)
		players.append(voice)
	chimes["bell"] = _tone(523,.64,0,0)
	chimes["bark"] = _tone(380,.25,400,3)
	chimes["wind"] = _tone(110,.18,-66,4)
	chimes["tick"] = _tone(200,.12,-88,0)
	chimes["sting"] = _tone(163,.3,-38,9)

func _tone(freq:float,secs:float,slide:float,fm:float):
	var wav := AudioStreamWAV.new()
	wav.mix_rate = 22050
	wav.format = AudioStreamWAV.FORMAT_16_BITS
	var b := PackedByteArray()
	var n := int(wav.mix_rate*secs)
	b.resize(n*2)
	for i in n:
		var s := float(i)/n
		var a := TAU*secs*s*(freq+slide*s)+fm*sin(18*s)
		var v := (sin(a)+.36*sin(a*2)+.21*sin(a*4.01))*minf(1,s*60)*exp(-5*s)*(1.-s)
		b.encode_s16(i*2,int(18000*v))
	wav.data = b
	return wav

func play(id:String,pitch:=1.0,db:=-7.0):
	var player = players[next]
	next = (next+1)%players.size()
	player.stream = chimes[id]
	player.pitch_scale = pitch
	player.volume_db = db
	player.play()

func tick(dt:float):
	delay -= dt
	if delay<=0:
		delay = .334
		if beat%4==0:
			play("bell",.25*pow(2.0,song[beat/4*4]/12.0),-24)
		if beat%16 not in [3,6,9,13,14,15]:
			play("bell",pow(2.0,song[beat]/12.0)*.75,-26)
		beat = (beat+1)%16

func event(kind:String):
	match kind:
		"catch": play("bark",1.42)
		"safe":
			for h in [1.0,1.25,1.5]:
				play("bell",h,-10)
		"unload": play("tick",.8)
		"pick": play("bell",1.33)
		"swing": play("wind",1.32,-13)
		"dash": play("wind",.81,-13)
		"hurt": play("sting")
		"warn": play("sting",1.4,-14)
