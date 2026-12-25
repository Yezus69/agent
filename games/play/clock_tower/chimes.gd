extends Node

var bank := {}
var voices := []
var next := 0
var old_beat := -1
var phrase := 0
var song := [0,7,12,0,3,7,10,7,5,12,3,15,12,10,7,2]

func _ready():
	for i in 9:
		var player := AudioStreamPlayer.new()
		add_child(player)
		voices.append(player)
	for row in [["clock",1150,0.088,0.5],["note",330,1.45,0.018],["bell",165,3.8,0.02],["leap",180,0.24,0.08],["clash",205,0.42,0.52],["thud",68,0.67,0.24],["swish",90,0.27,0.91]]:
		bank[row[0]]=tone(row[0],row[1],row[2],row[3])

func tone(what: String,hz: float,duration: float,noise: float):
	var audio := AudioStreamWAV.new()
	audio.format=AudioStreamWAV.FORMAT_16_BITS
	audio.mix_rate=22050
	var samples := int(duration*audio.mix_rate)
	var data := PackedByteArray()
	data.resize(samples*2)
	var r := RandomNumberGenerator.new()
	r.seed=1247
	var phase := 0.0
	var hiss := 0.0
	for i in samples:
		var x := float(i)/samples
		var f := hz
		if what=="leap": f*=1.0+1.8*x
		if what=="thud": f*=1.9-1.25*sqrt(x)
		phase+=f*TAU/audio.mix_rate
		hiss=0.76*hiss+0.24*r.randf_range(-1,1)
		var struck := minf(1,x*180)*exp(-5*x)
		var metal := 0.4*sin(phase)+0.24*sin(phase*2.01)+0.14*sin(phase*2.68)+0.13*sin(phase*4.08)*exp(-4*x)
		if what=="swish": struck=sin(PI*x)*sin(PI*x)
		var y := clampf(struck*lerpf(metal,1.9*hiss,noise),-1,1)
		data.encode_s16(2*i,int(y*32766))
	audio.data=data
	return audio

func sound(what: String,level: float,pitch:=1.0):
	var player: AudioStreamPlayer=voices[next]
	next=(next+1)%voices.size()
	player.stream=bank[what]
	player.volume_db=level
	player.pitch_scale=pitch
	player.play()

func music(g):
	var beat := int(g.clock*2.0)
	if beat==old_beat: return
	old_beat=beat
	if g.victory>0.0:
		if phrase==0: sound("bell",-4,1.34)
		phrase+=1
		return
	if g.fighting: return
	sound("clock",-23,1.0 if beat%2 else 0.72)
	if beat%2==0 and beat%32<26:
		var shift: float=song[(beat/2)%song.size()]+[0,-2,3,5][g.home]
		sound("note",-24,pow(2,shift/12.0))

