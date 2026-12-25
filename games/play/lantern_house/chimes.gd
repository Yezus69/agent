extends Node

var voice := []
var music := {}
var cursor := 0
var queue := []
var phrase := 0
var timer := 0.0

func setup(h):
	for i in 9:
		var n := AudioStreamPlayer.new()
		add_child(n)
		voice.append(n)
	h.jumped.connect(func(how): sound(16 if how=="double" else 10,"hop",-16))
	h.landed.connect(func(v):
		if v>6: sound(-12,"tap",-17))
	h.hurt.connect(func(_v,_why): sound(-23,"hop",-10))
	h.struck.connect(func(_a,_b): sound(-10,"tap",-7))
	h.picked.connect(func(_a): peal([0,7]))
	h.let_go.connect(func(_a,how): sound(4 if how=="threw" else -7,"tap",-14))

func instrument(key):
	if not music.has(key):
		var wav := AudioStreamWAV.new()
		wav.mix_rate = 22050
		wav.format = AudioStreamWAV.FORMAT_16_BITS
		var data := PackedByteArray()
		var count := int(22050*{"hop":0.16,"tap":0.21,"chime":1.18}[key])
		data.resize(2*count)
		for i in count:
			var t := float(i)/22050
			var x := TAU*329.63*t
			var u := float(i)/count
			var amp := minf(1.0,t*300)*exp(-4.0*u)*(1.0-u)
			var v := sin(x)+0.39*sin(2.008*x)+0.19*sin(3.03*x)
			if key=="hop":
				v = sin(x*(0.54+0.4*u))
			if key=="tap":
				v = sin(x*(0.43-0.19*u))+0.26*sin(x*6+5*sin(x*12.25))
			data.encode_s16(i*2,int(v*18300*amp))
		wav.data = data
		music[key] = wav
	return music[key]

func sound(note,key,db):
	if Lib.dark:
		return
	var n = voice[cursor]
	cursor = (cursor+1)%voice.size()
	n.stream = instrument(key)
	n.pitch_scale = pow(2.0,note/12.0)
	n.volume_db = db
	n.play()

func peal(chord):
	if Lib.dark:
		return
	for i in chord.size():
		queue.append([i*0.118,chord[i]])

func _process(d):
	if Lib.dark:
		return
	for i in range(queue.size()-1,-1,-1):
		queue[i][0] -= d
		if queue[i][0]<=0:
			sound(queue[i][1],"chime",-11)
			queue.remove_at(i)
	timer -= d
	if timer<0:
		var g = get_parent()
		var tune := [0,7,12,14,12,7,4,2,-5,2,7,11,9,4,2,7]
		var key: int = [-5,0,2,5,-3,-7][g.world.kind] if g.world else -5
		if g.loft and not g.finished:
			tune = [-12,-5,0,3,-14,-7,0,5,-12,-5,0,3,-17,-10,-5,2]
		sound(tune[phrase]+key-12,"chime",-23)
		timer = [0.49,0.23,0.23,0.47,0.73,0.22,0.48,1.93][phrase%8]
		phrase = (phrase+1)%16
