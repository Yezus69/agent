extends Node

const RATE = 22050
var voices = []
var sounds = {}
var cursor = 0

func _ready():
	for i in 4:
		var v = AudioStreamPlayer.new()
		v.volume_db=-11
		add_child(v)
		voices.append(v)
	for k in ["stamp","bell","wrong","step","bite","chord"]:
		var seq = {"stamp":[660,988],"bell":[523,784,1046],"wrong":[262,185],"step":[130],"bite":[89,60],"chord":[392,523,659,784,1046,1318,1568]}[k]
		var short = k in ["step","bite"]
		var long = k in ["bell","chord"]
		var gap = 0.13 if long else 0.07
		var time = 1.35 if long else 0.13 if short else 0.35
		var wave = PackedFloat32Array()
		wave.resize(ceili(RATE*(time+gap*seq.size())))
		for j in seq.size():
			var f = seq[j]*TAU
			var offset = roundi(j*gap*RATE)
			for i in int(time*RATE):
				var t = float(i)/RATE
				var a = f*t
				if short:a*=1.0-t*3
				var damp = clampf(t*430,0,1)*exp(-5.5*t/time)
				wave[i+offset] += (sin(a)+0.37*sin(a*2.01)+0.12*sin(a*3.9))*damp
		var data = PackedByteArray()
		data.resize(wave.size()*2)
		for i in wave.size():data.encode_s16(i*2,roundi(wave[i]*7800))
		var sound = AudioStreamWAV.new()
		sound.format = AudioStreamWAV.FORMAT_16_BITS
		sound.mix_rate=RATE
		sound.data=data
		sounds[k]=sound

func play(key,volume=0):
	var v=voices[cursor%voices.size()]
	cursor+=1
	v.stream=sounds[key]
	v.volume_db=-10+volume
	v.play()
