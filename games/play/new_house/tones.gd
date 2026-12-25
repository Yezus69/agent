extends Node

var clips := {}

func _ready():
	var rng=RandomNumberGenerator.new()
	rng.seed=931
	for note in [
		["tap",674,504,.096,.07],["clack",318,74,.126,.4],["take",400,828,.18,.015],
		["turn",478,382,.069,.11],["bubble",329,762,.18,.12],["drop",232,98,.19,.28],
		["alarm",192,98,.44,.16],["walk",148,49,.074,.45],["done",659,987,.45,.006],
		["win",523,1568,1.3,.003],["read",520,697,.3,.027],["pour",235,358,.5,.68]]:
		var clip=AudioStreamWAV.new()
		clip.mix_rate=16000
		clip.format=AudioStreamWAV.FORMAT_16_BITS
		var size=roundi(clip.mix_rate*note[3])
		var data=PackedByteArray()
		data.resize(size*2)
		var phase=0.0
		var noise=0.0
		for i in size:
			var t=float(i)/size
			var hz=lerpf(note[1],note[2],sqrt(t))
			var u=t
			if note[0] in ["done","win","read"]:
				hz=[523,659,784,1047,1319][int(t*5)] if note[0]=="win" else (note[1] if t<.5 else note[2])
				u=fmod(t*(5 if note[0]=="win" else 2),1.0)
			phase+=TAU*hz/clip.mix_rate
			noise=lerpf(noise,rng.randf_range(-1,1),.4)
			var wave=(sin(phase)+sin(2.01*phase)*.21+sin(phase*.5)*.12)*(1-note[4])+noise*note[4]*1.7
			var env=minf(1.0,u*32)*pow(1-u,1.9)
			data.encode_s16(i*2,int(wave*env*13750))
		clip.data=data
		var player=AudioStreamPlayer.new()
		add_child(player)
		player.stream=clip
		player.volume_db=-18 if note[0]=="walk" else -9
		clips[note[0]]=player

func ring(key,pitch=1.0):
	clips[key].pitch_scale=pitch
	clips[key].play()

