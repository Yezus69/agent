extends Node

const RATE := 16000
var bank := {}
var voices: Array[AudioStreamPlayer] = []
var cursor := 0

func _ready():
	for i in 6:
		var voice := AudioStreamPlayer.new()
		voice.volume_db = -10
		add_child(voice)
		voices.append(voice)
	bank.jump = phrase([205.0],.135,1.66)
	bank.kick = phrase([330.0,495.0],.084,1.26)
	bank.bell = phrase([988.0,1319.0],.085,1.)
	bank.heal = phrase([587.,740.,880.,1175.],.075,1.)
	bank.clear = phrase([392.,587.,659.,0.,784.,988.],.108,1.)
	bank.win = phrase([392.,494.,587.,784.,0.,659.,784.,880.,988.,0.,1175.,1568.],.138,1.)
	bank.splash = phrase([220.,138.,98.],.133,.46,.22)
	bank.bonk = phrase([178.,114.],.093,.68,.26)

func phrase(notes: Array, duration: float, bend: float, noise := 0.):
	var sample := AudioStreamWAV.new()
	sample.format = AudioStreamWAV.FORMAT_16_BITS
	sample.mix_rate = RATE
	var size := roundi(RATE*duration)
	var pcm := PackedByteArray()
	pcm.resize(notes.size()*size*2)
	var rng := RandomNumberGenerator.new()
	rng.seed = 32
	for j in notes.size():
		var phase := 0.0
		for k in size:
			var at := float(k)/size
			phase += TAU*notes[j]*lerpf(1.,bend,at)/RATE
			var level := (.46*sin(phase)+.16*sin(2.*phase)+.05*sin(3.*phase)+noise*rng.randf_range(-1,1))
			level *= smoothstep(0.,.032,at)*pow(1.-at,1.3)
			pcm.encode_s16((j*size+k)*2,roundi(31744*level))
	sample.data = pcm
	return sample

func cue(note: String):
	voices[cursor].stream = bank[note]
	voices[cursor].play()
	cursor = (cursor+1)%voices.size()

