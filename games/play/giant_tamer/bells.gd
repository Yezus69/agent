extends Node

const RATE := 22050
var notes := {}
var voices := []
var slot := 0
var phase := ""
var move := ""
var played := -1
var foot_time := 0.0

func _ready():
	for i in 5:
		var voice := AudioStreamPlayer.new()
		add_child(voice)
		voices.append(voice)
	notes.bell = instrument(1.42,392,.18,3.06,.0)
	notes.drum = instrument(.53,96,.24,1.53,.43)
	notes.thump = instrument(.33,141,.42,1.24,1.81)
	notes.wood = instrument(.16,312,.39,2.4,.49)
	notes.sweep = instrument(.35,160,.18,2.1,-.43)

func instrument(seconds: float,hz: float,bright: float,harmonic: float,fall: float) -> AudioStreamWAV:
	var samples := PackedByteArray()
	var count := int(seconds*RATE)
	samples.resize(count*2)
	for i in count:
		var time := i/float(RATE)
		var u := time/seconds
		var phi := TAU*hz*(time-fall*.04*exp(-time*25.0))
		var tone := .68*sin(phi)+bright*sin(harmonic*phi)*exp(-4*u)
		tone += .19*sin(1.004*phi)+.16*sin(3.81*phi)*exp(-12*u)
		tone *= minf(time*300,1)*exp(-6*u)
		samples.encode_s16(i*2,int(tone*20600))
	var wave := AudioStreamWAV.new()
	wave.format = AudioStreamWAV.FORMAT_16_BITS
	wave.mix_rate = RATE
	wave.data = samples
	return wave

func strike(which: String,rate := 1.0,db := -8.0):
	var player: AudioStreamPlayer = voices[slot]
	slot = (slot+1)%voices.size()
	player.volume_db = db
	player.pitch_scale = rate
	player.stream = notes[which]
	player.play()

func tick(g,dt: float):
	if phase!=g.phase:
		phase = g.phase
		if phase=="entry": strike("wood",1.2)
		if phase=="fight": strike("drum",.65,-3)
		if phase in ["down","carry","offering"]: strike("bell",.75+g.level*.125,-5)
		if phase=="rise": strike("bell",.49,-4)
		if phase=="win": played = -1
	if move!=g.bout.mode:
		move = g.bout.mode
		if move in ["rush","lash","flight","toss","jump"]: strike("sweep",.88)
		if move in ["squash","dizzy","finish","split"]: strike("thump",.62,-3)
		if move in ["spin","lift","rock","climb","half","bear"]: strike("wood",.92,-7)
	if phase=="win":
		var n := int(g.elapsed/.28)
		if n<6 and n>played:
			played = n
			strike("bell",[.75,1.,1.25,1.5,1.875,2.0][n],-5)
	foot_time += dt*g.flat(g.player.velocity).length()
	if g.grounded and foot_time>1.27:
		foot_time = 0
		strike("wood",.48,-23)

