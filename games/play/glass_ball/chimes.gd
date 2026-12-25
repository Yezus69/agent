extends Node

const RATE := 22050
const NOTES := [0,3,7,10,12,15,17,19]
const PATTERN := [2,4,5,-1,7,-1,6,4,1,-1,3,4,5,-1,-1,-1,0,2,4,5,3,-1,1,0,1,-1,2,-1,4,3,-1,-1]
const ROOTS := [50,55,46,48,50,43,46,45]

var sounds := {}
var beat := -1
var voices := []
var pick := 0
var rumble := AudioStreamPlayer.new()
var last := ""

func begin():
	for j in 10:
		var v := AudioStreamPlayer.new()
		add_child(v)
		voices.append(v)
	sounds.bell = synth(440.,.81,"bell")
	sounds.dust = synth(110.,.25,"dust")
	sounds.hop = synth(280.,.21,"hop")
	sounds.hit = synth(144.,.24,"hit")
	sounds.tick = synth(130.,.28,"tick")
	sounds.pluck = synth(440.,.58,"pluck")
	sounds.rolling = synth(48.,.5,"rolling")
	sounds.rolling.loop_mode = AudioStreamWAV.LOOP_FORWARD
	sounds.rolling.loop_end = int(RATE*.5)
	add_child(rumble)
	rumble.stream = sounds.rolling
	rumble.volume_db = -70.
	rumble.play()

func synth(hz: float,length: float,kind: String) -> AudioStreamWAV:
	var data := PackedByteArray()
	var n := int(length*RATE)
	data.resize(n*2)
	var smooth := 0.0
	var rnd := RandomNumberGenerator.new()
	rnd.seed = 3667
	for i in n:
		var u := float(i)/n
		var t := length*u
		var angle := TAU*t*hz
		var env := minf(t*260,1)*pow(1.-u,2.5)
		var sample := sin(angle)
		var hiss := rnd.randf_range(-1,1)
		smooth = lerpf(smooth,hiss,.13)
		match kind:
			"bell": sample += (.45*sin(angle*2)+.28*sin(angle*3.97))*exp(-u*7.)
			"pluck": sample += .34*sin(angle*2.01)+.12*sin(angle*3.03)
			"dust": sample = smooth*1.45+.26*hiss
			"hit": sample = sin(angle*(1.2-.5*u))*.65+smooth+hiss*.42
			"hop": sample = sin(angle*(.87+.85*u))
			"tick": sample = sin(angle*(1.02-.38*u))*exp(-u*3.)+.22*hiss
			"rolling":
				env = .71+.29*cos(angle/4.)
				sample = .7*sin(angle)+smooth*.74+.085*hiss
		data.encode_s16(i*2,int(clampf(sample*env,-1.9,1.9)*15146))
	var s := AudioStreamWAV.new()
	s.mix_rate=RATE
	s.format=AudioStreamWAV.FORMAT_16_BITS
	s.data=data
	return s

func play(kind: String, key: int, db: float):
	var a: AudioStreamPlayer = voices[pick%voices.size()]
	pick+=1
	a.stream=sounds[kind]
	a.volume_db=db
	a.pitch_scale=pow(2.,(key-(69 if kind in ["pluck","bell"] else 48))/12.)
	a.play()

func effect(kind: String):
	match kind:
		"save":
			for note in [66,73,81]: play("bell",note,-15)
		"sun": play("bell",74+NOTES[(beat/2)%8],-9)
		"hop": play("hop",49,-14)
		"drum": play("hop",41,-9)
		"shift": play("pluck",68,-9)
		"pin","hit": play("hit",50,-9)
		"hurt":
			play("hit",38,-3)
			for note in [80,81,91]: play("bell",note,-18)
		"skid","splash": play("dust",47,-13)

func tick(g,dt):
	if Yard.ended:
		rumble.stop()
		if last!="end" and Yard.ended==2: effect("save")
		last="end"
		return
	var speed: float = (g.player.velocity*Vector3(1,0,1)).length()
	rumble.pitch_scale=.9+speed*.19
	var volume := -75.0
	if g.player.contact and speed>.4: volume=-37.+minf(speed,10.)
	rumble.volume_db=move_toward(rumble.volume_db,volume,142.*dt)
	var pulse := int(g.clock*4)
	if pulse != beat:
		beat=pulse
		var root: int = ROOTS[(beat/8)%8]
		if beat%4==0: play("pluck",root+12,-23)
		if beat%4==2: play("tick",48,-24)
		var j: int=PATTERN[beat%32]
		if j>=0: play("bell",NOTES[j]+62+(12 if beat/32%2 else 0),-28)
	if last!=g.action:
		last=g.action
		if last in ["warn","chase"]: play("hit",35,-3)
