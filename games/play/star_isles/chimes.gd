extends Node

const SCORE := [[0,12,19,16,11,14,7,12],[5,17,16,12,7,14,9,16],[9,16,19,21,2,14,5,12],[7,14,19,11,0,12,16,19]]
var players := []
var bell: AudioStreamWAV
var tap: AudioStreamWAV
var part := 0
var pulse := 0.0
var beat := 0
var voice := 0
var cadence := 0
var last_health := 1.0
var tune := []
var wait := 0.0

func _ready():
	if Lib.dark:
		set_process(false)
		return
	bell = _wave(0.66,261.63)
	tap = _wave(0.26,119.5)
	for i in 10:
		var p := AudioStreamPlayer.new()
		add_child(p)
		players.append(p)

func _wave(length: float,hz: float) -> AudioStreamWAV:
	var tone := AudioStreamWAV.new()
	tone.format = AudioStreamWAV.FORMAT_16_BITS
	tone.mix_rate = 16000
	var samples := PackedByteArray()
	samples.resize(2*int(length*tone.mix_rate))
	for i in samples.size()/2:
		var t := float(i)/tone.mix_rate
		var u := t/length
		var phase := t*TAU*hz
		var env := minf(t/0.008,1)*exp(-5*u)*(1-u)
		var sound := sin(phase)+0.32*sin(2.0*phase)+0.14*sin(3.998*phase)*exp(-9*u)
		samples.encode_s16(i*2,int(16400*sound*env))
	tone.data = samples
	return tone

func _note(half: float,db: float,low:=false):
	if not players:
		return
	var p: AudioStreamPlayer = players[voice%players.size()]
	voice+=1
	p.stream = tap if low else bell
	p.pitch_scale = pow(2.0,half/12.0)
	p.volume_db = db
	p.play()

func arrive(id: int,hero):
	if not players:
		return
	part = id
	cadence = posmod(id,5)
	beat = 0
	pulse = 0.35
	hero.jumped.connect(_jump)
	hero.struck.connect(_hit)
	hero.picked.connect(_pick)

func _jump(how: String):
	_note({"long":12,"high":16,"wall":19,"triple":24}.get(how,7),-16,true)

func _hit(_who,_share):
	_note(-5,-7,true)

func _pick(_n):
	_note(14,-13)

func flourish(won:=false):
	tune = [0,4,7,12,16,19,24] if won else [12,19,16,24]
	wait = 0.0

func _process(d):
	if not players:
		return
	if Yard.health<last_health:
		_note(-9,-6,true)
	last_health = Yard.health
	wait -= d
	if tune and wait<=0:
		wait = 0.105
		_note(tune.pop_front()+cadence,-9)
	pulse -= d
	if pulse<=0:
		pulse = 0.32+0.025*cadence if part!=-2 else 0.21
		var row: Array = SCORE[(beat/8)%4]
		if beat%4==0:
			_note(row[beat%8]+cadence-7,-22,true)
		if (beat/32)%2==0 and beat%8!=7:
			_note(row[beat%8]+cadence-5,-22)
		beat += 1
