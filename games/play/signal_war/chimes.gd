extends Node3D

var pool := []
var banks := {}
var index := 0
var rng := RandomNumberGenerator.new()
var heard := -1
var live := -1
var hurt := 0.0
var loading := false
var footfall := 0.0
var wing := false
var motor := 0.0
var waiting := false

func _ready():
	rng.seed = 6637
	for i in 14:
		var p := AudioStreamPlayer3D.new()
		p.max_distance = 42
		p.unit_size = 3.7
		p.attenuation_filter_cutoff_hz = 5300
		p.panning_strength = 0.82
		add_child(p)
		pool.append(p)
	banks.shot = tone(390,55,0.165,0.41)
	banks.soft = tone(980,110,0.115,0.1)
	banks.heavy = tone(160,32,0.33,0.64)
	banks.step = tone(117,51,0.071,0.62)
	banks.reload = tone(1900,155,0.105,0.83)
	banks.ding = tone(1070,1170,0.29,0.018)
	banks.radio = tone(690,840,0.25,0.07)
	banks.hurt = tone(183,60,0.26,0.18)
	banks.hum = tone(85,70,0.14,0.21)

func tone(start: float,end: float,time: float,noise: float):
	var buf := PackedByteArray()
	var n := int(time*22050)
	buf.resize(n*2)
	var phase := 0.0
	var hiss := 0.0
	for i in n:
		var f := float(i)/n
		var hz := lerpf(start,end,1-pow(1-f,4))
		phase += TAU*hz/22050
		hiss = lerpf(hiss,rng.randf_range(-1,1),0.42)
		var z := (sin(phase)+0.24*sin(phase*2.04)+0.14*sin(phase*3.99))*0.65
		z = lerpf(z,hiss,noise)*minf(1,f*70)*pow(1-f,2.4)
		buf.encode_s16(i*2,int(z*30000))
	var s := AudioStreamWAV.new()
	s.mix_rate = 22050
	s.format = AudioStreamWAV.FORMAT_16_BITS
	s.data = buf
	return s

func play(kind: String, at: Vector3, volume: float, pitch := 1.0):
	var p: AudioStreamPlayer3D = pool[index]
	index = (index+1)%pool.size()
	p.position = at
	p.stream = banks[kind]
	p.volume_db = volume
	p.pitch_scale = pitch*rng.randf_range(0.96,1.04)
	p.play()

func listen(g):
	var f = g.player
	var here: Vector3 = g.camera.position
	if g.hot!=heard:
		play("radio",here,-10,1.25)
		heard = g.hot
	if f.held!=live:
		if f.held>=0:
			play("ding",here,-12,0.78+0.13*f.held)
		live = f.held
	if g.alert>hurt:
		play("hurt",here,-6)
	hurt = g.alert
	if (f.reload>0)!=loading:
		loading = f.reload>0
		play("reload",here,-8,0.7 if loading else 1.33)
	if g.driving and motor<g.clock:
		motor = g.clock+0.107
		play("hum",here,-13,0.84+f.velocity.length()/22)
	elif not g.driving and f.is_on_floor() and f.velocity.length()>1.2 and g.clock>footfall:
		play("step",here,-15)
		footfall = g.clock+clampf(1.64/f.velocity.length(),0.2,0.45)
	if g.hit_mark>0 and not wing:
		play("ding",here,-11,1.7 if g.hit_kind=="OUT" else 1.05)
	wing = g.hit_mark>0
	if g.drop_site>=0 and not waiting:
		play("radio",here,-9,0.72)
	waiting = g.drop_site>=0

