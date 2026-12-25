extends Node

var g
var bank := {}
var voices := []
var elapsed := 0.
var step := 0
var who := 0
var last := [0,0,0,0,0,0]
var token: MeshInstance3D
var spin := 0.
var light: OmniLight3D
const SCALE = [0,2,4,7,9,12,14,16]
const MELODY = [0,-1,3,2,-1,1,-1,-1,4,-1,2,1,3,-1,-1,0,5,-1,3,-1,6,5,-1,4,2,-1,1,-1,0,-1,-1,-1]

func _ready():
	for kind in ["bell","hop","hurt","tap","bass","bloom"]:
		bank[kind] = wave(kind)
	for i in 10:
		var a := AudioStreamPlayer.new()
		add_child(a)
		voices.append(a)
	g.h.jumped.connect(func(how): play("hop",6 if how in ["stomp","triple","high"] else 1,-15))
	g.h.hurt.connect(func(_v,_msg): play("hurt",0,-11))
	g.h.struck.connect(func(_who,_hp): play("tap",2,-13))
	g.h.picked.connect(func(_item): play("bell",5,-14))
	g.h.let_go.connect(func(_item,_how): play("tap",-2,-18))
	token = MeshInstance3D.new()
	g.add_child(token)
	var n = make_star()
	token.mesh = n
	token.hide()
	light = OmniLight3D.new()
	light.light_color = Color("ffba37")
	light.omni_range = 3.6
	token.add_child(light)

func make_star():
	var make = preload("res://kit/items_make.gd").new()
	make.color = Color("ffd637")
	make.cut("gold",Vector3.ZERO,make.star(.74,.5,5),.23,.045)
	make.color = Color("fff289")
	make.cut("glow",Vector3.ZERO,make.star(.55,.5,5),.255,.03)
	return make.mesh()

func wave(kind: String):
	var hz := 16000
	var length := .88 if kind in ["bell","bloom"] else .38
	var amount := int(hz*length)
	var samples := PackedByteArray()
	samples.resize(amount*2)
	for k in amount:
		var t := float(k)/hz
		var a := t*TAU*261.63
		var amp := 0.0
		match kind:
			"hop": amp = sin(a*(.87+3.*t))*exp(-14.*t)
			"bell": amp = (.65*sin(a)+.28*sin(a*2.008)+.06*sin(a*4.2))*exp(-5.*t)
			"hurt": amp = sin(a*(.63-t)*.71+1.4*sin(a*.14))*exp(-10.*t)
			"bass": amp = (.78*sin(.5*a)+.16*sin(a))*exp(-8.*t)
			"tap": amp = sin(a*.22+3.*sin(a*.33))*exp(-32.*t)
			"bloom": amp = (sin(a)+sin(a*1.25)+sin(a*1.5)+sin(2.*a))*.24*exp(-3.*t)
		var env := minf(1.,t*180.)*minf(1.,(length-t)*50.)
		samples.encode_s16(2*k,int(amp*env*30500.))
	var sample := AudioStreamWAV.new()
	sample.format = AudioStreamWAV.FORMAT_16_BITS
	sample.mix_rate = hz
	sample.data = samples
	return sample

func play(kind: String, pitch: int, db: int):
	var a = voices[who]
	who = (who+1)%voices.size()
	a.stream = bank[kind]
	a.volume_db = db
	a.pitch_scale = pow(2.,pitch/12.)
	a.play()

func _process(dt):
	var w = g.world
	var state = [g.stars,g.cells,w,g.mode,g.notes_left(),g.toast>0]
	if state != last:
		if g.stars>last[0]:
			spin = 1.22
			play("bloom",12,-8)
		elif g.cells>last[1] or g.mode == 2:
			play("bloom",7,-9)
		elif w != last[2]:
			play("bloom",-7,-17)
		elif state[4]!=last[4] or state[5] and not last[5]:
			play("bell",16,-13)
		last = state
	if spin>0:
		spin -= dt
		token.visible = spin>0
		var a := clampf(spin/1.22,0.,1.)
		var k := minf(1.,minf(a,1.-a)*6.)
		token.position = g.h.position + Vector3.UP*(2.13+sin(PI*a)*.85)
		token.rotation = Vector3(.0,g.cam.yaw+TAU*pow(a,3.),sin(a*TAU)*.32)
		token.scale = Vector3.ONE*maxf(.002,k)
		light.light_energy = k
	if g.dialog or Yard.ended: return
	elapsed += dt
	var speed := .158 if g.mode==1 else .24 if w == g.home else .204
	if elapsed >= speed:
		elapsed = fmod(elapsed,speed)
		var chord: int = [0,-3,2,-5][step/8]
		var key := wrapi(w.biome*5,0,12)-6
		var active: bool = g.cells>0 or w!=g.home
		if step%4==0: play("bass",chord+key,-20 if active else -27)
		if step%8==0 and g.cells>=2: play("bloom",chord+key,-26)
		if active and step%4==2: play("tap",10,-27)
		if active and MELODY[step]>=0: play("bell",key+SCALE[MELODY[step]]+12,-26)
		step = (step+1)%32
