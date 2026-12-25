extends Node

const RATE := 22050
var samples := {}
var voices := []
var next := 0
var rng := RandomNumberGenerator.new()
var wheels := AudioStreamPlayer.new()
var beat := 0.0
var hoof := 0.0

func _ready() -> void:
	rng.seed = 1516
	var specs := {
		"rail":1.34,"steam":1.6,"whistle":1.37,"hit":0.25,"gun":0.74,"switch":0.44,
		"chime":0.65,"click":0.19,"fall":0.63,"wheel":0.53,"jump":0.22,"warning":0.6
	}
	for id in specs:
		samples[id] = sample(id,specs[id])
	for i in 9:
		var v := AudioStreamPlayer.new()
		add_child(v)
		voices.append(v)
	add_child(wheels)
	wheels.stream = samples.rail
	wheels.volume_db = -12
	wheels.play()
	sound("whistle",-10)

func sample(id: String, duration: float) -> AudioStreamWAV:
	var bytes := PackedByteArray()
	var count := roundi(duration*RATE)
	bytes.resize(count*2)
	var smooth := 0.0
	var rumble := 0.0
	for i in count:
		var t := float(i)/RATE
		var z := t/duration
		var u := t*TAU
		var n := rng.randf_range(-1,1)
		smooth += (n-smooth)*0.17
		rumble += (n-rumble)*0.022
		var y := 0.0
		match id:
			"rail":
				var a := fmod(t,0.67)
				var d := fmod(t+0.51,0.67)
				var click := exp(-a*39)+0.68*exp(-d*48)
				y = 1.64*rumble+0.21*smooth+0.062*sin(47*z*TAU)
				y += click*(0.98*smooth+0.34*sin(125*u)+0.18*sin(328*u)+0.22*n)
				y += exp(-fmod(t,0.335)*14)*smooth*0.68
			"whistle":
				var p := u*228-minf(0.17,t)*1.56+0.12*sin(4.6*u)
				y = (0.24*sin(p)+0.13*sin(p*1.508)+0.1*sin(p*2.011)+0.33*smooth)*smoothstep(0.0,0.2,t)*smoothstep(1.0,0.41,z)
			"gun":
				y = exp(-t*11)*(smooth*2.4+n*0.59+rumble*3.4)+exp(-t*34)*sin(94*u)
				if t>0.17:
					y += smooth*exp(-(t-0.17)*10)
			"steam":
				y = (n-smooth)*0.62*smoothstep(0,0.08,z)*smoothstep(1.0,0.09,z)
			"chime","warning":
				var f := 695 if id=="chime" else 391
				y = (0.39*sin(f*u)+0.18*sin(f*2.01*u))*exp(-t*8)
				if t>0.109:
					y += sin((1.5 if id=="chime" else 0.81)*f*u)*0.35*exp(-(t-0.109)*7)
			"hit","fall":
				y = (sin(u*(154-82*z))*0.54+smooth*1.3+n*0.28)*exp(-7*z)
			"jump":
				y = (smooth-rumble)*sin(z*PI)*0.93
			"wheel":
				y = 0.89*smooth*exp(-fmod(t,0.068)*56)+sin((214+z*128)*u)*0.11*exp(-z*3)
			_:
				y = (0.3*sin(u*198)+0.26*sin(u*511)+0.68*n)*exp(-z*17)
				if id=="switch" and t>0.13:
					y += (smooth*1.6+0.28*sin(u*120))*exp(-(t-0.13)*16)
		if id!="rail":
			y *= smoothstep(0,0.002,t)*smoothstep(1.0,0.94,z)
		bytes.encode_s16(i*2,roundi(clampf(y,-0.97,0.97)*32767))
	var wave := AudioStreamWAV.new()
	wave.format = AudioStreamWAV.FORMAT_16_BITS
	wave.mix_rate = RATE
	wave.data = bytes
	if id=="rail":
		wave.loop_mode = AudioStreamWAV.LOOP_FORWARD
		wave.loop_end = count
	return wave

func sound(id: String, db := -6.0, pitch := 1.0) -> void:
	var v: AudioStreamPlayer = voices[next]
	next = (next+1)%voices.size()
	v.stream = samples[id]
	v.volume_db = db
	v.pitch_scale = pitch
	v.play()

func _process(dt: float) -> void:
	var g := get_parent()
	if Yard.ended:
		wheels.stop()
		return
	wheels.pitch_scale = clampf(1-g.braking*0.5,0.05,1)
	wheels.volume_db = (-16 if g.current.room else -11)-g.braking*7
	if g.braking>0:
		return
	if g.time>beat and g.hero.is_on_floor() and g.hero.velocity.length()>1.25 and not g.crouch:
		beat = g.time+0.24
		sound("click",-19,0.48+rng.randf()*0.12)
	for m in g.gang.men:
		if m.state=="ride" and absf(m.car.m-g.world_s)<23 and g.time>hoof:
			hoof = g.time+0.13
			sound("hit",-16,0.72+rng.randf()*0.18)

