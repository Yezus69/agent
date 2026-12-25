extends Node
var voices := {}
var breeze
var rasp
var last_foot := 0
var game

func setup(g):
	game = g
	var r:=RandomNumberGenerator.new()
	r.seed=142
	for k in ["bell","pick","jump","take","axe","hit","wolf","ice","step","slide","gust","fire","breeze","rasp"]:
		var secs:float={"bell":1.6,"gate":0.55,"hit":0.46,"ice":0.86,"step":0.19,"slide":5.8,"breeze":4.0,"gust":2.4,"wolf":0.86,"fire":5.3,"rasp":3.0}.get(k,0.31)
		var v:=AudioStreamPlayer.new()
		var pcm:=AudioStreamWAV.new()
		pcm.format=AudioStreamWAV.FORMAT_16_BITS
		pcm.mix_rate=16000
		var frames:=int(secs*pcm.mix_rate)
		var data:=PackedByteArray()
		data.resize(frames*2)
		var low:=0.0
		var bass:=0.0
		var pitch:=0.0
		var crack:=0.0
		for i in frames:
			var t:=i/16000.0
			var u:=t/secs
			var x:=r.randf_range(-1,1)
			low+=0.13*(x-low)
			bass+=0.053*(low-bass)
			if x>0.998: crack=1
			crack*=0.978
			var a:=0.0
			match k:
				"bell","gate":
					var f:=466 if k=="bell" else 784
					a=exp(-3.2*t)*(sin(TAU*f*t)+0.52*sin(TAU*f*2.013*t)+0.26*sin(TAU*f*3.04*t))
					if t>0.12: a+=0.62*sin(TAU*f*1.5*t)*exp(-3*(t-0.12))
				"pick": a=exp(-24*t)*(x+sin(TAU*1142*t)+sin(TAU*517*t))+0.4*exp(-13*t)*sin(TAU*2010*t)
				"take": a=sin(t*TAU*(510+360*u))*sin(PI*u)
				"hit": a=(bass*7+sin(TAU*(132-62*u)*t))*exp(-8*t)
				"slide": a=bass*10*(0.1+smoothstep(0.0,0.64,u))+(x*crack+low*2.2)*sin(PI*u)+sin(t*TAU*58)*0.34*exp(-1.9*t)
				"ice": a=(x*0.57+sin(TAU*(940-460*t)*t))*exp(-20*t)+low*3.1*(crack+exp(-4*t))
				"wolf":
					pitch+=TAU*(247+215*sin(PI*u)+bass*52)/16000.0
					a=(sin(pitch)+0.21*sin(pitch*2)+bass*2)*sin(PI*u)
				"gust","breeze": a=(low*0.44+bass*2.3+0.068*sin(TAU*151*t))*(0.68+0.32*sin(u*TAU))
				"fire": a=low*1.2+x*crack*0.8
				"rasp": a=low*1.3+0.4*x*crack
				"step": a=(x*0.23+bass*1.9+low*0.71)*sin(PI*sqrt(u))
				_: a=low*2.1*sin(PI*u)
			data.encode_s16(i*2,int(29500.0*clampf(a*0.53,-1,1)*minf(1,u*300)*minf(1,(1-u)*14)))
		pcm.data=data
		v.stream=pcm
		add_child(v)
		v.volume_db=-10 if k in ["pick","take","wolf","gate"] else -5
		voices[k]=v
		if k in ["breeze","rasp"]:
			pcm.loop_mode=AudioStreamWAV.LOOP_FORWARD
			pcm.loop_end=frames
			v.volume_db=-30
			v.play()
	breeze=voices.breeze
	rasp=voices.rasp

func play(k):
	if voices.has(k):
		voices[k].pitch_scale=1+0.045*sin(game.time*5.7)
		voices[k].play()

func update():
	breeze.volume_db=-20.0+4.0*absf(game.wind)+5*game.land.storm
	rasp.volume_db=-13 if game.stage==game.RIDE else -70
	var foot:=floori(game.walked/0.92)
	if foot!=last_foot:
		last_foot=foot
		if game.path<0 and game.stage!=game.RIDE and game.leap<=0: play("step")
