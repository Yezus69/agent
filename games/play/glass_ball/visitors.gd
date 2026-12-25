extends RefCounted
const N := 12
const UP := Vector3.UP
const C := preload("res://play/glass_ball/craft.gd")
var t
var bird: Node3D
var hedgehog: Node3D
var loot
var source: Vector3
var destination: Vector3
var perch: Vector3
var elapsed := 0.
var flight := "watch"
var mode := "patrol"
var time := 0.
var lane := 0.
var s := 0.
var start := 0.
var facing := -1
var speed := 0.
var seen := false
var spikes: Node3D
var warning: Node3D
var wings: Node3D

func start_at(g):
	t = g.track
	if g.level in [0,2,3]:
		loot = g.lamps[2]
		source = loot.node.position
		destination = t.at(2*N+6)
		perch = source+t.lines[loot.i].side*2.85+UP*3.3
		bird = g.thing("sun thief",perch,false,false,Vector3(2,.8,1))
		if not Lib.dark:
			wings = C.place(bird,Lib.make("ultimate_monsters/pigeon_2555",.73))
			Lib.play(wings,"fly")
	if g.level in [1,2,4]:
		start = t.lines[(8 if g.level==1 else (2 if g.level==4 else 6))*N-3].s
		s = start
		hedgehog = g.thing("prickle",t.sample(s).at,false,true,Vector3(1.6,1.45,1.6))
		if not Lib.dark:
			spikes = C.place(hedgehog,Lib.make("cubeworldkit/hedgehog",1.45))
			warning = C.hoop(hedgehog,1.21,.086,C.RED,"glow")
			warning.position.y=.14
			C.disc(hedgehog,1.35,Color(.07,.06,.13,.58)).position.y=.07

func tick(g,dt: float,f: Dictionary):
	if bird: fly(g,dt)
	if hedgehog: hunt(g,dt,f)

func fly(g,dt: float):
	elapsed += dt
	var prev := bird.position
	var ahead := source.distance_to(g.player.position)
	if flight in ["watch","dive"] and loot.got:
		flight = "lost"
		elapsed = 0
		Yard.did("outplay")
	match flight:
		"watch":
			bird.position = perch+Vector3(sin(elapsed*1.8),cos(elapsed*3)*.4,cos(elapsed*1.8))
			if ahead < 12+3*Yard.hard:
				flight = "dive"
				elapsed = 0
				perch = bird.position
		"dive":
			bird.position = perch.lerp(source+UP*1.49,smoothstep(0,.97,elapsed))
			if elapsed>.97:
				Yard.did("steal")
				g.event("SUN STOLEN!","pin",source)
				flight = "steal"
				elapsed = 0
		"steal":
			var u := minf(1,elapsed/1.78)
			var a: Vector3 = t.at(2*N+2)
			var q := source.lerp(a,u).lerp(a.lerp(destination,u),u)
			bird.position = q+UP*(1.52+1.17*sin(u*PI))
			if not loot.got:
				loot.node.position = bird.position-UP*1.52
			if u>=1.:
				flight = "lost"
				elapsed = 0
		"lost":
			var q := destination if source.distance_to(prev)>5 else source
			bird.position = prev.lerp(q+Vector3(4*cos(elapsed),4.1+sin(elapsed*2),4*sin(elapsed)),dt*2.0)
	if not Lib.dark:
		var f := (bird.position-prev)*C.FLAT
		if f.length_squared()>.000001:
			bird.rotation.y = atan2(-f.x,-f.z)
		wings.rotation.z = .16*sin(4*elapsed)

func hunt(g,dt: float,f: Dictionary):
	time -= dt
	var p: Vector3 = g.player.position
	var valid: bool = f and f.i<12*N and absf(t.lines[f.i].s-start)<26
	var diff: float = t.lines[f.i].s-s if valid else 80.
	var across: float = f.x if valid else 0.
	var range_to := p.distance_to(hedgehog.position)
	match mode:
		"patrol":
			if absf(s-start)>4: facing = -1 if s>start else 1
			speed = move_toward(speed,1.3*facing,dt*4)
			if valid and range_to<15:
				mode="chase"
				Yard.did("chased")
		"chase":
			if not valid:
				mode = "patrol"
				Yard.did("shake off")
			elif absf(diff)<7.3:
				facing = -1 if diff<0 else 1
				mode = "warn"
				time = .61-Yard.hard*.22
			else:
				facing = -1 if diff<0 else 1
				speed = move_toward(speed,facing*(5.3+Yard.hard*3.2),dt*12)
				lane = move_toward(lane,across,dt*3.5)
		"warn":
			speed = move_toward(speed,0,dt*15)
			if time<0:
				mode = "rush"
				speed = facing*(8+Yard.hard*5)
				time = .75
				seen = false
		"rush":
			if not seen and range_to<1.58 and p.y-hedgehog.position.y < .85:
				seen=true
				if g.player.weight==1 and g.player.velocity.length()>4:
					speed *= -1
					mode = "rest"
					time = 2.8
					Yard.did("stun")
					g.fx("hit",hedgehog.position)
				else:
					g.player.velocity += ((p-hedgehog.position)*C.FLAT).normalized()*4.
					g.player.crack(g,.34,"pricked")
					Yard.did("knocked back")
			if time<0:
				if not seen: Yard.did("dodge a strike")
				mode = "rest"
				time = 1.8
		"rest":
			speed = move_toward(speed,0,dt*23.)
			if time < 0: mode = "patrol"
	s=clampf(s+speed*dt,start-26,start+26)
	var sample: Dictionary = t.sample(s)
	lane=clampf(lane,-1.8,1.8)
	hedgehog.position=sample.at+sample.side*lane
	if not Lib.dark:
		var way: Vector3 = sample.f*facing
		hedgehog.rotation.y=atan2(-way.x,-way.z)
		warning.visible = mode in ["warn","rush"]
		var pose := "attack1" if mode=="rush" else "idle"
		Lib.play(spikes,pose)
		spikes.scale.y=.77 if mode=="warn" else 1.
		spikes.rotation.x=.31 if mode=="rush" else 0.
		spikes.rotation.z=sin(s*2.4)*.15
		spikes.position.y=.05+.11*absf(sin(s*2.4))
