extends RefCounted

const TRACK := ["First Splash","Sky Steps","Skip Stones","Catwalk","S Bend","Broken Pier","Split Decision","High Hurdles"]
const AIR := ["Double Trouble","Runway","Dive School","Tall Order","Punch Cards","Cloud Nine"]
const GEAR := ["Ticker Tape","Cross Current","Tilt Parade","Spinners","Drum Roll","Last Ferry","Turnstiles","Express Lift","Ring Road","Drop Beats"]
const STORM := ["Slipstream","Headwind","Whiteout","Rush Hour","Undertow","Black Ice","Surf School","Snow Chute"]
const CLIMB := ["Pole Position","Rigging","Cargo Nets","Kickback","Time Spiral","Helter Skelter"]
const GAUNTLET := ["Hammer Time","Log Jam","Low Profile","Open Sesame","Limbo","The Whisk","Red Alert","Steam Press","Blind Date"]
const MAIN := ["Power Play","Photo Finish","Grand Beacon"]

static func schedule(r: RandomNumberGenerator) -> Array:
	var groups := [TRACK,AIR,GEAR,STORM,CLIMB,GAUNTLET]
	var picked := []
	var reserve := []
	for pack in groups:
		var bag: Array = pack.duplicate()
		picked.append(bag.pop_at(r.randi()%bag.size()))
		reserve.append(bag.pop_at(r.randi()%bag.size()))
	var heats := [picked.pop_front()]
	picked.append(MAIN[0])
	picked.append(MAIN[1])
	for i in r.randi_range(1,5):
		picked.append(reserve.pop_at(r.randi()%reserve.size()))
	while picked:
		heats.append(picked.pop_at(r.randi()%picked.size()))
	heats.append(MAIN[2])
	return heats

