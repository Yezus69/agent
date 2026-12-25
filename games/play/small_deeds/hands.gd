extends RefCounted

const DIRS = {"U":Vector2.UP,"R":Vector2.RIGHT,"D":Vector2.DOWN,"L":Vector2.LEFT}
const ACT = {"X":"x","B":"b","Y":"y","x":"x","b":"b","y":"y","g":"x","k":"b","h":"y","p":"x","q":"y","f":"b","1":"x","2":"b","3":"y"}
var path := ""
var index := 0
var value := 0.0
var pace := 0.0
var taps := 0
var delay := 0.0
var action := ""
var error := ""
var red := 0.0
var waiting := false
var stick := Vector2.ZERO
var last := ""
var glow := 0.0
var challenge := 0.0

func start(sequence: String, level: float):
	path = sequence
	index = 0
	challenge = level
	delay = 0
	red = 0
	glow = 0
	new_move()

func new_move():
	action = path.substr(index,1)
	value = 0
	pace = 0
	taps = 0
	waiting = false

func fail(msg: String):
	red = 0.72
	error = msg

func advance():
	red = 0
	last = action
	glow = 0.25
	index += 1
	new_move()
	delay = 0.09

func button() -> String:
	return ACT.get(action,"")

func lower() -> float:
	return 0.46 + 0.15 * challenge

func upper() -> float:
	return 0.93 - 0.11 * challenge

func green() -> bool:
	return value >= lower() and value <= upper()

func tick(d: float, held: Dictionary, pressed: String, v: Vector2):
	stick = v
	red = maxf(0,red-d)
	glow = maxf(0,glow-d)
	delay = maxf(0,delay-d)
	if action == "" or delay > 0:
		return
	var key := button()
	var down: bool = held.get(key,false)
	if pressed != "" and key != "" and pressed != key and not down:
		fail("Try the other hand")
	if DIRS.has(action):
		var dot := v.dot(DIRS[action])
		if dot > 0.63 + challenge*0.18:
			value += d * (4.6 if path.length() < 5 else 6.8) * dot
		elif dot < -0.45:
			value = maxf(0,value - 2.4*d)
		if value >= 1:
			advance()
	elif action == ".":
		value += d * 0.94
		if pressed:
			fail("Wait for the signal")
			value = 0
		elif value >= 1:
			advance()
	elif action in ["1","2","3"]:
		value = fmod(value + d*(0.68 + 0.28*challenge),1.0)
		if pressed == key:
			if green():
				advance()
			else:
				fail("Too early" if value < lower() else "Too late")
	elif action in ["p","q","f"]:
		pace += d
		if pace > 0.7 - challenge*0.26 and taps:
			taps -= 1
			pace = 0.35
			fail("Tap faster")
		if pressed == key:
			taps += 1
			pace = 0
		value = float(taps)/(4 if challenge < 0.6 else 6)
		if value >= 1:
			advance()
	elif action in ["g","k","h"]:
		if down and not waiting:
			red = 0
			pace = 0
			value += d * (0.84 + 0.12 * challenge)
			if value >= 1:
				value = 0
				waiting = true
				fail("Too much! Let go")
		elif not down:
			waiting = false
			if value > upper():
				value = 0
				fail("Released too late")
			elif green():
				advance()
			elif value > 0:
				pace += d
				if pace > 0.22:
					fail("Hold longer")
					value = maxf(0,value - 0.34*d)
	elif action in ["x","y","b"]:
		if down:
			red = 0
			pace = 0
			value += d*1.22
			if value >= 1:
				advance()
		elif value > 0:
			pace += d
			if pace > 0.17:
				value = maxf(0,value - 0.55*d)
				fail("Keep holding")
	elif pressed == key and key:
		advance()

func fraction() -> float:
	return (index + (0.0 if action in ["1","2","3"] else value)) / path.length()

func remaining() -> float:
	return 3.0 * path.length() * (1.0 - fraction())

func press() -> String:
	if action in ["1","2","3"]:
		return button() if green() else ""
	if action in ["X","B","Y","f","p","q"]:
		return button()
	return ""

