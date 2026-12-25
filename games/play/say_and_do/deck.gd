extends RefCounted

const KEYS = {"go":"","return":"","wait":"","circle":"","through":"","follow":"","lead":"","jump":"a","stand":"a","hide":"zl","throw":"y","hit":"b"}
const HINT = {"crack":"Crack","flip":"Flip","go":"Move","look":"Inspect","talk":"Talk","read":"Read","through":"Walk through","touch":"Touch","wait":"Stay near","return":"Go back","stand":"Jump up","jump":"Jump over","circle":"Walk around","hide":"Crouch","hit":"Punch","take":"Pick up","put":"Set down","give":"Hand over","sort":"Put in","push":"Shove","throw":"Throw","open":"Open","shut":"Shut","switch":"Switch on","ring":"Ring","sit":"Sit","catch":"Catch","follow":"Follow","lead":"Lead","race":"Tag"}
const REQUESTS = {
	"go":["Go to %s","Find %s and stand close","Head over to %s","Get close to %s","Walk up to %s"],
	"look":["Have a close look at %s","Look closely at %s","Examine %s up close","Study %s from nearby"],
	"touch":["Touch %s","Tap %s","Put a hand on %s","Find %s and touch it","Reach out and touch %s"],
	"talk":["Ask %s about the feast","Go and talk to %s","See what %s needs","Speak to %s"],
	"take":["Pick up %s","Fetch %s","Bring me %s","Take %s","Go and get %s"],
	"open":["Open %s","Lift the lid of %s","See what's inside %s"],
	"shut":["Shut %s","Close %s","Put the lid back on %s"],
	"sit":["Sit on %s","Take a seat on %s","Rest on %s for a moment"],
	"hit":["Hit %s","Give %s a good whack","Strike %s","Punch %s"],
	"read":["Read %s","Check %s for instructions","What does %s say?"],
	"switch":["Turn on %s","Switch on %s","Light %s to guide us home"],
	"stand":["Stand on top of %s","Jump up onto %s","Get both feet on %s"],
	"jump":["Leap over %s","Jump clear over %s","Hop over %s"],
	"circle":["Go all the way around %s","Walk a circle round %s","Circle %s once"],
	"hide":["Crouch behind %s","Hide behind %s","Duck down behind %s"],
	"wait":["Wait by %s until it rings","Stay beside %s until it chimes"],
	"catch":["Catch %s","Tag %s before it gets away","Catch up with %s and pat it"],
	"follow":["Follow %s to its stop","Stay close behind %s","Go with %s to the next gate"],
	"ring":["Ring %s for the feast","Make %s sing","Sound %s to start the feast"]
}
const CLUES = {"chair":"something you can sit on","lamp":"what gives light","dog":"the animal that barks","horse":"the animal that neighs","book":"something you can read","key":"something that opens locks","cup":"something you can drink from","small chest":"the smaller of the two chests","large chest":"the larger of the two chests","red mushroom":"the red one of the two mushrooms","blue mushroom":"the blue one of the two mushrooms","pot":"the pot beside the cart","chef":"the cook in the white hat","ball":"the ball you kick","sign":"the wooden sign","table":"the feast table","flag":"the red flag","bell":"the golden bell","apple":"the fruit that grows on a tree"}
var g
var cards = []
var count = 0
var finale = 0
var food = ""
var remembered = ""
var host = ""
var stars = false

func pick(a):
	return g.pick(a)

func chance(ch):
	return g.r.randf()<ch

func phrase(v,k):
	var noun = CLUES[k] if k in CLUES and chance(0.55) else "the "+k
	var line = pick(REQUESTS[v])%noun
	if line.ends_with("?"):return line
	var manner = g.r.randf()
	if manner<0.14 and line.length()<30:return "Could you "+line.substr(0,1).to_lower()+line.substr(1)+"?"
	if manner<0.23 and line.length()<32:return "Please "+line.substr(0,1).to_lower()+line.substr(1)+"."
	if manner<0.34:return line.to_upper()+"!"
	if manner<0.41 and line.length()<27:return "Would you be so kind as to "+line.substr(0,1).to_lower()+line.substr(1)+"?"
	return line+pick([".",".","!"])

func deed(v,k,line="",source=""):
	return {"verb":v,"key":k,"line":line if line else phrase(v,k),"button":KEYS.get(v,"x"),"hint":HINT[v],"source":source,"speaker":""}

func add(chain,speaker=""):
	count+=1
	for i in chain.size():
		var j = chain[i]
		j.number = count
		j.part = i+1
		j.length = chain.size()
		j.speaker = speaker
		cards.append(j)

func _init(game):
	g = game
	var h = Yard.hard
	var shroom = pick(["red mushroom","blue mushroom"])
	food = pick(["book","apple","cup","key"])
	var chest = pick(["large chest","small chest"])
	var first = pick(["chef",shroom,g.local_word])
	host = "chef" if chance(0.6) else "sign"
	if first=="chef":
		add([deed("talk","chef")])
		add([deed("touch",shroom)],"Chef")
	else:
		add([deed(pick(["go","touch","look"]),first)])
		add([deed("talk","chef")])
		if first!=shroom:add([deed("touch",shroom)],"Chef")
	var visit = pick(g.visitors)
	var action = pick(["go","look","touch"])
	add([deed(action,visit)],"Chef")
	var challenge = pick(["jump","stand","circle","hide","sit","hit"])
	var physical = {"jump":"small chest","stand":"crate","circle":"barrel","hide":"barrel","sit":"chair","hit":"target"}
	add([deed(challenge,physical[challenge])])
	add([deed("open",chest),deed("shut",chest,"Now shut the same chest.")])
	if host=="sign":add([deed("read","sign")])
	var message = phrase("take",food)
	if chance(0.45):message="Fetch the "+food+". The chef needs it for the feast."
	add([deed("take",food,message),deed("put","table",pick(["Lay the "+food+" on the table.","Take it back and set it on the feast table."]),food)],host.capitalize())
	add([deed("return","empty stand","Go back to where you found the "+food+".")])
	if count<9 or h>0.55 or chance(0.48):
		var a = pick(["push","throw","hit","wait","through"])
		match a:
			"push":add([deed(a,"crate","Push the crate along the rails to the gold mark.")])
			"throw":add([deed("take","ball"),deed("throw","target","Throw the ball at the striped target.","ball")])
			"hit":add([deed("hit","target"),deed("touch","pot","Then touch the pot beside the cart.")])
			"wait":add([deed("wait","bell")])
			"through":add([deed("through","arch","Walk through the gold arch from Rose to Pool.")])
	var pet = pick(["lead","follow","catch"])
	var dog = [deed("catch","dog")]
	if pet=="lead":dog.append(deed("lead","flag","Lead the dog to the flag. Wait for it there."))
	if pet=="follow":dog.append(deed("follow","dog"))
	add(dog)
	stars = chance(0.28+0.4*h)
	if stars:
		add([deed("take","blue star","Collect both stars for the basket. Pick either one."),deed("sort","basket","Put that star into the basket.","blue star"),deed("take","red star","Fetch the other star."),deed("sort","basket","Put the last star in the basket.","red star")])
	else:
		add([deed("take","blue star","Fetch the blue star for the chef."),deed("give","chef","Bring the blue star back to the cook.","blue star")])
	if h>0.45:
		var close = g.visitors.filter(func(w):return g.things[w].room.id==g.company.roll_room.id)
		var other = pick(close if close else g.visitors)
		add([deed("go",other,"Avoid the rolling barrel. Get to the "+other+"."),deed("sit","chair","Then sit on the chair in Rose.")])
	if h>0.72 and count<12:
		add([deed("look","horse"),deed("touch","lamp","Next, touch the lamp."),deed("wait","bell","Finally, stay by the bell until it rings.")])
	var recipe = [deed("take","egg",pick(["Bring an egg for the feast.","Get the egg. We're making breakfast!","Fetch the egg for the frying pan."])),deed("crack","stove","Crack the egg into the pan on the stove.","egg")]
	var serve = [deed("flip","stove","Wait for the sizzle, then flip the egg!"),deed("take","pan","Pick up the pan with the fried egg."),deed("put","table","Carry the pan home. Set it on the feast table.","pan")]
	if count<=12:
		add(recipe,"Chef")
		add(serve,"Chef")
	else:add(recipe+serve,"Chef")
	if count<13:
		add([deed("read","sign"),deed("go","horse","Find the animal that neighs."),deed("touch","pot","Next touch the pot beside the cart.")],"Feast")
	add([deed("switch","lamp")])
	remembered = pick([shroom,chest,"dog","chef"])
	if remembered=="dog" and pet!="catch":remembered = chest
	finale = cards.size()
	var offering = pick(["book","cup","apple","key"].filter(func(w):return w!=food))
	var place = "the chest you opened" if "chest" in remembered else "the mushroom you touched" if "mushroom" in remembered else "the dog you caught" if remembered=="dog" else "the cook you met"
	add([deed("race",remembered,"Beat the gull! Tag "+place+"."),deed("take",offering,"Grab the "+offering+" before the gull does!"),deed("put","table","Set it beside the "+food+" on the table.",offering),deed("ring","bell","Last stop! Ring the bell before the gull!")],"Relay")
