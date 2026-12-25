extends RefCounted

var jobs := []
var cargo := []
var job: Dictionary
var last := -1
var home
var r

func start(title: String):
	job = {"title":title,"steps":[],"i":0,"due":-1.0,"burn":-1.0}
	jobs.append(job)

func step(site,verb,op := "use",did := "",item := -1,seconds := 0.0,hot := false):
	var a = {"site":site,"verb":verb,"op":op,"did":did,"item":item,"wait":seconds,"hot":hot,"offset":Vector3.ZERO}
	job.steps.append(a)
	return a

func take(site,thing,spawn := false):
	last = cargo.size()
	cargo.append({"name":thing,"site":site,"spawn":spawn})
	step(site,"Take "+thing,"take","take",last)
	return last

func put(site,verb,did := "put down",item := -1,op := "place"):
	return step(site,verb,op,did,last if item<0 else item)

func use_at(site,verb,did := "turn knob",seconds := 0.0,hot := false):
	return step(site,verb,"use",did,-1,seconds,hot)

func bring(source,thing,site,verb,did := "put down"):
	take(source,thing)
	return put(site,verb,did)

const MEALS = ["omelette","pancakes","grilled cheese","tomato soup","breakfast hash","crispy bacon","egg toast","cheese pizza"]
const DRINKS = ["coffee","tea","apple shake","hot cocoa","banana milk","orange juice"]
const TABLE = ["places","dishes","lunch","fruit","toast","cookies","cake"]
const HOME = ["laundry","iron","bed","windows","rubbish","lamp","spill","shoes","plants","books","repair"]
const FAMILY = ["glasses","mail","parcel","wake","school","radio","flowers","reading","snack"]
const PETS = ["cat","dog","water","ball","bear","car","pillow","snaps"]
var alt := false
var meal: String
var drink: String
var ask: int
var selected := []
var extra_title: String

func words(a,b):return b if alt else a

func use_up(site,verb,did):
	put(site,verb,did,-1,"consume")

func tool(site,verb,did):
	put(site,verb,did,-1,"keep")

func deliver(site,verb,x:=0.0,z:=0.0,did:="serve"):
	put(site,verb,did).offset=Vector3(x,0,z)

func recipe():
	start(words("Make "+("an " if meal=="omelette" else "")+meal,meal.capitalize()+" for two"))
	var pot = "pot" if meal=="tomato soup" else "pan"
	bring(home.pick(["cupboard","pantry"]),pot,"range","Set "+pot+" on hob","prepare")
	match meal:
		"omelette","pancakes":
			if meal=="pancakes":
				take("pantry","flour")
				use_up("range","Pour in flour","pour")
			var eggs = take("fridge","eggs")
			var whisk = take("drawer","whisk")
			put("range","Crack eggs","crack",eggs,"consume")
			put("range","Whisk smooth","stir",whisk,"consume")
			take("fridge","butter")
			use_up("range","Butter the pan","spread")
		"grilled cheese","cheese pizza":
			var base = take("pantry","bread" if meal=="grilled cheese" else "dough")
			var cheese = take("fridge","cheese")
			put("board","Lay out the base","prepare",base)
			put("board","Layer cheese","stack",cheese,"consume")
			use_at("board","Slice into portions","cut")
			take("board","sandwich" if meal=="grilled cheese" else "raw pizza",true)
			use_up("range","Slide into pan","prepare")
		"tomato soup","breakfast hash":
			var veg = "tomato" if meal=="tomato soup" else "potato"
			take("pantry",veg)
			tool("tap","Rinse "+veg,"wash")
			tool("board","Dice "+veg,"cut")
			use_up("range","Tip into "+pot,"pour")
			take("fridge","milk" if meal=="tomato soup" else "butter")
			use_up("range","Add "+cargo[last].name,"pour" if meal=="tomato soup" else "spread")
		"crispy bacon","egg toast":
			if meal=="egg toast":
				take("pantry","bread")
				use_up("range","Toast one side","prepare")
				take("fridge","eggs")
				use_up("range","Crack eggs","crack")
			else:
				take("fridge","bacon")
				tool("board","Trim the rind","cut")
				use_up("range","Lay down strips","prepare")
				take("pantry","honey")
				use_up("range","Glaze bacon","spread")
	use_at("range",words("Turn heat on","Light the hob"),"turn knob",4.0,true)
	var stir = meal in ["tomato soup","breakfast hash"]
	use_at("range",("Stir " if stir else "Flip ")+meal,"stir" if stir else "flip",2.6,true)
	use_at("range","Heat off","cook")
	bring("hutch","bowl" if meal=="tomato soup" else "plate","range","Plate "+meal,"put down")
	take("range",meal,true)
	deliver("table",words("Serve breakfast","Set out the food"),0,-.38)

func beverage():
	start(words("Make "+drink,drink.capitalize()+" for Gran"))
	var cup = take(home.pick(["hutch","sideboard"]),"mug")
	var i = DRINKS.find(drink)
	var ing = ["grounds","tea tin","apple","cocoa","banana","orange"][i]
	if i in [1,3]:
		take("cupboard","kettle")
		tool("tap","Fill kettle","turn knob")
		put("brewer","Set kettle down","prepare").offset.x=-.24
		use_at("brewer","Boil water","turn knob",3.1)
	take("pantry",ing)
	use_up("brewer","Add "+ing,"pour" if i in [0,1,3] else "prepare")
	put("brewer","Cup under spout","put down",cup)
	use_at("brewer",["Brew coffee","Steep tea","Blend apple","Stir cocoa","Blend milk","Press oranges"][i],"turn knob",3.5)
	take("brewer",drink,true)
	deliver("end table","Serve Gran",-.21)

func chore(id):
	var study="Study chest" if home.rooms.has("Study") else "hall stand"
	var shelf="Study shelf" if home.rooms.has("Study") else "bookcase"
	var bath="Bath chest" if home.rooms.has("Bath") else "linen"
	var lost=home.pick([study,"toy box","bench","sofa","sideboard"])
	match id:
		"places":
			start(words("Set four places","Plates for four"))
			for pair in 2:
				var a=take("hutch","plate")
				var b=take("hutch","plate")
				for i in 2:
					put("table","Set place %d / 4" % (pair*2+i+1),"sort",a if i==0 else b).offset=Vector3((i*2-1)*.59,0,-.12-.63*pair)
		"dishes":
			start("Load the dishwasher")
			var mug=take("end table","old mug")
			var plate=take("tray","used plate")
			put("dishwasher","Load the cup","stack",mug,"consume")
			put("dishwasher","Slot in plate","stack",plate,"consume")
			use_at("dishwasher","Close rack","prepare")
			use_at("dishwasher","Start wash","wash")
		"lunch":
			start("Pack lunch")
			bring("pantry","bread","board","Lay out bread","prepare")
			take("fridge","cheese")
			use_up("board","Add cheese","stack")
			take("board","sandwich",true)
			deliver("bag","Pack sandwich",.18,.0,"sort")
			bring("pantry","apple","bag","Add an apple","prepare").offset.x=-.2
		"fruit":
			start("Fill the fruit tray")
			for i in 3:
				take("fridge" if i==0 else "pantry",["apple","banana","orange"][i])
				tool("tap","Rinse fruit","wash")
				deliver("tray","Arrange fruit",.21*(i-1),-.08,"sort")
		"toast":
			start("Jam on toast")
			bring("pantry","bread","board","Load toaster","prepare")
			use_at("board","Press lever","lever",3.7)
			take("fridge","jam")
			use_up("board","Spread jam","spread")
			take("board","toast",true)
			deliver("tray","Serve toast")
		"cookies":
			start("Honey biscuits")
			take("pantry","flour")
			use_up("board","Dust the board","pour")
			take("pantry","honey")
			use_up("board","Mix in honey","stir")
			use_at("board","Bake biscuits","cook",5.3)
			take("board","cookies",true)
			deliver("tray","Set out biscuits")
		"cake":
			start("Split a birthday cake")
			bring("fridge","cake","board","Set down cake","prepare")
			use_at("board","Cut the cake","cut")
			for i in 2:
				take("board","slice",true)
				deliver("bedside" if i else "tray","Serve a slice")
		"laundry":
			start(words("Hang the washing","Fresh laundry"))
			bring("hamper","shirt","washer","Load shirt","prepare").op="consume"
			use_at("washer","Shut washer","prepare")
			use_at("washer","Run washer","wash",5.3)
			use_at("washer","Open washer","open")
			take("washer","wet shirt",true)
			deliver("line","Hang on line",0,0,"tie")
		"iron":
			start("Iron a shirt")
			bring("linen","shirt","iron","Spread shirt","spread")
			use_at("iron","Heat iron","turn knob",2.4,true)
			use_at("iron","Press both sides","spread")
			use_at("iron","Fold shirt","fold")
			take("iron","folded shirt",true)
			deliver("wardrobe","Put shirt away",0,0,"sort")
		"bed":
			start("Make the bed")
			bring("linen","quilt","bed","Spread the quilt","spread")
			use_at("bed","Tuck the sides","fold")
			bring("wardrobe","pillow","bed","Fluff pillow","prepare").offset=Vector3(.76,.07,-.33)
		"windows":
			start("Beat the rain")
			for room in home.perm(home.rooms.keys()).slice(0,3):
				use_at(room+" window","Close "+room+" window","in time")
		"rubbish":
			start("Take out rubbish")
			use_at("waste","Tie bag","tie")
			take("waste","rubbish",true)
			use_up("recycling","Bin the rubbish","sort")
			use_at("recycling","Latch lid","prepare")
		"lamp":
			start("Change a bulb")
			use_at("Lounge light","Switch off first","lever")
			take("tools","bulb")
			use_up("lamp","Screw in bulb","tool on obstacle")
			use_at("Lounge light","Switch back on","light")
		"spill":
			start("Mop the spill")
			take(bath,"sponge")
			tool("basin","Wet sponge","wash")
			tool("spill","Wipe up juice","sweep")
			tool("basin","Rinse out","wash")
			deliver("linen","Put away sponge",0,0,"put down")
		"shoes":
			start("Pair the shoes")
			for i in 2:
				take("bench" if i else "sofa","shoe")
				deliver("shoe rack","Pair shoes",.113*(2*i-1),0,"sort")
		"plants":
			start(words("Water dry plants","Thirsty plants"))
			take("tools","can")
			tool("tap","Fill watering can","turn knob")
			var pots = home.perm(["fern","palm","cactus"]+(["Sunroom plant"] if home.rooms.has("Sunroom") else []))
			tool(pots[0],"Water "+pots[0],"pour")
			tool(pots[1],"Water "+pots[1],"pour")
			deliver("basin","Return watering can",0,0,"put down")
		"books":
			start("Sort the books")
			for i in 2:
				take("post" if i==0 else "desk",["blue book","red book"][i])
				deliver(shelf,"Shelve by colour",-.26+.16*i,0,"sort")
		"repair":
			start("Fix a loose hinge")
			take("tools","driver")
			tool("wardrobe","Tighten top hinge","tool on obstacle")
			tool("wardrobe","Tighten base hinge","tool on obstacle")
			deliver("tools","Stow driver",0,0,"put down")
		"glasses":
			start("Grandpa's glasses")
			bring(lost,"specs","Grandpa","Hand to Grandpa","helped").op="consume"
		"mail":
			start("Fetch the post")
			bring("post","mail",study,"Deliver the letters","sort")
		"parcel":
			start("Answer the door")
			use_at("doorstep","Answer the knock","open")
			take("doorstep","parcel")
			deliver("console","Leave parcel",.3,0,"put down")
		"wake":
			start("Wake Pip gently")
			use_at("bedside","Stop alarm","turn knob")
			use_at("Pip","Call Pip","talk")
			use_at("Nursery light","Light on","light")
		"school":
			start("Pack school things")
			bring(shelf,"reader","bag","Pack reader","prepare").offset.z=-.26
			bring("drawer","pencils","bag","Add pencils","sort").offset.x=.3
		"radio":
			start("Tune the radio")
			bring(study,"radio","console","Plug in radio","prepare").offset.x=-.32
			use_at("console","Tune the dial","turn knob")
		"flowers":
			start("Fresh flowers")
			take("sideboard","vase")
			tool("tap","Fill vase","turn knob")
			deliver("table","Set centrepiece",0,-.86,"put down")
			take("potting table" if home.rooms.has("Sunroom") else "post","flowers")
			use_up("table","Arrange flowers","prepare")
		"reading":
			start("Read to Pip")
			take(shelf,"story")
			tool("Pip","Read aloud","talk")
			deliver("desk","Leave storybook",-.25,0,"put down")
		"snack":
			start("Grandpa's snack")
			take("pantry","apple")
			tool("tap","Rinse apple","wash")
			tool("board","Slice for Grandpa","cut")
			use_up("Grandpa","Offer fruit","serve")
		"cat","dog":
			start("Feed the "+id)
			var cat = id=="cat"
			take("fridge" if cat else "pantry","fish" if cat else "kibble")
			put(id+" bowl","Feed only the "+id,"serve",-1,"place" if cat else "consume")
			use_at(id+" bowl","Call "+("Fig" if cat else "Milo"),"command")
		"water":
			start("Refill pet bowls")
			take("cupboard","jug")
			tool("tap","Fill jug","turn knob")
			tool("dog bowl","Pour for Milo","pour")
			tool("cat bowl","Pour for Fig","pour")
			deliver("tap","Return jug",0,0,"put down")
		"ball":
			start("Find the puppy's ball")
			take(lost,"ball")
			deliver("dog bowl","Roll ball to Milo",0,0,"roll a ball")
		"bear":
			start("Bring back Teddy")
			bring(lost,"bear","bed","Sit Teddy up","put down").offset=Vector3(-.65,.03,-.37)
		"car":
			start("Tidy the toys")
			bring("bench","car","toy box","Put away car","sort").offset.x=-.18
			bring("sofa","ball","toy box","Stow the ball","sort").offset.x=.19
		"pillow":
			start("A softer sofa")
			for i in 2:
				take("wardrobe","cushion")
				deliver("sofa","Arrange cushions",.71*(2*i-1),-.27,"put down")
		"snaps":
			start("Sort postcards")
			for i in 2:
				take("post","card")
				deliver("desk" if i==0 else "hall stand","Deliver a card",.17,0,"sort")

func build(g):
	home=g
	r=g.r
	alt=r.randi()%2==1
	meal=home.pick(MEALS+["omelette","omelette","omelette"])
	drink=home.pick(DRINKS+["coffee"])
	start("The family note")
	use_at("fridge",words("Read the list","Check the fridge"),"prepare")
	recipe()
	beverage()
	var count=clampi(6+roundi(2.35*Yard.hard)+r.randi_range(0,1),6,9)
	selected=[home.pick(TABLE),home.pick(PETS)]+home.perm(HOME).slice(0,count-5)+[home.pick(FAMILY)]
	selected=home.perm(selected)
	ask=r.randi_range(4,count)
	for id in selected:chore(id)
	extra_title=jobs[ask].title
	jobs[ask].title="One more thing..."
	jobs[ask].steps.push_front({"site":"Gran","verb":"Hear Gran out","op":"use","did":"talk","item":-1,"wait":0.0,"hot":false,"offset":Vector3.ZERO})
	start("Sign off")
	use_at("fridge","Sign the list","in time")
	home=null

