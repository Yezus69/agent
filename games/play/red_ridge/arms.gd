extends Node3D

const Make = preload("res://kit/items_make.gd")
const X = Vector3.RIGHT
const Y = Vector3.UP
const F = Vector3.FORWARD
const DARK = "212731"
const METAL = "49505b"
const ORANGE = "ff5924"
const BONE = "cfcdc0"
var part
var guns := []
var blast
var stride := 0.0

func _ready():
	scale = Vector3.ONE*0.32
	for i in 3:
		part = Make.new()
		body(i)
		glove()
		var n = part.node()
		add_child(n)
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		guns.append(n)
	part = Make.new()
	for i in 6:
		var end := (Y*0.08).rotated(F,i*PI/3)+F*0.15
		pipe("ffb333",Vector3.ZERO,end,0.04,"glow",0.001)
	pipe("fffdd1",Vector3.ZERO,F*0.34,0.052,"glow",0.001)
	blast = part.node()
	add_child(blast)
	blast.position = F*0.5
	blast.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF

func update(g,dt):
	stride += dt*g.moving*2.65
	var bounce:float = minf(1,g.moving*0.25)*(1.0-g.ads)
	var hand := Vector3(0.198,-0.201,-0.402)
	hand += Vector3(sin(stride)*0.012,absf(cos(stride))*0.018,0.0)*bounce
	hand = hand.lerp(Vector3(0.0,-0.114,-0.35),g.ads)
	var loading := sin(PI*clampf(g.reload/g.LOAD[g.weapon],0.0,1.0))
	var melee := sin(PI*clampf(g.butt/0.48,0.0,1.0))
	hand += Vector3(-0.17,0.1,-0.35)*melee
	position = (hand+Vector3(-0.055*loading,-0.118*loading,0.07*loading+g.kick*1.5))*0.32
	rotation = Vector3(0.053*(1-g.ads)+g.kick*1.18+loading*0.27,0.132*(1-g.ads)-0.35*loading+1.2*melee,-0.037*(1-g.ads)-loading*0.9)
	for i in 3: guns[i].visible = i==g.weapon
	blast.visible = g.flash>0 and g.reload<=0

func block(color:String,p:Vector3,size:Vector3,kind:="metal",edge:=0.005):
	part.color = Color(color)
	part.box(kind,p,size,edge)

func pipe(color:String,a:Vector3,b:Vector3,r:float,kind:="metal",tip:=-1.0):
	part.color = Color(color)
	part.tube(kind,a,b,r,12,tip)

func body(i):
	var coat:String = [BONE,"ba4c28","d59318"][i]
	var width := 0.108 if i!=2 else 0.15
	block(DARK,-F*0.19-Y*0.028,Vector3(width*0.78,0.096,0.26))
	block(METAL,Vector3.ZERO,Vector3(width,0.115,0.365))
	block(coat,Vector3(0,0.003,-0.027),Vector3(width+0.003,0.082,0.25),"paint",0.012)
	block(DARK,Vector3(0,0.054,-0.02),Vector3(0.063,0.023,0.36))
	for j in 19: block(METAL,Vector3(0,0.068,-0.19+j*0.018),Vector3(0.056,0.007,0.011),"metal",0.001)
	for s in [-1,1]:
		var side:Vector3 = X*s*(width*0.5+0.003)
		block(DARK,side-F*0.11,Vector3(0.009,0.039,0.137))
		block(ORANGE,side*1.095-F*0.105,Vector3(0.004,0.017,0.062),"paint",0.001)
		for j in 3: pipe(METAL,side*0.96+F*(0.01+j*0.05),side*1.06+F*(0.01+j*0.05),0.008)
		block(METAL,side*0.77-F*0.163+Y*0.017,Vector3(0.025,0.071,0.035))
		block("48f4ef",side*0.77-F*0.182+Y*0.027,Vector3(0.012,0.027,0.003),"glow",0.001)
	block(DARK,F*0.23,Vector3(0.086,0.093,0.212))
	for j in 8:
		block(METAL,F*(0.163+0.021*j),Vector3(0.092,0.097,0.012))
	pipe(DARK,F*0.32,F*0.513,0.026 if i!=2 else 0.081)
	for j in 3: pipe(METAL,F*(0.44+j*0.027),F*(0.467+j*0.027),0.036 if i!=2 else 0.088)
	if i==1:
		pipe(METAL,F*0.295-Y*0.05,F*0.49-Y*0.05,0.023)
	if i==2:
		pipe(coat,F*0.05-Y*0.06,F*0.35-Y*0.06,0.137)
		for j in 3: pipe(DARK,F*(0.05+0.12*j)-Y*0.06,F*(0.08+0.12*j)-Y*0.06,0.144)
	block(DARK,Vector3(0,0.077,0.062),Vector3(0.096,0.018,0.08))
	for s in [-1,1]:
		block(DARK,Vector3(0.041*s,0.111,0.067),Vector3(0.015,0.07,0.062))
		block(coat,Vector3(0.041*s,0.12,0.1),Vector3(0.01,0.045,0.005),"paint",0.002)
		block("54ffe1",Vector3(0.038*s,0.092,0.102),Vector3(0.01,0.006,0.006),"glow",0.001)
	block(METAL,Vector3(0,0.149,0.067),Vector3(0.093,0.015,0.063))
	pipe(DARK,Vector3(-0.04,0.09,0.054),Vector3(-0.064,0.09,0.054),0.018)

func glove():
	var wrist := Vector3(-0.089,-0.098,-0.17)
	var elbow := Vector3(-0.43,-0.33,0.225)
	var d := elbow-wrist
	pipe("45525c",elbow,wrist,0.112,"cloth",0.073)
	pipe("242e3b",wrist+d*0.29,wrist,0.085,"cloth")
	pipe(ORANGE,wrist+d*0.235,wrist+d*0.18,0.086,"cloth")
	pipe("111721",wrist+d*0.07,wrist-d*0.035,0.078,"cloth")
	block("191f28",wrist+Vector3(0.022,0.046,-0.027),Vector3(0.094,0.11,0.134),"cloth",0.024)
	for j in 4:
		var base := Vector3(-0.068,-0.021,-0.164-0.029*j)
		pipe("25262a",base,base+Y*0.043,0.016,"cloth")
		pipe("2c3039",base+Y*0.043,base+Y*0.059+X*0.038,0.016,"cloth")
	pipe("292e32",wrist+Y*0.065,wrist+Vector3(0.012,0.091,0.068),0.024,"cloth")

