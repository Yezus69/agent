extends Node
const RATE = 16000
const SOUNDS = {
	"whistle":[[0.,780.,.19,540.,.44],[.14,1140.,.31,53.,.34]],
	"order":[[0.,650.,.12,155.,.42],[.07,864.,.14,80.,.38]],
	"dash":[[0.,245.,.097,-180.,.23]],
	"alarm":[[0.,240.,.16,125.,.46],[.14,300.,.23,-222.,.4]],
	"wind":[[0.,124.,.35,122.,.38],[.22,92.,.28,98.,.3]],
	"hit":[[0.,132.,.12,-70.,.6],[0.,630.,.064,-455.,.26]],
	"crash":[[0.,104.,.31,-72.,.66],[.025,144.,.13,-92.,.32]],
	"complete":[[0.,587.,.32,0.,.29],[.09,740.,.32,0.,.3],[.18,880.,.46,0.,.28],[.27,1174.,.64,0.,.2]],
	"hurt":[[0.,385.,.14,-297.,.45],[.12,268.,.33,-194.,.37]],
	"sunset":[[0.,587.,.58,0.,.26],[.33,440.,.68,0.,.28],[.65,392.,1.,0.,.31]],
	"won":[[0.,294.,2.9,0.,.27],[.18,440.,2.6,0.,.22],[.37,587.,2.43,0.,.21],[.56,740.,2.18,0.,.2],[.79,1174.,1.95,0.,.26]]
}
static var bank:={}
var players:=[]
var index:=0

func _ready():
	for i in 7:
		var a:=AudioStreamPlayer.new()
		add_child(a)
		a.volume_db=-8
		players.append(a)
	if not bank:
		for key in SOUNDS: bank[key]=make(SOUNDS[key])

func make(chord:Array) -> AudioStreamWAV:
	var count:=0
	for note in chord: count=maxi(count,ceili((note[0]+note[2])*RATE))
	var samples:=PackedFloat32Array()
	samples.resize(count)
	for note in chord:
		var start:=roundi(note[0]*RATE)
		var frames:=floori(note[2]*RATE)
		var freq:float=note[1]
		var gliss:float=note[3]
		var volume:float=note[4]
		for i in frames:
			var t:=float(i)/RATE
			var u:=float(i)/frames
			var angle:=TAU*t*(freq+gliss*u*.5)
			var amp:=minf(1,t*190.)*pow(1-u,1.7)
			var bell:=sin(angle)+.31*sin(angle*2.012)+.14*sin(angle*3.75)
			samples[start+i]+=amp*volume*bell
	var bytes:=PackedByteArray()
	bytes.resize(count*2)
	for i in count: bytes.encode_s16(2*i,roundi(clampf(samples[i],-1.,1.)*32000.))
	var sound:=AudioStreamWAV.new()
	sound.mix_rate=RATE
	sound.format=AudioStreamWAV.FORMAT_16_BITS
	sound.data=bytes
	return sound

func play(key):
	var a:AudioStreamPlayer=players[index]
	index=(index+1)%players.size()
	a.stream=bank[key]
	a.play()

