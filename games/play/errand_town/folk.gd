extends "res://play/errand_town/walker.gd"
## A person of the town: stands at work by day, goes home at seven, answers through the door at night.

var game
var who := ""
var trade := ""
var woman := false
var post := Vector3.ZERO
var post_yaw := 0.0
var post_name := ""  # the street or square where he works
var home  # the door
var gives := ""
var needs := ""
var job
var before  # who has what this one needs
var asked := false
var done := false
var inside := false
var going := false
var keeps := false  # stays at work all night
var words := []  # what a bystander tells
var reach := 2.1
var mark: Node3D
var work := "idle"
var leave := 19.0


func hint() -> String:
	return "Talk to " + who


func use(_by = null) -> bool:
	look_to(_by.global_position)
	game.talk_to(self)
	return true


func stand() -> Vector3:
	return global_position


func where() -> Node3D:
	return home if inside and home else self


func _ready() -> void:
	set_process(seen)


func _physics_process(d: float) -> void:
	if inside:
		return
	var h: Node3D = game.hero
	if not seen and not going and (game.hour < leave or keeps) and absf(h.global_position.x - post.x) > 8.0:
		face = post_yaw
		rotation.y = post_yaw
		return
	if going:
		if not walk(d):
			inside = true
			visible = false
			solid.disabled = true
			remove_from_group("use")
		clip = "walk"
		clip_speed = pace / 1.1
	elif game.hour >= leave and not keeps and home:
		going = true
		way = town.route(global_position, home.spot) + [home.global_position + home.out * 0.4]
		pace = 1.7
	else:
		if gap(h) < 4.5:
			look_to(h.global_position)
			clip = "wave" if trade != "" and not asked and not done else "idle"
		else:
			face = post_yaw
			clip = work
		clip_speed = 1.0
		walk(d)
	show_clip()


func _process(_d: float) -> void:
	if mark:
		mark.visible = game.marks(self)
		mark.position.y = 2.15 + 0.06 * sin(Time.get_ticks_msec() * 0.004)
