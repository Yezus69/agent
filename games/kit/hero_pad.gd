extends RefCounted
## What somebody wants a body to do right now: the player's gamepad, or a rival that thinks for itself.
##
## Every body made with kit/hero.gd has one: hero.pad. For the player it reads Godot's Input by itself.
## For a rival, Hero.new("swordsman", {"rival": true}), your own code presses it, once per physics step or less often:
##     rival.pad.go(to_player, 0.8)      # walk that way over the ground, 0 to 1 as far as a stick can be pushed
##     rival.pad.tap("b")                # press a button once
##     rival.pad.hold("zl", true)        # keep it down until hold("zl", false)
##     rival.pad.aim = player.global_position + Vector3(0, 1.2, 0)   # what it looks, strikes and shoots at; null for straight on
## Anybody can also take the player's body over for a film scene: hero.pad.human = false, and back with true.

const BUTTONS := ["a", "b", "x", "y", "l", "r", "zl", "zr", "select", "d_up", "d_down", "d_left", "d_right"]
var human := true
var stick := Vector2.ZERO  ## x to the right, y toward oneself
var look := Vector2.ZERO  ## x to the right, y down
var way := Vector3.ZERO  ## a direction in the world in place of the stick
var aim = null  ## a point in the world, or null
var uses := BUTTONS  ## the buttons worth asking for
var held := {}
var before := {}
var _keep := {}
var _taps := []


## Once per physics step, by the body it belongs to.
func read() -> void:
	before = held
	if human:
		stick = Input.get_vector("left", "right", "forward", "back")
		look = Input.get_vector("look_left", "look_right", "look_up", "look_down")
		held = {}
		for b in uses:
			if Input.is_action_pressed(b):
				held[b] = true
		return
	held = _keep.duplicate()
	for b in _taps:
		held[b] = true
	_taps.clear()


func go(direction: Vector3, push := 1.0) -> void:
	way = Vector3(direction.x, 0, direction.z).normalized() * push
	stick = Vector2.ZERO


func tap(button: String) -> void:
	_taps.append(button)


func hold(button: String, on := true) -> void:
	if on:
		_keep[button] = true
	else:
		_keep.erase(button)


## Everything let go.
func rest() -> void:
	way = Vector3.ZERO
	stick = Vector2.ZERO
	look = Vector2.ZERO
	_keep.clear()
	_taps.clear()


func down(button: String) -> bool:
	return held.has(button)


func pressed(button: String) -> bool:
	return held.has(button) and not before.has(button)


func released(button: String) -> bool:
	return before.has(button) and not held.has(button)
