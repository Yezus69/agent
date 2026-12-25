extends CharacterBody3D

var number: int
var nick: String
var gliding := true
var low := false
var hidden_in_grass := false
var hp := 100.0
var armor := 0.0
var dressings := 0
var healing := 0.0
var hand := 0
var spare := 0
var ammo := 0
var spare_ammo := 0
var ready_at := 0.0
var kills := 0
var steps := 0.0
var reported := -10.0
var focus := -1
var memory := Vector3.ZERO
var search_until := 0.0
var skill := 0.5
var daring := 0.5
var dest := Vector3.ZERO
var route := PackedVector3Array()
var leg := 0
var target_loot: Node3D
var rest := 0.0
var reconsider := 0.0
var wind := 0.0
var aim := Vector3.ZERO
var face := 0.0
var last_seen := -10.0
var action := ""
var act_until := 0.0
var model: Node3D
var wing: Node3D
var weapon: Node3D
var equipped := -1
var at_death := 0.0

func exchange():
	var w := spare
	var a := spare_ammo
	spare = hand
	spare_ammo = ammo
	hand = w
	ammo = a

func act(move: String, until: float):
	action = move
	act_until = until

func eye() -> Vector3:
	return position + Vector3.UP * (0.95 if low else 1.34)

