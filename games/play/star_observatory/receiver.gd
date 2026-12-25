extends Node3D
var channel

func take(_who, item: Node3D) -> bool:
	if channel.fitted or item != channel.cell:
		return false
	channel.game.install(channel)
	return true
