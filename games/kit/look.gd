extends Node3D
## LIGHT, WEATHER AND STYLES: one call dresses a whole game, small calls add lamps and effects. Looks only: nothing here ever decides
## anything, nothing here costs anything when nobody watches, and the picture never changes how a game goes.
##
##   const Look := preload("res://kit/look.gd")
##   func build(r):
##       ...
##       Look.dress(self, r, {"where": "outdoors"})                                    # light, weather and style by chance
##       Look.dress(self, r, {"where": "outdoors", "light": ["night", "storm"], "style": "cel"})    # one of these, this one
##       Look.dress(self, r, {"where": "room", "light": "torches"})                    # inside: add lamps and windows yourself
##       var t := Look.lamp("torch", self, Vector3(3, 1.6, -7))                        # t.on = false puts it out
##   func hit_it():
##       Look.burst("hit", foe.global_position + Vector3.UP); Look.blink(foe); Look.shake(0.15)
##
## Look.dress(game, r, how) belongs into build(), once, before or after the place is laid out. It takes exactly one roll from r.
##   where    "outdoors" (sky, sun, fog, weather); "room" (closed places: soft light from all sides, no sun unless a wall is open);
##            "both": outdoors with houses in it: also give "rooms": [AABB, ...], or call Look.room_at(AABB) after dress, for every inside:
##            no rain, no snow, no wet floor and the light of a room in there
##   light    outdoors: dawn morning noon afternoon sunset dusk night overcast storm fog winter polar desert ember poison alien candy,
##            and by name only: space deep (under water). room: daylight evening torches candles moonlit crystals neon bright alarm gloom furnace ice
##   weather  clear rain drizzle thunder snow white (snow on everything, none falling) leaves petals dust sand embers ash fireflies spores mist
##            bubbles motes (dust in the light). Left out: one that suits the light. Wet ground and snow come by themselves on every library surface.
##   style    real painted cel clay dark console (early 3D console) blocky (early 32 bit) lowpoly nightvision robot (camera) film; left out: any, the last three seldom.
##            Every material of the library and every StandardMaterial3D is redrawn in it, also of things that come later.
##   Fine tuning, all 1 when left out: "fill" soft light, "sun", "self" light that goes with the player, "fog", "shafts" beams in the air, "thick" weather.
##   "side": where the sun stands (degrees, else by chance), "size": metres of sharp shadows (70), "sky": "drawn" or "photo".
## Afterwards: Look.here.style, .light, .weather say what it became; they are the same with and without pictures.
##
## Look.lamp(kind, parent, at, how) torch candle candles lantern street fire (camp fire) hearth (flames only) ceiling (at: the ceiling) standing tube
##   crystal screen glow (light only). how: color, power, reach, model, size. It has on (true or false) and power. As many as you like: the nearest 3 throw shadows.
## Look.window(parent, transform, size, how) a window in a closed wall with daylight falling in; its -z looks into the room. how: color, power, falls (degrees)
## Look.burst(kind, at, how) dust splash sparks hit smoke explosion magic shine (something was taken) heal poof (something is gone) chips (wood breaks) goo confetti.
##   how: size, color, more
## Look.slash(body, how) the trail of a blade, Look.ring(node, color, radius) a glowing ring under a wanted thing, Look.beacon(node, color) a pillar of light over it
## Look.number(at, text, color)  Look.blink(node, color)  Look.light_up(at, color, power)  Look.flash(color)  Look.edge(color) red edge when hurt  Look.shake(strength)
## Everything but flash and edge also works in a game that was never dressed.
## Look.again(node) after you gave a thing another material while the game runs. Changes of albedo_color and emission are followed by themselves.
## Your own shader gets the weather if it has "uniform float wet" or "uniform float snow".
## The first time a machine ever sees a style it builds its shaders, which takes 5 to 15 seconds once; after that they lie on its disk.
## The camera of nightvision and robot bends the edges of the picture by up to 10 dots, which the true camera data do not know.
## Materials of the library are shared: never change them, take a duplicate(). Do not use depth of field (it eats luck that belongs to the game).

const SKY := preload("res://kit/look_sky.gdshader")
const SCREEN := preload("res://kit/look_screen.gdshader")
const INK := preload("res://kit/look_ink.gdshader")
const AIR := preload("res://kit/look_weather.gdshader")
const BURST := preload("res://kit/look_burst.gdshader")
const GLOW := preload("res://kit/look_glow.gdshader")

# sky: top, horizon, below. sun: height in degrees, colour, strength. clouds: share, lit, dark side. fog: colour, metres one sees.
# tone: tint of dark parts, of bright parts, colourfulness, contrast. fill: soft light from everywhere. self: light that goes with the player.
const OUTDOORS := {
	"dawn": {"sky": ["#40609e", "#ffb48c", "#6a5a58"], "sun": [9, "#ffd0a6", 2.0], "clouds": [0.45, "#ffd2b4", "#8c7fa0"], "fog": ["#e4c4b4", 150], "tone": ["#76708c", "#8a8074", 1.05, 1.0], "fill": 0.95, "self": 0.35, "weather": ["clear", "clear", "mist"], "photo": "sunrise"},
	"morning": {"sky": ["#2f73cf", "#c4dcee", "#6e7466"], "sun": [30, "#ffe8c8", 2.3], "clouds": [0.4, "#ffffff", "#93a9c8"], "fog": ["#c0d6e8", 260], "tone": ["#787c8a", "#848078", 1.05, 1.02], "fill": 1.0, "self": 0.0, "weather": ["clear", "clear", "leaves", "mist"], "photo": "morning"},
	"noon": {"sky": ["#1d5fc4", "#a9cdeb", "#77786c"], "sun": [60, "#fff6e4", 2.5], "clouds": [0.38, "#ffffff", "#9ab0cc"], "fog": ["#b4d0e8", 320], "tone": ["#7a7e88", "#82807c", 1.08, 1.03], "fill": 1.0, "self": 0.0, "weather": ["clear"], "photo": "midday"},
	"afternoon": {"sky": ["#2a68bf", "#d4d8d4", "#7a705e"], "sun": [36, "#ffdba8", 2.4], "clouds": [0.42, "#fff6e6", "#9aa2b8"], "fog": ["#d6d2c0", 240], "tone": ["#767a8a", "#88806f", 1.06, 1.03], "fill": 0.95, "self": 0.0, "weather": ["clear", "clear", "leaves"], "photo": "afternoon"},
	"sunset": {"sky": ["#34508e", "#ff9a52", "#5c4640"], "sun": [7, "#ffc08c", 2.4], "clouds": [0.5, "#ffb27a", "#74587e"], "fog": ["#e8b490", 170], "tone": ["#706a90", "#90806c", 1.1, 1.03], "fill": 0.9, "self": 0.4, "weather": ["clear", "clear", "dust"], "photo": "sunset"},
	"dusk": {"sky": ["#1c2450", "#b06a78", "#33303c"], "sun": [14, "#b48cc0", 0.9], "clouds": [0.45, "#d08a98", "#3a3560"], "fog": ["#80607e", 120], "tone": ["#6c6e98", "#887c80", 1.0, 1.0], "fill": 1.15, "self": 0.6, "stars": 0.4, "weather": ["clear", "fireflies", "mist"], "photo": "dusk"},
	"night": {"sky": ["#081230", "#2c4470", "#141a28"], "sun": [42, "#9db8f2", 1.05], "moon": 1.0, "clouds": [0.3, "#5a74a4", "#101830"], "fog": ["#223458", 110], "tone": ["#66729c", "#7c8290", 0.95, 1.0], "fill": 1.5, "self": 0.8, "stars": 1.0, "nebula": 0.5, "weather": ["clear", "clear", "fireflies", "mist"], "photo": ""},
	"overcast": {"sky": ["#8f9aa6", "#c2c8cc", "#66665f"], "sun": [55, "#e8ecf0", 0.9], "clouds": [1.0, "#d8dde2", "#8e98a4"], "fog": ["#b4bcc2", 140], "tone": ["#7a7f86", "#80807e", 0.92, 1.03], "fill": 1.05, "self": 0.15, "soft": true, "weather": ["clear", "rain", "drizzle", "leaves"], "photo": "overcast"},
	"storm": {"sky": ["#3a4250", "#727c86", "#383a3c"], "sun": [48, "#b8c4d4", 0.75], "clouds": [1.0, "#7c8794", "#2c3340"], "fog": ["#69737e", 80], "tone": ["#6e7a8c", "#7e8284", 0.88, 1.05], "fill": 1.3, "self": 0.4, "soft": true, "weather": ["thunder", "thunder", "rain"], "photo": "storm"},
	"fog": {"sky": ["#aab4ba", "#ccd2d4", "#9a9e9c"], "sun": [32, "#fff0dc", 0.9], "clouds": [0.8, "#dfe4e6", "#b4bcc2"], "fog": ["#c0c8cc", 38], "tone": ["#787e86", "#82807c", 0.92, 1.02], "fill": 0.9, "self": 0.2, "soft": true, "weather": ["mist"], "photo": "fog"},
	"winter": {"sky": ["#6a90bc", "#dce6ec", "#b8c4cc"], "sun": [22, "#ffeeda", 1.6], "clouds": [0.55, "#ffffff", "#a8b8cc"], "fog": ["#d4e0e8", 120], "tone": ["#74809a", "#82807c", 0.95, 1.0], "fill": 0.8, "self": 0.0, "weather": ["snow", "snow", "white"], "photo": "overcast"},
	"polar": {"sky": ["#06142c", "#1f5060", "#8094a4"], "sun": [35, "#a8c4f0", 1.0], "moon": 1.0, "clouds": [0.12, "#48708c", "#0e1c30"], "fog": ["#2c4c64", 140], "tone": ["#6a7a98", "#7a8488", 1.0, 1.0], "fill": 1.4, "self": 0.7, "stars": 1.0, "nebula": 0.6, "lights": 0.9, "weather": ["white", "snow"], "photo": ""},
	"desert": {"sky": ["#3b78b8", "#ecd6a8", "#b08c5c"], "sun": [48, "#fff0cc", 2.6], "clouds": [0.12, "#fff6e4", "#c8b49a"], "fog": ["#e4cc9c", 170], "tone": ["#7e7480", "#88806e", 1.02, 1.03], "fill": 0.85, "self": 0.0, "weather": ["clear", "dust", "sand"], "photo": "clear midday"},
	"ember": {"sky": ["#24141c", "#b8603c", "#30201c"], "sun": [24, "#ffa878", 1.7], "clouds": [0.75, "#c87850", "#2a1a22"], "fog": ["#80503c", 85], "tone": ["#7a6470", "#908070", 1.05, 1.05], "fill": 1.3, "self": 0.5, "weather": ["embers", "ash"], "photo": ""},
	"poison": {"sky": ["#2a4430", "#a4b46c", "#343c28"], "sun": [38, "#dce88c", 1.3], "clouds": [0.7, "#bcc868", "#38482a"], "fog": ["#7c8c5c", 75], "tone": ["#6c7a68", "#848870", 1.0, 1.03], "fill": 1.1, "self": 0.4, "weather": ["spores", "mist"], "photo": ""},
	"alien": {"sky": ["#2a1450", "#38a8a0", "#2c2048"], "sun": [34, "#d8c8ff", 1.8], "clouds": [0.35, "#8ce0d4", "#4a2c78"], "fog": ["#4a8c98", 130], "tone": ["#786c98", "#7c8884", 1.1, 1.02], "fill": 1.1, "self": 0.4, "stars": 0.7, "planet": 0.24, "weather": ["spores", "clear"], "photo": ""},
	"space": {"sky": ["#010208", "#05060e", "#020206"], "sun": [40, "#fff8ee", 2.6], "clouds": [0.0, "#ffffff", "#000000"], "fog": ["#000000", 0], "tone": ["#727a90", "#80807e", 1.0, 1.0], "fill": 5.0, "self": 0.6, "stars": 1.4, "nebula": 1.0, "planet": 0.34, "weather": ["clear"], "photo": ""},
	"deep": {"sky": ["#2c9cc0", "#0c4a70", "#062438"], "sun": [70, "#a8f0ff", 1.5], "clouds": [0.0, "#ffffff", "#000000"], "fog": ["#0f5a80", 45], "tone": ["#64809a", "#748a8c", 1.05, 1.0], "fill": 1.2, "self": 0.6, "sun_size": 0.12, "weather": ["bubbles"], "photo": ""},
	"candy": {"sky": ["#7cc4f0", "#ffd8e4", "#e8c8dc"], "sun": [44, "#fff2e4", 2.0], "clouds": [0.5, "#ffffff", "#e0b8dc"], "fog": ["#f4d8e8", 200], "tone": ["#847c94", "#847c80", 1.12, 0.98], "fill": 1.0, "self": 0.0, "weather": ["clear", "petals"], "photo": ""},
}
# rooms: soft light from above, from the sides, from below; what the sky outside a window looks like; the colour lamps have here
const ROOMS := {
	"daylight": {"room": ["#c4ccd8", "#a8a49c", "#8c7c68"], "outside": "morning", "fog": ["#d8d4c8", 0.012], "tone": ["#7a7c88", "#848078", 1.03, 1.02], "fill": 0.5, "self": 0.15, "key": 0.25, "lamp": "#ffdcae"},
	"evening": {"room": ["#a88468", "#94705c", "#6c5044"], "outside": "dusk", "fog": ["#c89c78", 0.008], "tone": ["#76708a", "#8a8070", 1.05, 1.02], "fill": 0.5, "self": 0.25, "key": 0.12, "lamp": "#ffc27a"},
	"torches": {"room": ["#5a6488", "#5c5866", "#6a5444"], "outside": "night", "fog": ["#8c7460", 0.02], "tone": ["#6e74a0", "#8c8070", 1.05, 1.03], "fill": 0.66, "self": 0.45, "key": 0.10, "lamp": "#ff9a48"},
	"candles": {"room": ["#7c6460", "#76584c", "#6a4838"], "outside": "night", "fog": ["#a07850", 0.012], "tone": ["#746c8c", "#8e806c", 1.04, 1.02], "fill": 0.55, "self": 0.4, "key": 0.08, "lamp": "#ffb060"},
	"moonlit": {"room": ["#5c74a8", "#4a5c88", "#343c54"], "outside": "night", "fog": ["#6c84b0", 0.02], "tone": ["#6a78a4", "#7c8490", 0.95, 1.02], "fill": 0.62, "self": 0.5, "key": 0.16, "lamp": "#a4c0ff"},
	"crystals": {"room": ["#4c5ca0", "#5c509c", "#386c80"], "outside": "night", "fog": ["#6c80c8", 0.02], "tone": ["#6c70a4", "#7c8894", 1.1, 1.02], "fill": 0.55, "self": 0.45, "key": 0.10, "lamp": "#66d8ff"},
	"neon": {"room": ["#5c4c94", "#7c4488", "#2c6480"], "outside": "night", "fog": ["#8c58b0", 0.02], "tone": ["#6c6ca0", "#887c94", 1.12, 1.03], "fill": 0.5, "self": 0.45, "key": 0.10, "lamp": "#ff4fc0"},
	"bright": {"room": ["#dce4ea", "#c4ccd2", "#a0a4a4"], "outside": "overcast", "fog": ["#d8e0e4", 0.0], "tone": ["#7c8288", "#80807e", 1.0, 1.03], "fill": 0.62, "self": 0.0, "key": 0.35, "lamp": "#eef6ff"},
	"alarm": {"room": ["#7c4448", "#6c3c44", "#50343c"], "outside": "night", "fog": ["#a04038", 0.02], "tone": ["#7c6c80", "#8c7c78", 1.0, 1.05], "fill": 0.55, "self": 0.5, "key": 0.12, "lamp": "#ff3a2c", "pulse": 0.45},
	"gloom": {"room": ["#5c7074", "#50605c", "#444c3c"], "outside": "fog", "fog": ["#647870", 0.035], "tone": ["#6c7c84", "#80847c", 0.85, 1.03], "fill": 0.6, "self": 0.5, "key": 0.12, "lamp": "#d8e8a0"},
	"furnace": {"room": ["#64403c", "#7c4834", "#a8542c"], "outside": "ember", "fog": ["#b0582c", 0.025], "tone": ["#786a80", "#907e6c", 1.06, 1.04], "fill": 0.6, "self": 0.4, "key": 0.10, "lamp": "#ff7a30"},
	"ice": {"room": ["#a0cce4", "#7cacd0", "#6c98b8"], "outside": "winter", "fog": ["#a8d0e4", 0.02], "tone": ["#6c80a0", "#7c8688", 1.0, 1.0], "fill": 0.6, "self": 0.25, "key": 0.22, "lamp": "#b4ecff"},
}
# air: [form, colour, second colour, speed, size, swing, turn, how many, power], wet, snow, flashes, fog: how much less one sees
const WEATHER := {
	"clear": {},
	"rain": {"air": [[0, "#c8d8ec66", "#c8d8ec4c", Vector3(1.2, -13, 0.6), Vector2(0.011, 0.36), 0.0, 0.0, 2600, 1.0]], "wet": 0.9, "fog": 0.75},
	"drizzle": {"air": [[0, "#c8d8ec50", "#c8d8ec3c", Vector3(0.6, -8, 0.2), Vector2(0.008, 0.18), 0.1, 0.0, 1500, 1.0]], "wet": 0.65, "fog": 0.85},
	"thunder": {"air": [[0, "#c4d4ec70", "#c4d4ec58", Vector3(4.5, -15, 1.5), Vector2(0.012, 0.45), 0.0, 0.0, 3800, 1.0]], "wet": 1.0, "fog": 0.6, "bolts": 1.0},
	"snow": {"air": [[2, "#ffffffe6", "#eaf2ffd0", Vector3(0.5, -1.3, 0.3), Vector2(0.028, 0.028), 0.35, 0.0, 2600, 1.0]], "snow": 0.85, "fog": 0.7},
	"white": {"snow": 0.8},
	"leaves": {"air": [[3, "#c8842cff", "#a8481cff", Vector3(1.1, -0.9, 0.5), Vector2(0.055, 0.085), 0.6, 2.2, 90, 0.85]]},
	"petals": {"air": [[3, "#ffb8d0ff", "#ffe0ecff", Vector3(0.8, -0.7, 0.3), Vector2(0.035, 0.05), 0.6, 2.0, 160, 1.0]]},
	"dust": {"air": [[1, "#ffe8c080", "#ffe8c050", Vector3(0.7, 0.05, 0.3), Vector2(0.018, 0.018), 0.4, 0.0, 700, 1.0]], "fog": 0.85},
	"sand": {"air": [[0, "#e8cc9880", "#d8b87c60", Vector3(9, -0.4, 2), Vector2(0.012, 0.32), 0.1, 0.0, 1800, 0.9], [1, "#e0c08c18", "#e0c08c10", Vector3(5, 0, 1), Vector2(1.4, 0.9), 0.2, 0.0, 60, 0.9]], "fog": 0.35},
	"embers": {"air": [[1, "#ff7a28ff", "#ffb050ff", Vector3(0.4, 0.8, 0.2), Vector2(0.018, 0.018), 0.5, 0.0, 420, 3.0]], "fog": 0.9},
	"ash": {"air": [[2, "#8c8480c0", "#5c5450c0", Vector3(0.4, -0.6, 0.2), Vector2(0.025, 0.02), 0.5, 1.2, 900, 0.8], [1, "#ff7a28ff", "#ffb050ff", Vector3(0.4, 0.7, 0.2), Vector2(0.015, 0.015), 0.5, 0.0, 160, 3.0]], "fog": 0.75},
	"fireflies": {"air": [[4, "#d8ff70ff", "#a0ff80ff", Vector3(0.0, 0.02, 0.0), Vector2(0.06, 0.06), 0.8, 0.0, 130, 2.2]]},
	"spores": {"air": [[1, "#b8ff9cc0", "#8cf0e0c0", Vector3(0.1, 0.12, 0.05), Vector2(0.024, 0.024), 0.5, 0.0, 500, 1.4]]},
	"mist": {"air": [[1, "#dce4e81c", "#dce4e814", Vector3(0.35, 0.0, 0.15), Vector2(2.6, 1.1), 0.3, 0.0, 70, 1.0]], "fog": 0.6},
	"bubbles": {"air": [[1, "#c8f4ff70", "#c8f4ff50", Vector3(0.05, 0.35, 0.0), Vector2(0.02, 0.02), 0.25, 0.0, 500, 1.2]]},
	"motes": {"air": [[1, "#fff0d090", "#fff0d060", Vector3(0.03, -0.02, 0.02), Vector2(0.009, 0.009), 0.25, 0.0, 700, 1.3]], "inside": true},
}
# surface: number in look_surface. texels: how many dots wide the pictures on things are shown, wide: those on ground and walls. screen: settings of look_screen. The rest is said where it is read.
const STYLES := {
	"real": {"surface": 0, "samples": 2, "corners": 1.0, "bounce": true, "bloom": 0.35, "tone": 3, "screen": {"contrast": 1.1, "colors": 1.12, "vignette": 0.12, "grain": 0.012}},
	"painted": {"surface": 1, "texels": 128, "wide": 72, "samples": 1, "corners": 0.8, "bounce": true, "bloom": 0.6, "tone": 2, "screen": {"brush": 4.0, "colors": 1.12, "contrast": 1.16, "vignette": 0.18}},
	"cel": {"surface": 2, "texels": 96, "samples": 2, "corners": 0.0, "bloom": 0.25, "tone": 1, "ink": 0.9, "hard_shadow": true, "flat_sky": true, "screen": {"colors": 1.1, "contrast": 1.1}},
	"clay": {"surface": 3, "texels": 64, "wide": 10, "samples": 2, "corners": 1.4, "bounce": true, "bloom": 0.15, "tone": 2, "flat_sky": true, "screen": {"mini": 1.0, "colors": 1.22, "contrast": 1.14, "vignette": 0.12}},
	"dark": {"surface": 0, "samples": 2, "corners": 2.0, "bounce": true, "bloom": 0.45, "tone": 3, "dim": 0.8, "screen": {"colors": 0.62, "contrast": 1.12, "vignette": 0.4, "grain": 0.05, "shade": "#74808c", "light": "#84807a"}},
	"console": {"surface": 5, "texels": 48, "samples": 0, "corners": 0.0, "bloom": 0.0, "tone": 1, "small": 0.5, "blobs": true, "simple": true, "screen": {"low": Vector2(320, 240), "smear": 1.6, "steps": 31.0, "dither": 0.5, "colors": 1.15, "contrast": 1.08}},
	"blocky": {"surface": 6, "texels": 64, "samples": 0, "corners": 0.0, "bloom": 0.0, "tone": 1, "small": 0.5, "nearest": true, "blobs": true, "simple": true, "screen": {"low": Vector2(320, 240), "hard": 1.0, "steps": 31.0, "dither": 1.6, "colors": 0.95, "contrast": 1.04}},
	"lowpoly": {"surface": 7, "texels": 64, "samples": 2, "corners": 0.7, "bloom": 0.1, "tone": 2, "flat_sky": true, "exposure": 0.85, "screen": {"colors": 1.15, "contrast": 1.12}},
	"nightvision": {"surface": 0, "self": 3.5, "hours": ["night", "dusk", "polar", "storm", "moonlit", "gloom", "candles", "torches"], "samples": 0, "corners": 0.8, "bloom": 0.9, "tone": 2, "lift": 1.7, "screen": {"mono": 0.94, "mono_dark": "#010a04", "mono_light": "#a8ffb0", "gain": 1.2, "contrast": 1.35, "noise": 0.2, "lines": 0.14, "bend": 0.1, "vignette": 0.75}},
	"robot": {"surface": 0, "samples": 0, "corners": 0.8, "bloom": 0.4, "tone": 2, "screen": {"bend": 0.14, "split": 1.0, "noise": 0.09, "lines": 0.1, "colors": 0.72, "light": "#7a8684", "shade": "#788490", "vignette": 0.35, "contrast": 1.05}},
	"film": {"surface": 0, "self": 3.0, "samples": 2, "corners": 1.0, "bloom": 0.5, "tone": 2, "screen": {"mono": 0.95, "mono_dark": "#140c08", "mono_light": "#fff0d4", "film": 1.0, "grain": 0.12, "vignette": 0.55, "contrast": 1.3}},
}

static var here: Node3D  # the look of the game being played
static var blind := DisplayServer.get_name() == "headless"  # nobody sees it: nothing but the choices is made
static var shaders := {}

var style := "real"
var light := "morning"
var weather := "clear"
var where := "outdoors"
var mood := {}
var dress_of := {}  # the entry of STYLES
var q := RandomNumberGenerator.new()  # luck for looks only, so that pictures never change the game
var sun: DirectionalLight3D
var fill: OmniLight3D
var env: Environment
var sky: ShaderMaterial
var screen: ShaderMaterial
var worn := {}  # material -> what it looks like here
var fresh := []  # things not dressed yet
var follow := []  # [material, its new look]: colours changed by the game are carried over
var rooms: Array[AABB] = []
var lamps := []
var airs := []
var bursts := []
var numbers := []
var blinks := []
var blobs := []
var shaking := Vector2.ZERO  # strength, seconds left
var flashing := {}
var clock := 0.0
var bolt := {"next": 4.0, "left": 0.0}
var sun_power := 1.0


## how: where: "outdoors", "room" or "both"; light, weather, style: a name, a list to choose from, or nothing for any.
static func dress(game: Node, r: RandomNumberGenerator, how := {}) -> Node3D:
	if is_instance_valid(here):
		here.free()
	here = new()
	here.name = "Look"
	here._choose(r.randi(), how)
	game.add_child(here)
	if not blind:
		here._make(how)
	return here


func _choose(luck: int, how: Dictionary) -> void:
	q.seed = luck
	where = how.get("where", "outdoors")
	var table: Dictionary = ROOMS if where == "room" else OUTDOORS
	var usual := STYLES.keys().slice(0, -3)
	style = _one_of(how.get("style", ""), usual + usual + usual + STYLES.keys().slice(-3), STYLES)  # the last three are strong stuff: seldom
	var hours: Array = STYLES[style].get("hours", table.keys())
	light = _one_of(how.get("light", ""), table.keys().filter(func(k): return k in hours and k not in ["space", "deep"]), table)
	mood = table[light].duplicate()
	weather = _one_of(how.get("weather", ""), mood.get("weather", ["motes", "clear"]), WEATHER)
	if STYLES.has(Yard.feel.get("style", "")):  # now and then a game is drawn quite otherwise than it was meant to be
		style = Yard.feel.style
	dress_of = STYLES[style]


func _one_of(wish, likely: Array, known: Dictionary) -> String:
	var i := q.randi()  # one roll in every case
	var got: String = wish[i % wish.size()] if wish is Array else wish if wish != "" else likely[i % likely.size()]
	if not known.has(got):
		push_error("Look knows no '%s' here, only: %s" % [got, " ".join(known.keys())])
		return likely[0]
	return got


func _tell(m: ShaderMaterial, all: Dictionary) -> void:
	for k in all:
		m.set_shader_parameter(k, Color(all[k]) if all[k] is String else all[k])


# ---- sky, sun, soft light, fog --------------------------------------------------------------------------------------
func _make(how: Dictionary) -> void:
	var room: bool = where == "room"
	var out: Dictionary = OUTDOORS[mood.outside] if room else mood
	env = Environment.new()
	var world := WorldEnvironment.new()
	world.environment = env
	add_child(world)
	_sky(out, room, how)
	env.ambient_light_source = Environment.AMBIENT_SOURCE_SKY
	env.reflected_light_source = Environment.REFLECTION_SOURCE_SKY
	env.ambient_light_energy = how.get("fill", 1.0) * dress_of.get("lift", 1.0) * (1.35 if room else 0.72 * mood.fill)
	_fog(out, room, how)
	_tone()
	fill = _lamp_light(OmniLight3D.new(), Color(mood.lamp if room else out.sky[1]).lerp(Color.WHITE, 0.6), maxf(mood.self, 0.2 if dress_of.has("self") else 0.0) * dress_of.get("self", 1.0) * how.get("self", 1.0), 7.0)
	fill.omni_attenuation = 0.8
	fill.light_specular = 0.0
	add_child(fill)
	for box in how.get("rooms", []):
		room_at(box)
	_air(how)
	_style()


func _sky(out: Dictionary, room: bool, how: Dictionary) -> void:
	sky = ShaderMaterial.new()
	sky.shader = SKY
	var s := Sky.new()
	s.sky_material = sky
	s.radiance_size = Sky.RADIANCE_SIZE_128
	s.process_mode = Sky.PROCESS_MODE_INCREMENTAL
	env.background_mode = Environment.BG_SKY
	env.sky = s
	var turn: float = deg_to_rad(how.side) if how.has("side") else q.randf() * TAU
	var high := deg_to_rad(out.sun[0] + q.randf_range(-3, 3))
	var way := Vector3(0, sin(high), -cos(high)).rotated(Vector3.UP, turn)  # to where the sun stands
	var plain: bool = dress_of.get("flat_sky", false) or dress_of.get("simple", false)
	_tell(sky, {"top": out.sky[0], "side": out.sky[1], "ground": out.sky[2], "sun_color": out.sun[1], "sun_glow": 0.2 if out.has("soft") else 0.7,
		"cover": minf(out.clouds[0] * q.randf_range(0.6, 1.5), 1.0), "cloud_lit": out.clouds[1], "cloud_dark": out.clouds[2], "cloud_size": q.randf_range(0.8, 1.6),
		"softness": 0.03 if plain else q.randf_range(0.1, 0.22), "wind": Vector2.from_angle(q.randf() * TAU) * q.randf_range(0.006, 0.02),
		"moon": out.get("moon", 0.0), "sun_size": out.get("sun_size", 0.055 if out.has("moon") else 0.0001 if out.has("soft") else 0.032),
		"stars": out.get("stars", 0.0), "nebula": out.get("nebula", 0.0), "lights": out.get("lights", 0.0), "planet": out.get("planet", 0.0),
		"planet_way": (way * Vector3(1, 0, 1)).normalized().rotated(Vector3.UP, q.randf_range(0.7, 2.0)) + Vector3(0, 0.45, 0), "planet_color": Color.from_hsv(q.randf(), 0.45, 0.8)})
	var from_photo: bool = how.get("sky", "photo" if q.randf() < 0.5 else "drawn") == "photo" and out.photo != "" and not plain
	if from_photo:
		var got: Sky = Lib.sky(out.photo + " pure", q)
		if got.sky_material is PanoramaSkyMaterial and got.sky_material.panorama:
			var falls: Vector3 = got.get_meta("sun", -way)
			var there := atan2(-falls.x, falls.z)  # where the sun is in the photo, turned to where it should be here
			_tell(sky, {"photo": got.sky_material.panorama, "photo_light": clampf(0.55 / maxf(got.get_meta("ambient", Color.GRAY).get_luminance(), 0.6 * got.get_meta("horizon", Color.GRAY).get_luminance()), 0.4, 1.5), "photo_turn": there - atan2(way.x, -way.z), "sun_size": 0.0001, "sun_glow": 0.0})
			way = Vector3(0, clampf(-falls.y, 0.1, 1.0), 0) + Vector3(way.x, 0, way.z).normalized() * sqrt(1.0 - clampf(falls.y * falls.y, 0.0, 0.98))
			way = way.normalized()
	sky.set_shader_parameter("sun_way", way)
	if room:
		var c: Array = mood.room.map(func(x): return _paler(Color(x), 0.3))
		_tell(sky, {"inside": 1.0, "room_top": c[0], "room_side": c[1], "room_ground": c[2], "room_light": mood.fill})
	# the light itself: never as flat as the lowest sun, or the ground gets none
	var low := Vector3(way.x, 0, way.z).normalized()
	var up := maxf(asin(clampf(way.y, -1, 1)), deg_to_rad(17.0))
	sun = DirectionalLight3D.new()
	sun.basis = Basis.looking_at(-(low * cos(up) + Vector3.UP * sin(up)), Vector3.UP if up < 1.5 else Vector3.RIGHT)
	sun.light_color = Color(out.sun[1])
	sun_power = 1.2 * out.sun[2] * how.get("sun", 1.0) * dress_of.get("dim", 1.0)
	sun.light_energy = sun_power
	sun.light_angular_distance = 0.0 if dress_of.get("hard_shadow", false) or dress_of.get("simple", false) else 4.0 if out.has("soft") else 0.6
	sun.shadow_enabled = true
	sun.shadow_opacity = 0.55 if out.has("soft") else 0.7 if dress_of.get("simple", false) else 0.92
	sun.shadow_blur = 0.6 if dress_of.get("hard_shadow", false) else 1.0
	sun.directional_shadow_mode = DirectionalLight3D.SHADOW_PARALLEL_2_SPLITS
	sun.directional_shadow_split_1 = 0.22
	sun.directional_shadow_max_distance = how.get("size", 70.0)
	sun.light_volumetric_fog_energy = 1.6
	sun.light_specular = 0.35 if _weathered() else 0.7  # no glare on wet ground
	sun.sky_mode = DirectionalLight3D.SKY_MODE_LIGHT_ONLY
	add_child(sun)
	if room:  # shape for things no lamp reaches
		var key := DirectionalLight3D.new()
		key.basis = Basis.looking_at(Vector3(0.45, -1.0, -0.6).rotated(Vector3.UP, turn))
		key.light_color = Color(mood.room[0]).lerp(Color.WHITE, 0.4)
		key.light_energy = mood.key
		key.light_specular = 0.2
		key.sky_mode = DirectionalLight3D.SKY_MODE_LIGHT_ONLY
		add_child(key)


func _fog(out: Dictionary, room: bool, how: Dictionary) -> void:
	var less: float = WEATHER[weather].get("fog", 1.0) / maxf(how.get("fog", 1.0), 0.01)
	if room:
		env.fog_enabled = false
	elif out.fog[1] > 0:
		env.fog_enabled = true
		env.fog_light_color = _paler(Color(out.fog[0]), 0.3)
		env.fog_light_energy = 0.9
		var sight: float = maxf(out.fog[1] * less, 14.0)
		env.fog_density = 1.3 / sight
		env.fog_sky_affect = clampf(1.0 - sight / 160.0, 0.0, 0.85)
		env.fog_aerial_perspective = 0.25
		env.fog_sun_scatter = 0.12
	if dress_of.get("simple", false):
		if env.fog_enabled:  # a wall of one colour, as old consoles hid the end of the world
			env.fog_mode = Environment.FOG_MODE_DEPTH
			env.fog_depth_begin = minf(12.0, out.fog[1] * less * 0.3)
			env.fog_depth_end = clampf(out.fog[1] * less, 25.0, 90.0)
			env.fog_density = 1.0
			env.fog_sun_scatter = 0.0
			env.fog_aerial_perspective = 0.0
		return
	var thick: float = mood.fog[1] if room else {"mist": 0.02, "rain": 0.004, "thunder": 0.006, "clear": 0.002}.get(weather, 0.003)
	thick *= how.get("shafts", 1.0)
	if thick > 0.0:
		env.volumetric_fog_enabled = true
		env.volumetric_fog_density = thick
		env.volumetric_fog_albedo = Color(mood.fog[0] if room else out.fog[0]).lerp(Color.WHITE, 0.3)
		env.volumetric_fog_length = 40.0
		env.volumetric_fog_anisotropy = 0.45
		env.volumetric_fog_ambient_inject = 0.25
		env.volumetric_fog_sky_affect = 0.0
		env.volumetric_fog_temporal_reprojection_amount = 0.7


static func _paler(c: Color, much: float) -> Color:
	var g := c.get_luminance() ** 0.45
	return c.lerp(Color(g, g, g, c.a), much)


func _tone() -> void:
	env.tonemap_mode = [Environment.TONE_MAPPER_LINEAR, Environment.TONE_MAPPER_REINHARDT, Environment.TONE_MAPPER_FILMIC, Environment.TONE_MAPPER_AGX][dress_of.tone]
	env.tonemap_white = 4.0
	env.tonemap_agx_contrast = 1.5
	env.tonemap_exposure = dress_of.get("exposure", 1.0) * (1.0 if where == "room" else 0.82)
	if dress_of.corners > 0.0:
		env.ssao_enabled = true
		env.ssao_radius = 0.7
		env.ssao_intensity = 1.6 * dress_of.corners
		env.ssao_light_affect = 0.15
	if dress_of.get("bounce", false):
		env.ssil_enabled = true
		env.ssil_radius = 4.0
		env.ssil_intensity = 1.4
	if dress_of.bloom > 0.0:
		env.glow_enabled = true
		env.glow_intensity = dress_of.bloom
		env.glow_blend_mode = Environment.GLOW_BLEND_MODE_SCREEN
		env.glow_hdr_threshold = 0.95
		env.glow_bloom = 0.02


## A box that is indoors in a game that has both: no rain, snow or wet floor in it, and the soft light of a room.
## light: one of ROOMS. At most 8 of them. Call it after dress.
static func room_at(box: AABB, light := "evening") -> void:
	if blind or not is_instance_valid(here) or here.rooms.size() >= 8:
		return
	here._room(box, light)


func _room(box: AABB, light_of: String) -> void:
	rooms.append(box)
	var p := ReflectionProbe.new()
	p.position = box.get_center()
	p.size = box.size
	p.interior = true
	p.box_projection = true
	p.max_distance = box.size.length()
	p.ambient_mode = ReflectionProbe.AMBIENT_COLOR
	p.ambient_color = Color(ROOMS[light_of].room[1])
	p.ambient_color_energy = ROOMS[light_of].fill
	p.intensity = 0.6
	add_child(p)
	for m in airs + worn.values():
		if m is ShaderMaterial:
			_tell(m, _walls())


func _walls() -> Dictionary:
	return {"rooms": rooms.size(), "room_from": rooms.map(func(x): return x.position), "room_to": rooms.map(func(x): return x.end)}


# ---- weather --------------------------------------------------------------------------------------------------------
static var _faces := {}

## Many small faces in one mesh, each with four numbers of luck.
static func faces(n: int) -> ArrayMesh:
	if not _faces.has(n):
		var luck := RandomNumberGenerator.new()
		luck.seed = 5
		var v := PackedVector3Array()
		var uv := PackedVector2Array()
		var c := PackedFloat32Array()
		var at := PackedInt32Array()
		for i in n:
			var l := [luck.randf(), luck.randf(), luck.randf(), luck.randf()]
			for k in 4:
				var x := Vector2([0, 1, 1, 0][k], [0, 0, 1, 1][k])
				v.append(Vector3(x.x - 0.5, 0.5 - x.y, 0) * 2.0)
				uv.append(x)
				c.append_array(l)
			for k in [0, 1, 2, 0, 2, 3]:
				at.append(4 * i + k)
		var a := []
		a.resize(Mesh.ARRAY_MAX)
		a[Mesh.ARRAY_VERTEX] = v
		a[Mesh.ARRAY_TEX_UV] = uv
		a[Mesh.ARRAY_CUSTOM0] = c
		a[Mesh.ARRAY_INDEX] = at
		var m := ArrayMesh.new()
		m.add_surface_from_arrays(Mesh.PRIMITIVE_TRIANGLES, a, [], {}, Mesh.ARRAY_CUSTOM_RGBA_FLOAT << Mesh.ARRAY_FORMAT_CUSTOM0_SHIFT)
		m.custom_aabb = AABB(Vector3.ONE * -4000, Vector3.ONE * 8000)
		_faces[n] = m
	return _faces[n]


func _air(how: Dictionary) -> void:
	var w: Dictionary = WEATHER[weather]
	var thick: float = how.get("thick", 1.0)
	for a in w.get("air", []):
		var m := ShaderMaterial.new()
		m.shader = AIR
		var box := Vector3(26, 13, 26) if a[0] in [0, 2, 3] else Vector3(18, 7, 18)
		var gust := Vector3(a[3].x, 0, a[3].z).rotated(Vector3.UP, q.randf() * TAU)
		_tell(m, {"form": a[0], "color": Color(a[1]), "color_b": Color(a[2]), "fall": Vector3(gust.x, a[3].y, gust.z), "size": a[4], "swing": a[5], "turn": a[6], "power": a[8], "box": box,
			"indoors": 2.0 if where == "room" or w.has("inside") else 0.0, "share": minf(thick, 1.0)})
		_tell(m, _walls())
		var n := MeshInstance3D.new()
		n.mesh = faces(int(a[7] * maxf(thick, 1.0)))
		n.material_override = m
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(n)
		airs.append(m)


# ---- styles ---------------------------------------------------------------------------------------------------------
func _style() -> void:
	var v := get_viewport()
	var small: float = dress_of.get("small", 1.0)
	v.scaling_3d_scale = small
	v.scaling_3d_mode = Viewport.SCALING_3D_MODE_NEAREST if dress_of.get("nearest", false) else Viewport.SCALING_3D_MODE_BILINEAR
	v.msaa_3d = [Viewport.MSAA_DISABLED, Viewport.MSAA_2X, Viewport.MSAA_4X][dress_of.samples]
	screen = ShaderMaterial.new()
	screen.shader = SCREEN
	_tell(screen, {"shade": mood.tone[0], "light": mood.tone[1], "floor_light": 0.01 if dress_of.get("simple", false) else 0.035 if where == "room" else 0.025})
	_tell(screen, dress_of.screen)
	for k in ["colors", "contrast"]:
		screen.set_shader_parameter(k, dress_of.screen.get(k, 1.0) * mood.tone[2 if k == "colors" else 3])
	var layer := CanvasLayer.new()
	layer.layer = -10
	var all := ColorRect.new()
	all.set_anchors_preset(Control.PRESET_FULL_RECT)
	all.mouse_filter = Control.MOUSE_FILTER_IGNORE
	all.material = screen
	layer.add_child(all)
	add_child(layer)
	if dress_of.has("ink"):
		var m := ShaderMaterial.new()
		m.shader = INK
		m.render_priority = Material.RENDER_PRIORITY_MIN
		_tell(m, {"strong": dress_of.ink})
		var n := MeshInstance3D.new()
		n.mesh = QuadMesh.new()
		n.custom_aabb = AABB(Vector3.ONE * -4000, Vector3.ONE * 8000)
		n.material_override = m
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		add_child(n)
	if dress_of.has("blobs"):
		var round_ := GradientTexture2D.new()
		round_.gradient = Gradient.new()
		round_.gradient.set_color(0, Color(0, 0, 0, 0.75))
		round_.gradient.set_color(1, Color(0, 0, 0, 0))
		round_.gradient.set_offset(0, 0.55)
		round_.fill = GradientTexture2D.FILL_RADIAL
		round_.fill_from = Vector2(0.5, 0.5)
		round_.fill_to = Vector2(1.0, 0.5)
		for i in 9:
			var b := Decal.new()
			b.texture_albedo = round_
			b.upper_fade = 0.0001
			b.lower_fade = 0.6
			b.visible = false
			add_child(b)
			blobs.append(b)
	if dress_of.surface > 0 or _weathered():
		fresh.assign(get_parent().find_children("*", "GeometryInstance3D", true, false))
		get_tree().node_added.connect(_came)


func _exit_tree() -> void:
	if blind:
		return
	var v := get_viewport()
	v.scaling_3d_scale = 1.0
	v.scaling_3d_mode = Viewport.SCALING_3D_MODE_BILINEAR
	v.msaa_3d = Viewport.MSAA_DISABLED


func _weathered() -> bool:
	return where != "room" and (WEATHER[weather].has("wet") or WEATHER[weather].has("snow"))


func _came(n: Node) -> void:
	if n is GeometryInstance3D:
		fresh.append(n)


## Gives a thing the looks of this life. Things that come into the world are dressed by themselves; call it only after you gave one another material.
static func again(n: Node) -> void:
	if not blind and is_instance_valid(here) and here.get_tree().node_added.is_connected(here._came):
		here.fresh.append_array([n] + n.find_children("*", "GeometryInstance3D", true, false))


func _wear(n: Node) -> void:
	if not is_instance_valid(n) or is_ancestor_of(n):
		return
	var alive: bool = n is MeshInstance3D and n.skin != null
	if n is GeometryInstance3D and n.material_override:
		n.material_override = _new_look(n.material_override, alive)
	elif n is MeshInstance3D and n.mesh:
		for i in n.mesh.get_surface_count():
			var m: Material = n.get_active_material(i)
			if m:
				n.set_surface_override_material(i, _new_look(m, alive))
	elif n is MultiMeshInstance3D and n.multimesh and n.multimesh.mesh:
		var mesh: Mesh = n.multimesh.mesh
		if not worn.has(mesh):
			var copy: Mesh = mesh.duplicate()
			for i in copy.get_surface_count():
				if mesh.surface_get_material(i):
					copy.surface_set_material(i, _new_look(mesh.surface_get_material(i), false))
			worn[mesh] = copy
			worn[copy] = copy
		n.multimesh.mesh = worn[mesh]
	elif n is CSGPrimitive3D and "material" in n and n.material:
		n.material = _new_look(n.material, false)


const CHANNEL := [Vector4(1, 0, 0, 0), Vector4(0, 1, 0, 0), Vector4(0, 0, 1, 0), Vector4(0, 0, 0, 1), Vector4(0.33, 0.33, 0.33, 0)]

func _new_look(m: Material, alive: bool) -> Material:
	var key = [m, alive]
	if worn.has(key):
		return worn[key]
	var w: Material = m
	var air: Dictionary = WEATHER[weather] if _weathered() else {}
	if m is ShaderMaterial and m.shader and not m.has_meta("look"):  # somebody's own surface: tell it the weather if it asks for it
		for u in m.shader.get_shader_uniform_list():
			if u.name in ["wet", "snow"]:
				m.set_shader_parameter(u.name, air.get(u.name, 0.0))
	elif m is BaseMaterial3D and m.billboard_mode == BaseMaterial3D.BILLBOARD_DISABLED and m.shading_mode != BaseMaterial3D.SHADING_MODE_UNSHADED and not m.no_depth_test:
		w = ShaderMaterial.new()
		w.shader = _shader(m)
		w.render_priority = m.render_priority
		w.next_pass = m.next_pass
		w.set_meta("look", true)
		_tell(w, {"color": m.albedo_color, "tex": m.albedo_texture, "rough": m.roughness, "metal": m.metallic, "shine": m.metallic_specular, "uv_size": m.uv1_scale, "uv_shift": m.uv1_offset,
			"cut": m.alpha_scissor_threshold, "tinted": float(m.vertex_color_use_as_albedo), "sharp": m.uv1_triplanar_sharpness, "three_ways": (2 if m.uv1_world_triplanar else 1) if m.uv1_triplanar else 0, "texels": dress_of.get("wide" if m.uv1_triplanar and dress_of.has("wide") else "texels", 0.0), "alive": float(alive), "edge_color": Color(mood.sky[1] if mood.has("sky") else mood.lamp),
			"wet": air.get("wet", 0.0), "snow": air.get("snow", 0.0)})
		if m is ORMMaterial3D:
			_tell(w, {"tex_rough": m.orm_texture, "tex_metal": m.orm_texture, "tex_shade": m.orm_texture, "rough_from": CHANNEL[1], "metal_from": CHANNEL[2], "rough": 1.0, "metal": 1.0 if m.orm_texture else 0.0})
		else:
			_tell(w, {"tex_rough": m.roughness_texture, "tex_metal": m.metallic_texture, "tex_shade": m.ao_texture if m.ao_enabled and not m.ao_on_uv2 else null, "rough_from": CHANNEL[m.roughness_texture_channel], "metal_from": CHANNEL[m.metallic_texture_channel],
				"shade_from": CHANNEL[m.ao_texture_channel], "shade_light": m.ao_light_affect})
		if m.normal_enabled:
			_tell(w, {"tex_bumps": m.normal_texture, "bumps": m.normal_scale})
		_glow_of(m, w)
		if m.resource_path == "" or "::" not in m.resource_path and not m.resource_path.begins_with("res://lib"):
			follow.append([m, w])
		if rooms:
			_tell(w, _walls())
	worn[key] = w
	worn[[w, alive]] = w
	return w


func _glow_of(m: BaseMaterial3D, w: ShaderMaterial) -> void:
	if m.emission_enabled:
		_tell(w, {"glow": m.emission, "glow_power": m.emission_energy_multiplier, "tex_glow": m.emission_texture, "glow_times": float(m.emission_texture != null and m.emission_operator == BaseMaterial3D.EMISSION_OP_MULTIPLY)})
	else:
		w.set_shader_parameter("glow_power", 0.0)


func _shader(m: BaseMaterial3D) -> Shader:
	var modes := [["cull_back", "cull_front", "cull_disabled"][m.cull_mode]]
	var with := ["#define STYLE %d" % dress_of.surface, "#define TEXELS %s" % ("filter_nearest_mipmap" if dress_of.surface == 6 else "filter_linear_mipmap_anisotropic")]
	if m.transparency in [BaseMaterial3D.TRANSPARENCY_ALPHA_SCISSOR, BaseMaterial3D.TRANSPARENCY_ALPHA_HASH, BaseMaterial3D.TRANSPARENCY_ALPHA_DEPTH_PRE_PASS]:
		with.append("#define HOLES")
	elif m.transparency == BaseMaterial3D.TRANSPARENCY_ALPHA:
		with.append("#define GLASS")
	var code := "shader_type spatial;\nrender_mode %s;\n%s\n#include \"res://kit/look_surface.gdshaderinc\"\n" % [", ".join(modes), "\n".join(with)]
	if not shaders.has(code):
		shaders[code] = Shader.new()
		shaders[code].code = code
	return shaders[code]


# ---- lamps ----------------------------------------------------------------------------------------------------------
# colour ("": that of the mood), strength, reach, how much it flickers, flame (width, height), what to look for in the library, its height, where the light sits (share of the height)
const LAMPS := {
	"torch": ["#ffb27c", 2.4, 9.0, 0.35, Vector2(0.24, 0.5), "dungeon_remastered/torch_mounted", 0.75, 0.95],
	"candle": ["#ffc690", 0.8, 4.0, 0.2, Vector2(0.05, 0.12), "dungeon_remastered/candle", 0.22, 0.95],
	"candles": ["#ffc690", 1.3, 5.5, 0.2, Vector2(0.055, 0.13), "dungeon_remastered/candle_triple", 0.3, 0.9],
	"lantern": ["#ffcc98", 1.7, 7.0, 0.1, Vector2.ZERO, "halloween_bits/lantern_standing", 0.45, 0.5],
	"street": ["#ffe0b8", 3.6, 12.0, 0.0, Vector2.ZERO, "modularstreets/streetlight_single", 4.6, 0.93],
	"fire": ["#ffa870", 3.0, 10.0, 0.45, Vector2(0.75, 0.95), "survival/bonfire", 0.4, 0.4],
	"hearth": ["#ffa870", 2.8, 9.0, 0.45, Vector2(0.8, 0.7), "", 0.0, 0.0],
	"ceiling": ["", 2.4, 9.0, 0.0, Vector2.ZERO, "ultimatehomeinterior/light_ceilingsingle", 0.45, -0.7],
	"standing": ["#ffdcb0", 1.9, 7.0, 0.0, Vector2.ZERO, "furniture_bits/lamp_standing", 1.6, 0.85],
	"tube": ["", 1.8, 6.0, 0.0, Vector2.ZERO, "", 0.0, 0.0],
	"crystal": ["#66d8ff", 1.7, 6.0, 0.06, Vector2.ZERO, "", 0.0, 0.4],
	"screen": ["#9cd4ff", 0.9, 3.2, 0.08, Vector2.ZERO, "", 0.0, 0.0],
	"glow": ["", 1.5, 6.0, 0.0, Vector2.ZERO, "", 0.0, 0.0],
}
const SHADOWS := 3  # so many lamps nearest to the eye throw shadows


## What lamp() gives back: a node to move about, to switch (on), to dim (power).
class Lamp extends Node3D:
	var light := OmniLight3D.new()
	var shining := []  # what glows with it
	var strength := 1.0
	var flicker := 0.0
	var luck := 0.0
	var high := 0.0  # where the light sits
	var power := 1.0
	var on := true:
		set(v):
			on = v
			for n in shining + [light]:
				n.visible = v


static var unlit: Array[Callable] = []  # lamps and windows that wait for the first picture: by then the game is dressed

## Puts a lamp into the world. kind: torch candle candles lantern street fire hearth ceiling standing tube crystal screen glow.
## how: color, power (1), reach (metres), model (another one of the library, or false: only the light, for one that stands there already), size (Vector2, for tube and screen).
static func lamp(kind: String, parent: Node, at: Vector3, how := {}) -> Lamp:
	var k: Array = LAMPS[kind]
	var n := Lamp.new()
	n.name = "Lamp"
	n.position = at
	n.add_child(n.light)
	parent.add_child(n)
	var model = how.get("model", k[5])
	if model is String and model != "":
		var m: Node3D = Lib.make(model, k[6])
		m.position.y = -k[6] if k[7] < 0.0 else 0.0  # hangs down
		n.add_child(m)
		n.high = k[6] * k[7]
		if not blind:
			for part in m.find_children("*", "MeshInstance3D", true, false):
				part.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	if not blind:
		_ready_to_show()
		unlit.append(_kindle.bind(n, kind, how))
	return n


static func _kindle(n: Lamp, kind: String, how: Dictionary) -> void:
	var k: Array = LAMPS[kind]
	var c: Color = how.get("color", Color(k[0] if k[0] != "" else here.mood.get("lamp", "#ffe0b8")))
	n.strength = k[1] * how.get("power", 1.0)
	n.flicker = k[3]
	n.luck = fmod(absf(n.position.x * 7.13 + n.position.z * 3.71 + n.position.y), 10.0)
	_lamp_light(n.light, c, n.strength, how.get("reach", k[2]))
	n.light.position.y = n.high + (k[4].y * 0.6 if k[4].y > 0 else 0.0)
	n.light.omni_attenuation = 1.1
	n.light.shadow_bias = 0.06
	n.light.distance_fade_enabled = true
	n.light.distance_fade_begin = 32.0
	n.light.distance_fade_length = 10.0
	var size: Vector2 = how.get("size", {"tube": Vector2(1.2, 0.05), "screen": Vector2(0.5, 0.32)}.get(kind, Vector2.ONE))
	if k[4].y > 0.0:
		for i in 3 if k[4].x > 0.5 else 1:
			var f := _shine(0, c.lerp(Color(1, 0.45, 0.1), 0.35), Color("#ffe9a8"), k[4] * (1.0 if i == 0 else 0.7), 2.4, n.luck + i * 0.37)
			f.position = Vector3([0.0, -0.22, 0.2][i] * k[4].x, n.high - 0.02, 0.0 if i == 0 else 0.06)
			n.shining.append(f)
		n.shining.append(_shine(1, c, c, Vector2.ONE * k[4].y * 4.5, 0.32, n.luck))
		n.shining[-1].position.y = n.light.position.y
	elif kind == "crystal":
		n.shining.append(_crystals(c, n.luck))
		n.light.position.y = 0.5
	elif kind in ["tube", "screen"]:
		n.shining.append(_plate(kind, c, size))
		n.light.position += Vector3(0, -0.12, 0) if kind == "tube" else Vector3(0, 0, -0.25)
	elif kind != "glow":
		n.shining.append(_shine(1, c, c, Vector2.ONE * (0.5 if n.high < 2.0 else 1.1), 0.7, n.luck))
		n.shining[-1].position.y = n.high
	for x in n.shining:
		n.add_child(x)
	n.on = n.on
	here.lamps.append(n)


static func _lamp_light(l: OmniLight3D, c: Color, power: float, reach: float) -> OmniLight3D:
	l.light_color = c
	l.light_energy = power
	l.omni_range = reach
	return l


static var _shapes := {}

static func _shine(form: int, c: Color, hot: Color, big: Vector2, power: float, luck := 0.0) -> MeshInstance3D:
	if not _shapes.has("face"):
		_shapes.face = QuadMesh.new()
		_shapes.face.size = Vector2.ONE
		_shapes.lying = PlaneMesh.new()
		_shapes.lying.size = Vector2.ONE
		_shapes.glow = ShaderMaterial.new()
		_shapes.glow.shader = GLOW
	var n := MeshInstance3D.new()
	n.mesh = _shapes.lying if form == 2 else _shapes.face
	n.material_override = _shapes.glow
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	n.extra_cull_margin = maxf(big.x, big.y)
	var all := {"form": float(form), "color": c, "hot": hot, "big": big, "power": power, "luck": luck}
	for k in all:
		n.set_instance_shader_parameter(k, all[k])
	return n


static func _bright(c: Color, power: float) -> StandardMaterial3D:
	var m := StandardMaterial3D.new()
	m.albedo_color = c.darkened(0.3)
	m.emission_enabled = true
	m.emission = c
	m.emission_energy_multiplier = power
	m.roughness = 0.25
	return m


static func _plate(kind: String, c: Color, size: Vector2) -> MeshInstance3D:
	var n := MeshInstance3D.new()
	n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
	var m := BoxMesh.new()
	m.size = Vector3(size.x, size.y, size.y if kind == "tube" else 0.02)
	n.mesh = m
	n.material_override = _bright(c, 2.2 if kind != "screen" else 1.0)
	if kind == "screen":
		var im := Image.create(32, 20, false, Image.FORMAT_RGB8)
		im.fill(c.darkened(0.75))
		for y in range(2, 18, 2):
			for x in range(2, 4 + (y * 7 + int(c.r * 31)) % 26):
				if (x * 5 + y * 3) % 7 > 1:
					im.set_pixel(x, y, c.lerp(Color.WHITE, 0.4))
		n.material_override.emission_texture = ImageTexture.create_from_image(im)
		n.material_override.emission_operator = BaseMaterial3D.EMISSION_OP_MULTIPLY
		n.material_override.emission = Color.WHITE
	return n


## A cluster of six-sided shards.
static func _crystals(c: Color, luck: float) -> MeshInstance3D:
	var t := SurfaceTool.new()
	t.begin(Mesh.PRIMITIVE_TRIANGLES)
	t.set_smooth_group(-1)
	for i in 6:
		var a := i * 2.399 + luck
		var lean := Basis(Vector3(sin(a), 0, -cos(a)), 0.0 if i == 0 else 0.45 + 0.12 * fmod(luck * i, 1.0))
		var high := 0.95 if i == 0 else 0.4 + 0.35 * fmod(luck * 3.1 * i, 1.0)
		var wide := high * 0.17
		var foot := Vector3(cos(a), 0, sin(a)) * (0.0 if i == 0 else 0.12)
		for k in 6:
			var p := Vector3(cos(k * TAU / 6), 0, sin(k * TAU / 6)) * wide
			var o := Vector3(cos((k + 1) * TAU / 6), 0, sin((k + 1) * TAU / 6)) * wide
			var body := Vector3(0, high * 0.7, 0)
			for v in [p, p + body, o, o, p + body, o + body, p + body, Vector3(0, high, 0), o + body]:
				t.add_vertex(foot + lean * v)
	t.generate_normals()
	var n := MeshInstance3D.new()
	n.mesh = t.commit()
	n.material_override = _bright(c, 0.75)
	return n


## A window with light falling in: a bright pane that looks along its own -z into the room, a patch of light and a visible beam.
static func window(parent: Node, at: Transform3D, size := Vector2(1.1, 1.4), how := {}) -> Node3D:
	var n := Node3D.new()
	n.transform = at
	parent.add_child(n)
	if not blind:
		_ready_to_show()
		unlit.append(_open.bind(n, size, how))
	return n


static func _open(n: Node3D, size: Vector2, how: Dictionary) -> void:
	var c: Color = how.get("color", Color(OUTDOORS[here.mood.get("outside", "morning")].sun[1]))
	var power: float = how.get("power", 1.0)
	var pane := _plate("screen", c, size)
	pane.material_override = _bright(c.lerp(Color(0.8, 0.9, 1.0), 0.5), 1.3 * power)
	n.add_child(pane)
	var frame := MeshInstance3D.new()
	frame.mesh = _frame(size)
	frame.material_override = _shapes.wood
	n.add_child(frame)
	var falls := deg_to_rad(how.get("falls", 38.0))
	var l := SpotLight3D.new()  # throws the shape of the window; a picture in front of a light needs its shadow
	l.position = Vector3(0, 0.2, -0.05)
	l.basis = Basis.looking_at(Vector3(0, -sin(falls), -cos(falls)))
	l.spot_range = 8.0
	l.spot_angle = 24.0
	l.spot_attenuation = 0.35
	l.light_color = c
	l.light_energy = 7.0 * power
	l.light_projector = _bars(how.get("bars", true))
	l.shadow_enabled = true
	l.shadow_blur = 1.5
	l.distance_fade_enabled = true
	l.distance_fade_begin = 18.0
	l.distance_fade_length = 6.0
	l.distance_fade_shadow = 24.0
	n.add_child(l)
	var soft := _lamp_light(OmniLight3D.new(), c, 0.9 * power, 6.0)
	soft.position = Vector3(0, 0, -0.7)
	soft.light_specular = 0.2
	n.add_child(soft)
	for i in 3:
		var b := _shine(3, c, c, Vector2.ONE, 0.16 * power, i * 0.3)
		var q_ := QuadMesh.new()
		q_.size = Vector2(size.x * 0.95, 3.2)
		b.mesh = q_
		b.basis = Basis(Vector3.RIGHT, falls - PI / 2 + PI)
		b.position = Vector3(0, size.y * (0.3 - 0.3 * i), 0) + Vector3(0, -sin(falls), -cos(falls)) * 1.6
		n.add_child(b)


static func _frame(size: Vector2) -> ArrayMesh:
	if not _shapes.has("wood"):
		_shapes.wood = StandardMaterial3D.new()
		_shapes.wood.albedo_color = Color("#5a4230")
		_shapes.wood.roughness = 0.7
	if not _shapes.has(size):
		var t := SurfaceTool.new()
		for p in [[-0.5, 0, 0.09, 1], [0.5, 0, 0.09, 1], [0, 0, 0.045, 1], [0, -0.5, 1, 0.09], [0, 0.5, 1, 0.09], [0, 0, 1, 0.045]]:
			var m := BoxMesh.new()
			m.size = Vector3(p[2] if p[2] < 1 else size.x + 0.09, p[3] if p[3] < 1 else size.y + 0.09, 0.08)
			t.append_from(m, 0, Transform3D(Basis(), Vector3(p[0] * size.x, p[1] * size.y, 0)))
		_shapes[size] = t.commit()
	return _shapes[size]


static func _bars(with: bool) -> Texture2D:
	if not _shapes.has(with):
		var im := Image.create(64, 64, false, Image.FORMAT_RGB8)
		for y in 64:
			for x in 64:
				var bar: bool = with and (absi(x - 32) < 2 or absi(y - 32) < 2)
				im.set_pixel(x, y, Color.WHITE if x > 11 and x < 52 and y > 11 and y < 52 and not bar else Color.BLACK)
		im.generate_mipmaps()
		_shapes[with] = ImageTexture.create_from_image(im)
	return _shapes[with]


# ---- small effects --------------------------------------------------------------------------------------------------
# every part: form, share of 40 bits, glow; life; colours; speed (slowest, fastest, lift, flat); force (pull, drag, turning, swirl); size (first, last, stretch, starts in)
const BITS := {
	"dust": [[0, 0.35, 1.0, 0.7, "#d8c8a8a0", "#d8c8a800", Vector4(0.5, 1.5, 0.25, 2), Vector4(0.0, 3.5, 1.0, 0), Vector4(0.12, 0.34, 1, 0.12)]],
	"splash": [[3, 0.9, 1.0, 0.7, "#e4f4ffe0", "#a8d4f000", Vector4(0.6, 2.2, 2.6, 0), Vector4(-11, 0.6, 0, 0), Vector4(0.05, 0.02, 2.2, 0.15)], [5, 1.0, 1.0, 0.8, "#e4f4ffc0", "#c8e4ff00", Vector4.ZERO, Vector4.ZERO, Vector4(0.1, 0.9, 1, 0)]],
	"sparks": [[1, 0.6, 3.0, 0.45, "#ffe8a8ff", "#ff7a2000", Vector4(2.0, 6.0, 1.0, 1), Vector4(-12, 1.5, 0, 0), Vector4(0.02, 0.006, 7, 0.03)]],
	"hit": [[2, 0.1, 2.0, 0.22, "#ffffffff", "#ffd88000", Vector4(0.0, 0.5, 0, 1), Vector4(0, 1, 2, 0), Vector4(0.3, 0.5, 1, 0.05)], [1, 0.4, 3.0, 0.32, "#fff4c8ff", "#ff9c4000", Vector4(2.0, 5.0, 0.5, 1), Vector4(-6, 3, 0, 0), Vector4(0.03, 0.008, 6, 0.05)]],
	"smoke": [[0, 0.45, 1.0, 2.0, "#58545290", "#80808000", Vector4(0.1, 0.5, 0.9, 0), Vector4(0.25, 1.0, 0.8, 0), Vector4(0.18, 0.75, 1, 0.12)]],
	"explosion": [[6, 0.6, 2.6, 0.75, "#ffd070ff", "#c0300000", Vector4(1.0, 4.5, 0.8, 1), Vector4(1.0, 4.0, 1.5, 0), Vector4(0.45, 1.1, 1, 0.2)], [0, 0.7, 1.0, 2.0, "#38343490", "#60606000", Vector4(0.6, 2.6, 0.9, 1), Vector4(0.5, 1.8, 0.7, 0), Vector4(0.5, 1.5, 1, 0.3)],
		[1, 1.0, 3.5, 0.9, "#ffe8a0ff", "#ff601000", Vector4(4.0, 11.0, 2.0, 1), Vector4(-12, 1.2, 0, 0), Vector4(0.035, 0.01, 7, 0.1)], [5, 1.0, 1.4, 0.45, "#ffe8c0ff", "#ff904000", Vector4.ZERO, Vector4.ZERO, Vector4(0.3, 3.2, 1, 0)]],
	"magic": [[2, 0.7, 2.2, 1.1, "#c8a0ffff", "#60c0ff00", Vector4(0.3, 1.1, 0.9, 1), Vector4(0.6, 1.0, 2, 3.5), Vector4(0.12, 0.03, 1, 0.4)], [0, 0.25, 0.8, 0.9, "#8060ff60", "#40a0ff00", Vector4(0.1, 0.6, 0.6, 1), Vector4(0.3, 1.0, 1, 2), Vector4(0.25, 0.5, 1, 0.3)]],
	"shine": [[2, 0.45, 2.4, 0.8, "#fff0a0ff", "#ffc04000", Vector4(0.6, 1.8, 0.8, 1), Vector4(-1.5, 2.0, 2, 0), Vector4(0.16, 0.05, 1, 0.12)], [5, 1.0, 1.2, 0.4, "#fff0a0c0", "#ffe08000", Vector4.ZERO, Vector4.ZERO, Vector4(0.15, 0.9, 1, 0)]],
	"heal": [[2, 0.6, 2.0, 1.2, "#a0ffa8ff", "#40ff8000", Vector4(0.1, 0.5, 1.1, 0), Vector4(0.5, 0.8, 0.5, 1.5), Vector4(0.12, 0.06, 1, 0.45)]],
	"poof": [[0, 0.6, 1.0, 0.9, "#f4f0e8d0", "#d8d4d000", Vector4(0.8, 2.4, 0.5, 1), Vector4(0.4, 3.0, 1, 0), Vector4(0.28, 0.6, 1, 0.2)], [2, 0.15, 2.0, 0.6, "#fff8d0ff", "#ffe08000", Vector4(1.0, 2.5, 0.6, 1), Vector4(-2, 2, 2, 0), Vector4(0.18, 0.05, 1, 0.2)]],
	"chips": [[4, 0.6, 1.0, 1.1, "#a07848ff", "#7c5a34ff", Vector4(1.2, 3.8, 2.2, 1), Vector4(-13, 0.7, 9, 0), Vector4(0.07, 0.04, 1, 0.15)], [0, 0.2, 1.0, 0.8, "#c8b49090", "#c8b49000", Vector4(0.4, 1.2, 0.3, 1), Vector4(0, 2.5, 1, 0), Vector4(0.2, 0.5, 1, 0.15)]],
	"goo": [[3, 0.7, 1.0, 0.7, "#8cd048ff", "#5c982cff", Vector4(1.0, 3.2, 1.6, 1), Vector4(-12, 0.7, 0, 0), Vector4(0.07, 0.03, 1.8, 0.1)]],
	"confetti": [[4, 0.35, 1.0, 1.8, "#ff5c5cff", "#ff5c5cff", Vector4(1.5, 4.5, 3.0, 1), Vector4(-6, 1.8, 8, 0), Vector4(0.05, 0.05, 1, 0.1)], [4, 0.35, 1.0, 1.8, "#58b0ffff", "#58b0ffff", Vector4(1.5, 4.5, 3.0, 1), Vector4(-6, 1.8, 8, 0), Vector4(0.05, 0.05, 1, 0.1)], [4, 0.35, 1.0, 1.8, "#ffd850ff", "#ffd850ff", Vector4(1.5, 4.5, 3.0, 1), Vector4(-6, 1.8, 8, 0), Vector4(0.05, 0.05, 1, 0.1)]],
}


static func _ready_to_show() -> bool:
	if blind:
		return false
	if not is_instance_valid(here):  # nobody dressed this game yet: only lamps and effects
		here = new()
		here.name = "Look"
		Yard.game.add_child(here)
	return here.is_inside_tree()


## A small effect at a place in the world: dust splash sparks hit smoke explosion magic shine heal poof chips goo confetti. how: size (1), color, more (1).
static func burst(kind: String, at: Vector3, how := {}) -> void:
	if not _ready_to_show():
		return
	var big: float = how.get("size", 1.0)
	for b in BITS[kind]:
		var n := MeshInstance3D.new()
		if not _shapes.has("burst"):
			_shapes.burst = ShaderMaterial.new()
			_shapes.burst.shader = BURST
		n.mesh = faces(40)
		n.material_override = _shapes.burst
		n.cast_shadow = GeometryInstance3D.SHADOW_CASTING_SETTING_OFF
		n.custom_aabb = AABB(Vector3.ONE * -6 * big, Vector3.ONE * 12 * big)
		var c := Color(b[4])
		var d := Color(b[5])
		if how.has("color"):
			c = Color(how.color, c.a)
			d = Color(how.color, d.a)
		var all := {"life": b[3], "start_color": c, "end_color": d, "speed": Vector4(b[6].x * big, b[6].y * big, b[6].z * big, b[6].w), "force": b[7], "size": Vector4(b[8].x * big, b[8].y * big, b[8].z, b[8].w * big), "kind": Vector4(b[0], b[1] * how.get("more", 1.0), b[2], here.q.randf() * 50.0)}
		for k in all:
			n.set_instance_shader_parameter(k, all[k])
		here.add_child(n)
		n.global_position = at + (Vector3(0, 0.05, 0) if b[0] == 5 else Vector3.ZERO)
		here.bursts.append([n, 0.0, b[3]])
	if kind == "explosion":
		light_up(at, Color("#ffb060"), 6.0 * big, 0.35)
		shake(0.35 * big, 0.5)


## A light that is gone again after so many seconds: a shot, a spell.
static func light_up(at: Vector3, c: Color, power := 3.0, seconds := 0.25) -> void:
	if _ready_to_show():
		var l := _lamp_light(OmniLight3D.new(), c, power, 4.0 + power)
		here.add_child(l)
		l.global_position = at
		here.bursts.append([l, 0.0, seconds, power])


## The trail of a blade in front of a body: it hangs on the body and sweeps from one side to the other. how: color, radius (1.5), up (1.0), tilt (degrees), back (true: from the other side), arc (150), seconds (0.25)
static func slash(body: Node3D, how := {}) -> void:
	if not _ready_to_show():
		return
	var c: Color = how.get("color", Color("#cfe6ff"))
	var n := _shine(4, c, Color.WHITE, Vector2.ONE, 1.8)
	n.mesh = _arc(how.get("arc", 150.0))
	body.add_child(n)
	n.basis = Basis(Vector3.FORWARD, deg_to_rad(how.get("tilt", 0.0))) * Basis.from_scale(Vector3(-1 if how.get("back", false) else 1, 1, 1) * how.get("radius", 1.5))
	n.position.y = how.get("up", 1.0)
	here.bursts.append([n, 0.0, how.get("seconds", 0.25)])


static func _arc(degrees: float) -> ArrayMesh:
	if not _shapes.has(degrees):
		var t := SurfaceTool.new()
		t.begin(Mesh.PRIMITIVE_TRIANGLE_STRIP)
		for i in 25:
			var a := deg_to_rad(degrees) * (i / 24.0 - 0.5)
			for k in 2:
				t.set_uv(Vector2(i / 24.0, k))
				t.add_vertex(Vector3(sin(a), 0, -cos(a)) * (0.45 + 0.55 * k))
		_shapes[degrees] = t.commit()
	return _shapes[degrees]


## A glowing ring on the ground under something wanted; it moves with the node. Free it to take it away.
static func ring(node: Node3D, c := Color("#ffe07a"), radius := 0.7) -> Node3D:
	var n: Node3D = Node3D.new() if blind else _shine(2, c, c, Vector2.ONE, 1.6)
	n.scale = Vector3.ONE * radius * 2.0
	n.position.y = 0.04
	node.add_child(n)
	return n


## A pillar of light seen from far away.
static func beacon(node: Node3D, c := Color("#ffe07a"), high := 9.0, wide := 0.7) -> Node3D:
	var n := Node3D.new()
	node.add_child(n)
	if not blind:
		for i in 2:
			var b := _shine(3, c, c, Vector2.ONE, 0.55, i * 0.4)
			b.scale = Vector3(wide, -high, 1)  # brightest at its foot
			b.position.y = high / 2
			b.rotation.y = i * PI / 2
			n.add_child(b)
	return n


## A number or a word that rises and fades.
static func number(at: Vector3, what: Variant, c := Color.WHITE, size := 1.0) -> void:
	if not _ready_to_show():
		return
	var n := Label3D.new()
	n.text = str(what)
	n.modulate = c
	n.outline_modulate = Color(0.05, 0.04, 0.08)
	n.font_size = 64
	n.outline_size = 18
	n.pixel_size = 0.0065 * size
	n.billboard = BaseMaterial3D.BILLBOARD_ENABLED
	n.no_depth_test = true
	n.render_priority = 20
	n.outline_render_priority = 19
	n.font = Lib.font("bold")
	here.add_child(n)
	n.global_position = at
	here.numbers.append([n, 0.0])


## The whole picture turns this colour and comes back.
static func flash(c := Color.WHITE, strength := 0.6, seconds := 0.3) -> void:
	if _ready_to_show():
		here.flashing["flash"] = [c, strength, seconds, seconds]


## The edge of the picture turns this colour, as when one is hurt.
static func edge(c := Color("#c01818"), strength := 0.8, seconds := 0.6) -> void:
	if _ready_to_show():
		here.flashing["border"] = [c, strength, seconds, seconds]


## Shakes the picture; the camera itself stays where it is.
static func shake(strength := 0.2, seconds := 0.3) -> void:
	if _ready_to_show() and strength >= here.shaking.x * minf(here.shaking.y * 3.0, 1.0):
		here.shaking = Vector2(strength, seconds)


## A thing lights up for a moment: hit, or just healed.
static func blink(node: Node3D, c := Color.WHITE, seconds := 0.16) -> void:
	if not _ready_to_show():
		return
	var key := "blink%s" % c
	if not _shapes.has(key):
		var m := StandardMaterial3D.new()
		m.shading_mode = BaseMaterial3D.SHADING_MODE_UNSHADED
		m.transparency = BaseMaterial3D.TRANSPARENCY_ALPHA
		m.albedo_color = Color(c, 0.7)
		_shapes[key] = m
	for n in node.find_children("*", "MeshInstance3D", true, false):
		if n.material_override == null or n.material_override != _shapes.get("glow"):  # not the rings and beams around it
			n.material_overlay = _shapes[key]
			here.blinks.append([n, _shapes[key], seconds])


# ---- while it runs: looks only --------------------------------------------------------------------------------------
func _ready() -> void:
	set_process(not blind)
	process_mode = Node.PROCESS_MODE_ALWAYS


func _process(d: float) -> void:
	clock += d
	if unlit:
		unlit = unlit.filter(func(u): return is_instance_valid(u.get_bound_arguments()[0]))
		for u in unlit.filter(func(u): return u.get_bound_arguments()[0].is_inside_tree()):
			unlit.erase(u)
			u.call()
	if fresh:
		var some := fresh
		fresh = []
		for n in some:
			_wear(n)
	var cam := get_viewport().get_camera_3d()
	if cam:
		_shake(cam, d)
	_effects(d)
	if Engine.get_process_frames() % 6 == 0:  # as often as a picture is made
		_slow(cam)


func _shake(cam: Camera3D, d: float) -> void:
	if shaking.y > 0.0:
		shaking.y -= d
		var s := shaking.x * clampf(shaking.y * 4.0, 0.0, 1.0) * float(shaking.y > 0.0)
		cam.h_offset = s * sin(clock * 71.0)
		cam.v_offset = s * cos(clock * 57.0) * 0.8


func _effects(d: float) -> void:
	for b in bursts:
		b[1] += d
		if not is_instance_valid(b[0]):
			b[1] = 1e9
		elif b[1] >= b[2]:
			b[0].queue_free()
		elif b[0] is Light3D:
			b[0].light_energy = b[3] * (1.0 - b[1] / b[2])
		else:
			b[0].set_instance_shader_parameter("age", b[1] / b[2] if b[0].get_instance_shader_parameter("form") else b[1])
	bursts = bursts.filter(func(b): return b[1] < b[2])
	for n in numbers:
		n[1] += d
		n[0].position.y += d * 1.4 * (1.0 - n[1])
		n[0].modulate.a = clampf((1.0 - n[1]) * 3.0, 0.0, 1.0)
		n[0].outline_modulate.a = n[0].modulate.a
		if n[1] >= 1.0:
			n[0].queue_free()
	numbers = numbers.filter(func(n): return n[1] < 1.0)
	for b in blinks:
		b[2] -= d
		if b[2] <= 0.0 and is_instance_valid(b[0]) and b[0].material_overlay == b[1]:
			b[0].material_overlay = null
	blinks = blinks.filter(func(b): return b[2] > 0.0)


func _slow(cam: Camera3D) -> void:
	if screen:
		for k in flashing.keys():
			var f: Array = flashing[k]
			f[3] -= 0.1
			screen.set_shader_parameter(k, Color(f[0], f[1] * maxf(f[3], 0.0) / f[2]))
			if f[3] <= 0.0:
				flashing.erase(k)
	for f in follow:
		if f[0].albedo_color != f[1].get_shader_parameter("color"):
			f[1].set_shader_parameter("color", f[0].albedo_color)
		if f[0].emission_enabled or f[1].get_shader_parameter("glow_power") != 0.0:
			_glow_of(f[0], f[1])
	if cam == null:
		return
	if fill and is_instance_valid(Yard.me) and Yard.me.is_inside_tree():
		var p: Vector3 = Yard.me.global_position + Vector3.UP * Yard.tall * 1.3
		fill.global_position = p + (cam.global_position - p).limit_length(1.6)
	if blobs:
		_dots(cam)
	_burn(cam)
	_storm()


## Round shadows under everybody who moves, as consoles without real shadows had them.
func _dots(cam: Camera3D) -> void:
	var who := [[0.0, Yard.me, Yard.tall]] if is_instance_valid(Yard.me) else []
	for t in Yard.things:
		if t.hurts and is_instance_valid(t.node) and t.node.is_inside_tree():
			who.append([t.node.global_position.distance_squared_to(cam.global_position), t.node, t.size.y])
	who.sort_custom(func(a, b): return a[0] < b[0])
	for i in blobs.size():
		blobs[i].visible = i < who.size() and who[i][0] < 900.0
		if blobs[i].visible:
			var wide: float = clampf(who[i][2] * 0.62, 0.4, 4.0)
			blobs[i].size = Vector3(wide, 5.1, wide)
			blobs[i].global_position = who[i][1].global_position - Vector3(0, 2.45, 0)


func _burn(cam: Camera3D) -> void:
	lamps = lamps.filter(func(l): return is_instance_valid(l) and l.is_inside_tree())
	var near := []
	for l in lamps:
		if l.on:
			var t: float = clock * 9.0 + l.luck * 7.0
			l.light.light_energy = l.strength * l.power * (1.0 + l.flicker * 0.5 * (sin(t) * sin(t * 0.37 + 1.0) + 0.5 * sin(t * 2.3)))
			var away: float = l.global_position.distance_squared_to(cam.global_position)
			if away < 900.0:
				near.append([away, l])
	near.sort_custom(func(a, b): return a[0] < b[0])
	for i in near.size():
		near[i][1].light.shadow_enabled = i < SHADOWS
	if mood.has("pulse"):
		env.ambient_light_energy = 1.0 + mood.pulse * sin(clock * 4.0)


func _storm() -> void:
	if not WEATHER[weather].has("bolts") or where == "room":
		return
	bolt.next -= 0.1
	bolt.left = maxf(bolt.left - 0.1, 0.0)
	if bolt.next <= 0.0:
		bolt.next = q.randf_range(4.0, 11.0)
		bolt.left = 0.4
	var f: float = bolt.left / 0.4 * (0.4 + 0.6 * q.randf()) if bolt.left > 0.0 else 0.0
	sky.set_shader_parameter("flash", f)
	sun.light_energy = sun_power * (1.0 + 3.0 * f)
