extends RefCounted
## Original woodland riddles, Elder Croak dialogue, and valley signage for Moss Wardens.

const RIDDLES := [
	{
		"ask": "I drink the sky through a thousand green hands, yet I never take a single step. What am I?",
		"choices": ["A great oak tree", "A leaping brook", "A sleepy badger"],
		"right": 0,
		"cheer": "Ribbit! Wise bark and deep roots! Take this Sluice Key and my Spring Dew-Flask!",
	},
	{
		"ask": "I wear a velvet green coat over cold grey bones, and I grow thickest where the sun hides. What am I?",
		"choices": ["A pine cone", "Soft woodland moss", "A river pebble"],
		"right": 1,
		"cheer": "Kroak! True words from a real Warden! The Sluice Key and Spring Dew-Flask are yours!",
	},
	{
		"ask": "I have no wings yet I leap from stone to stone; I sing all night yet have no throat. What am I?",
		"choices": ["A mountain brook", "A hollow log", "An iron lantern"],
		"right": 0,
		"cheer": "Splendid! You listen to the water well! Take the Sluice Key and this Spring Dew-Flask!",
	},
	{
		"ask": "I carry a spotted umbrella though I never fear the rain, and I spring up overnight in the shade. What am I?",
		"choices": ["A wild mushroom", "A wooden barrel", "A copper bell"],
		"right": 0,
		"cheer": "Ha-ha! Sharp eyes in the undergrowth! Here is the Sluice Key and the Spring Dew-Flask!",
	},
	{
		"ask": "I spin all day beside the weir without ever growing dizzy, turning rushing water into work. What am I?",
		"choices": ["A fern frond", "A mossy boulder", "A mill wheel"],
		"right": 2,
		"cheer": "Kroak-kroak! The old wheel waits for you! Take the Sluice Key and my Spring Dew-Flask!",
	},
	{
		"ask": "I carry a tiny golden lantern through the dusk, yet I burn no oil and need no wick. What am I?",
		"choices": ["A glowing firefly", "A river reed", "An acorn cap"],
		"right": 0,
		"cheer": "Bright as summer dusk! Take the Sluice Key and the Spring Dew-Flask on the jetty!",
	},
	{
		"ask": "I hold a whole forest asleep inside one tiny brown cup until rain wakes me. What am I?",
		"choices": ["A granite cairn", "A little acorn", "A wooden oar"],
		"right": 1,
		"cheer": "Wisdom in a nutshell! Take the Sluice Key for the mill and this Spring Dew-Flask!",
	},
	{
		"ask": "I cross the stream without ever getting my feet wet, arching my stony back from bank to bank. What am I?",
		"choices": ["A spotted frog", "A willow reed", "A stone bridge"],
		"right": 2,
		"cheer": "Well reasoned, little Warden! The Sluice Key and Spring Dew-Flask belong to you!",
	},
]


static func pick(r: RandomNumberGenerator) -> Dictionary:
	return RIDDLES[r.randi() % RIDDLES.size()]
