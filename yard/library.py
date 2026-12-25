"""Turns the raw models, surfaces, skies, fonts and icons into the library the games use (lib/), and shows what is in it.
python -m yard.library                 whatever is new or changed, then the catalog (run it again whenever raw files arrive)
python -m yard.library --only kaykit   one source; --again redoes what is there; --jobs 40 how many at once
python -m yard.library --sheets        the picture sheets as well (needs a card); --sheets chest,tree only these kinds
Raw files: runs/.../lib/<source>/index.jsonl. Ready ones: runs/.../lib_built/ (catalog.json, sheets/, tex/, clips/, <source>/)."""
import argparse
import fcntl
import hashlib
import json
import multiprocessing
import os
import re
import struct
import subprocess
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

RUNS = Path(os.environ.get("YARD_RUNS", "/home/yezus/agent/runs/lab/worlds/20261223"))
RAW, BUILT = RUNS / "lib", RUNS / "lib_built"
BARE = RUNS / "studio/library/build"  # a project without games, only for the conversion
SOURCES = ["kaykit", "quaternius", "quaternius_b", "polyhaven", "home", "objaverse", "fonts_ui"]

# ---- how big things truly are, in metres ---------------------------------------------------------------------------
PERSON = 1.7
# height of the standing thing
TALL = {
    "treasure chest": 0.65, "chest": 0.6, "barrel": 0.95, "box": 0.5, "crate": 0.8, "food crate": 0.35, "table": 0.76, "kitchen table": 0.76, "chair": 0.95, "stool": 0.5, "bed": 0.75, "sofa": 0.85, "armchair": 0.95,
    "candle": 0.25, "bottle": 0.3, "torch": 0.7, "pumpkin": 0.35, "jack-o-lantern": 0.4, "skull": 0.22, "coffin": 0.7, "gravestone": 1.1, "crypt": 5.5, "shrine": 1.9, "lantern": 0.4, "street lamp": 4.5, "lamp": 1.5,
    "tree": 7.0, "dead tree": 5.0, "bush": 1.0, "grass": 0.35, "flower": 0.4, "mushroom": 0.25, "cactus": 1.8, "snowman": 1.7, "gingerbread house": 0.4,
    "traffic light": 4.0, "fire hydrant": 0.75, "bench": 0.5, "trash bin": 1.2, "trash bag": 0.6, "water tower": 14.0, "traffic cone": 0.5, "sign": 1.8, "arrow sign": 1.8,
    "fridge": 1.8, "oven": 0.9, "stove": 0.9, "kitchen counter": 0.9, "kitchen cabinet": 0.9, "kitchen hood": 0.8, "wood stove": 1.6, "anvil": 0.6, "bucket": 0.35, "grindstone": 0.95, "door": 2.1, "mug": 0.12, "plate": 0.025,
    "bowl": 0.08, "cooking pot": 0.22, "frying pan": 0.08, "jar": 0.2, "ketchup": 0.2, "mustard": 0.2, "burger": 0.1, "bookcase": 1.9, "shelf": 1.6, "cabinet": 1.3, "wardrobe": 2.0, "desk": 0.76, "television": 0.7,
    "well": 1.9, "tent": 2.0, "tractor": 2.6, "fence": 1.1, "scarecrow": 1.8, "ladder": 3.0, "bookshelf": 1.9, "tombstone": 1.0,
    "heart": 0.45, "star": 0.55, "coin": 0.45, "gem": 0.4, "key": 0.5, "bomb": 0.5, "lightning bolt": 0.55, "flag": 2.6, "spring": 0.5, "spring pad": 0.5, "button": 0.18, "lever": 0.6, "power-up block": 0.9,
    "backpack": 0.5, "helmet": 0.3, "watermelon": 0.28, "golden statue": 0.45, "guitar": 1.0, "umbrella": 0.95, "present": 0.4, "ball": 0.45,
    # buildings
    "house": 6.0, "castle": 26.0, "church": 12.0, "windmill": 11.0, "watermill": 8.0, "tower": 14.0, "tavern": 8.0, "barracks": 7.5, "blacksmith": 5.5, "market": 4.5, "mine": 5.0, "sawmill": 6.5, "archery range": 6.0,
    "building": 14.0, "barn": 8.0, "farmhouse": 7.0, "silo": 9.0, "skyscraper": 45.0, "shop": 6.0,
    # moving creatures; the body, hats and horns on top of it
    "bear": 1.5, "dog": 0.6, "wolf": 0.85, "cat": 0.32, "horse": 1.8, "cow": 1.45, "pig": 0.75, "sheep": 0.95, "zebra": 1.6, "llama": 1.75, "chicken": 0.42, "chick": 0.16, "duck": 0.4, "goat": 0.85, "deer": 1.6, "fox": 0.45, "stag": 1.9,
    "bull": 1.55, "donkey": 1.35, "raccoon": 0.35, "hedgehog": 0.25, "rat": 0.22, "frog": 0.25, "snake": 0.4, "spider": 0.7, "bat": 0.5, "bee": 0.5, "wasp": 0.5, "slime": 0.8, "crab": 0.6, "rabbit": 0.35, "monkey": 0.9,
    "giant": 3.2, "demon": 2.1, "yeti": 2.6, "goblin": 1.25, "zombie": 1.7, "skeleton": 1.7, "orc": 2.0, "dragon": 2.4, "robot mech": 3.4, "ghost": 1.4, "alien": 1.6, "dinosaur": 3.0, "t-rex": 4.2, "triceratops": 2.4, "stegosaurus": 2.8,
    "velociraptor": 1.7, "apatosaurus": 6.0, "parasaurolophus": 3.4,
    "tank": 2.4, "helicopter": 3.4, "mushroom monster": 1.2, "cactus monster": 1.5, "golem": 2.6, "wizard": PERSON,
}
# longest side
LONG = {
    "sword": 1.05, "dagger": 0.42, "axe": 0.85, "hammer": 0.75, "mace": 0.9, "club": 0.9, "spear": 2.1, "halberd": 2.1, "magic staff": 1.7, "magic wand": 0.45, "bow": 1.35, "crossbow": 0.85, "arrow": 0.75, "shield": 0.85, "quiver": 0.65,
    "brass knuckles": 0.16, "claw": 0.35, "scythe": 1.8, "trident": 1.9, "katana": 1.05, "pickaxe": 0.95, "shovel": 1.2, "saw": 0.6, "screwdriver": 0.25, "wrench": 0.3, "scissors": 0.2, "knife": 0.3, "pencil": 0.18, "chisel": 0.25, "file": 0.25,
    "nail": 0.08, "screw": 0.08, "mallet": 0.4, "tongs": 0.45, "trowel": 0.3, "hand drill": 0.35, "wood plane": 0.3, "map": 0.6, "blueprint": 0.6, "book": 0.32, "compass": 0.12, "drawing compass": 0.2, "magnifying glass": 0.25, "rope": 0.5, "bone": 0.4,
    "pistol": 0.24, "revolver": 0.28, "rifle": 0.95, "shotgun": 1.0, "sniper rifle": 1.2, "machine gun": 0.75, "submachine gun": 0.6, "assault rifle": 0.9, "smg": 0.6, "grenade": 0.13, "rocket launcher": 1.3, "grenade launcher": 0.9, "bullet": 0.05, "toy gun": 0.5,
    "ray gun": 0.35, "bazooka": 1.3, "minigun": 1.1,
    "car": 4.3, "sports car": 4.4, "police car": 4.8, "taxi": 4.7, "ambulance": 6.0, "fire truck": 8.5, "truck": 7.5, "pickup truck": 5.3, "van": 5.4, "bus": 11.0, "school bus": 10.5, "motorcycle": 2.1, "bicycle": 1.75, "tram": 16.0, "train": 14.0,
    "airplane": 14.0, "ship": 18.0, "boat": 5.0, "rowing boat": 3.6, "sailing ship": 24.0, "spaceship": 11.0, "space truck": 6.5, "carriage": 3.2, "cart": 2.2, "wheelbarrow": 1.5, "log": 1.8, "plank": 1.6, "metal bar": 0.35, "nugget": 0.18, "brick": 0.22, "stone": 0.5,
    "candy cane": 0.3, "cookie": 0.1, "rug": 2.2, "pillow": 0.5, "suitcase": 0.7, "bell": 0.3, "wreath": 0.6, "hoop": 2.6, "slingshot": 0.3, "apple": 0.09, "banana": 0.2, "carrot": 0.22, "cheese": 0.2, "tomato": 0.09, "potato": 0.11, "onion": 0.09, "steak": 0.25, "ham": 0.35,
    "lettuce": 0.22, "bread": 0.32, "taco": 0.18, "pizza": 0.34, "egg": 0.06, "fish": 0.4, "camera": 0.16, "photo": 0.1, "puzzle cube": 0.08, "roller skate": 0.3, "comic book": 0.26, "playing card": 0.1, "dice": 0.03, "domino": 0.06,
}
TALL.update({
    "altar": 1.1, "apple tree": 5.0, "arcade machine": 1.8, "bamboo": 4.5, "banner": 2.4, "bathtub": 0.65, "bedside table": 0.6, "bee hive": 0.6, "berry bush": 0.9, "bird house": 0.45, "blender": 0.42, "bollard": 0.9, "broom": 1.4, "cage": 1.8, "cake": 0.22, "campfire": 0.6,
    "candlestick": 0.35, "candles": 0.3, "canister": 0.8, "capsule": 2.2, "cauldron": 0.8, "cherry blossom tree": 6.5, "chess piece": 0.09, "chicken coop": 1.9, "chimney": 2.5, "christmas tree": 2.6, "clock": 0.35, "clover": 0.12, "coffee machine": 0.42, "computer": 0.45, "control panel": 1.2,
    "coral": 0.7, "corn": 2.0, "wheat": 0.9, "crystal": 0.9, "crystal ball": 0.28, "cup": 0.1, "cupcake": 0.09, "curtain": 2.2, "dog house": 1.0, "doll": 0.4, "drawers": 0.9, "dresser": 0.95, "drinks fridge": 1.9, "drum": 0.4, "drum kit": 1.2, "fern": 0.6, "ferris wheel": 24.0, "fireplace": 1.3, "floor window": 3.0,
    "fort": 7.0, "fountain": 2.4, "gas bottle": 0.6, "gas can": 0.45, "generator": 1.1, "gift": 0.4, "glass": 0.13, "goblet": 0.17, "gun stand": 1.3, "hay bale": 1.0, "health pack": 0.35, "hedge": 1.0, "hospital": 14.0, "bank": 11.0, "hot air balloon": 18.0, "hot chocolate": 0.13, "hourglass": 0.3, "hut": 4.0, "igloo": 2.3,
    "jug": 0.28, "kettle": 0.24, "keypad": 0.25, "knife block": 0.24, "lighthouse": 26.0, "locker": 1.9, "mailbox": 1.15, "market stall": 2.6, "milk": 0.24, "mirror": 1.5, "monster": 2.0, "number": 0.8, "obelisk": 6.0, "office chair": 1.1, "palm tree": 8.0, "phone booth": 2.4, "pillar": 3.5, "pine tree": 9.0, "pineapple": 0.3,
    "pod": 2.4, "portal": 3.0, "post": 2.6, "pot": 0.45, "potion": 0.22, "potted plant": 0.8, "plant": 0.7, "pressure plate": 0.1, "radar dish": 3.0, "radio": 0.28, "road sign": 2.2, "rocket": 14.0, "ruins": 5.0, "sack": 0.7, "salt shaker": 0.1, "satellite dish": 2.4, "shower": 2.2, "skull post": 2.4, "slide": 2.4, "soda": 0.22,
    "soda can": 0.12, "solar panel": 1.6, "spice jar": 0.13, "spikes": 0.6, "statue": 2.4, "stone arch": 5.0, "sink": 0.9, "swing": 2.3, "switch": 0.35, "syringe": 0.16, "target": 1.2, "target dummy": 1.7, "training dummy": 1.8, "teddy bear": 0.4, "teapot": 0.18, "telephone": 0.22, "telescope": 1.4, "temple": 14.0,
    "throne": 1.9, "toilet": 0.78, "torii gate": 5.0, "toy chicken": 0.3, "trash can": 0.95, "dumpster": 1.4, "tree house": 8.0, "tree stand": 0.3, "tree stump": 0.55, "trophy": 0.4, "turnip": 0.2, "beet": 0.2, "turret": 1.7, "tv": 0.7, "vase": 0.4, "vending machine": 1.9, "vine": 2.0, "volcano": 60.0, "wall decoration": 0.35,
    "washing machine": 0.86, "water bottle": 0.26, "water mill": 8.0, "water tank": 3.5, "waterfall": 9.0, "watering can": 0.35, "weapon rack": 1.4, "wind turbine": 40.0, "workbench": 0.95, "cardboard box": 0.4, "sandbags": 0.8, "container": 2.5, "tentacle": 3.0, "ice cream": 0.18, "ice cream cone": 0.18, "milkshake": 0.22,
    "microwave": 0.3, "toaster": 0.2, "mixer": 0.35, "igloo ": 2.3, "island": 14.0, "cliff": 9.0, "cave": 6.0, "sword rack": 1.2, "book stand": 1.2, "teleporter": 0.35, "teleporter base": 0.35, "space house": 4.0, "dome": 5.0, "ore block": 1.0, "peanut butter jar": 0.13, "sauce bottle": 0.2, "empty bottle": 0.25, "jar": 0.2, "toy": 0.3,
    "armor": 0.75, "backpack": 0.5, "lamp": 1.5, "ceiling lamp": 0.4, "chandelier": 0.9, "lock": 0.12, "padlock": 0.12, "bird": 0.3, "gorilla": 1.7, "chimpanzee": 1.2, "elephant": 3.1, "giraffe": 5.0, "lion": 1.2, "tiger": 1.0, "panda": 1.1, "polar bear": 1.5, "penguin": 0.8, "owl": 0.4, "crow": 0.35, "eagle": 0.8, "squirrel": 0.25,
    "turtle": 0.4, "snail": 0.12, "octopus": 1.0, "squid": 0.6, "unicorn": 1.8, "alpaca": 1.6, "ghost": 1.5, "werewolf": 2.1, "vampire": 1.85, "samurai": 1.75, "ninja": 1.7, "viking": 1.85, "king": 1.8, "queen": 1.7, "chef": 1.75, "pirate": 1.75, "soldier": 1.8, "man": 1.75, "woman": 1.65, "child": 1.2, "boy": 1.3, "girl": 1.3,
    "farmer": 1.75, "knight": 1.75, "astronaut": 1.85, "robot": 1.8, "mummy": 1.75, "elf": 1.7, "mermaid": 1.6, "monk": 1.75, "priest": 1.75, "warrior": 1.85, "archer": 1.7, "thief": 1.65, "barbarian": 1.8, "cyclops": 2.4, "tree monster": 2.4, "masked monster": 1.6, "shark man": 1.9, "sea monster": 1.8, "blob": 0.9, "insect": 0.9,
    "worker": 1.75, "doctor": 1.75, "witch": 1.65, "cowboy": 1.8, "businessman": 1.78, "businesswoman": 1.68, "punk": 1.75, "adventurer": 1.75, "survivor": 1.7, "hero": 1.5, "mannequin": 1.8, "giant mannequin": 2.7, "person": 1.7, "space woman": 1.7, "scarecrow": 1.8, "deer": 1.6, "goat": 0.85, "swan": 0.9, "seal": 0.7,
})
TALL.update({"pedestal": 1.1, "can": 0.12})
for k in ("key", "coin", "guitar"):  # they lie flat in many files
    LONG[k] = TALL.pop(k)
LONG.update({
    "basket": 0.5, "cinder block": 0.4, "air conditioner": 0.95, "ammo": 0.25, "anchor": 1.6, "ant": 0.6, "beetle": 0.5, "ladybug": 0.4, "butterfly": 0.35, "antenna": 1.8, "avocado": 0.12, "bacon": 0.22, "bag": 0.45, "balloon": 0.4, "bandage": 0.12, "battery": 0.18, "bear trap": 0.7, "beard": 0.2, "bell pepper": 0.11, "berry": 0.03, "blood": 0.9, "board": 0.6, "bones": 0.7,
    "books": 0.35, "boots": 0.32, "bottles": 0.4, "bottle crate": 0.45, "bricks": 0.6, "broccoli": 0.16, "broken vase": 0.4, "broken pot": 0.4, "bun": 0.12, "burger patty": 0.12, "butter": 0.14, "cabbage": 0.24, "cable": 1.2, "candy": 0.08, "cannon": 2.1, "cannonball": 0.2, "carpet": 2.6, "catapult": 4.2, "chain": 0.8,
    "cherry": 0.05, "chicken leg": 0.16, "chocolate": 0.16, "chopping board": 0.4, "cutting board": 0.4, "chopsticks": 0.24, "circuit board": 0.2, "clamp": 0.25, "cloth": 0.5, "cloud": 9.0, "cobweb": 0.9, "spider web": 1.2, "coconut": 0.16, "coin bag": 0.3, "coins": 0.3, "colander": 0.27, "cookies": 0.25, "corn dog": 0.2,
    "crab sticks": 0.12, "crane": 14.0, "crocodile": 3.2, "lizard": 0.6, "croissant": 0.16, "crown": 0.24, "cruise ship": 120.0, "cucumber": 0.24, "dango": 0.18, "dart": 0.14, "dinner": 0.26, "dish rack": 0.45, "dolphin": 2.4, "whale": 12.0, "shark": 3.6, "manta ray": 3.0, "jellyfish": 0.8, "starfish": 0.25, "seashell": 0.14,
    "donut": 0.1, "drone": 0.8, "dumpling": 0.07, "eel": 0.7, "eggplant": 0.2, "excavator": 7.5, "forklift": 3.4, "eyebrows": 0.12, "fish bone": 0.3, "fishing rod": 2.1, "flare gun": 0.24, "flashlight": 0.22, "flour": 0.24, "food": 0.26, "food truck": 5.8, "fork": 0.19, "fried egg": 0.12, "fries": 0.14, "fruit": 0.3,
    "game controller": 0.16, "gear": 0.5, "gears": 0.8, "gingerbread man": 0.14, "glasses": 0.15, "glove": 0.24, "oven mitt": 0.3, "gold bars": 0.5, "gold ore": 0.5, "grater": 0.25, "gun": 0.6, "gun grip": 0.12, "gun scope": 0.3, "gun stock": 0.35, "laser gun": 0.7, "silencer": 0.2, "hair": 0.3, "hat": 0.36, "hatch": 1.2,
    "horn": 0.4, "hot dog": 0.18, "ice": 1.2, "ketchup line": 0.1, "key card": 0.1, "kitchen knife": 0.3, "kite": 1.1, "ladle": 0.32, "lemon": 0.09, "lifeboat": 6.0, "lily pad": 0.6, "logs": 1.8, "lute": 0.85, "magnet": 0.35, "manhole cover": 0.7, "match": 0.06, "matchbox": 0.06, "meat": 0.35, "medal": 0.12, "menu": 0.3,
    "minecart": 1.6, "mistletoe": 0.3, "money": 0.3, "moon": 3.0, "sun": 3.0, "planet": 4.0, "mouse": 0.12, "necklace": 0.25, "neon signs": 3.0, "noodle soup": 0.24, "orange": 0.08, "orb": 0.4, "paddle": 1.5, "paint brush": 0.24, "painting": 0.9, "picture": 0.6, "pan": 0.45, "pancake": 0.18, "paper": 0.3, "papers": 0.4,
    "paper towel": 0.28, "petals": 0.25, "phone": 0.15, "piano": 1.7, "piggy bank": 0.22, "pipes": 2.5, "pitchfork": 1.5, "rake": 1.5, "planks": 1.8, "plaque": 0.8, "popsicle": 0.17, "pot lid": 0.25, "pouch": 0.18, "propeller": 1.0, "race car": 4.4, "raft": 3.6, "remote control": 0.18, "rice": 0.2, "ring": 0.3, "road barrier": 1.8,
    "rolling pin": 0.42, "rover": 4.2, "rubber duck": 0.12, "sailboat": 7.0, "sashimi": 0.12, "satellite": 4.0, "sausage": 0.18, "saw blade": 1.1, "scorpion": 0.9, "scroll": 0.35, "sea urchin": 0.12, "ship wheel": 1.1, "shop sign": 1.6, "shrimp": 0.09, "skateboard": 0.8, "snowball": 0.25, "snowflake": 0.4, "soup": 0.24, "stew": 0.24,
    "soy sauce": 0.15, "spatula": 0.32, "spiky ball": 1.0, "spoon": 0.18, "staff": 1.7, "steamer": 0.28, "strawberry": 0.05, "submarine": 12.0, "sushi": 0.08, "swords": 1.0, "sword and shield": 1.0, "tire": 0.65, "tires": 1.2, "toast": 0.12, "toilet paper": 0.12, "toolbox": 0.5, "towel": 0.6, "towel rail": 0.7, "train car": 9.0,
    "train wagon": 12.0, "locomotive": 14.0, "trap": 0.8, "ufo": 8.0, "valve": 0.4, "viking ship": 16.0, "waffle": 0.16, "wasabi": 0.05, "wheel": 0.8, "whisk": 0.28, "carrot": 0.22, "ammo box": 0.4, "helmet": 0.34, "fish": 0.45, "robot vacuum": 0.35, "stone": 0.5, "compass": 0.12, "umbrella": 1.0, "boat": 5.0,
})
# pieces that belong together on a grid keep the size their maker gave them
GRID = {"wall", "floor", "stairs", "platform", "ramp", "wall with window", "wall with door opening", "pillar", "railing", "foundation", "floor grate", "gate", "floor with hole", "barrier", "pipe", "arch", "strut", "metal pole", "metal frame", "metal tower",
        "block", "stone block", "wood block", "brick block", "grass block", "dirt block", "sand block", "snow block", "water block", "lava block", "gravel block", "glass block", "metal block", "prototype block", "cube", "spike trap", "roof", "ceiling",
        "swinging bar", "spike roller", "road", "road tile", "ground tile", "grass tile", "river tile", "beach tile", "water tile", "tunnel", "bridge", "terrain", "wall trim", "door frame", "window", "beam", "column", "target wall", "finish line", "pallet", "path",
        "train track", "scaffolding", "rubble", "hill", "mountain", "moss", "corridor", "trim", "corner", "balcony", "staircase"}
# packs whose things were made for figures of another size: what one of their units is, in metres
PACKS = {
    "kaykit": 0.77, "medieval_hexagon": 6.5, "city_builder_bits": 5.2, "space_base_bits": 4.5, "board_game_bits": 0.12, "block_bits": 1.0, "platformer": 1.0, "prototype_bits": 1.0, "mini_game_variety": 1.0, "dungeon_remastered": 1.0, "halloween_bits": 1.0,
    "forest_nature": 1.0, "resource_bits": 0.6, "restaurant_bits": 0.75, "furniture_bits": 0.75, "holiday_bits": 0.75, "rpg_tools_bits": 0.55,
}
# in these packs the pieces stay as they are together, whatever the kind; most are in true metres
WHOLE = {"medieval_hexagon", "city_builder_bits", "space_base_bits", "board_game_bits", "downtowncitymegakit", "modularscifimegakit", "medieval_village_megakit", "fantasy_props_megakit", "stylized_nature_megakit", "scifiessentialskit"}

# ---- which movement is which ---------------------------------------------------------------------------------------
# plain name: what the packs call it, best first (the part behind the last | counts)
MOVES = {
    "idle": ["Idle", "Idle_A", "Idle_Loop", "Idle_Neutral", "Flying_Idle", "Alien_Idle", "ZombieIdle", "Idle_Closed", "Chest_Idle_Closed", "Chest_Closed", "Bouncer_Idle", "Swim", "Fan_Idle", "Idle_2", "Idle_Hold"],
    "walk": ["Walking_A", "Walk", "Walk_Loop", "Alien_Walk", "Walking", "ZombieWalk", "Tank_Forward", "WalkSlow", "Fast_Flying", "Crawl"],
    "run": ["Running_A", "Run", "Running", "Jog_Fwd_Loop", "Alien_Run", "ZombieRun", "Gallop", "Fast_Flying"],
    "sprint": ["Running_B", "Sprint_Loop", "Sprint", "Gallop", "Run_Arms"],
    "sneak": ["Sneaking", "Crouch_Fwd_Loop", "Crouch_Walk", "Sneak", "Walking_C", "Duck", "WalkSlow"],
    "jump": ["Jump_Start", "Jump", "Hop", "Alien_Jump", "Jump_NoHeight", "Run_Jump"],
    "fall": ["Jump_Idle", "Jump_Loop", "Fall", "Falling"],
    "land": ["Jump_Land", "Jump_Landing", "Land"],
    "roll": ["Dodge_Forward", "Roll", "DashFront", "Dodge", "BackFlip"],
    "hit": ["Hit_A", "HitReact", "HitRecieve", "Hit_Chest", "Hit_Head", "HitReact_Left", "Idle_HitReact_Left", "HitRecieve_1", "HitReceive", "RecieveHit", "Idle_HitReact1", "HitReact1", "Hit", "Block_Hit", "Melee_Block_Hit"],
    "die": ["Death_A", "Death", "Death01", "Dead", "Alien_Death", "TurnOff", "Die", "Stegosaurus_Death"],
    "attack1": ["1H_Melee_Attack_Slice_Diagonal", "Melee_1H_Attack_Slice_Diagonal", "Melee_1H_Slash", "Sword_Slash", "Sword_Attack", "SwordSlash", "Sword", "Slash", "Dagger_Attack", "Staff_Attack", "Attack(1h)", "Weapon", "Alien_SwordSlash", "Attack", "Attack_Headbutt", "Swim_Bite", "Bite_Front", "Bite", "ZombieBite", "Punch", "Punch_Right", "Headbutt"],
    "attack2": ["1H_Melee_Attack_Chop", "Melee_1H_Attack_Chop", "Melee_1H_Stab", "Sword_AttackFast", "Dagger_Attack2", "AttackCombo", "Stab", "Attack2", "Bite_InPlace", "Attack_Kick", "Attack_001", "Punch_Left", "Punch_Jab", "Kick", "Run_Attack", "Alien_Punch", "Headbutt", "Punch", "Attack_Kick", "AttackAuto"],
    "attack3": ["1H_Melee_Attack_Stab", "Melee_1H_Attack_Stab", "Melee_Unarmed_Kick", "AttackSpinning", "Kick_Right", "Punch_Cross", "Kick_Left", "Punch"],
    "heavy": ["2H_Melee_Attack_Spin", "Melee_2H_Attack_Spin", "Melee_2H_Slam", "HeavyAttack", "Kick", "Kick_Right", "Attack_Headbutt", "Headbutt", "Run_Attack"],
    "block": ["Blocking", "Melee_Blocking", "Block", "Shield_Loop", "Duck"],
    "cast": ["Spellcast_Shoot", "Ranged_Magic_Shoot", "Spell_Simple_Shoot", "Spell1"],
    "shoot": ["1H_Ranged_Shoot", "Ranged_1H_Shoot", "Shoot(1h)", "Gun_Shoot", "Pistol_Shoot", "Idle_Gun_Shoot", "Idle_Shoot", "Shoot_Small", "Shoot", "Shoot_OneHanded", "Bow_Attack_Shoot", "Fire", "FireWBullet", "Run_Shoot"],
    "aim": ["1H_Ranged_Aiming", "Ranged_1H_Aiming", "Idle_Gun_Pointing", "Pistol_Idle_Loop", "Idle_Gun"],
    "pick": ["PickUp", "Pickup", "PickUp_Table", "PickUp_Kneeling", "Interact"],
    "throw": ["Throw", "OverhandThrow"],
    "carry": ["Holding_A", "Idle_Holding", "Idle_Hold", "Alien_IdleHold", "Walk_Carry_Loop", "Walk_Holding"],
    "climb": ["Climbing", "Climb_Loop", "Climb_Up_Loop", "Climb"],
    "swim": ["Swim_Fwd_Loop", "Alien_Swimming", "Swimming_Normal", "Swimming_Fast", "Swim", "Swim_001", "Swimming"],
    "sit": ["Sit_Floor_Idle", "Sit_Chair_Idle", "Sitting_Idle_Loop", "GroundSit_Idle_Loop", "Alien_Sitting", "Sitting", "Sit"],
    "wave": ["Waving", "Wave", "Hello"],
    "cheer": ["Cheering", "Cheer", "Victory", "Dance_Loop", "Dance", "Alien_Clapping", "Yes"],
    "sleep": ["Lie_Idle", "LayingDownIdle", "Sleep", "Idle_2_HeadLow"],
    "eat": ["Eating", "Idle_Eating", "Idle_Peck", "Eat", "Consume", "Use_Item"],
    "fly": ["Flying_Idle", "Flying", "Fast_Flying", "Flap", "Fly"],
    # more, for those who have them
    "spin": ["2H_Melee_Attack_Spinning", "Melee_2H_Attack_Spinning"], "slam": ["2H_Melee_Attack_Chop", "Melee_2H_Attack_Chop", "Melee_2H_Slam"], "slice": ["2H_Melee_Attack_Slice", "Melee_2H_Attack_Slice", "Melee_2H_Attack"],
    "punch": ["Unarmed_Melee_Attack_Punch_A", "Melee_Unarmed_Attack_Punch_A", "Melee_Unarmed_Punch", "Punch_Right", "Punch_Jab", "Punch", "Alien_Punch"], "kick": ["Unarmed_Melee_Attack_Kick", "Melee_Unarmed_Attack_Kick", "Melee_Unarmed_Kick", "Kick_Right", "Kick"],
    "bow_aim": ["Ranged_Bow_Aiming_Idle"], "bow_draw": ["Ranged_Bow_Draw"], "bow_shoot": ["Ranged_Bow_Release", "Shoot(2h)Bow"], "rifle_aim": ["2H_Ranged_Aiming", "Ranged_2H_Aiming"], "rifle_shoot": ["2H_Ranged_Shoot", "Ranged_2H_Shoot", "Shoot(2h)"],
    "reload": ["1H_Ranged_Reload", "Ranged_1H_Reload", "Reload", "Pistol_Reload"], "summon": ["Spellcast_Summon", "Ranged_Magic_Summon", "Spellcast_Raise", "Ranged_Magic_Raise"], "chant": ["Spellcasting", "Ranged_Magic_Spellcasting"],
    "guard_idle": ["Idle_Attacking", "Attacking_Idle", "Attack_Idle", "2H_Melee_Idle", "Melee_2H_Idle", "Idle_Combat", "Idle_Sword"], "sad": ["Defeat"], "taunt": ["Taunt", "Skeletons_Taunt", "Flexing", "No"], "spawn": ["Spawn_Ground_Skeletons", "Skeletons_Spawn_Ground", "Spawn_Ground"], "wake": ["Skeletons_Awaken_Floor", "Lie_StandUp"],
    "walk_back": ["Walking_Backwards", "Walk_Back", "Run_Back", "Tank_Backwards"], "left": ["Running_Strafe_Left", "Run_Left", "Tank_TurningLeft"], "right": ["Running_Strafe_Right", "Run_Right", "Tank_TurningRight"],
    "dodge_left": ["Dodge_Left", "DashLeft"], "dodge_right": ["Dodge_Right", "DashRight"], "dodge_back": ["Dodge_Backward", "Dodge_Backwards", "DashBack"], "crawl": ["Crawling", "Crawl", "ZombieCrawl"], "sit_chair": ["Sit_Chair_Idle", "Sitting_Idle_Loop"],
    "chop": ["Chopping"], "dig": ["Digging"], "hammer": ["Hammering"], "mine": ["Pickaxing"], "saw": ["Sawing"], "fish": ["Fishing_Idle"], "fish_cast": ["Fishing_Cast"], "work": ["Working_A"], "interact": ["Interact"], "use": ["Use_Item"], "dance": ["Dance", "Dance_Loop"],
    "yes": ["Yes"], "no": ["No"], "talk": ["Idle_Talking_Loop"], "push": ["Push_Loop"], "open": ["Open", "Chest_Open"], "close": ["Close", "Chest_Close"], "opened": ["Idle_Open", "Chest_Idle_Open", "Chest_Opened"], "on": ["Lever_On", "On"], "off": ["Lever_Off", "Off"], "bounce": ["Bouncer_Bounce", "Bounce"], "activate": ["SpikeTrap_Activate", "Activate"], "swim_fast": ["Swim_Fast"], "reload_gun": ["Reload"], "slide_gun": ["Slide"], "run_shoot": ["Run_Shoot", "Run_Gun_Shoot"], "run_gun": ["Run_Gun"], "charge": ["Charging", "Charge"], "look": ["Look"],
    "drive": ["Driving_Loop"], "crouch": ["Crouching", "Crouch_Idle_Loop", "Duck"],
}
# collected figures whose movements have names of their own, or none at all (then the file's name says what it shows; all seen in pictures): by the letters at their end
MORE = {
    "af28cc41 061697e3 b191c3e0 b28fe049 dc6e3599 6b91be2a 82ada91f 844ba0cf abc35c5c 1684014e 4a711a40 97c552b0 ae083170 30203bf3": "fly",
    "1049ca24 b621ec88 2ce6e525 2d664e98 64adc2e5 665ab731 77730298 77b7c7c3 f77876d8 7932cf65 849e2d70 eee90d91 f0a53b38 f1529842 63b680d7 c6e739fc": "swim",
    "ffd55e32 17a2a56e 6650f4cd 0242fe38 2705e748 2e2fc883 3883b063 913f50d2 40e2de1d 733afd85": "walk",
    "dab3f156 7ab75a9c f3effd0b": "run",
    "79ef2c76 495d374a f71b5e7f 240e658c be3cbcb6": "idle",
    "783fcb78": dict(idle="IdleNorm", walk="WalkCycle", sit="IdleSit"), "311de15c": dict(walk="move", attack1="attack01", attack2="attack02", heavy="special01", hit="damage", die="down", block="guard", cheer="win"),
    "f523dae0": dict(idle="0_Idle", walk="1_Walk", attack1="3_Attack", hit="4_GetHit", die="5_Die"), "1eda2e7c": dict(idle="0_Idle", walk="1_Walk", attack1="3_Attack", hit="4_GetHit"),
    "bf19db99": dict(idle="MechIddle", walk="MechWalk", hit="MechHurt1", jump="MechJump", die="MechKnockdown"),
    "3f97fc43": dict(idle="IdleNormal", walk="WalkFWD", run="RunFWD", attack1="Attack01", attack2="Attack02", hit="GetHit", guard_idle="IdleBattle", walk_back="WalkBWD"), "8bb433df": dict(idle="IdleAnimation", walk="WalkingAnimation", die="DieAnimation"),
    "74493f72": dict(idle="spider.stand", walk="spider.walkwalk"), "3f5f7d12": dict(land="landing", shoot="gun_firing", aim="gun_pointing", climb="climb_up", reload="gun_reload"), "39f97fe5": dict(walk="Fox_Walk_InPlace", run="Fox_Run_InPlace", walk_back="Fox_Walk_Back_InPlace", attack1="Fox_Attack_Paws", attack2="Fox_Attack_Tail"),
    "832a54d3": dict(hit="hurt", roll="dash"), "1edb8ced": dict(attack1="melee"), "c6baa697": dict(eat="sniffing"), "73ef58af": dict(walk="Walk_InPlace", run="Run_InPlace", die="FallingBack"),
}
MORE = {t: v for k, v in MORE.items() for t in k.split()}
# The Universal Animation Library: every two-legged figure takes from here what its own pack does not give it
UAL = {
    "idle": ["Idle_Loop"], "walk": ["Walk_Loop"], "run": ["Jog_Fwd_Loop"], "sprint": ["Sprint_Loop"], "sneak": ["Crouch_Fwd_Loop"], "jump": ["Jump_Start"], "fall": ["Jump_Loop"], "land": ["Jump_Land"], "roll": ["Roll"], "hit": ["Hit_Chest"], "die": ["Death01"],
    "attack1": ["Sword_Regular_A"], "attack2": ["Sword_Regular_B"], "attack3": ["Sword_Regular_C"], "heavy": ["Sword_Attack"], "block": ["Idle_Shield_Loop"], "cast": ["Spell_Simple_Shoot"], "shoot": ["Pistol_Shoot"], "aim": ["Pistol_Aim_Neutral"], "pick": ["PickUp_Table"], "throw": ["OverhandThrow"],
    "carry": ["Walk_Carry_Loop"], "swim": ["Swim_Fwd_Loop"], "sit": ["Sitting_Idle_Loop"], "cheer": ["Dance_Loop"], "sleep": ["LayToIdle"], "eat": ["Consume"], "talk": ["Idle_Talking_Loop"], "push": ["Push_Loop"], "drive": ["Driving_Loop"], "guard_idle": ["Sword_Idle"], "punch": ["Punch_Cross"], "reload": ["Pistol_Reload"],
    "chop": ["TreeChopping_Loop"], "work": ["Fixing_Kneeling"], "slide": ["Slide_Loop"], "combo": ["Sword_Regular_Combo"], "crouch": ["Crouch_Idle_Loop"], "interact": ["Interact"], "open": ["Chest_Open"], "float": ["Swim_Idle_Loop"], "yes": ["Yes"], "no": ["Idle_No_Loop"], "dig": ["Farm_Harvest"], "torch": ["Idle_Torch_Loop"],
}
UAL_FILES = ["quaternius/universal_animation_library_2/UAL2_Standard.glb", "quaternius/universal_animation_library/UAL1_Standard.glb"]
# creatures that take their movements from files they share
K = "kaykit/character_animations_1.1/"
SHARED = {
    "kaykit_medium": dict(files=[K + f"Rig_Medium/Rig_Medium_{x}.glb" for x in ("MovementBasic", "MovementAdvanced", "General", "CombatMelee", "CombatRanged", "Simulation", "Special", "Tools")], body=2.2),
    "kaykit_large": dict(files=[K + f"Rig_Large/Rig_Large_{x}.glb" for x in ("MovementBasic", "MovementAdvanced", "General", "CombatMelee", "Simulation", "Special")], body=3.6),
}
SHARED["kaykit_bones"] = dict(SHARED["kaykit_medium"], first={"walk": ["Skeletons_Walking"], "die": ["Skeletons_Death"], "idle": ["Skeletons_Idle"], "taunt": ["Skeletons_Taunt"], "spawn": ["Skeletons_Spawn_Ground"], "wake": ["Skeletons_Awaken_Floor"]})
SHARED["kaykit_medium"]["first"] = {"sprint": ["Running_B"], "idle": ["Idle_A"]}


def family(r):
    f = r["file"]
    if not r["rigged"]:
        return ""
    if f.startswith("kaykit/adventurers_") or f.endswith("Mannequin_Medium.glb"):
        return "kaykit_medium"
    if f.endswith("Mannequin_Large.glb"):
        return "kaykit_large"
    if f.startswith("kaykit/skeletons_1.0"):
        return "kaykit_bones"
    return ""


# hand-held things baked into a figure: kept are those that suit it
GUNS = {"Revolver", "Sniper", "Revolver_Small", "Pistol", "SMG", "GrenadeLauncher", "ShortCannon", "Shotgun", "Sniper_2", "RocketLauncher", "AK", "Shovel", "Knife_2", "Knife_1"}
DROP = {
    "adventurers_1.0/characters/Barbarian": ["2H_Axe", "1H_Axe_Offhand", "Mug", "Barbarian_Round_Shield"], "adventurers_1.0/characters/Knight": ["1H_Sword_Offhand", "Rectangle_Shield", "Round_Shield", "Spike_Shield", "2H_Sword"],
    "toonshootergamekit/Character_Enemy": GUNS - {"AK"}, "toonshootergamekit/Character_Hazmat": GUNS - {"Shotgun"}, "toonshootergamekit/Character_Soldier": GUNS - {"SMG"},
    "adventurers_1.0/characters/Mage": ["Spellbook", "Spellbook_open", "1H_Wand"], "adventurers_1.0/characters/Rogue": ["Knife_Offhand", "1H_Crossbow", "2H_Crossbow", "Throwable"], "adventurers_1.0/characters/Rogue_Hooded": ["Knife_Offhand", "1H_Crossbow", "2H_Crossbow", "Throwable"],
}


# Which way things look in their files, where it is not to the front as in all the others (seen on the sheets): the packs by id, the collected ones by the letters at their end
LOOK_LEFT = """
    01f2e8a6 0416f308 090772a1 0a84c1c1 0e189bc8 0f12b822 14749419 14fe03d7 1586710e 177b3adc 20ef523b 259aa716 260bd2ab 27ce91e2 27e7637f 2d664e98 2d69b813 304bcb95 34d4e9d8 356a3acb 3f7be769
    42624411 4f476423 59e9c369 5bbed2de 63cbe44a 67b5720f 683cbf72 6b16309d 71243ecf 719224df 727bd894 8239a2b8 84cd8adb 84d7315b 890ba220 9007fd1d 95c72bc7 9776fff2 9aa37ce8 9b526e57 9fbd8acf
    a2f48779 a33f6e51 a89b49b3 animatedtanks/tank animatedtanks/tank2 animatedtanks/tank3 animatedtanks/tank4 b6d5e398 ba8b7a59 bd51ffc4 c2237b03 cdb44565 cddd1a1d ce07bc73 d02e753d d27ecbc7
    d4d902a5 dab3f156 db4460e6 dcc1b54a dd63402d e0755e38 e08bb2e7 e5ffc821 e9713d8e eb41c649 f1529842 f1d1eb1f f2962a9d f3a18faf f6e9c689 fe97d02d fea999c1 ff071d96
    modulartrain/cargotrain_coalcontainer modulartrain/cargotrain_container modulartrain/cargotrain_front modulartrain/cargotrain_wagon modulartrain/cargotrain_wagonempty
    modulartrain/cargotrain_wagonopencontainer modulartrain/highspeed_front modulartrain/highspeed_wagon modulartrain/locomotive_coaltender modulartrain/locomotive_front
    modulartrain/locomotive_passengerwagon modulartrain/locomotive_wagon pirate_kit/prop_cannon pirate_kit/prop_fish_mackerel pirate_kit/prop_fish_tuna pirate_kit/ship_large
    pirate_kit/ship_small publictransport/bus publictransport/schoolbus sushirestaurantkit/dead_fish sushirestaurantkit/dead_flounder sushirestaurantkit/dead_mackerel
    sushirestaurantkit/dead_salmon sushirestaurantkit/dead_tuna"""
LOOK_RIGHT = """
    061ae543 06db7f1b 0b7cdd53 0bfaf902 0e0d2153 0f5b12ea 1049ca24 11d5f3da 160345df 17ab00cb 19123e0a 197dd882 1d7b005b 222d072c 2761f326 278d7637 278fc1e0 2901c4f0 3160c6c5 322850e9 3289a66b
    3453f98f 3770bb02 38a3b1f8 45076905 49c9823c 4a22e018 4a711a40 4cc60fa6 4d403792 4fe2b072 524e3301 5434e9c5 58b6dca1 634c3a05 6671c502 692d4d15 6dcd0166 734528a2 78996f6b 7932cf65 79bd16a8
    79ef2c76 80eb41d0 84ca7f75 88fbad9f 8ab56077 90e0e8cb 914d1dfc 935cd42b 93868236 9c130e43 9da4203c a71c7c85 a938d952 ac2571d5 b11b66f2 b7c5cacd bb8b8dab c0165f18 c0dcebcb c1c05eb6 cadb1e5e
    cce39de2 cd97e1e0 cec5f375 d89f7d5a e05d043c e43c9047 e6b12965 f033545b f7e2e485 f7e3e961 fef7c196 ultimate_modular_ruins/cart ultimatefood/fish vehicles_transport/dutch_ship_large_01
    vehicles_transport/dutch_ship_medium"""
LOOK_BACK = """
    0242fe38 12e0d1b6 25392b75 25dd37fa 28680106 2943470a 3883b063 477f00bc 60630a95 61abe4aa 6392ece3 6c5bd43d 733afd85 7b2082e5 801f5d27 99a2abc1 b5ac89e4 ca123df9 dfa314a5 e443d31d e9efb0df
    f25a052b f3effd0b fed41335 ffd55e32 publictransport/bicycle"""
TURN = {i: d for some, d in ((LOOK_LEFT, 90), (LOOK_RIGHT, -90), (LOOK_BACK, 180)) for i in some.split()}
# what some truly are
KINDS = {"rock_cliff/aerial_grass_rock_diff": "grass", "rocky_ground/rocky_terrain_02_diff": "grass", "grass/withered_grass_diff": "dry grass", "grass/grass_path_2_diff": "grass path", "grass/grass_path_3_diff": "grass path"}
# what a thing is called in the catalog where the lists of the makers mislead (its size still goes by the first name)
CALLED = {
    "modular_character_outfits_fantasy/male_peasant": "outfit", "modular_character_outfits_fantasy/male_ranger": "outfit", "modular_character_outfits_fantasy/female_peasant": "outfit", "modular_character_outfits_fantasy/female_ranger": "outfit",
    "universal_base_characters/superhero_male_fullbody": "bare man", "universal_base_characters/superhero_female_fullbody": "bare woman", "ultimate_animated_characters/basecharacter": "bare man",
    "ultimate_animated_characters/cow": "cow man", "ultimate_animated_characters/pug": "pug man", "pirate_kit/characters_skeleton_headless": "headless skeleton",
    "zombieapocalypsekit/wooden_bat_barbed": "baseball bat", "zombieapocalypsekit/wooden_bat_saw": "baseball bat", "leisure/baseball_bat": "baseball bat", "ultimate_monsters/squidle": "squid monster",
    "cute_monsters/mushroom": "mushroom monster", "ultimate_monsters/mushroomking": "mushroom monster", "ultimate_monsters/mushnub": "mushroom monster", "ultimate_monsters/mushnub_evolved": "mushroom monster",
    "cute_monsters/cactus": "cactus monster", "ultimate_monsters/cactoro": "cactus monster", "ultimate_monsters/cactoro_2aed": "cactus monster", "cute_monsters/skull": "skull monster", "ultimate_platformer/skull": "skull monster",
    "ultimate_monsters/fish": "fish monster", "ultimate_monsters/fish_8ce4": "fish monster",
}
LIFELESS = {"boots", "hair", "beard", "eyebrows", "teddy bear", "tank", "shirt", "trousers", "sleeves", "hood"}  # some of these have bones, but nobody expects them to walk
OWN = ["6392ece3", "c1c05eb6", "3637b7c3", "c06f1a5c"]  # built like people, but the movements of others look wrong on them
# left out: broken, or with a piece of ground or water around them
SPOILT = """
    09573fbc 28086388 45815482 64ad49b1 79bd16a8 9f8f0885 b6e26ddc ce0d5eb8 d22e3dc9 e185c3fd f2235c31"""


# ---- reading what there is -----------------------------------------------------------------------------------------
def rows():
    out, seen = [], set()
    for s in SOURCES:
        f = RAW / s / "index.jsonl"
        if not f.exists():
            continue
        for line in open(f):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue  # still being written
            r["source"] = s
            r["what"] = "sky" if r["file"].endswith((".hdr", ".exr")) else "surface" if r.get("files") or r["file"].endswith(".jpg") else "font" if r["file"].endswith((".ttf", ".otf")) else "icon" if r["file"].endswith((".svg", ".png")) else "model"
            r["id"] = name(r)
            r["kind"] = KINDS.get(r["id"], ("board game " if r["id"].startswith("board_game_bits/") else "") + r["kind"])
            if r["id"] in seen:
                r["id"] += "_" + hashlib.sha1(r["file"].encode()).hexdigest()[:4]
            seen.add(r["id"])
            if r["what"] == "model" and (r.get("kind") == "animation library" or tail(r["id"]) in SPOILT.split()):
                continue
            out += split(r)
    return out + people(out)


def tail(i):
    """The letters a collected thing has at its end, or its whole id."""
    m = re.search(r"_([0-9a-f]{8})$", i)
    return m[1] if m else i


def split(r):
    """Some files hold several plants or stones side by side (their parts end in _a, _b or _01, _02): each becomes a thing of its own."""
    parts = r.get("parts") or []
    ends = [re.search(r"(?:_([a-z])|_?(\d\d?))(?:_LOD0)?$", p["node"]) for p in parts]
    if r.get("rigged") or not all(ends) or len({e[1] or e[2] for e in ends}) < 2:
        return [r]
    most = max(parts, key=lambda p: p["size"][0] * p["size"][2])["size"]
    if max(r["size"][0] / (most[0] + 1e-3), r["size"][2] / (most[2] + 1e-3)) < 1.35:  # they lie on or in each other: one thing
        return [r]
    by = defaultdict(list)
    for p, e in zip(parts, ends):
        by[e[1] or e[2]].append(p)
    return [dict(r, id=f"{r['id']}_{k}", part=[p["node"] for p in v], size=max((p["size"] for p in v), key=max), tris=sum(p["tris"] for p in v)) for k, v in list(by.items())[:8]]


def people(rs):
    """Whole persons out of clothes, a head and hair that share the same bones; they can do everything."""
    q = "quaternius/"
    clothes, body, hair = q + "modular_character_outfits_fantasy/outfits/{}_{}.gltf", q + "universal_base_characters/characters/Superhero_{}_FullBody.gltf", q + "universal_base_characters/hair_rigged/{}.gltf"
    base = next((r for r in rs if r["file"] == clothes.format("Male", "Ranger")), None)
    if not base:
        return []
    brown, black, blond, red, grey = "#6b4630", "#2a2320", "#d9b065", "#a5472a", "#b9b6b0"
    out = []
    for name_, sex, wear, hood, tops in [
        ("ranger_man", "Male", "Ranger", True, [("Hair_Beard", brown)]), ("ranger_man_2", "Male", "Ranger", False, [("Hair_SimpleParted", black)]), ("ranger_man_3", "Male", "Ranger", False, [("Hair_Buzzed", grey), ("Hair_Beard", grey)]),
        ("ranger_woman", "Female", "Ranger", True, []), ("ranger_woman_2", "Female", "Ranger", False, [("Hair_Long", red)]), ("ranger_woman_3", "Female", "Ranger", False, [("Hair_Buns", blond)]),
        ("villager_man", "Male", "Peasant", True, [("Hair_SimpleParted", brown)]), ("villager_man_2", "Male", "Peasant", True, [("Hair_Buzzed", black)]), ("villager_man_3", "Male", "Peasant", True, [("Hair_SimpleParted", grey), ("Hair_Beard", grey)]),
        ("villager_woman", "Female", "Peasant", True, [("Hair_Long", brown)]), ("villager_woman_2", "Female", "Peasant", True, [("Hair_Buns", red)]), ("villager_woman_3", "Female", "Peasant", True, [("Hair_Long", blond)]),
    ]:
        add = [dict(file=str(RAW / body.format(sex)), only=["Head", "neck_01"], brow=tops[0][1] if tops else brown)] + [dict(file=str(RAW / hair.format(h)), colour=c) for h, c in tops]
        out.append(dict(base, file=clothes.format(sex, wear), id="people/" + name_, kind="man" if sex == "Male" else "woman", words=["person", "human", wear.lower(), "hero" if wear == "Ranger" else "villager", "archer" if wear == "Ranger" else "farmer", "hooded" if hood and wear == "Ranger" else "hair", "fantasy", "medieval"],
                        add=add, tall=1.78 if sex == "Male" else 1.7, dropped=[] if hood else [f"{sex}_Ranger_Head_Hood"]))
    return out


def name(r):
    p = Path(r["file"])
    parts = [x for x in p.parts[1:-1] if x not in ("characters", "items", "models", "scans", "surfaces", "skies", "buildings", "decoration", "tiles", p.stem)]
    stem = re.sub(r"__[A-Za-z0-9_-]{8,12}$", "", p.stem)  # the letters some collections add
    stem = re.sub(r"_[124]k$", "", stem)
    return re.sub(r"[^a-z0-9_./-]+", "_", "/".join([parts[0] if parts else r["source"], stem]).lower())


def recipe(r):
    """What to do with one raw model."""
    j = dict(do="model", id=r["id"], file=str(RAW / r["file"]), out=f"res://lib/{r['source']}/{r['id']}.scn", turn=180 + TURN.get(tail(r["id"]), 0), pivot="keep", big=1024, style=r["style"])
    if r.get("part"):
        j["part"] = r["part"]
    if r["source"] == "home":
        j["most"] = 12000
    if r["kind"] == "truck" and "pickup" in r["id"]:
        r["kind"] = "pickup truck"
    kind, size = r["kind"], r.get("size") or [1, 1, 1]
    pack = Path(r["file"]).parts[1]
    small = max(size) if r["source"] in ("polyhaven", "home") else 0
    fam = family(r)
    drop = DROP.get(r["file"].split("/", 1)[1].rsplit(".", 1)[0], [])
    if drop or fam:
        j["drop"] = sorted(drop)
    if tail(r["id"]) in OWN:
        j["own"] = True
    if pack == "block_bits":
        r["kind"] = kind = kind if kind.endswith("block") else kind + " block"
    if fam:
        j.update(share=f"res://lib/clips/{fam}.res", body=SHARED[fam]["body"], tall=PERSON if "large" not in fam else 2.7)
        return j
    if r["rigged"] or r["clips"]:
        j["clips"] = MOVES
        more = MORE.get(tail(r["id"]))
        if isinstance(more, str):  # its one movement; when there are several, the first
            more = {more: next(str(x) for x in r["clips"]).split("|")[-1]}
        if more:
            j["clips"] = {**MOVES, **{p: [n.replace(".", "_")] + MOVES.get(p, []) for p, n in more.items()}}  # the engine writes _ for a dot
    if pack in ("ultimate_animated_characters", "animated_robot"):
        j["lost"] = True
    if re.search(r"\b(tree|bamboo)$", kind) and kind != "family tree":
        j["trunk"] = True
    if "add" in r:
        j.update(add=r["add"], tall=r["tall"], drop=r["dropped"], clips=MOVES)
        return j
    whole = pack in WHOLE and not r["rigged"]
    unit = PACKS.get(pack, PACKS.get(r["source"], 1.0))
    word = " ".join([kind, r["id"].split("/")[-1].replace("_", " ")])
    bigger = 0.75 if re.search(r"\b(small|little|mini)\b", word) else 1.25 if re.search(r"\b(large|big|tall|huge)\b", word) else 1.0
    if r["source"] in ("polyhaven", "home") or r.get("true_size"):
        j["scale"] = 1.0
        j["big"] = 512 if small < 0.35 else 1024
    elif whole:
        j["scale"] = unit
    elif kind == "rock":  # as different as they are, but none like a house
        j["long"] = min(max(max(size) * unit, 0.4), 2.2)
    elif kind in GRID and r["source"] != "objaverse":
        j["scale"] = 1.0
    elif kind in GRID:
        j["tall"] = {"door": 2.1, "wall": 2.6, "window": 1.4, "gate": 3.0, "bridge": 2.4, "stairs": 2.6, "tunnel": 4.0, "pillar": 3.5, "button": 0.2, "road barrier": 1.0, "bars": 2.4}.get(kind, 2.0)
    elif kind in TALL:
        j["tall"] = TALL[kind] * (1.0 if r["rigged"] else bigger)
        wide = j["tall"] * max(size) / max(size[1], 1e-3)
        if not r["rigged"] and kind not in ("fence", "hedge") and wide > 2.8 * USUAL.get(kind, wide):  # a lid is no crate: such a flat one would get far too wide
            del j["tall"]
            j["long"] = 1.6 * USUAL[kind]
    elif kind in LONG:
        j["long"] = LONG[kind] * bigger
    elif r["rigged"]:
        j["tall"] = PERSON
    else:
        j["scale"] = unit
    return j


USUAL = {}  # kind -> how long its things usually are when they are as high as they should be


def usual(rs):
    by = defaultdict(list)
    for r in rs:
        if r["what"] == "model" and r["kind"] in TALL and not r["rigged"] and r["source"] not in ("polyhaven", "home") and Path(r["file"]).parts[1] not in WHOLE and r.get("size"):
            by[r["kind"]].append(TALL[r["kind"]] * max(r["size"]) / max(r["size"][1], 1e-3))
    USUAL.update({k: round(sorted(v)[len(v) // 2], 2) for k, v in by.items() if len(v) > 3})


def picture_jobs(r):
    """A surface comes in four looks: as photographed, as painted, as in a cartoon, as in an old game."""
    f, out = r.get("files") or {"albedo": r["file"]}, []
    for look in LOOKS if r["kind"] != "window view" else ["real"]:
        for part, kind in (("albedo", "colour"), ("normal", "normal"), ("arm", "plain")):
            if part in f and (look in ("real", "painted") or part == "albedo"):
                more = dict(dict(shape=str(RAW / f["arm"])) if "arm" in f else {}, of=r["kind"], v=4) if look == "toon" else dict(of=r["kind"], v=2) if r["kind"] in ("grass", "moss") and part == "albedo" else {}
                out.append(dict(more, do="picture", id=f"{r['id']}:{look}:{part}", raw=str(RAW / f[part]), look=look, part=part, kind=kind, big=1024 if look == "real" else 512 if look != "retro" else 64, out=f"res://lib/tex/{r['id'].replace('/', '_')}_{look}_{part}.res"))
    return out


def jobs(rs):
    usual(rs)
    out = [dict(do="master", id="clips/master", files=[str(RAW / f) for f in UAL_FILES], out="res://lib/clips/master.scn", clips=UAL)] if all((RAW / f).exists() for f in UAL_FILES) else []
    out += [dict(do="clips", id="clips/" + k, files=[str(RAW / f) for f in v["files"]], out=f"res://lib/clips/{k}.res", clips={p: v.get("first", {}).get(p, []) + n for p, n in MOVES.items()}) for k, v in SHARED.items() if all((RAW / f).exists() for f in v["files"])]
    for r in rs:
        if r["what"] == "model":
            out.append(recipe(r))
        elif r["what"] == "surface":
            out += picture_jobs(r)
        elif r["what"] == "sky":
            out.append(dict(do="picture", id=r["id"], raw=str(RAW / r["file"]), look="sky", kind="sky", big=2048, out=f"res://lib/tex/sky_{r['id'].split('/')[-1]}.res", light=light_of(r), v=3))
        elif r["what"] == "icon":
            out.append(dict(do="picture", id=r["id"], file=str(RAW / r["file"]), kind="icon", big=128, out=f"res://lib/icons/{r['id'].split('/')[-1]}.res"))
        elif r["what"] == "font":
            out.append(dict(do="font", id=r["id"], file=str(RAW / r["file"]), out=f"res://lib/fonts/{r['id'].split('/')[-1]}.res"))
    return out


def light_of(r):
    """How much light a sky gives (1.1: a bright day), and how dark or bright the open sky itself may look: all skies can be used with the same settings."""
    w = " ".join(r["words"]).lower()
    if ("night" in w or "moon" in w) and "sunset" not in w:
        return [0.12, 0.02, 0.07]
    if any(x in w for x in ("sunset", "sunrise", "dusk", "dawn", "twilight")):
        return [0.8, 0.22, 0.6]
    return [0.6, 0.15, 0.5] if "indoor" in w else [1.1, 0.36, 0.75]


# ---- pictures of surfaces and skies --------------------------------------------------------------------------------
LOOKS = ["real", "painted", "toon", "retro"]


def wrapped(a, f, n=64):
    """f done so that the picture still fits its own other side"""
    import cv2

    return f(cv2.copyMakeBorder(a, n, n, n, n, cv2.BORDER_WRAP))[n:-n, n:-n]


def draw(j):
    """Prepares one picture for the converter. -> facts for the catalog"""
    import cv2
    import numpy as np

    to = BUILT / "work" / (hashlib.sha1(j["id"].encode()).hexdigest()[:16] + (".hdr" if j["kind"] == "sky" else ".png"))
    j["file"] = str(to)
    if j["kind"] == "sky":
        return sky(j, to)
    a = cv2.imread(j["raw"], cv2.IMREAD_COLOR)
    if a is None:
        return dict(bad="cannot read")
    look, part = j["look"], j["part"]
    if j.get("of") in ("grass", "moss") and part == "albedo" and look != "toon":
        a = greener(a)
    if look == "painted":
        a = cv2.resize(a, (512, 512), interpolation=cv2.INTER_AREA)
        if part == "albedo":
            a = wrapped(a, lambda x: cv2.pyrMeanShiftFiltering(cv2.bilateralFilter(x, 7, 40, 5), 7, 24))
            a = richer(a, 1.25, 1.08)
        else:
            a = wrapped(a, lambda x: cv2.GaussianBlur(x, (0, 0), 2.0))
            if part == "normal":
                a = np.clip(128 + (a.astype(np.float32) - 128) * (0.8, 0.8, 1), 0, 255).astype(np.uint8)
    elif look == "toon":
        a = toon(a, cv2.imread(j["shape"], cv2.IMREAD_COLOR) if j.get("shape") else None, j["of"], int(hashlib.sha1(j["id"].encode()).hexdigest()[:4], 16) / 65535)
    elif look == "retro":
        a = cv2.resize(a, (64, 64), interpolation=cv2.INTER_AREA)
        a = richer(a, 1.3, 1.1)
        v = a.reshape(-1, 3).astype(np.float32)
        cv2.setRNGSeed(1)
        _, l, c = cv2.kmeans(v, 14, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0), 1, cv2.KMEANS_PP_CENTERS)
        a = c[l[:, 0]].reshape(64, 64, 3).clip(0, 255).astype(np.uint8)
    cv2.imwrite(str(to), a, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    return dict(shade=[round(float(x) / 255, 3) for x in a.reshape(-1, 3).mean(0)[::-1]]) if part == "albedo" else {}


def toon(a, arm, kind="", luck=0.5):
    """A few clear tones that follow the stones, planks or tufts, in fresh colours."""
    import cv2
    import numpy as np

    n = 512
    a = cv2.resize(a, (n, n), interpolation=cv2.INTER_AREA)
    even = lambda x: (x - x.mean()) / (x.std() + 1e-3)
    l = cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32)
    l = l - 0.7 * wrapped(l, lambda x: cv2.GaussianBlur(x, (0, 0), 48), 160)
    deep = float(np.clip(wrapped(l, lambda x: cv2.GaussianBlur(x, (0, 0), 3)).std() / 13, 0.22, 1.0))  # flat things stay nearly flat
    l = even(l)
    if arm is not None:  # the gaps are where little light gets in
        ao = cv2.resize(arm, (n, n), interpolation=cv2.INTER_AREA)[:, :, 2].astype(np.float32)
        if ao.std() > 2:
            l = even(l + 0.9 * even(ao))
            deep = max(deep, float(np.clip(wrapped(ao, lambda x: cv2.GaussianBlur(x, (0, 0), 3)).std() / 16, 0, 1.0)))
    g = np.clip(128 + 42 * l, 0, 255).astype(np.uint8)
    g = wrapped(g, lambda x: cv2.medianBlur(cv2.bilateralFilter(cv2.medianBlur(x, 7), 15, 60, 9), 9))
    cuts = [np.percentile(g, q) for q in (11, 36, 76)]
    tone = np.full((n, n), 0.60, np.float32)
    for c, v in zip(cuts, (0.80, 1.0, 1.13)):
        tone[g > c] = v
    tone = wrapped(tone, lambda x: cv2.GaussianBlur(x, (0, 0), 1.3))
    base = wrapped(a, lambda x: cv2.GaussianBlur(x, (0, 0), 14), 64).astype(np.float32)
    base = 0.45 * base + 0.55 * a.reshape(-1, 3).mean(0)
    light = base.max(-1).mean() / 255
    base = richer(np.clip(base * min(1.45, max(1.0, 0.56 / (light + 1e-3))), 0, 255).astype(np.uint8), 1.32, 1.05).astype(np.float32)
    if kind in ("grass", "moss"):  # fresh greens
        base = 0.25 * base + 0.75 * np.array([(72, 172, 104), (58, 158, 128), (92, 160, 78), (60, 186, 140), (84, 140, 92)][int(luck * 4.99)], np.float32)
    tone = 1 + (tone - 1) * deep * (0.5 if kind in ("snow", "sand", "plaster", "concrete", "dirt", "mud", "forest floor", "rocky ground", "asphalt", "moon ground") else 1.0)
    out = base * tone[..., None]
    out += (1 - np.clip(tone, 0, 1))[..., None] * np.array([22, 6, 0], np.float32)  # shadows a little bluer
    return np.clip(out, 0, 250).astype(np.uint8)


def draw_it(j):
    return draw(j), j["file"]


def greener(a):
    """The photographs of grass are nearly all of dry grass: turned to a fresh green, and none too dark."""
    import cv2
    import numpy as np

    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32)
    dry = np.clip(1 - np.abs(h[..., 0] - 20) / 24, 0, 1) ** 0.5  # yellow and brown
    h[..., 0] += dry * (40 + 0.35 * (h[..., 0] - 20) - h[..., 0])
    h[..., 1] = np.clip(h[..., 1] * 1.2 + 18, 0, 215)
    h[..., 2] = np.clip(h[..., 2] * np.clip(108 / h[..., 2].mean(), 0.85, 1.5), 0, 245)
    return cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)


def richer(a, colour, light):
    import cv2
    import numpy as np

    h = cv2.cvtColor(a, cv2.COLOR_BGR2HSV).astype(np.float32)
    h[..., 1] = np.clip(h[..., 1] * colour, 0, 235)
    h[..., 2] = np.clip(h[..., 2] * light, 0, 245)
    return cv2.cvtColor(h.astype(np.uint8), cv2.COLOR_HSV2BGR)


def sky(j, to):
    """Finds the sun, takes it out of the picture (a light does its work) and brings all skies to one brightness."""
    import cv2
    import numpy as np

    a = cv2.imread(j["raw"], cv2.IMREAD_ANYDEPTH | cv2.IMREAD_COLOR)
    if a is None:
        return dict(bad="cannot read")
    a = np.nan_to_num(a[..., ::-1].astype(np.float64), posinf=1e4)
    h, w = a.shape[:2]
    v, u = np.meshgrid((np.arange(h) + 0.5) / h * np.pi, (np.arange(w) + 0.5) / w * 2 * np.pi, indexing="ij")
    way = np.stack([np.sin(u) * np.sin(v), np.cos(v), -np.cos(u) * np.sin(v)], -1)  # as the engine lays the picture around us
    solid = np.sin(v) * (np.pi / h) * (2 * np.pi / w)
    lum = a @ np.array([0.2126, 0.7152, 0.0722])
    up = way[..., 1] > 0
    soft = cv2.GaussianBlur(np.where(up, lum, 0), (0, 0), 3)
    i, k = np.unravel_index(soft.argmax(), soft.shape)
    near = way @ way[i, k] > np.cos(np.radians(9))
    level = np.median(lum[near])
    hot = near & (lum > max(3 * level, 0.08 * lum[near].max()))
    e = (a * solid[..., None])[hot].sum(0) if hot.any() else np.zeros(3)  # light that comes from the sun alone
    d = (way * (lum * solid)[..., None])[hot].sum(0) if hot.any() else way[i, k]
    d = d / (np.linalg.norm(d) + 1e-9)
    b = a.copy()
    cap = max(6 * np.percentile(lum[up], 97), 1e-3)
    b *= np.minimum(1.0, cap / np.maximum(lum, 1e-9))[..., None]
    amb = (b * (solid * np.maximum(way[..., 1], 0))[..., None]).sum((0, 1)) / np.pi
    power = float(e.max() / np.pi)
    open_ = (way[..., 1] > 0.12) & (way @ d < np.cos(np.radians(25)))
    seen = max(float(np.percentile(lum[open_], 60)), 1e-6)
    all_, low, high = j["light"]
    given = float(amb @ [0.2126, 0.7152, 0.0722])
    k = float(np.clip(all_ / (given + power * max(d[1], 0.25) + 1e-9), low / seen, high / seen))
    c = e / max(e.max(), 1e-9) if e.max() > 0 else np.ones(3)
    power = min(power * k, 1.5 * all_)
    if power * max(d[1], 0.25) < 0.2 * all_:  # behind clouds, or gone: a soft light from where it is brightest, from higher up
        power = 0.4 * all_
        c = 0.5 + 0.5 * amb / max(amb.max(), 1e-9)
        flat_ = np.array([d[0], 0, d[2]]) / (np.hypot(d[0], d[2]) + 1e-6)
        up_ = np.radians(max(45.0, np.degrees(np.arcsin(np.clip(d[1], -1, 1)))))
        d = flat_ * np.cos(up_) + np.array([0, np.sin(up_), 0])
    ring = (np.abs(way[..., 1] - 0.06) < 0.05)
    flat = (b * k * (solid * ring)[..., None]).sum((0, 1)) / (solid * ring).sum()
    out = cv2.resize((b * k).astype(np.float32), (2048, 1024), interpolation=cv2.INTER_CUBIC).clip(0, None)
    cv2.imwrite(str(to), out[..., ::-1].copy())
    return dict(sun=[round(float(-x), 4) for x in d], sun_colour=[round(float(x), 3) for x in c], sun_power=round(float(power), 3), ambient=[round(float(x), 3) for x in amb * k], horizon=[round(float(x), 3) for x in flat], sun_height=round(float(np.degrees(np.arcsin(np.clip(d[1], -1, 1)))), 1))


# ---- doing it ------------------------------------------------------------------------------------------------------
def mark(j):
    """Changes when the raw file or what is to be done with it changes."""
    f = Path(j.get("raw") or j.get("file") or j["files"][0])
    s = f.stat() if f.exists() else None
    return hashlib.sha1(json.dumps([j, s and [s.st_size, int(s.st_mtime)], 1 if j["do"] == "picture" else TOOL if j["do"] == "model" and "clips" not in j and "share" not in j else [TOOL, LIFE]], sort_keys=True).encode()).hexdigest()[:16]


TOOL = 4  # one more when library_tool.gd makes something else out of the same job
LIFE = 8  # one more when only what moves comes out differently


def run(todo, at_once):
    done = BUILT / "done.jsonl"
    have = {}
    if done.exists():
        for line in open(done):
            o = json.loads(line)
            have[o["id"]] = o
    for j in todo:
        j["mark"] = mark(j)
    here = lambda j: BUILT / j["out"][len("res://lib/"):]
    left = [j for j in todo if have.get(j["id"], {}).get("mark") != j["mark"] or not here(j).exists() and "bad" not in have[j["id"]]]
    print(f"{len(todo)} things, {len(left)} to do", flush=True)
    for d in {here(j).parent for j in left} | {BUILT / "tex", BUILT / "work"}:
        d.mkdir(parents=True, exist_ok=True)
    marks = {j["id"]: j["mark"] for j in left}

    def one(k, some):
        facts = dict(zip([j["id"] for j in some if "raw" in j], drawers.map(draw_it, [j for j in some if "raw" in j]))) if any("raw" in j for j in some) else {}
        for j in some:
            if "raw" in j:
                facts[j["id"]], j["file"] = facts[j["id"]]
        a, b = BUILT / f"work/{os.getpid()}_{k}.json", BUILT / f"work/{os.getpid()}_{k}.jsonl"
        a.write_text(json.dumps(some))
        try:
            p = subprocess.run([str(RUNS / "bin/editor"), "--headless", "--path", str(BARE), "--script", "res://yard/library_tool.gd", "--", str(a), str(b)], capture_output=True, text=True, errors="replace", timeout=60 + 40 * len(some))
            err = [x for x in p.stderr.splitlines() if x.startswith(("ERROR", "SCRIPT ERROR", "USER ERROR")) and "PagedAllocator" not in x and "RID" not in x and "still in use" not in x and "ObjectDB" not in x]
        except subprocess.TimeoutExpired:
            err = ["took too long"]
        got = [json.loads(x) for x in open(b)] if b.exists() else []
        a.unlink(missing_ok=True)
        b.unlink(missing_ok=True)
        for o in got:
            o["mark"] = marks[o["id"]]
            o.update(facts.get(o["id"], {}))
        for j in some:
            if "raw" in j:
                Path(j["file"]).unlink(missing_ok=True)
        if got:
            with open(done, "a") as f:
                f.write("".join(json.dumps(o) + "\n" for o in got))
        missing = {j["id"] for j in some} - {o["id"] for o in got}
        if missing and len(some) > 1:  # one of them brought the engine down: find it
            again = [j for j in some if j["id"] in missing]
            half = len(again) // 2 or 1
            for i, q in enumerate([again[:half], again[half:]]):
                if q:
                    e2, _ = one(f"{k}_{i}", q)
                    err += e2
        elif missing:
            with open(done, "a") as f:
                f.write(json.dumps(dict(id=some[0]["id"], bad="brought the engine down", mark=some[0]["mark"])) + "\n")
        return err, len(got)

    drawers = ProcessPoolExecutor(at_once, mp_context=multiprocessing.get_context("forkserver")) if any("raw" in j for j in left) else None
    t, errs = time.time(), Counter()
    for part in ([j for j in left if j["do"] == "master"], [j for j in left if j["do"] == "clips"], [j for j in left if j["do"] not in ("master", "clips")]):
        if not part:
            continue
        n = max(1, min(24, len(part) // at_once + 1))
        size = lambda j: Path(j.get("raw") or j.get("file", "")).stat().st_size if Path(j.get("raw") or j.get("file", "")).is_file() else 0
        part.sort(key=lambda j: -size(j))
        groups = [part[i::max(1, -(-len(part) // n))] for i in range(max(1, -(-len(part) // n)))]
        with ThreadPoolExecutor(at_once) as pool:
            for e, _ in pool.map(lambda x: one(*x), enumerate(groups)):
                errs.update(re.sub(r"0x\w+|\d{4,}", "#", x)[:160] for x in e)
    print(f"took {time.time() - t:.0f} s")
    for e, n in errs.most_common(12):
        print(f"  {n} x {e}")
    # the newest answer for everything, once
    have = {}
    if done.exists():
        for line in open(done):
            o = json.loads(line)
            have[o["id"]] = o
        tmp = done.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(o) + "\n" for o in have.values()))
        tmp.rename(done)
    return have


def words_of(text):
    """Plain small words without the s of the many, as in lib.gd"""
    out = []
    for w in re.split(r"[\s_/.,-]+", text.lower()):
        w = w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w
        if w and w not in out:
            out.append(w)
    return out


def small(entries):
    """The same catalog for the engine (without who made it): lists to search in, and each entry as text that is read only when it is wanted."""
    codes, styles = ["model", "surface", "sky", "font", "icon"], ["toon", "painted", "real", "retro"]
    kinds_, words_, lines, at = [], [], [], [0]
    for e in entries:
        k = words_of(e["kind"])
        kinds_.append(" " + " ".join(k) + " ")
        words_.append(" " + " ".join(words_of(" ".join(e["words"]) + " " + e["id"] + " " + e["style"])) + " ")
        here = {k: v for k, v in e.items() if k not in ("id", "what", "words", "url", "by", "licence") and not (k == "style" and v in styles) and (v or k in ("file", "kind")) and v != [0, 0, 0]}
        lines.append(json.dumps(here, ensure_ascii=True, separators=(",", ":")).encode())
        at.append(at[-1] + len(lines[-1]))
    blocks = [bytes(codes.index(e["what"]) for e in entries), bytes(styles.index(e["style"]) if e["style"] in styles else 0 for e in entries), bytes(len(k.split()) for k in kinds_), struct.pack(f"<{len(at)}i", *at),
              "\n".join(kinds_).encode(), "\n".join(words_).encode(), "\n".join(e["id"] for e in entries).encode(), b"".join(lines)]
    tmp = BUILT / "catalog.bin.tmp"
    tmp.write_bytes(struct.pack("<8i", *map(len, blocks)) + b"".join(blocks))
    tmp.rename(BUILT / "catalog.bin")


def catalog(rs, have):
    out = []
    for r in rs:
        o = have.get(r["id"])
        base = dict(id=r["id"], what=r["what"], kind=r["kind"], words=[w for w in r["words"] if len(w) < 24], licence=r["licence"], by=r["by"], url=r["url"])
        if r["what"] == "surface":
            for look in LOOKS:
                p = {part: have.get(f"{r['id']}:{look}:{part}") for part in ("albedo", "normal", "arm")}
                if not p["albedo"] or "bad" in p["albedo"]:
                    continue
                at = lambda part: f"tex/{r['id'].replace('/', '_')}_{look}_{part}.res"
                metres = r["size"][0] if r.get("files") and r["size"][0] else 2.0
                out.append(dict(base, id=r["id"] if look == "real" else f"{r['id']}_{look}", style=look, size=[metres, 0, metres], colour=at("albedo"), normal=at("normal") if p["normal"] else "", arm=at("arm") if p["arm"] else "", shade=p["albedo"].get("shade"), clips=[], rigged=False))
            continue
        if not o or "bad" in o:
            continue
        if r["what"] == "sky":
            if {"midday", "afternoon", "morning"} & set(base["words"]) and not {"sunset", "sunrise", "night", "dusk", "dawn"} & set(base["words"]):
                base["words"].append("day")
            out.append(dict(base, style="real", file=f"tex/sky_{r['id'].split('/')[-1]}.res", size=[0, 0, 0], clips=[], rigged=False, **{k: o[k] for k in ("sun", "sun_colour", "sun_power", "sun_height", "ambient", "horizon") if k in o}))
            continue
        if r["what"] in ("icon", "font"):
            out.append(dict(base, style=r["style"], file=f"{r['what']}s/{r['id'].split('/')[-1]}.res", size=[0, 0, 0], clips=[], rigged=False))
            continue
        e = dict(id=r["id"], what=r["what"], file=f"{r['source']}/{r['id']}.scn", kind=r["kind"], words=[w for w in r["words"] if len(w) < 24], style=r["style"], size=o.get("size"), clips=o.get("clips", []), rigged=bool(o.get("bones") or o.get("clips")), tris=o.get("tris", 0),
                 licence=r["licence"], by=r["by"], url=r["url"])
        if o.get("body") and e["rigged"]:
            e["body"] = o["body"]
        e["kind"] = CALLED.get(e["id"], e["kind"])
        out.append(e)
    # a dog that cannot walk is a "still dog": who asks for a dog gets one that lives
    lives = lambda e: e["what"] == "model" and ({"walk", "run", "fly", "swim"} & set(e["clips"]) or {"idle", "attack1"} <= set(e["clips"]))
    living = {e["kind"] for e in out if lives(e)} - LIFELESS
    for e in out:
        if e["what"] == "model" and e["kind"] in living and not lives(e):
            e["kind"] = "still " + e["kind"]
    tmp = BUILT / "catalog.tmp"
    tmp.write_text("[\n" + ",\n".join(json.dumps(e) for e in out) + "\n]\n")
    tmp.rename(BUILT / "catalog.json")
    small(out)
    print(f"catalog: {len(out)} entries,", dict(Counter(e["what"] for e in out)), f"{sum(e['rigged'] for e in out)} move")
    now = {r["id"] for r in rs if r["what"] != "surface"}
    bad = [(i, o["bad"]) for i, o in have.items() if "bad" in o and (i in now or i.count(":") == 2)]
    if bad:
        print(f"{len(bad)} could not be made:", bad[:8])
    return out


# ---- the sheets ----------------------------------------------------------------------------------------------------
def draw_all(items, side=160, cards=(2, 2, 0, 1, 2, 0, 1), at_once=6):
    """[{id, move, at}] -> as many small pictures"""
    import cv2

    to = BUILT / "work" / f"show_{os.getpid()}"
    X = RUNS / "engine/xvfb/usr"
    env = dict(os.environ, DISPLAY=":77", LD_LIBRARY_PATH=str(X / "lib/x86_64-linux-gnu"))
    n = max(1, min(400, -(-len(items) // at_once)))

    def one(k):
        d = to / str(k)
        d.mkdir(parents=True, exist_ok=True)
        some = items[k * n : (k + 1) * n]
        (d / "list.json").write_text(json.dumps(some))
        for t, card in enumerate(cards):  # a card that is too busy says no: ask again, and the others
            p = subprocess.run([str(RUNS / "bin/yardgodot"), "--path", str(BARE), "--display-driver", "x11", "--rendering-driver", "vulkan", "--audio-driver", "Dummy", "--disable-vsync", "--gpu-index", str(card), "--resolution", "64x64", "--script", "res://yard/library_show.gd", "--", str(d / "list.json"), str(d), str(side)], env=env, capture_output=True, text=True, errors="replace", timeout=600)
            if (d / f"{len(some) - 1}.png").exists():
                break
            time.sleep(3 + 2 * t)
        err = [x for x in p.stderr.splitlines() if "ERROR" in x and "RID" not in x and "exit" not in x and "class cache" not in x and "script cache" not in x]
        if err:
            print("  drawing:", Counter(err).most_common(4))
        out = [cv2.imread(str(d / f"{i}.png")) for i in range(len(some))]
        for f in d.iterdir():
            f.unlink()
        d.rmdir()
        return out

    with ThreadPoolExecutor(at_once) as pool:
        out = [x for some in pool.map(one, range(-(-len(items) // n))) for x in some]
    to.rmdir()
    return out


def label(im, lines, side):
    import cv2
    import numpy as np

    bar = np.full((13 * len(lines) + 4, side, 3), 24, np.uint8)
    for i, t in enumerate(lines):
        cv2.putText(bar, t, (3, 11 + 13 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (235, 235, 235), 1, cv2.LINE_AA)
    return np.vstack([im if im is not None else np.zeros((side, side, 3), np.uint8), bar])


def cut(text, n, rows):
    out = [text[i : i + n] for i in range(0, len(text), n)][:rows]
    return out + [""] * (rows - len(out))


def sheets(entries, only=(), side=160, across=8):
    """One picture per kind (surfaces, skies, fonts and icons by group), and the list of kinds."""
    import cv2
    import numpy as np

    to = BUILT / "sheets"
    to.mkdir(exist_ok=True)
    groups = defaultdict(list)
    for e in entries:
        groups[{"model": e["kind"], "surface": f"surface {e['kind']}", "sky": "sky", "font": "font", "icon": "icon"}[e["what"]]].append(e)
    todo = [(g, v) for g, v in sorted(groups.items()) if not only or g in only]
    old = {f for f in to.glob("*.jpg") if not f.name.startswith("moves_")} if not only else set()
    flat = [e for _, v in todo for e in v]
    pics = dict(zip([e["id"] for e in flat], draw_all([dict(id=e["id"]) for e in flat], side)))
    for g, v in todo:
        tiles = []
        for e in v:
            much = f"{e['style']} " + (("x".join(f"{x:.2g}" for x in e["size"]) + "m") if e["what"] == "model" else f"{e['size'][0]:.3g}m" if e["what"] == "surface" else "") + (f" {len(e['clips'])} moves" if e["clips"] else "")
            tiles.append(label(pics[e["id"]], cut(e["id"], 27, 2) + [much], side))
        tiles += [np.full_like(tiles[0], 24)] * (-len(tiles) % across if len(tiles) > across else 0)
        w = min(across, len(tiles))
        page = np.vstack([np.hstack(tiles[i : i + w]) for i in range(0, len(tiles), w)])
        for k in range(0, page.shape[0], 12 * tiles[0].shape[0]):
            name_ = re.sub(r"[^a-z0-9]+", "_", g.lower()) + (f"_{k // (12 * tiles[0].shape[0]) + 1}" if k else "")
            old.discard(to / f"{name_}.jpg")
            cv2.imwrite(str(to / f"{name_}.jpg"), page[k : k + 12 * tiles[0].shape[0]], [cv2.IMWRITE_JPEG_QUALITY, 88])
    for f in old:
        f.unlink()
    kinds(entries)


def kinds(entries):
    """kinds.txt: every kind with how many there are in which style; what moves stands first ("still dog": dogs that cannot walk)."""
    by = defaultdict(Counter)
    for e in entries:
        by[("creatures and what else moves" if e["rigged"] else "things") if e["what"] == "model" else e["what"] + "s"][(e["kind"], e["style"])] += 1
    with open(BUILT / "sheets/kinds.txt", "w") as f:
        for g in sorted(by):
            ks = defaultdict(dict)
            for (k, s), n in by[g].items():
                ks[k][s] = n
            f.write(f"== {g} ({sum(by[g].values())})\n" + "\n".join(f"{k}: " + ", ".join(f"{n} {s}" for s, n in sorted(v.items())) for k, v in sorted(ks.items(), key=lambda x: (-sum(x[1].values()), x[0]))) + "\n\n")


def strip(ids, moves, to, side=150):
    """What creatures look like while they move: one row each."""
    import cv2
    import numpy as np

    pics = draw_all([dict(id=i, move=m.split("@")[0], at=float(m.split("@")[1]) if "@" in m else 0.4) for i in ids for m in moves], side)
    rows_ = []
    for k, i in enumerate(ids):
        rows_.append(np.hstack([label(p, [m if j else i[-24:], "" if j else m], side) for j, (p, m) in enumerate(zip(pics[k * len(moves) : (k + 1) * len(moves)], moves))]))
    cv2.imwrite(str(to), np.vstack(rows_), [cv2.IMWRITE_JPEG_QUALITY, 88])


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--only", default="")
    a.add_argument("--again", action="store_true")
    a.add_argument("--jobs", type=int, default=40)
    a.add_argument("--like", default="", help="only ids that contain this")
    a.add_argument("--sheets", nargs="?", const="all", default="")
    q = a.parse_args()
    BUILT.mkdir(exist_ok=True)
    lock = open(BUILT / "lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)  # one at a time
    rs = rows()
    todo = [j for j in jobs(rs) if (not q.only or f"res://lib/{q.only}/" in j["out"] or q.only == "fonts_ui" and j["out"].startswith(("res://lib/icons/", "res://lib/fonts/")) or q.only == "polyhaven" and j["do"] == "picture" and j["out"].startswith("res://lib/tex/")) and q.like in j["id"] or j["id"].startswith("clips/")]
    if q.again:
        for j in todo:
            (BUILT / j["out"][len("res://lib/"):]).unlink(missing_ok=True)
    entries = catalog(rs, run(todo, q.jobs))
    (BUILT / "sheets").mkdir(exist_ok=True)
    kinds(entries)
    if q.sheets:
        sheets(entries, () if q.sheets == "all" else [x.strip() for x in q.sheets.split(",")])
