import cv2
import numpy as np

ANSWER = {"type": "object", "properties": {"more": {"type": "string", "enum": ["A", "B", "equal"]}, "why": {"type": "string"}}, "required": ["more", "why"], "additionalProperties": False}
LABEL = {"A": 1.0, "B": 0.0, "equal": 0.5}


def letter(img, s, scale):
    img = cv2.resize(img, (round(img.shape[1] * scale), round(img.shape[0] * scale)), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(img, (0, 0), (44, 44), (0, 0, 0), -1)
    cv2.putText(img, s, (8, 36), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3, cv2.LINE_AA)
    return img


def sheet(a, b):
    if len(a) == 1:
        A, B = letter(np.ascontiguousarray(a[0]), "A", 2), letter(np.ascontiguousarray(b[0]), "B", 2)
        return np.concatenate([A, np.full((A.shape[0], 12, 3), 255, np.uint8), B], 1)
    rows = []
    for frames, s in ((a, "A"), (b, "B")):
        fs = [cv2.resize(np.ascontiguousarray(f), (384, 288), interpolation=cv2.INTER_NEAREST) for f in frames]
        fs[-1] = cv2.copyMakeBorder(fs[-1][6:-6, 6:-6], 6, 6, 6, 6, cv2.BORDER_CONSTANT, value=(255, 210, 0))
        fs[0] = letter(fs[0], s, 1)
        rows.append(np.concatenate(sum([[f, np.full((288, 6, 3), 255, np.uint8)] for f in fs], [])[:-1], 1))
    return np.concatenate([rows[0], np.full((14, rows[0].shape[1], 3), 255, np.uint8), rows[1]], 0)


def history(offsets):
    back = [o for o in offsets if o > 0]
    return (f"The image shows two moments of the agent's own play: A in the top row and B in the bottom row. Each row shows the {max(back)} seconds up "
            f"to that moment: frames from {', '.join(str(o) for o in back[:-1])} and {back[-1]} seconds before it, oldest on the left; the moment itself is "
            "the rightmost frame, framed in yellow. A black frame is from before the current life began.")


def prompt(brief, star, n=1, offsets=None):
    where = (history(offsets) if offsets else "The image shows two moments of the agent's own play: A on the left and B on the right." if n == 1 else
             f"The image shows two moments of the agent's own play: A in the top row and B in the bottom row. Each row shows the last {n - 1} "
             "seconds up to that moment, one frame per second, oldest on the left; the moment itself is the rightmost frame, framed in yellow.")
    return ("You are judging the play of an agent that is learning to play a video game from its own experience. What the game's manual and its own "
            "screens tell a player:\n" + brief + f"\nThe agent's current goal: on the star-select screen it saw when it last entered a course, the star "
            f"to go for was \"{star}\".\n" + where + " The two moments come from different times and possibly different lives.\n"
            "Question: at which moment has Mario made more progress toward that star and the game's objective? Judge where Mario is in the game, "
            "not the camera angle, his health or his lives. Use everything the screens show to tell where Mario is, including what the HUD displays. "
            "Answer \"equal\" when both moments are at about the same point of progress, for example "
            "in the same area; answer A or B only when one is clearly further along. "
            'Answer with JSON {"more": "A" | "B" | "equal", "why": "<one sentence>"}.')
