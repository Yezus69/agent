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


BASE = ("You are an expert video-game analyst. You look carefully at every image you are given, frame by frame, and reason about what each "
        "one shows and how the frames connect in time before you answer. You answer with the requested JSON only.")
DEV = "Review the recording you are given and answer with the requested JSON. Do not run commands and do not read or write files."
REVIEW = {"type": "object", "properties": {"frames": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "place": {"type": "string"},
          "progress": {"type": "number"}}, "required": ["n", "place", "progress"], "additionalProperties": False}}}, "required": ["frames"], "additionalProperties": False}
REVIEW_NEXT = {"type": "object", "properties": {"frames": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"}, "place": {"type": "string"},
               "next": {"type": "string"}, "progress": {"type": "number"}}, "required": ["n", "place", "next", "progress"], "additionalProperties": False}}}, "required": ["frames"],
               "additionalProperties": False}
RUBRIC = {"type": "object", "properties": {"milestones": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}},
          "required": ["name", "looks"], "additionalProperties": False}}}, "required": ["milestones"], "additionalProperties": False}


def rubric_prompt(brief, star):
    return ("What the game's manual and its own screens tell a player:\n" + brief + f"\nThe goal is the star \"{star}\", as named on the star-select "
            "screen. From the manual and what you know, list in order the milestones a player passes on the way from the start of the game to holding "
            "that star, each with a short name and what the screen looks like there, so that someone could tell from a screenshot which milestone "
            "was last reached. Answer with JSON {\"milestones\": [{\"name\": ..., \"looks\": ...}, ...]}.")


GAME_RUBRIC = {"type": "object", "properties": {"stars": {"type": "array", "items": {"type": "object", "properties": {"star": {"type": "string"}, "milestones": {"type": "array",
               "items": {"type": "object", "properties": {"name": {"type": "string"}, "looks": {"type": "string"}}, "required": ["name", "looks"], "additionalProperties": False}}},
               "required": ["star", "milestones"], "additionalProperties": False}}}, "required": ["stars"], "additionalProperties": False}


def game_rubric_prompt(brief, held, most=6, fine=False, names=()):
    return ("What the game's manual and its own screens tell a player:\n" + brief + f"\nThe player holds {held} stars"
            + (" - among them " + "; ".join(names) + " - so leave those out" if names else "") + ". From the manual and what you know, "
            f"name the stars this player could get next - up to {most}, the ones nearest for a player who holds that many stars and starts a fresh life - and for "
            "each list in order the milestones a player passes from the start of a life to holding it, each with a short name and what the screen looks like "
            "there, so that someone could tell from a screenshot which milestone was last reached." + (FINE_RUBRIC if fine else "") +
            " Answer with JSON {\"stars\": [{\"star\": ..., \"milestones\": [{\"name\": ..., \"looks\": ...}, ...]}, ...]}.")


FINE_RUBRIC = (" Be fine-grained where the play is hard. Besides the places on the way, list as its own milestone each step a player must do there - a move to make, "
               "something to stand on, hit, carry or throw, an enemy to get past or beat - and each change in the world that the step causes, each time it must "
               "happen, so that partial progress on a hard step can be told apart in screenshots. Keep the milestones before the hard steps short.")


def game_review_prompt(brief, held, k, secs, rubric, fine=True):
    text = ("You are reviewing a recording of one life of an agent that is learning to play a video game from its own experience. What the game's "
            "manual and its own screens tell a player:\n" + brief + f"\nThe agent's goal is the game's objective: to get every star. It holds {held} stars, "
            "so its next goal is a new star - any star it does not hold yet.\n"
            f"The images show this life's frames in time order: {k} frames over its {secs} seconds, each labelled with its number and the seconds "
            "since the life began. The life begins at a game restart, right after a death or right after a new star, and ends at the next one.\n"
            "Before this review you wrote these stars a player holding that many stars could get next, with the milestones on the way to each:\n" +
            "\n".join(f"{chr(65 + j)}. {s['star']}: " + "; ".join(f"{i}. {m['name']}: {m['looks']}" for i, m in enumerate(s["milestones"])) for j, s in enumerate(rubric)) + "\n"
            "For every frame, say where Mario is, in a few words of your own, and rate how far along he is toward getting a new star - toward whichever of "
            "those stars he is nearest to getting from where he is - from 0 (the start of a life) to 100 (touching a new star). The rating is about where Mario "
            "is and what he has done toward the star - not the camera angle, his health or his lives. Use the whole recording: what happens before and after a "
            "frame tells you where it is and what changed. Keep the scale the same for every recording, so that the same progress gets the same number in any "
            "life, consistent with your milestones." + (FINE_GAME if fine else "") +
            " Answer with JSON: {\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...]}, one entry per frame, in order.")
    return text


ZOOM_EVENTS = {"type": "object", "properties": {"frames": REVIEW["properties"]["frames"], "events": {"type": "array", "items": {"type": "object", "properties": {
               "n": {"type": "integer"}, "what": {"type": "string"}}, "required": ["n", "what"], "additionalProperties": False}}}, "required": ["frames", "events"], "additionalProperties": False}
EVENTS = (" Also list as events the frames where Mario completes a step on the way to a star that changes the world and lasts - in your milestones' terms, something "
          "pounded, pressed, broken, opened, freed, beaten, grabbed, thrown or collected that a star needs - each with the frame where it happens and a few words. "
          "Do not list walking, jumping, ordinary coins, getting hurt or tries that fail. List none if nothing like that happens in the stretch.")


def game_zoom_events_prompt(brief, held, k, secs, rubric, r0, r1):
    head = game_zoom_prompt(brief, held, k, secs, rubric, r0, r1).rsplit(" Answer with JSON:", 1)[0]
    return (head + EVENTS + " Answer with JSON: {\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...], \"events\": [{\"n\": <frame number>, "
            "\"what\": \"<a few words>\"}, ...]}, one frames entry per frame, in order.")


def game_zoom_prompt(brief, held, k, secs, rubric, r0, r1):
    return ("You are reviewing a short stretch of one life of an agent that is learning to play a video game from its own experience. What the game's "
            "manual and its own screens tell a player:\n" + brief + f"\nThe agent's goal is the game's objective: to get every star. It holds {held} stars, "
            "so its next goal is a new star - any star it does not hold yet.\n"
            "Before this review you wrote these stars a player holding that many stars could get next, with the milestones on the way to each:\n" +
            "\n".join(f"{chr(65 + j)}. {s['star']}: " + "; ".join(f"{i}. {m['name']}: {m['looks']}" for i, m in enumerate(s["milestones"])) for j, s in enumerate(rubric)) + "\n"
            f"The images show {k} frames of a stretch of {secs:.1f} seconds in time order, about three per second, each labelled with its number and the seconds "
            f"since the life began. In your review of the whole life you rated this stretch's first moment {r0:.1f} and its last {r1:.1f}, on your scale from 0 "
            "(the start of a life) to 100 (touching a new star), toward whichever of those stars Mario is nearest to getting. Rate every frame on that same scale. "
            "Look closely at what Mario does inside the stretch: a frame right after he does something that brings him nearer a star - reaching a new spot on "
            "the way, landing a move the star needs, changing something in the world - gets a higher number than the frames before it, and a frame after he "
            "loses ground gets a lower one. Say in a few words where Mario is and what he is doing." + FINE_GAME +
            " Answer with JSON: {\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", \"progress\": <0-100>}, ...]}, one entry per frame, in order.")


FINE_GAME = (" The same spot with the world in the same state gets the same number whether Mario arrives, returns or is leaving; something he changed "
             "on the way to a star - a switch pressed, an enemy beaten, an object moved - counts while it lasts. Inside one area, a spot nearer the way on "
             "toward the star gets a higher number than a spot farther from it. Where the next step needs a move made at one spot - on, beside or at "
             "something - a frame with Mario right at that spot, ready to make the move, gets a clearly higher number than frames with him only in the same "
             "area. Use one decimal place.")


FINE = (" Rate where Mario is, not what he did before: the same spot gets the same number whether he arrives, returns or is leaving. Inside one "
        "area, a spot nearer the way on toward the star gets a higher number than a spot farther from it; give two frames the same number only "
        "when Mario is at about the same spot. Use one decimal place.")


AHEAD = (" For every frame also say where Mario should head next from there to get on toward that star: the next place on the way, one a player "
         "could reach from there within about ten seconds, in a few words of your own. This is your advice as the player and can differ from where he "
         "went in this recording. Name places the same way in \"place\" and \"next\", so that the same place gets the same words.")


def review_prompt(brief, star, k, secs, rubric=None, fine=False, ahead=False):
    text = ("You are reviewing a recording of one life of an agent that is learning to play a video game from its own experience. What the game's "
            "manual and its own screens tell a player:\n" + brief + f"\nThe agent's current goal: on the star-select screen it saw when it last "
            f"entered a course, the star to go for was \"{star}\".\n"
            f"The images show this life's frames in time order: {k} frames over its {secs} seconds, each labelled with its number and the seconds "
            "since the life began. The life begins at a game restart or right after a death, and ends at the next one.\n")
    if rubric:
        text += ("Before this review you wrote these milestones on the way to that star, from the manual and what you know:\n" +
                 "\n".join(f"{i}. {m['name']}: {m['looks']}" for i, m in enumerate(rubric)) + "\n")
    text += ("For every frame, say where Mario is, in a few words of your own, and rate how far along he is toward that star, from 0 (the start of "
             "the game) to 100 (holding the star). The rating is about where Mario is on the way to the goal - not the camera angle, his health "
             "or his lives. Use the whole recording: what happens before and after a frame tells you where it is. Keep the scale the same for "
             "every recording, so that the same progress gets the same number in any life" + (", consistent with your milestones" if rubric else "") +
             "." + (FINE if fine else "") + (AHEAD if ahead else "") + " Answer with JSON: {\"frames\": [{\"n\": <frame number>, \"place\": \"<a few words>\", " +
             ("\"next\": \"<a few words>\", " if ahead else "") + "\"progress\": <0-100>}, ...]}, one entry per "
             "frame, in order.")
    return text


HEALTH = {"type": "object", "properties": {"full": {"type": "integer"}, "frames": {"type": "array", "items": {"type": "object", "properties": {"n": {"type": "integer"},
          "units": {"type": "integer"}}, "required": ["n", "units"], "additionalProperties": False}}}, "required": ["full", "frames"], "additionalProperties": False}


def health_prompt(brief, avatar, k):
    return ("What the game's manual and its own screens tell a player:\n" + brief + f"\nThe images show {k} frames of one continuous stretch of play, one per "
            f"second, numbered in time order. The player's character is {avatar}. For every frame from 1 to {k}, say how many units of health the character "
            "has in that frame, as the game's health display shows it. When the display is not on screen during play, give the number that the game's rules "
            "above imply. Answer -1 only for a frame that shows no play: a black or fading screen, a title, menu or select screen, or a full-screen message. "
            "Also say how many units the display holds when health is full. Answer with JSON: {\"full\": <units>, \"frames\": [{\"n\": <frame number>, "
            "\"units\": <units, or -1>}, ...]}, one entry per frame from 1 to " + f"{k}, in order.")


def life_sheets(frames, labels, cols=4, rows=3, size=(384, 288)):
    tiles = []
    for img, lab in zip(frames, labels, strict=True):
        im = cv2.resize(np.ascontiguousarray(img), size, interpolation=cv2.INTER_NEAREST)
        bar = np.zeros((26, size[0], 3), np.uint8)
        cv2.putText(bar, lab, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
        tiles.append(np.concatenate([bar, im], 0))
    per, out = cols * rows, []
    for s in range(0, len(tiles), per):
        ts = tiles[s:s + per]
        ts += [np.full_like(ts[0], 255)] * (per - len(ts))
        line = [np.concatenate(sum([[t, np.full((t.shape[0], 6, 3), 255, np.uint8)] for t in ts[r * cols:(r + 1) * cols]], [])[:-1], 1) for r in range(rows)]
        out.append(np.concatenate(sum([[x, np.full((8, x.shape[1], 3), 255, np.uint8)] for x in line], [])[:-1], 0))
    return out


def review_pairs(ticks, progress, margin, k, rng, gap=50):
    t, p = np.asarray(ticks), np.asarray(progress, float)
    i, j = np.triu_indices(len(t), 1)
    keep = np.abs(t[j] - t[i]) >= gap
    i, j = i[keep], j[keep]
    d = p[i] - p[j]
    ordered, equal = np.flatnonzero(np.abs(d) > margin), np.flatnonzero(np.abs(d) <= margin)
    take = list(rng.permutation(ordered)[:k // 2]) + list(rng.permutation(equal)[:k - min(k // 2, len(ordered))])
    out = []
    for q in take:
        a, b = (i[q], j[q]) if rng.random() < 0.5 else (j[q], i[q])
        out.append((int(a), int(b), 1.0 if p[a] - p[b] > margin else 0.0 if p[b] - p[a] > margin else 0.5))
    return out
