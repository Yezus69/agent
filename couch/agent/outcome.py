import numpy as np


PROMPT = """You are the visual outcome sense of a continuing game agent. These are its own exact consecutive clip samples, in order, at the stated times. Use only visible evidence and the supplied brief. Do not recommend actions or use game internals.
Identify the visible controlled body's tight bounding box in each frame, excluding shadows, trails and held objects. A swimming or airborne body is still the visible body: never project its feet onto a surface. If occluded or too small to locate reliably, return null.
The target phrase came from this agent's own thinker. In the FIRST frame choose one visibly identifiable local physical point on that target. Match that SAME physical point in all later frames. Never pick a different convenient point on the same broad region. If the phrase is absent, the local point is ambiguous, it leaves view, a cut occurs, or identity cannot be established, return null for that frame and valid=false for the clip. Confidence alone is not visibility.
Return JSON: {"reference": "brief description of the fixed physical point", "valid": boolean, "reason": "visible evidence or reason for rejection", "frames": [{"index": 0, "body": [left,top,right,bottom] or null, "target": [x,y] or null}, ...]}.
All coordinates use the ORIGINAL frame dimensions stated below, not a displayed resize. Report screen geometry only. It is not proof of progress, contact or success.
"""


def prompt(brief, target, ticks, width, height):
    return PROMPT + f"\nOriginal dimensions: {width}x{height}. Sample ticks at 10 Hz: {list(map(int, ticks))}.\nTarget phrase: {target}\nBrief:\n{brief}"


def measure(answer, count, width, height):
    if not isinstance(answer, dict) or type(answer.get("valid")) is not bool:
        raise ValueError("missing visual validity")
    frames = answer.get("frames")
    if not isinstance(frames, list) or len(frames) != count:
        raise ValueError("wrong visual frame count")
    body, target, available = [], [], []
    for j, frame in enumerate(frames):
        if frame.get("index") != j:
            raise ValueError("visual frame order mismatch")
        box, point = frame.get("body"), frame.get("target")
        if box is None or point is None:
            body.append([np.nan, np.nan])
            target.append([np.nan, np.nan])
            available.append(False)
            continue
        box, point = np.asarray(box, float), np.asarray(point, float)
        if box.shape != (4,) or point.shape != (2,) or not np.isfinite(np.r_[box, point]).all():
            raise ValueError("invalid visual coordinates")
        if not (0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height and
                0 <= point[0] < width and 0 <= point[1] < height):
            raise ValueError("visual coordinates outside frame")
        body.append((box[:2] + box[2:]) / 2)
        target.append(point)
        available.append(True)
    valid = answer["valid"] and all(available) and bool(str(answer.get("reference", "")).strip())
    return {"valid": bool(valid), "body": np.asarray(body), "target": np.asarray(target),
            "error": (np.asarray(target) - np.asarray(body)) / np.array([width, height]), "available": available}
