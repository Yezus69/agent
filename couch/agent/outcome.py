import numpy as np
import cv2


PROMPT = """You are the visual outcome sense of a continuing game agent. These are its own exact consecutive clip samples, in order, at the stated times. Use only visible evidence and the supplied brief. Do not recommend actions or use game internals.
Identify the visible controlled body's tight bounding box in each frame, excluding shadows, trails and held objects. A swimming or airborne body is still the visible body: never project its feet onto a surface. If occluded or too small to locate reliably, return null.
The target phrase came from this agent's own thinker. In the FIRST frame choose one visibly identifiable local physical point on that target. Match that SAME physical point in all later frames. Never pick a different convenient point on the same broad region. If the phrase is absent, the local point is ambiguous, it leaves view, a cut occurs, or identity cannot be established, return null for that frame and valid=false for the clip. Confidence alone is not visibility.
Return JSON: {"reference": "brief description of the fixed physical point", "valid": boolean, "reason": "visible evidence or reason for rejection", "frames": [{"index": 0, "body": [left,top,right,bottom] or null, "target": [x,y] or null}, ...]}.
All coordinates use the ORIGINAL frame dimensions stated below, not a displayed resize. Report screen geometry only. It is not proof of progress, contact or success.
"""


REGION_PROMPT = """You are the visual outcome sense of a continuing game agent, inspecting its own exact clip samples in chronological order. Use visible evidence and the supplied brief only; do not recommend actions or infer game internals.
In every frame give the tight box of the visible controlled body, excluding shadows, trails and held objects. Use the visible body even when swimming or airborne, never projected feet. Return null if it cannot be located reliably.
The target phrase was chosen by this agent's thinker. Identify the SAME intended visible object or surface region across the frames. Describe its identity once. Outline its actually visible pixels with a simple polygon in boundary order (3 to24 vertices). For a broad surface, outline its visible area, not an arbitrary point. Do not bridge gaps, include other surfaces, infer occluded parts or draw the area where you think it ought to be. A small discrete object uses its visible silhouette. If absent, ambiguous, too blurred, or impossible to outline as one simple polygon, return null for that frame and valid=false for the clip. Distinguish the target region from nearby similar regions.
This instrument measures the screen distance from the visible body's center to the closest pixel of that region, zero if inside. This is NOT physical distance, contact or success. A camera move can change it. Do not assign a success verdict.
Return JSON: {"reference": "identity of the intended visible region", "valid": boolean, "reason": "visual evidence or rejection reason", "frames": [{"index": 0, "body": [left,top,right,bottom] or null, "region": [[x,y],...] or null}, ...]}.
Coordinates use the ORIGINAL frame dimensions below, not a displayed resize.
"""


REFERENCE_PROMPT = """You are the local visual consequence sense of a continuing game agent. These are exact samples from its own play in chronological order. Use only visible evidence and the supplied brief; do not recommend actions or infer game internals.
Identify the visible controlled body's tight box in each frame, excluding shadows, trails and held objects. Use the visible body in all poses, never a projected contact location. Return null for an obscured or indistinct body.
Choose one distinctive stationary physical scene landmark visible in the FIRST frame, such as a local corner or texture junction, and match that SAME physical point through the remaining frames. It may be anywhere in the scene; it is a measurement reference, not a navigation goal. Do not use the HUD, the controlled body, its shadow, or an animated/deforming feature. Prefer a point whose identity and localization are unambiguous. Do not move to another point if it leaves view. If no reliable shared reference exists or a cut occurs, set valid=false and return null where unavailable.
Return JSON: {"reference": "precise visual identity of the fixed landmark", "valid": boolean, "reason": "visible evidence or rejection reason", "frames": [{"index": 0, "body": [left,top,right,bottom] or null, "target": [x,y] or null}, ...]}.
Coordinates use the ORIGINAL frame dimensions below, not a displayed resize. The output is screen-relative local motion, not physical distance, contact, success, or a replacement goal.
"""


def prompt(brief, target, ticks, width, height, region=False, reference=False):
    text = REFERENCE_PROMPT if reference else REGION_PROMPT if region else PROMPT
    goal = "" if reference else f"\nTarget phrase: {target}"
    return text + f"\nOriginal dimensions: {width}x{height}. Sample ticks at 10 Hz: {list(map(int, ticks))}.{goal}\nBrief:\n{brief}"


def region_measure(answer, count, width, height):
    if not isinstance(answer, dict) or not isinstance(answer.get("frames"), list):
        raise ValueError("missing visual frames")
    rows = []
    for frame in answer["frames"]:
        poly, box = frame.get("region"), frame.get("body")
        target = None
        if poly is not None:
            poly = np.asarray(poly, np.float32)
            if poly.ndim != 2 or poly.shape[1] != 2 or not 3 <= len(poly) <= 24 or not np.isfinite(poly).all():
                raise ValueError("invalid target polygon")
            if np.any(poly < 0) or np.any(poly >= [width, height]) or abs(cv2.contourArea(poly)) < 1:
                raise ValueError("target polygon outside frame or empty")
            if box is not None:
                box = np.asarray(box, float)
                if box.shape != (4,):
                    raise ValueError("invalid body box")
                center = (box[:2] + box[2:]) / 2
                if cv2.pointPolygonTest(poly, tuple(center), False) >= 0:
                    target = center.tolist()
                else:
                    edge = np.roll(poly, -1, axis=0) - poly
                    u = np.clip(((center - poly) * edge).sum(1) / np.maximum((edge * edge).sum(1), 1e-12), 0, 1)
                    closest = poly + u[:, None] * edge
                    target = closest[np.square(closest - center).sum(1).argmin()].tolist()
        rows.append(frame | {"target": target})
    return measure(answer | {"frames": rows}, count, width, height)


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


def correspondence(answer, frames):
    result = {"valid": False, "roundtrip_px": [], "label_residual_px": [], "photometric": [], "tracked": [], "status": []}
    if not isinstance(answer, dict) or not answer.get("valid"):
        return result
    rows = answer.get("frames", [])
    if len(rows) != len(frames) or any(r.get("target") is None for r in rows):
        return result
    gray = [cv2.cvtColor(np.asarray(f), cv2.COLOR_RGB2GRAY) for f in frames]
    points = np.asarray([r["target"] for r in rows], np.float32)
    if points.shape != (len(frames), 2) or not np.isfinite(points).all():
        return result
    result["valid"] = True
    for j in range(1, len(frames)):
        start = points[j - 1].reshape(1, 1, 2)
        dest, ok, photo = cv2.calcOpticalFlowPyrLK(gray[j - 1], gray[j], start, points[j].reshape(1, 1, 2).copy(), winSize=(15, 15), maxLevel=0,
                                             criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01), minEigThreshold=0.001, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        back, reverse, rphoto = cv2.calcOpticalFlowPyrLK(gray[j], gray[j - 1], dest, start.copy(), winSize=(15, 15), maxLevel=0,
                                                  criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01), minEigThreshold=0.001, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        fb = float(np.linalg.norm(back[0, 0] - start[0, 0]))
        residual = float(np.linalg.norm(dest[0, 0] - points[j]))
        result["roundtrip_px"].append(fb)
        result["label_residual_px"].append(residual)
        result["tracked"].append(dest[0, 0].tolist())
        result["status"].append([bool(ok[0, 0]), bool(reverse[0, 0])])
        match = [float(photo[0, 0]), float(rphoto[0, 0])]
        result["photometric"].append(match)
        result["valid"] &= bool(ok[0, 0] and reverse[0, 0] and np.isfinite([fb, residual, *match]).all() and fb <= 2 and residual <= 8 and max(match) <= 20)
    return result
