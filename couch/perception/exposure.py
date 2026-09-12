def resolve(applies, prev_ns, ns, dominant_frac=0.6):
    best, best_ov = -1, 0
    for k, (cid, apply_ns) in enumerate(applies):
        end = applies[k + 1][1] if k + 1 < len(applies) else ns
        ov = min(end, ns) - max(apply_ns, prev_ns)
        if ov > best_ov:
            best, best_ov = cid, ov
    return best, int(best_ov < dominant_frac * (ns - prev_ns))
