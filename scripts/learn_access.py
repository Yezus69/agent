"""From blank games, discover and learn an opening that leads to controllable motion."""

import argparse
from pathlib import Path

from scripts import discover_access, fit_access, learn_onset


def run(args):
    if bool(args.parent) != bool(args.reference):
        raise ValueError("provide both linking inputs or neither")
    root = args.out
    root.mkdir(parents=True, exist_ok=False)
    practice = root/"practice"
    learn_onset.run(argparse.Namespace(**(vars(args) | dict(out=practice, parent=None, reference=None))))
    discover_access.run(argparse.Namespace(
        game=args.game, gpus=args.gpus, device=args.device, onset=practice/"onset.pt",
        practice=args.practice[0] if args.practice else practice/"train", out=root/"trials",
        motion_probe=args.motion_probe,
    ))
    fit_access.run(argparse.Namespace(
        trials=root/"trials", out=root/"policy", parent=args.parent, reference=args.reference,
    ))


if __name__ == "__main__":
    parser = learn_onset.practice_parser(__doc__)
    parser.add_argument("--motion-probe", action=argparse.BooleanOptionalAction, default=True,
                        help="verify stick control with fresh button-free probes")
    parser.add_argument("--parent", type=Path, help="optional previously learned campaign")
    parser.add_argument("--reference", type=Path, help="parent's own frames for the optional handoff")
    run(parser.parse_args())
