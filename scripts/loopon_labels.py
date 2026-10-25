import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from couch.agent.archive import stores
from couch.agent.ledger import LABELS, write


def main():
    roots = [str(s) for s in stores()]
    with ProcessPoolExecutor(len(roots)) as ex:
        for root, (R, count) in zip(roots, ex.map(write, roots)):
            print(root, R, count, flush=True)
    print(LABELS)


if __name__ == "__main__":
    main()
