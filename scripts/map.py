import argparse
import json
import os

p = argparse.ArgumentParser()
p.add_argument("out")
p.add_argument("episodes", nargs="+")
p.add_argument("--extend")
p.add_argument("--gpu", default="1")
p.add_argument("--cache")
a = p.parse_args()
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = a.gpu

from couch.agent import mapper

keys = []
for e in a.episodes:
    keys += mapper.course(e)
    mapper.log(e, "course frames", len(keys))
m, info = mapper.extend(mapper.load(a.extend) if a.extend else None, keys, cache=a.cache)
mapper.save(m, a.out)
json.dump(info, open(a.out + ".json", "w"), indent=1)
