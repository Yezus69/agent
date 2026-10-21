import sys, json
import numpy as np, torch, cv2
from transformers import Owlv2Processor, Owlv2ForObjectDetection
M = "/home/yezus/models/owlv2-base-patch16-ensemble"
dev, S = sys.argv[1], int(sys.argv[2])
ph = sys.argv[3].split("|")
proc = Owlv2Processor.from_pretrained(M)
net = Owlv2ForObjectDetection.from_pretrained(M, torch_dtype=torch.float16).to(dev).eval()
z = np.load("/home/yezus/agent/runs/s4/lantern/probe/episodes/e05_00099.npz")
ks = list(range(0, 900, 15))
ims = [cv2.imdecode(np.frombuffer(z["film_jpg"][z["film_off"][k]:z["film_off"][k + 1]].tobytes(), np.uint8), 1)[..., ::-1].copy() for k in ks]
sheet = np.concatenate([np.concatenate([ims[r * 10 + c] for c in range(10)], 1) for r in range(6)], 0)
cv2.imwrite(sys.argv[4], cv2.resize(sheet[..., ::-1], (1600, 720)))
tx = proc(text=[ph], return_tensors="pt").to(dev)
x = torch.from_numpy(np.stack(ims)).to(dev).permute(0, 3, 1, 2).half() / 255
x = torch.nn.functional.pad(x, (0, 0, 0, 80), value=0.5)
x = torch.nn.functional.interpolate(x, size=(S, S), mode="bilinear")
mu = torch.tensor(proc.image_processor.image_mean, device=dev).view(1, 3, 1, 1)
sd = torch.tensor(proc.image_processor.image_std, device=dev).view(1, 3, 1, 1)
x = ((x - mu) / sd).half()
with torch.no_grad():
    o = net(input_ids=tx["input_ids"].repeat(len(x), 1), attention_mask=tx["attention_mask"].repeat(len(x), 1), pixel_values=x, interpolate_pos_encoding=S != 960)
lg, bx = o.logits.float().sigmoid(), o.pred_boxes.float()
for i in range(len(ims)):
    s, j = lg[i].max(0)
    print(i, " ".join(f"{float(s[q]):.2f}@{[round(float(v) * 320) for v in bx[i, j[q]]]}" for q in range(len(ph))))
