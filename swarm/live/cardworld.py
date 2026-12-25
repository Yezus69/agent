"""How fast would a world be that lives on the graphics card? Boxes, gravity, jumping, things with hidden effects by look x manner, 64 rays; ten decisions a second, six steps of physics each.
A speed test, not yet a world to learn in. The millimetre in step() keeps whoever stands on the ground from being pushed out sideways by a rounding error (found by the crew on 24 December: every body jumped up to 27 m)."""
import sys,time,torch
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); torch.set_float32_matmul_precision('high')
D='cuda'
class Worlds:
    def __init__(s,B,M=48,K=32,rays=64):
        g=torch.Generator(D).manual_seed(1); r=lambda *a: torch.rand(*a,device=D,generator=g)
        s.B,s.M=B,M; s.g=g
        s.c=torch.stack([r(B,M)*30-15,r(B,M)*5,r(B,M)*30-15],-1); s.h=torch.stack([r(B,M)*2+.4,r(B,M)*.8+.1,r(B,M)*2+.4],-1)
        s.c[:,0]=torch.tensor([0,-1.,0],device=D); s.h[:,0]=torch.tensor([20.,1,20],device=D)  # the ground
        s.kind=torch.randint(0,K,(B,M),device=D,generator=g); s.rule=torch.randint(0,8,(B,K,4),device=D,generator=g); s.btn=torch.argsort(r(B,8),1)  # hidden: what looks like this does that when touched so; which button does what
        s.look=torch.nn.functional.normalize(torch.randn(K,5,device=D,generator=g),dim=-1)
        s.p=torch.zeros(B,3,device=D); s.p[:,1]=2; s.v=torch.zeros(B,3,device=D); s.on=torch.ones(B,M,dtype=torch.bool,device=D); s.hp=torch.ones(B,device=D); s.score=torch.zeros(B,device=D)
        a=torch.arange(16,device=D)/16*6.2832; e=torch.tensor([-.6,-.25,0,.3],device=D); s.d=torch.stack([torch.cos(e)[:,None]*torch.sin(a),torch.sin(e)[:,None].expand(4,16),torch.cos(e)[:,None]*torch.cos(a)],-1).reshape(1,rays,3)
        s.half=torch.tensor([.35,.9,.35],device=D); s.i=torch.arange(B,device=D)
    def step(s,pad):
        b=pad[:,4:12].gather(1,s.btn); go=pad[:,:2]*6; jump=b[:,0]>.5
        ground=torch.zeros(s.B,dtype=torch.bool,device=D); hit=torch.zeros(s.B,s.M,dtype=torch.bool,device=D); above=hit.clone()
        for _ in range(6):
            s.v[:,0]=go[:,0]; s.v[:,2]=go[:,1]; s.v[:,1]=(s.v[:,1]-20/60).clamp(min=-25)
            for ax in (0,2,1):
                s.p[:,ax]+=s.v[:,ax]/60
                q=(s.p[:,None]-s.c); o=s.h+s.half-q.abs(); t=(o>1e-3).all(-1)&s.on
                push=torch.where(t,o[...,ax]*torch.sign(q[...,ax]),0.); k=push.abs().argmax(1); m=push[s.i,k]
                s.p[:,ax]+=m; hit|=t
                if ax==1: ground=m>0; above|=t; s.v[:,1]=torch.where(m!=0,0.,s.v[:,1])
            s.v[:,1]=torch.where(ground&jump,8.,s.v[:,1])
        manner=above.long()+2*(b[:,1:2]>.5).long()
        e=s.rule.gather(1,s.kind[...,None].expand(-1,-1,4)).gather(2,manner[...,None])[...,0]; hit[:,0]=False
        s.hp=s.hp-.1*(hit&(e==1)).any(1); s.score=s.score+(hit&(e==2)&s.on).sum(1); s.on=s.on&~(hit&((e==2)|(e==3)))
        s.v[:,1]=torch.where((hit&(e==4)).any(1),14.,s.v[:,1])
        dead=(s.hp<=0)|(s.p[:,1]<-15); s.p=torch.where(dead[:,None],torch.tensor([0,2.,0],device=D),s.p); s.hp=torch.where(dead,1.,s.hp)
        return s.see()
    def see(s):
        i=1/s.d; lo=(s.c-s.h-s.p[:,None])[:,None]*i[:,:,None]; hi=(s.c+s.h-s.p[:,None])[:,None]*i[:,:,None]
        n=torch.minimum(lo,hi).amax(-1); f=torch.maximum(lo,hi).amin(-1)
        t=torch.where((n<f)&(f>0)&s.on[:,None],n.clamp(min=0),40.); d,k=t.min(-1)
        return torch.cat([(d/40)[...,None],s.look[s.kind.gather(1,k)]],-1).flatten(1)
if __name__=='__main__':
    for B in (4096,16384):
        w=Worlds(B); step=torch.compile(w.step); pad=torch.rand(B,18,device=D)*2-1
        for _ in range(12): step(pad)
        torch.cuda.synchronize(); t=time.time(); n=0
        while time.time()-t<3:
            for _ in range(20): x=step(torch.rand(B,18,device=D)*2-1)
            torch.cuda.synchronize(); n+=20
        print(f'worlds alone, {B} at once: {n*B/(time.time()-t):,.0f} moments a second; {torch.cuda.max_memory_allocated()/2**30:.1f} GB; moved {float(w.p[:,[0,2]].norm(dim=1).mean()):.1f} m, found {float(w.score.mean()):.1f}, x {tuple(x.shape)}',flush=True)
        del w,step; torch.cuda.empty_cache()
    from brain import Brain
    for B in (1024,4096):  # kv=1: the small memory of swarm/live
        w=Worlds(B); step=torch.compile(w.step); br=Brain(B,kv=1); x=w.see().float()
        for _ in range(20): x=step(br.step(x).float())
        torch.cuda.synchronize(); t=time.time(); n=0
        while time.time()-t<5:
            for _ in range(20): x=step(br.step(x).float())
            torch.cuda.synchronize(); n+=20
        print(f'worlds and brain, {B} at once: {n*B/(time.time()-t):,.0f} moments a second; {torch.cuda.max_memory_allocated()/2**30:.1f} GB',flush=True)
        del w,step,br; torch.cuda.empty_cache()
