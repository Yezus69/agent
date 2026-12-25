"""Can the worth of an experiment be taught as a label? Worlds: 8 things with looks never seen, 4 acts, hidden: which thing+act wins, which thing hurts, which thing tells the winner.
Five tries of 8 experiments, layout shuffled. python voi.py MODE LOOKS RULES SECONDS   MODE voi|goal|rl ; LOOKS 0 = without end; RULES = rule books per look-set, 0 = without end"""
import sys, time, json, itertools, torch, torch.nn as nn, torch.nn.functional as F
mode, NW, NR, SEC = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
torch.manual_seed(0); D='cuda'; torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32=True
K,A,T,TR,DL=8,4,8,5,16; B=1024
H=torch.tensor([(g,a,d,x) for g in range(K) for a in range(A) for d in range(K) if d!=g for x in range(K) if x not in(g,d)],device=D); n=len(H); P=K*A
k=torch.arange(K,device=D).repeat_interleave(A); c=torch.arange(A,device=D).repeat(K)
O=torch.zeros(n,P,dtype=torch.long,device=D)
O[H[:,2:3]==k]=1; O=torch.where(H[:,2:3]==k,3+H[:,:1],torch.where(H[:,3:4]==k,1,torch.where((H[:,:1]==k)&(H[:,1:2]==c),2,0)))
R=n//P; OH=F.one_hot(O,3+K).float().view(P,R,P,3+K)
def teacher(alive):
    m=torch.einsum('bpr,prxo->bpxo',alive.view(-1,P,R),OH); tot=m.sum(1); pr=tot/tot.sum(-1,keepdim=True)
    cost=((m>0).sum(1)+1)/2.; cost[:,:,2]=0; cost[:,:,1]+=3
    return 1+(pr*cost).sum(-1)
class Net(nn.Module):
    def __init__(s,d=128):
        super().__init__(); s.h=nn.Linear(DL*2+A+3+2,d); s.t=nn.Linear(DL,d); s.pos=nn.Parameter(torch.randn(T*TR,d)*.02)
        s.f=nn.TransformerEncoder(nn.TransformerEncoderLayer(d,4,4*d,0,'gelu',batch_first=True,norm_first=True),4,enable_nested_tensor=False); s.o=nn.Linear(d,A); s.v=nn.Linear(d,1)
    def forward(s,h,t,mask):
        x=torch.cat([s.t(t),s.h(h)+s.pos],1); m=torch.cat([torch.zeros(len(t),K,dtype=torch.bool,device=D),mask],1)
        y=s.f(x,src_key_padding_mask=m); return s.o(y[:,:K]).flatten(1),s.v(y[:,:K].mean(1))[:,0]
PL=torch.randn(NW,K,DL,device=D) if NW else None; PR=torch.randint(n,(NW,NR),device=D) if NW and NR else None
def worlds(b,new):
    if new or not NW: return torch.randn(b,K,DL,device=D),torch.randint(n,(b,),device=D)
    w=torch.randint(NW,(b,),device=D); return PL[w],(PR[w,torch.randint(NR,(b,),device=D)] if NR else torch.randint(n,(b,),device=D))
def live(net,b,new=False,act='net',wipe=False):
    L,r=worlds(b,new); I=torch.arange(b,device=D); alive=torch.ones(b,n,device=D); h=torch.zeros(b,T*TR,DL*2+A+5,device=D); mask=torch.ones(b,T*TR,dtype=torch.bool,device=D)
    S=[];win=torch.zeros(b,TR,device=D); tell=torch.zeros(b,TR,device=D)
    for tr in range(TR):
        on=torch.ones(b,dtype=torch.bool,device=D)
        if wipe: mask[:]=True
        for t in range(T):
            i=tr*T+t; p=torch.rand(b,K,device=D).argsort(1); Lt=L.gather(1,p[...,None].expand(-1,-1,DL)); Lt=Lt+.1*torch.randn_like(Lt)
            with torch.autocast('cuda',torch.bfloat16),torch.no_grad(): lo,v=net(h,Lt,mask)
            lo=lo.float(); q=None
            if act=='teach' or mode=='voi' and not new:
                q=teacher(alive).view(b,K,A).gather(1,p[...,None].expand(-1,-1,A)).flatten(1)
            a=(-q+1e-3*torch.rand_like(q)).argmax(1) if act=='teach' else torch.distributions.Categorical(logits=lo).sample()
            slot=a//A; th=p[I,slot]; x=th*A+a%A; o=O[r,x]
            gl=(p==H[r,0,None]).float().argmax(1)*A+H[r,1]
            if not new: S.append(dict(h=h.clone(),t=Lt,m=mask.clone(),a=a,on=on.clone(),q=q,g=gl,lp=F.log_softmax(lo,1)[I,a],v=v.float(),r=((o==2)&on).float()-.3*((o==1)&on).float()))
            win[:,tr]+=(on&(o==2)); tell[:,tr]+=(on&(o>2))
            e=torch.cat([Lt[I,slot],torch.where((o>2)[:,None],L[I,(o-3).clamp(0)],0.),F.one_hot(a%A,A),F.one_hot(o.clamp(max=3),4)[:,1:],torch.full((b,1),tr/4.,device=D),torch.ones(b,1,device=D)],1)
            h[:,i]=torch.where(on[:,None],e,h[:,i]); mask[:,i]=~on
            alive=torch.where(on[:,None],alive*(O[:,x].T==o[:,None]),alive); on=on&~((o==1)|(o==2))
    return S,win,tell
net=Net().to(D); opt=torch.optim.AdamW(net.parameters(),3e-4,weight_decay=.01); t0=time.time(); lived=0; nxt=1e5; log=[]
def show():
    with torch.no_grad(): _,w,te=live(net,2048,True); _,z,_=live(net,2048,True,wipe=True)
    f=lambda x:[round(y,3) for y in x.mean(0).tolist()]
    print(json.dumps(dict(mode=mode,looks=NW,rules=NR,lived=int(lived),sec=round(time.time()-t0),win=f(w),asks=f(te),wiped=f(z))),flush=True)
if mode=='voi' and not NW:
    _,w,te=live(net,2048,True,act='teach'); print('teacher itself',w.mean(0).tolist(),te.mean(0).tolist(),flush=True)
while time.time()-t0<SEC:
    S,w,_=live(net,B); C={k:torch.stack([s[k] for s in S]) for k in S[0] if S[0][k] is not None}; on=C['on']; lived+=on.sum().item()
    if mode=='rl':
        G=torch.zeros_like(C['r']); adv=torch.zeros_like(G); g=0; nv=0
        for i in reversed(range(len(S))): de=C['r'][i]+.97*nv-C['v'][i]; g=de+.97*.95*g; adv[i]=g; nv=C['v'][i]
        G=adv+C['v']; C['adv']=(adv-adv[on].mean())/adv[on].std(); C['G']=G
    X={k:v[on] for k,v in C.items()}; N=len(X['a'])
    for ep in range(3 if mode=='rl' else 1):
        for j in torch.randperm(N,device=D).split(2048):
            with torch.autocast('cuda',torch.bfloat16): lo,v=net(X['h'][j],X['t'][j],X['m'][j])
            lo,v=lo.float(),v.float(); l=F.log_softmax(lo,1)
            if mode=='voi': loss=-(F.softmax(-X['q'][j]*4,1)*l).sum(1).mean()
            elif mode=='goal': loss=F.nll_loss(l,X['g'][j])
            else:
                ra=(l[torch.arange(len(j)),X['a'][j]]-X['lp'][j]).exp(); ad=X['adv'][j]
                loss=-torch.min(ra*ad,ra.clamp(.8,1.2)*ad).mean()+.5*F.mse_loss(v,X['G'][j])+.01*(l.exp()*l).sum(1).mean()
            opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(),1.); opt.step()
    if lived>nxt: show(); nxt=lived*1.7
show()
