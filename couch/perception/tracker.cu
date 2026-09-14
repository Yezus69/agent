#include <cuda_runtime.h>
#include <cmath>

__device__ void track_frame(const float *f, const float *tpl, float *v, float *hist,
                           int r, int c, const float *cfg, const float *scale, float *sim, int *queue, int *seen) {
  int p=threadIdx.x,n=r*c;
  if(p<n) {
    float dot=0,nf=0,nt=0;
    for(int d=0;d<128;++d) {
      float a=f[p*128+d]*scale[d],b=tpl[d]*scale[d];dot+=a*b;nf+=a*a;nt+=b*b;
    }
    sim[p]=dot/(fmaxf(sqrtf(nf),1e-6f)*fmaxf(sqrtf(nt),1e-6f));seen[p]=0;
  }
  __syncthreads();
  if(!p) {
    int rr=min(int(v[1]*r),r-1),cc=min(int(v[0]*c),c-1),best=-1,glob=0;
    float conf=-2;
    for(int k=0;k<n;++k) {
      if(sim[k]>sim[glob])glob=k;
      if(abs(k/c-rr)<=int(cfg[0])/2 && abs(k%c-cc)<=int(cfg[0])/2 && sim[k]>conf) {best=k;conf=sim[k];}
    }
    v[9]=conf<cfg[2]?v[9]+1:0;v[3]=(v[3]||v[9]>=cfg[3]);v[11]=0;
    if(v[3]) {
      float outside=-1;
      for(int k=0;k<n;++k)
        if(abs(k/c-glob/c)>int(cfg[7])/2 || abs(k%c-glob%c)>int(cfg[7])/2)outside=fmaxf(outside,sim[k]);
      if(sim[glob]>=cfg[5] && outside<sim[glob]-cfg[6]) {
        best=glob;rr=glob/c;cc=glob%c;conf=sim[glob];v[3]=v[9]=0;v[11]=1;
      }
    }
    if(v[11]) {v[0]=(cc+0.5f)/c;v[1]=(rr+0.5f)/r;}
    else if(!v[3]) {
      float sx=0,sy=0,z=0;
      for(int k=0;k<n;++k)if(abs(k/c-rr)<=int(cfg[0])/2 && abs(k%c-cc)<=int(cfg[0])/2) {
        float h=expf(cfg[1]*(sim[k]-conf));z+=h;sx+=h*(k%c+0.5f)/c;sy+=h*(k/c+0.5f)/r;
      }
      v[0]=sx/z;v[1]=sy/z;
    }
    if(!v[3] && conf>=cfg[2]) {
      float edges[4]={v[1]*r,(1-v[1])*r,v[0]*c,(1-v[0])*c};int e=0;
      for(int k=0;k<4;++k){v[4+k]=0;if(edges[k]<edges[e])e=k;}
      v[4+e]=edges[e]<=cfg[9];
    }
    bool interior=!(v[4]||v[5]||v[6]||v[7]);
    v[10]=(conf<cfg[2] && interior && sim[glob]<cfg[8])?v[10]+1:0;v[12]=v[10]>=cfg[4];v[13]=conf;
    int head=0,tail=0;
    if(best>=0 && sim[best]>cfg[10]){queue[tail++]=best;seen[best]=1;}
    while(head<tail) {
      int k=queue[head++],adj[4]={k-c,k+c,k-1,k+1};
      for(int d=0;d<4;++d) {
        int a=adj[d];
        if(a<0||a>=n||(d==2&&k%c==0)||(d==3&&k%c==c-1))continue;
        if(!seen[a] && sim[a]>cfg[10]){seen[a]=1;queue[tail++]=a;}
      }
    }
    v[2]=float(tail)/n;
    for(int k=0;k<49;++k)hist[k]=hist[k+1];hist[49]=v[2];
  }
  __syncthreads();
}

__global__ void track_kernel(const float *f,float *tpl,float *s,float *hist,float *counts,int r,int c,
                             const float *cfg,const float *scale,const float *ring,int ring_n,const long long *tick,
                             const long long *command,const float *templates,const float *centers,long long *applied) {
  int j=blockIdx.x,p=threadIdx.x;
  __shared__ float sim[1024];
  __shared__ int queue[1024],seen[1024];
  __shared__ long long begin,end;
  const long long *cmd=command+j*3;
  float *v=s+j*16,*th=hist+j*50,*tp=tpl+j*128;
  if(!p) {
    begin=end=*tick;
    if(cmd[0]!=applied[j]) {
      applied[j]=cmd[0];
      for(int k=0;k<16;++k)v[k]=0;
      for(int k=0;k<50;++k)th[k]=0;
      for(int k=0;k<128;++k)tp[k]=cmd[1]==1?templates[j*128+k]:0;
      if(cmd[1]==1) {
        v[0]=centers[j*2];v[1]=centers[j*2+1];v[8]=1;
        float edges[4]={v[1]*r,(1-v[1])*r,v[0]*c,(1-v[0])*c};int e=0;
        for(int k=1;k<4;++k)if(edges[k]<edges[e])e=k;
        v[4+e]=edges[e]<=cfg[9];v[3]=cmd[2]<*tick-1-ring_n;
        begin=max(cmd[2]+1,max(0LL,*tick-ring_n));
      }
    }
  }
  __syncthreads();
  if(!v[8])return;
  for(long long t=begin;t<end;++t)track_frame(ring+(t%ring_n)*r*c*128,tp,v,th,r,c,cfg,scale,sim,queue,seen);
  track_frame(f,tp,v,th,r,c,cfg,scale,sim,queue,seen);
  if(!p){atomicAdd(counts,1);atomicAdd(counts+1,v[3]);atomicAdd(counts+2,v[12]);atomicAdd(counts+3,v[11]);}
}

extern "C" __declspec(dllexport) void track(const float *f,float *tpl,float *s,float *hist,float *counts,int r,int c,
                                           int n,const float *cfg,const float *scale,const float *ring,int ring_n,const long long *tick,
                                           const long long *command,const float *templates,const float *centers,
                                           long long *applied,cudaStream_t stream) {
  track_kernel<<<n,1024,0,stream>>>(f,tpl,s,hist,counts,r,c,cfg,scale,ring,ring_n,tick,command,templates,centers,applied);
}
