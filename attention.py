"""Three-view attention, 4 heads x 20 channels. FP32 reductions on BF16 projections."""
import math
import torch,triton
import triton.language as tl


@triton.jit
def mix(X,Y,G,DX,N,T:tl.constexpr,BACK:tl.constexpr):
    h=tl.program_id(0)*T+tl.arange(0,T)
    d=tl.arange(0,32)
    ix=(h//4*240+h%4*20)[:,None]+d[None,:]
    stride=N*240
    mask=(h[:,None]<4*N)&(d[None,:]<20)
    dst=h[:,None]*80//4+d[None,:]
    if BACK:
        g=tl.load(G+dst,mask,0).to(tl.float32)
    q=();k=();v=()
    for i in tl.static_range(3):
        q+=(tl.load(X+ix+stride*i,mask,0).to(tl.float32),)
        k+=(tl.load(X+ix+stride*i+80,mask,0).to(tl.float32),)
        v+=(tl.load(X+ix+stride*i+160,mask,0).to(tl.float32),)
    a=tl.full((T,),0.,tl.float32);b=a;c=a
    if BACK:
        ga=tl.sum(v[0]*g,1)/3.;gb=tl.sum(v[1]*g,1)/3.;gc=tl.sum(v[2]*g,1)/3.
        ka=tl.full((T,32),0.,tl.float32);kb=ka;kc=ka
    for i in tl.static_range(3):
        l0=tl.sum(q[i]*k[0],1)*0.22360679774997896
        l1=tl.sum(q[i]*k[1],1)*0.22360679774997896
        l2=tl.sum(q[i]*k[2],1)*0.22360679774997896
        peak=tl.maximum(l0,tl.maximum(l1,l2))
        u=tl.exp(l0-peak);w=tl.exp(l1-peak);z=tl.exp(l2-peak)
        inv=1./(u+w+z)
        u=u*inv;w=w*inv;z=z*inv
        a+=u;b+=w;c+=z
        if BACK:
            avg=ga*u+gb*w+gc*z
            sa=((ga-avg)*u*0.22360679774997896)[:,None]
            sb=((gb-avg)*w*0.22360679774997896)[:,None]
            sc=((gc-avg)*z*0.22360679774997896)[:,None]
            ka+=sa*q[i];kb+=sb*q[i];kc+=sc*q[i]
            tl.store(DX+ix+stride*i,sa*k[0]+sb*k[1]+sc*k[2],mask)
    if BACK:
        ks=(ka,kb,kc);weights=(a,b,c)
        for i in tl.static_range(3):
            tl.store(DX+ix+stride*i+80,ks[i],mask)
            tl.store(DX+ix+stride*i+160,g*(weights[i]/3.)[:,None],mask)
    else:
        y=v[0]*(a/3.)[:,None]+v[1]*(b/3.)[:,None]+v[2]*(c/3.)[:,None]
        tl.store(Y+dst,y,mask)


def execute(x,plan,g=None):
    t,w=plan;n=x.shape[1]
    if g is None:
        y=x.new_empty((n,80))
        mix[(triton.cdiv(4*n,t),)](x,y,None,None,n,t,False,num_warps=w)
        return y
    dx=torch.empty_like(x)
    mix[(triton.cdiv(4*n,t),)](x,None,g.contiguous(),dx,n,t,True,num_warps=w)
    return dx


def reference(x):
    q,k,v=[u.reshape(len(x),3,4,20).transpose(1,2).float() for u in x.chunk(3,-1)]
    scores=(q.unsqueeze(-2)*k.unsqueeze(-3)).sum(-1)/math.sqrt(20)
    return (scores.softmax(-1).mean(-2).unsqueeze(-1)*v).sum(-2).reshape(-1,80).to(x.dtype)


PLAN = (32, 8)

class _Mix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if x.ndim != 3 or x.shape[0] != 3 or x.shape[2] != 240 or not x.is_cuda:
            raise ValueError('Expected CUDA projections [3, vertices, 240]')
        x = x.contiguous()
        ctx.save_for_backward(x)
        return execute(x, PLAN)

    @staticmethod
    def backward(ctx, g):
        x, = ctx.saved_tensors
        return execute(x, PLAN, g)


fused = _Mix.apply


