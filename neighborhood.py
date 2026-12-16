"""CSR mean and its transpose. Do not assume undirected adjacency or regular padding."""
import torch
import triton
import triton.language as tl


@triton.jit
def aggregate(X,R,E,Y,N,ROWS:tl.constexpr,C:tl.constexpr,BACK:tl.constexpr,TRANSPOSE:tl.constexpr):
    i=tl.program_id(0)*ROWS+tl.arange(0,ROWS)
    c=tl.program_id(1)*C+tl.arange(0,C)
    a=tl.load(R+i,i<N,0).to(tl.int32)
    d=tl.load(R+i+1,i<N,0).to(tl.int32)-a
    den=tl.maximum(d,1).to(tl.float32)[:,None]
    off=i[:,None]*80+c[None,:]
    mask=(i[:,None]<N)&(c[None,:]<80)
    if BACK:
        val=tl.load(X+off,mask,0).to(tl.float32)/den
    else:
        y=tl.full((ROWS,C),0,tl.float32)
    for k in range(0,tl.max(d,0)):
        idx=tl.load(E+a+k,k<d,0).to(tl.int32)
        dest=idx[:,None]*80+c[None,:]
        valid=(k<d[:,None])&(c[None,:]<80)
        if BACK:
            tl.atomic_add(Y+dest,val,valid,sem='relaxed')
        elif TRANSPOSE:
            # For symmetric A, (D^-1 A)^T g = A (D^-1 g).
            degree=(tl.load(R+idx+1)-tl.load(R+idx)).to(tl.float32)
            y+=tl.load(X+dest,valid,0).to(tl.float32)/tl.maximum(degree,1.)[:,None]
        else:
            y+=tl.load(X+dest,valid,0).to(tl.float32)
    if TRANSPOSE:
        tl.store(Y+off,y,mask)
    elif not BACK:
        tl.store(Y+off,y/den,mask)


def call(x,r,e,plan,back,transpose=False,*,output_dtype=None):
    x=x.contiguous()
    n=x.shape[0]
    assert x.shape==(n,80) and r.shape==(n+1,) and r.is_contiguous() and e.is_contiguous()
    rows,c,w=plan
    dtype=output_dtype or x.dtype
    y=torch.zeros_like(x,dtype=torch.float32) if back else torch.empty_like(x, dtype=dtype)
    aggregate[(triton.cdiv(n,rows),triton.cdiv(80,c))](x,r,e,y,n,rows,c,back,transpose,num_warps=w)
    return y.to(dtype)

class _Mean(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, r, e, symmetric, project_bf16):
        ctx.save_for_backward(r, e)
        ctx.symmetric = symmetric
        ctx.project_bf16 = project_bf16
        if project_bf16:
            return call(x, r, e, (16, 32, 4), False, output_dtype=torch.bfloat16)
        return call(x, r, e, (8, 32, 2), False)

    @staticmethod
    def backward(ctx, g):
        r, e = ctx.saved_tensors
        if ctx.project_bf16:
            dx = call(g, r, e, (16, 32, 1), False, True, output_dtype=torch.float32)
        elif ctx.symmetric:
            dx = call(g, r, e, (32, 32, 8), False, True)
        else:
            dx = call(g, r, e, (16, 16, 8), True)
        return dx, None, None, None, None


def mean(x, rows, edges, symmetric=False, *, for_projection=False):
    # Only move the following linear's cast into the store; both reductions stay FP32.
    direct = (for_projection and symmetric and x.dtype == torch.float32
              and torch.is_autocast_enabled('cuda') and torch.get_autocast_dtype('cuda') == torch.bfloat16)
    return _Mean.apply(x, rows, edges, symmetric, direct)


