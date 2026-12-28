import torch, time, statistics
torch.backends.cuda.matmul.allow_tf32=False
dev='cuda'
def bench(fn, iters=5):
    for _ in range(1): fn()
    torch.cuda.synchronize(); start=torch.cuda.Event(True); end=torch.cuda.Event(True)
    ts=[]
    for _ in range(iters):
        start.record(); fn(); end.record(); torch.cuda.synchronize(); ts.append(start.elapsed_time(end))
    return statistics.median(ts)
for B,Q in [(4,1024),(4,512),(1,1024)]:
    shape=(B,Q,8,3,1024)
    x=torch.randn(shape,device=dev)
    bits=x.contiguous().view(torch.int32).to(torch.int64)&0xFFFFFFFF
    key=torch.where((bits>>31).bool(), bits^0xFFFFFFFF, bits^0x80000000)
    packed=(key<<10)|((1024-1)-torch.arange(1024,device=dev))
    packedf=packed.to(torch.float64)
    print('shape',shape)
    print(' float topk sorted', bench(lambda: torch.topk(x,8,dim=-1,largest=True,sorted=True)))
    print(' float topk unsorted', bench(lambda: torch.topk(x,8,dim=-1,largest=True,sorted=False)))
    print(' int64 topk sorted', bench(lambda: torch.topk(packed,8,dim=-1,largest=True,sorted=True)))
    print(' int64 topk unsorted', bench(lambda: torch.topk(packed,8,dim=-1,largest=True,sorted=False)))
    print(' float64 topk sorted', bench(lambda: torch.topk(packedf,8,dim=-1,largest=True,sorted=True)))
    del x,bits,key,packed,packedf; torch.cuda.empty_cache()
