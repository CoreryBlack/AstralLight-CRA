// Diagnostic single-head/slot CRA-R/0.2 operator. Compile for SM80 without fast math.
// All pair IDs are owned by the checked native proposal; no gold ledger is accepted.
#include <cuda_runtime.h>
#include <math.h>

namespace {
constexpr int A=32, V=64, D=96, P=16, F=160;
constexpr float inv_scale=0.17677669529663688f, beta=0.25f;
__device__ float feature(const float *l,const float *r,int a) {
    if(a<V)return l[A+a];
    if(a<2*V)return r[A+a-V];
    return l[a-2*V]*r[a-2*V];
}
}
extern "C" __global__ void v02_read(const float *query,const float *left,const float *right,
    const int *pairs,const int *counts,float *prob,float *pooled) {
    const int row=blockIdx.x, lane=threadIdx.x, n=counts[row];const float *q=query+row*A;
    const int *ids=pairs+row*P*2; __shared__ float z[P],maximum,den;
    if(lane<P){float score=-INFINITY;
        if(lane<n){const float *l=left+ids[2*lane]*D,*r=right+ids[2*lane+1]*D;
            float dot=0,lq=0,rq=0;
            for(int a=0;a<A;++a){const float t=__fmul_rn(l[a],q[a]);dot=__fmaf_rn(t,r[a],dot);lq+=t;rq+=__fmul_rn(r[a],q[a]);}
            score=dot*inv_scale+beta*(lq*inv_scale+rq*inv_scale);}
        z[lane]=score;}
    __syncthreads();if(lane==0){float m=n?z[0]:0;for(int p=1;p<n;++p)m=fmaxf(m,z[p]);maximum=m;}__syncthreads();
    if(lane<P)z[lane]=lane<n?expf(z[lane]-maximum):0;__syncthreads();
    if(lane==0){float s=0;for(int p=0;p<n;++p)s+=z[p];den=n?1.f/s:0;}__syncthreads();
    if(lane<P){z[lane]*=den;prob[row*P+lane]=z[lane];}__syncthreads();
    for(int a=lane;a<F;a+=blockDim.x){float sum=0;for(int p=0;p<n;++p){const float *l=left+ids[2*p]*D,*r=right+ids[2*p+1]*D;sum=__fmaf_rn(z[p],feature(l,r,a),sum);}pooled[row*F+a]=sum;}
}
extern "C" __global__ void v02_query_vjp(const float *left,const float *right,const int *pairs,
    const int *counts,const float *prob,const float *cot,float *dz,float *dq) {
    const int row=blockIdx.x,lane=threadIdx.x,n=counts[row];const int *ids=pairs+row*P*2;
    const float *up=cot+row*F,*w=prob+row*P;__shared__ float g[P],mean;
    if(lane<P){float sum=0;if(lane<n){const float *l=left+ids[2*lane]*D,*r=right+ids[2*lane+1]*D;
        for(int a=0;a<F;++a)sum=__fmaf_rn(up[a],feature(l,r,a),sum);}g[lane]=sum;}__syncthreads();
    if(lane==0){float m=0;for(int p=0;p<n;++p)m=__fmaf_rn(w[p],g[p],m);mean=m;}__syncthreads();
    if(lane<P){g[lane]=(w[lane]*(g[lane]-mean))*inv_scale;dz[row*P+lane]=g[lane];}__syncthreads();
    if(lane<A){float d=0;for(int p=0;p<n;++p){float l=left[ids[2*p]*D+lane],r=right[ids[2*p+1]*D+lane];d=__fmaf_rn(g[p],l*r+beta*(l+r),d);}dq[row*A+lane]=d;}
}
extern "C" __global__ void v02_end_vjp(const float *query,const float *left,const float *right,const int *pairs,
    const int *counts,const float *prob,const float *cot,const float *dz,float *dl,float *dr,int rows){
    const int end=blockIdx.x,a=threadIdx.x;if(a>=D)return;float lsum=0,rsum=0;
    for(int row=end;row<rows;++row){const float *u=cot+row*F;for(int p=0;p<counts[row];++p){int i=row*P+p,li=pairs[2*i],ri=pairs[2*i+1];
        if(li==end){float g=a<A?prob[i]*u[2*V+a]*right[ri*D+a]+dz[i]*query[row*A+a]*(right[ri*D+a]+beta):prob[i]*u[a-A];lsum+=g;}
        if(ri==end){float g=a<A?prob[i]*u[2*V+a]*left[li*D+a]+dz[i]*query[row*A+a]*(left[li*D+a]+beta):prob[i]*u[V+a-A];rsum+=g;}}}
    dl[end*D+a]=lsum;dr[end*D+a]=rsum;
}
