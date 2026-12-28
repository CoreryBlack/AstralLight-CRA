#include <metal_stdlib>
using namespace metal;
// One SIMD group per final-token four-slot read. The frozen prefix is
// precontracted, NOT a table of expected answers. W is the trainable
// displacement of the native core.write_delta.weight.
constant uint ROW = 394;
kernel void slot_backward(device const float *x [[buffer(0)]],
                          device const float *w [[buffer(1)]],
                          device float *adj [[buffer(2)]],
                          device float *out [[buffer(3)]],
                          constant uint &n [[buffer(4)]],
                          uint t [[thread_position_in_grid]]) {
    const uint b=t/32, i=t%32;
    if(b>=n) return;
    device const float *r=x+ROW*b;
    float4 s=0.f,v=0.f;
    for(uint k=0;k<32;++k){
        float a=w[32*i+k];
        s+=a*float4(r[k],r[32+k],r[64+k],r[96+k]);
    }
    float4 logits,values;
    for(uint j=0;j<4;++j){
        uint l=32*j+i;
        logits[j]=r[384+j]+simd_sum(s[j]*r[128+l]);
        values[j]=r[388+j]+simd_sum(s[j]*r[256+l]);
    }
    float4 p=exp(logits-max(max(logits.x,logits.y),max(logits.z,logits.w)));
    p/=dot(p,float4(1.f));
    float y=dot(p,values);
    float e=y+r[392];
    float u=e*r[393];
    for(uint j=0;j<4;++j){
        uint l=32*j+i;
        adj[b*128+l]=u*p[j]*(r[256+l]+(values[j]-y)*r[128+l]);
    }
    if(i==0) out[1024+b]=0.5f*e*u;
}
// Tiled outer products, split the batch to keep all cores occupied.
kernel void partial(device const float *x [[buffer(0)]],
                    device const float *adj [[buffer(1)]],
                    device float *parts [[buffer(2)]],
                    constant uint &n [[buffer(3)]],
                    uint3 tid [[thread_position_in_grid]]) {
    uint k=tid.x, i=tid.y, b=tid.z*16;
    float g=0.f;
    for(uint l=b;l<min(b+16,n);++l){
        for(uint j=0;j<4;++j){
            g += adj[128*l+32*j+i]*x[l*ROW+32*j+k];
        }
    }
    parts[1024*tid.z+32*i+k]=g;
}
kernel void reduce_grad(device const float *parts [[buffer(0)]],
                        device float *out [[buffer(1)]],
                        constant uint &n [[buffer(2)]],
                        uint k [[thread_position_in_grid]]) {
    float g=0.f;
    for(uint j=0;j<(n+15)/16;++j) g+=parts[1024*j+k];
    out[k]=g;
}
