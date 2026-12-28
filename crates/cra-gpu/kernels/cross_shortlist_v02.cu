// Stable compaction of all 64 integer priorities. One CTA per query/head/slot.
#include <cuda_runtime.h>
#include <stdint.h>
namespace {
__global__ void cross(const int64_t *left,const int64_t *right,const uint8_t *lv,const uint8_t *rv,
    int64_t *lc,int64_t *rc,int64_t *take,uint8_t *ok,int64_t *ol,int64_t *orr){
    const int g=blockIdx.x,k=threadIdx.x,lane=k&31,warp=k>>5;
    __shared__ unsigned ballots[2];__shared__ int nl,nr;
    if(!warp){bool a=k<8&&lv[g*8+k],b=k<8&&rv[g*8+k];int x=__popc(__ballot_sync(~0u,a)),y=__popc(__ballot_sync(~0u,b));if(!k){nl=x;nr=y;lc[g]=x;rc[g]=y;}}
    // Enumerate (left_rank+right_rank,left_rank), independent of sample data.
    int rest=k,sum=0;for(;sum<14;++sum){int size=sum<8?sum+1:15-sum;if(rest<size)break;rest-=size;}
    const int i=(sum<8?0:sum-7)+rest,j=sum-i;
    __syncthreads();const int64_t l=left[g*8+i],r=right[g*8+j];bool valid=i<nl&&j<nr&&l!=r;
    const unsigned bits=__ballot_sync(~0u,valid);if(!lane)ballots[warp]=bits;__syncthreads();
    const int good_before=(warp?__popc(ballots[0]):0)+__popc(bits&((1u<<lane)-1));
    const int total=__popc(ballots[0])+__popc(ballots[1]);const int dst=valid?good_before:total+k-good_before;
    if(dst<16){const int z=g*16+dst;take[z]=k;ok[z]=valid;ol[z]=valid?l:0;orr[z]=valid?r:0;}
}
}
extern "C" int cra_launch_cross_v1(const void *const *a,int rows,void *stream){
    cross<<<rows,64,0,reinterpret_cast<cudaStream_t>(stream)>>>(
        (const int64_t*)a[0],(const int64_t*)a[1],(const uint8_t*)a[2],(const uint8_t*)a[3],
        (int64_t*)a[4],(int64_t*)a[5],(int64_t*)a[6],(uint8_t*)a[7],(int64_t*)a[8],(int64_t*)a[9]);
    return int(cudaGetLastError());
}
