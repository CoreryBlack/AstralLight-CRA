// Thin Metal process boundary. Rust owns the model, optimizer and examples.
// One immutable dataset per child. Never substitute CPU if Metal is absent.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <stdio.h>
#include <stdint.h>
static id<MTLComputePipelineState> pipeline(id<MTLDevice> d, id<MTLLibrary> lib, NSString *fn){
    NSError *e=nil;
    id<MTLFunction> f=[lib newFunctionWithName:fn];
    if(!f) return nil;
    id<MTLComputePipelineState> p=[d newComputePipelineStateWithFunction:f error:&e];
    if(!p) NSLog(@"%@",e);
    return p;
}
int main(int argc,char **argv){
  @autoreleasepool{
    if(argc!=3) return 2;
    unsigned n=(unsigned)strtoul(argv[2],NULL,10);
    if(!n||n>100000) return 3;
    id<MTLDevice> d=MTLCreateSystemDefaultDevice();
    if(!d){fprintf(stderr,"No Metal device\n");return 4;}
    NSError *e=nil;
    NSString *src=[NSString stringWithContentsOfFile:[NSString stringWithUTF8String:argv[1]]
        encoding:NSUTF8StringEncoding error:&e];
    if(!src){NSLog(@"%@",e);return 5;}
    MTLCompileOptions *opts=[MTLCompileOptions new];
    opts.mathMode=MTLMathModeSafe;
    id<MTLLibrary> lib=[d newLibraryWithSource:src options:opts error:&e];
    if(!lib){NSLog(@"%@",e);return 6;}
    id<MTLComputePipelineState> f=pipeline(d,lib,@"slot_backward");
    id<MTLComputePipelineState> p=pipeline(d,lib,@"partial");
    id<MTLComputePipelineState> r=pipeline(d,lib,@"reduce_grad");
    id<MTLCommandQueue> q=[d newCommandQueue];
    if(!q||!f||!p||!r||f.threadExecutionWidth!=32) return 7;
    unsigned tiles=(n+15)/16;
    id<MTLBuffer> x=[d newBufferWithLength:394*n*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> w=[d newBufferWithLength:1024*4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> a=[d newBufferWithLength:128*n*4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tmp=[d newBufferWithLength:1024*tiles*4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> out=[d newBufferWithLength:(1024+n)*4 options:MTLResourceStorageModeShared];
    if(!x||!w||!a||!tmp||!out) return 8;
    if(fread(x.contents,4,n*394,stdin)!=n*394) return 9;
    printf("%s\n",d.name.UTF8String);fflush(stdout);
    for(;;) @autoreleasepool{
        size_t got=fread(w.contents,4,1024,stdin);
        if(!got && feof(stdin)) return 0;
        if(got!=1024) return 10;
        id<MTLCommandBuffer> cmd=[q commandBuffer];
        id<MTLComputeCommandEncoder> enc=[cmd computeCommandEncoder];
        [enc setComputePipelineState:f];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1];
        [enc setBuffer:a offset:0 atIndex:2]; [enc setBuffer:out offset:0 atIndex:3];
        [enc setBytes:&n length:4 atIndex:4];
        [enc dispatchThreads:MTLSizeMake(32*n,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc setComputePipelineState:p];
        [enc setBuffer:x offset:0 atIndex:0]; [enc setBuffer:a offset:0 atIndex:1];
        [enc setBuffer:tmp offset:0 atIndex:2]; [enc setBytes:&n length:4 atIndex:3];
        [enc dispatchThreads:MTLSizeMake(32,32,tiles) threadsPerThreadgroup:MTLSizeMake(32,8,1)];
        [enc setComputePipelineState:r];
        [enc setBuffer:tmp offset:0 atIndex:0]; [enc setBuffer:out offset:0 atIndex:1];
        [enc setBytes:&n length:4 atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1024,1,1) threadsPerThreadgroup:MTLSizeMake(128,1,1)];
        [enc endEncoding]; [cmd commit]; [cmd waitUntilCompleted];
        if(cmd.status!=MTLCommandBufferStatusCompleted){NSLog(@"%@",cmd.error);return 11;}
        double elapsed=cmd.GPUEndTime-cmd.GPUStartTime;
        if(fwrite(&elapsed,8,1,stdout)!=1||fwrite(out.contents,4,1024+n,stdout)!=1024+n) return 12;
        fflush(stdout);
    }
  }
}
