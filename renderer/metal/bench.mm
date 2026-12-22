#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <vector>
#include <fstream>
#include <string>
#include <chrono>
#include <algorithm>
#include <cmath>
using namespace std;
double now(){return chrono::duration<double,milli>(chrono::steady_clock::now().time_since_epoch()).count();}
void check(bool ok,NSString* reason){if(!ok){fprintf(stderr,"%s\n",reason.UTF8String);exit(1);}}
struct Scene {float a[16],side; unsigned m;};
struct Item {string filename;Scene s;vector<float> verts,dst;id<MTLBuffer> in,out;};
struct Stats {double gpu,wall,upload,copy;};
int main(int argc,char**argv){@autoreleasepool{
 if(argc<5){fprintf(stderr,"usage: ./bench resolution grid_side repeats scene.geo [...]\n");return 2;}
 int n=atoi(argv[1]),m=atoi(argv[2]),k=atoi(argv[3]);
 check(n>0&&n<=1024&&m>0&&m<=16&&k>0&&k<=1000&&argc<=36,@"Invalid arguments");
 double origin=now(); id<MTLDevice> dev=MTLCreateSystemDefaultDevice();check(dev!=nil,@"Metal unavailable");
 NSError* err=nil;
 NSString* src=[NSString stringWithContentsOfFile:@"ombre.metal" encoding:NSUTF8StringEncoding error:&err]; check(src!=nil,err.localizedDescription);
 id<MTLLibrary> lib=[dev newLibraryWithSource:src options:nil error:&err];check(lib!=nil,err.localizedDescription);
 MTLRenderPipelineDescriptor* desc=[MTLRenderPipelineDescriptor new];
 desc.inputPrimitiveTopology=MTLPrimitiveTopologyClassTriangle;
 desc.vertexFunction=[lib newFunctionWithName:@"project"];
 desc.fragmentFunction=[lib newFunctionWithName:@"coverage"];
 desc.colorAttachments[0].pixelFormat=MTLPixelFormatR8Unorm;
 id<MTLRenderPipelineState> rp=[dev newRenderPipelineStateWithDescriptor:desc error:&err];check(rp!=nil,err.localizedDescription);
 id<MTLComputePipelineState> cp=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"integrate"] error:&err];check(cp!=nil,err.localizedDescription);
 id<MTLCommandQueue> queue=[dev newCommandQueue];
 fprintf(stderr,"%s, setup %.2f ms\n",dev.name.UTF8String,now()-origin);
 auto td=[MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm width:n height:n mipmapped:NO];
 td.textureType=MTLTextureType2DArray; td.arrayLength=m*m; td.usage=MTLTextureUsageRenderTarget|MTLTextureUsageShaderRead; td.storageMode=MTLStorageModePrivate;
 id<MTLTexture> masks=[dev newTextureWithDescriptor:td];check(masks!=nil,@"texture allocation failed");
 auto pass=[MTLRenderPassDescriptor renderPassDescriptor];pass.renderTargetArrayLength=m*m;
 auto col=pass.colorAttachments[0];col.texture=masks;col.loadAction=MTLLoadActionClear;col.storeAction=MTLStoreActionStore;col.clearColor=MTLClearColorMake(0,0,0,0);
 vector<Item> items;
 for(int a=4;a<argc;a++){
    Item it{};it.filename=argv[a];ifstream f(argv[a],ios::binary|ios::ate);long len=f.tellg();
    check(len>68&&(len-68)%36==0&&len<100000000,@"Bad geometry");
    f.seekg(0); f.read((char*)&it.s,68);it.s.m=m;
    it.verts.resize((len-68)/4);f.read((char*)it.verts.data(),len-68);check(f.good(),@"Read failed");
    it.dst.resize(n*n/4);
    it.in=[dev newBufferWithLength:len-68 options:MTLResourceStorageModeShared];
    it.out=[dev newBufferWithLength:n*n options:MTLResourceStorageModeShared];check(it.in&&it.out,@"Buffer allocation failed");
    items.push_back(std::move(it));
 }
 bool resident=false;
 auto run=[&](int start,int count)->Stats{@autoreleasepool{
    double t0=now();
    if(!resident)for(int i=start;i<start+count;i++){auto &x=items[i];memcpy(x.in.contents,x.verts.data(),x.verts.size()*4);}
    double t1=now();
    id<MTLCommandBuffer> cmd=[queue commandBuffer];
    for(int i=start;i<start+count;i++){
       auto &x=items[i];auto r=[cmd renderCommandEncoderWithDescriptor:pass];
       [r setRenderPipelineState:rp];[r setVertexBytes:&x.s length:sizeof(Scene) atIndex:0];
       [r setVertexBuffer:x.in offset:0 atIndex:1];
       [r drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:x.verts.size()/3 instanceCount:m*m];
       [r endEncoding];
       auto c=[cmd computeCommandEncoder]; [c setComputePipelineState:cp];
       [c setTexture:masks atIndex:0];[c setBytes:&x.s length:sizeof(Scene) atIndex:0];
       [c setBuffer:x.out offset:0 atIndex:1];
       [c dispatchThreads:MTLSizeMake(n/2,n/2,1) threadsPerThreadgroup:MTLSizeMake(16,8,1)];[c endEncoding];
    }
    [cmd commit];[cmd waitUntilCompleted]; double t2=now();
    check(cmd.status==MTLCommandBufferStatusCompleted,cmd.error.localizedDescription);
    if(!resident)for(int i=start;i<start+count;i++){auto &x=items[i];memcpy(x.dst.data(),x.out.contents,n*n);}
    double t3=now();
    return {(cmd.GPUEndTime-cmd.GPUStartTime)*1000/count,(t3-t0)/count,(t1-t0)/count,(t3-t2)/count};
 }};
 int count=(int)items.size();
 auto print=[&](const char* label,int rep,Stats a){printf("%d,%d,%s,%d,%.6f,%.6f,%.6f,%.6f\n",n,m*m,label,rep,a.gpu,a.wall,a.upload,a.copy);};
 for(int j=0;j<8;j++)run(0,count);
 resident=getenv("RESIDENT")!=nullptr;
 if(getenv("ROTATE_LIGHT")){
    vector<Scene> bases;for(auto& item:items)bases.push_back(item.s);
    double wall0=now(),gpu=0,up=0,down=0;
    for(int j=0;j<k;j++){
        for(int i=0;i<count;i++){
            float angle=6.283185307179586*(j+double(i)/count)/k;
            float ca=cosf(angle),sa=sinf(angle);
            for(int l=0;l<4;l++){
                float x=bases[i].a[l],y=bases[i].a[4+l];
                items[i].s.a[l]=ca*x-sa*y;
                items[i].s.a[4+l]=sa*x+ca*y;
            }
        }
        Stats r=run(0,count);gpu+=r.gpu;up+=r.upload;down+=r.copy;
    }
    double elapsed=now()-wall0;
    printf("%d,%d,%d,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f\n",n,m*m,k*count,elapsed/1000,1000*k*count/elapsed,elapsed/(k*count),gpu/k,up/k,down/k);
    return 0;
 }
 for(int j=0;j<k;j++){
    if(j<15)
    for(int i=0;i<count;i++){int idx=(i+j)%count;print(items[idx].filename.c_str(),j,run(idx,1));}
    print("batch",j,run(0,count));
 }
 for(auto &x:items){
   for(float f:x.dst)check(isfinite(f)&&f>=0&&f<1.00001,@"invalid output");
   string output=x.filename+"."+to_string(n)+"."+to_string(m*m)+".f32";
   ofstream f(output,ios::binary);
   f.write((char*)x.dst.data(),n*n);check(f.good(),@"Write failed");
 }
}}
