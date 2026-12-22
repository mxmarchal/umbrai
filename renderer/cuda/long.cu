#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <cmath>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#define CK(call) do{cudaError_t e=(call);if(e!=cudaSuccess){fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
using U=unsigned;
constexpr int B=12, MAXSIDE=1024, CAP=1<<20;
constexpr float C=.45405414796f,S=.89097409094f;
struct Scene{float a[16],side;};
struct Lamps{float3 l[64],axis;};
struct Large {float2 a,b,c; int x,y,w,h; U scene,light;};
__global__ void makeLights(Scene* scenes,Lamps* lamps,float radians){
 int k=threadIdx.x,j=blockIdx.x; Scene& s=scenes[j];float u=s.side*((k/8+.5f)/8-.5f),v=s.side*((k%8+.5f)/8-.5f);
 float x=s.a[3]+u*s.a[0]+v*s.a[1],y=s.a[7]+u*s.a[4]+v*s.a[5];
 float ca=cosf(radians),sa=sinf(radians);
 lamps[j].l[k]=make_float3(x*ca-y*sa,x*sa+y*ca,s.a[11]+u*s.a[8]+v*s.a[9]);
 if(k==0)lamps[j].axis=make_float3(s.a[2]*ca-s.a[6]*sa,s.a[2]*sa+s.a[6]*ca,s.a[10]);
}
__device__ __forceinline__ float2 project(float3 p,float3 l,int n){
 float t=p.z/(l.z-p.z);
 return make_float2(n*(.5f+(p.x+t*(p.x-l.x))/4.2f)-.5f,n*(.5f-((p.y+t*(p.y-l.y))*C-.45f*S)/4.2f)-.5f);
}
__device__ __forceinline__ float edge(float2 a,float2 b,float2 p){return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
__device__ __forceinline__ void cover(float2 a,float2 b,float2 c,int x,int y,int n,U*mask,int l){
 float2 p=make_float2(x,y);
 if((edge(a,b,p)>=0)&(edge(b,c,p)>=0)&(edge(c,a,p)>=0))atomicOr(&mask[2*(y*n+x)+(l>>5)],1u<<(l&31));
}
__global__ void raster(float3* tri,int count,Lamps* lamps,int scene,int n,U* mask,Large* queue,U* qsize){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count)return;
 int l=blockIdx.y;float3 L=lamps[scene].l[l];
 float2 a=project(tri[3*i],L,n),b=project(tri[3*i+1],L,n),c=project(tri[3*i+2],L,n);
 float det=edge(a,b,c);
 if(det==0)return;
 if(det<0){float2 tmp=b;b=c;c=tmp;}
 int x=max(0,__float2int_ru(fminf(a.x,fminf(b.x,c.x)))),y=max(0,__float2int_ru(fminf(a.y,fminf(b.y,c.y))));
 int w=min(n-1,__float2int_rd(fmaxf(a.x,fmaxf(b.x,c.x))))-x+1;
 int h=min(n-1,__float2int_rd(fmaxf(a.y,fmaxf(b.y,c.y))))-y+1;
 if(w<=0||h<=0)return;
 if(w*h>192){
    U idx=atomicAdd(qsize,1u);
    if(idx<CAP)queue[idx]={a,b,c,x,y,w,h,U(scene),U(l)};
    return;
 }
 U* ptr=mask+2*scene*n*n;
 for(int j=y;j<y+h;j++)for(int k=x;k<x+w;k++)cover(a,b,c,k,j,n,ptr,l);
}
__global__ void finishLarge(Large* queue,U* qsize,U* mask,int n){
 if(*qsize>CAP){if(blockIdx.x==0&&threadIdx.x==0)asm("trap;");return;}
 for(U i=blockIdx.x;i<*qsize;i+=gridDim.x){
    Large e=queue[i];
    for(int k=threadIdx.x;k<e.w*e.h;k+=blockDim.x)
        cover(e.a,e.b,e.c,e.x+k%e.w,e.y+k/e.w,n,mask+2*e.scene*n*n,e.light);
 }
}
__device__ __forceinline__ float eval(int x,int y,int n,const Lamps& lights,const uint2* mask){
 uint2 bits=mask[y*n+x];
 if((bits.x|bits.y)==0)return 0;
 if((bits.x&bits.y)==0xffffffffu)return 1;
 float fx=((x+.5f)/n-.5f)*4.2f,fy=((.5f-(y+.5f)/n)*4.2f+.45f*S)/C;
 float3 axis=lights.axis;
 float den=0,num=0;
 #pragma unroll 8
 for(int k=0;k<64;k++){
  float3 r=lights.l[k];r.x-=fx;r.y-=fy;float d=r.x*r.x+r.y*r.y+r.z*r.z;
  float w=r.z*fmaxf(0.f,r.x*axis.x+r.y*axis.y+r.z*axis.z)/(d*d);
  den+=w;num+=w*(((k<32?bits.x:bits.y)>>(k&31))&1);
 }
 return num/fmaxf(den,1e-15f);
}
template<int scale> __global__ void integrate(Lamps* lights,int n,U*mask,float*out){
 const int j=blockIdx.y,size=n/scale;
 const int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=size*size)return;
 int x=i%size,y=i/size;
 float sum=0;
 for(int v=0;v<scale;v++)for(int u=0;u<scale;u++)sum+=eval(x*scale+u,y*scale+v,n,lights[j],(uint2*)mask+j*n*n);
 out[j*size*size+i]=sum/(scale*scale);
}
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv){
 if(argc!=73)return 1;
 cudaDeviceProp dp; CK(cudaGetDeviceProperties(&dp,0));fprintf(stderr,"%s CC %d.%d\n",dp.name,dp.major,dp.minor);
 size_t total=0,offset[72];int counts[72];Scene scene[72];std::vector<float3> vertices;
 for(int i=0;i<72;i++){
  FILE*f=fopen(argv[i+1],"rb");if(!f)return 3;
  fseek(f,0,SEEK_END);long len=ftell(f)-68;rewind(f);
  if(len<=0||len%36||len>64000000)return 4;
  offset[i]=total;counts[i]=len/36;total+=3*counts[i];vertices.resize(total);
  if(fread(&scene[i],68,1,f)!=1||fread(vertices.data()+offset[i],len,1,f)!=1)return 5;
  fclose(f);
 }
 float3 *host,*dev;Scene *ds;Lamps* ls;Large* big;U* mask,*qs;float *out,*dst;
 CK(cudaMallocHost(&host,total*12));memcpy(host,vertices.data(),total*12);
 CK(cudaMalloc(&dev,total*12));CK(cudaMemcpy(dev,host,total*12,cudaMemcpyHostToDevice));
 CK(cudaMalloc(&ds,72*sizeof(Scene)));CK(cudaMemcpy(ds,scene,sizeof(scene),cudaMemcpyHostToDevice));
 CK(cudaMalloc(&ls,B*sizeof(Lamps)));CK(cudaMalloc(&big,CAP*sizeof(Large)));CK(cudaMalloc(&qs,4));
 CK(cudaMalloc(&mask,8*B*MAXSIDE*MAXSIDE));CK(cudaMalloc(&out,4*B*MAXSIDE*MAXSIDE));CK(cudaMallocHost(&dst,4*B*MAXSIDE*MAXSIDE));
 cudaEvent_t begin,end;CK(cudaEventCreate(&begin));CK(cudaEventCreate(&end));
 printf("resolution,output,batch,mode,rep,shadows,ms_each,event_ms_each\n");
 for(int config=2;config<3;config++){
  int n=config==0?256:(config==3?1024:512),scale=config==2?2:1,d=n/scale;
  int loops=13889;
  for(int start=0;start<72;start+=B){
   size_t off=offset[start],bytes=12*(offset[start+B-1]+counts[start+B-1]*3-off);
   auto run=[&](float turn,bool copy){
    if(copy)CK(cudaMemcpyAsync(dev+off,host+off,bytes,cudaMemcpyHostToDevice));
    makeLights<<<B,64>>>(ds+start,ls,turn);
    CK(cudaMemsetAsync(mask,0,8*B*n*n));CK(cudaMemsetAsync(qs,0,4));
    for(int j=0;j<B;j++){
      int i=start+j;
      raster<<<dim3((counts[i]+127)/128,64),128>>>(dev+offset[i],counts[i],ls,j,n,mask,big,qs);
    }
    finishLarge<<<4096,128>>>(big,qs,mask,n);
    dim3 grid((d*d+127)/128,B);
    if(scale==1)integrate<1><<<grid,128>>>(ls,n,mask,out);
    else integrate<2><<<grid,128>>>(ls,n,mask,out);
    CK(cudaGetLastError());
    if(copy)CK(cudaMemcpyAsync(dst,out,B*d*d*4,cudaMemcpyDeviceToHost));
   };
   run(0,true);CK(cudaDeviceSynchronize());
   if(false){
     char path[64];sprintf(path,"test-%d.bin",config);auto f=fopen(path,start==0?"wb":"ab");
     if(!f||fwrite(dst,4,B*d*d,f)!=B*d*d)return 6;
     fclose(f);
   }
   for(int rep=0;rep<1;rep++)for(int mode=0;mode<1;mode++){
    auto t=Clock::now();CK(cudaEventRecord(begin));
    for(int i=0;i<loops;i++){
       run(6.2831853f*i/loops,false);
       if(i%512==511)CK(cudaDeviceSynchronize());
    }
    CK(cudaEventRecord(end));CK(cudaEventSynchronize(end));
    double wall=std::chrono::duration<double,std::milli>(Clock::now()-t).count(); float gpu;
    CK(cudaEventElapsedTime(&gpu,begin,end));
    CK(cudaMemcpy(dst,out,B*d*d*4,cudaMemcpyDeviceToHost));
    double mass=0;for(int j=0;j<B*d*d;j++){if(!std::isfinite(dst[j])||dst[j]<0||dst[j]>1.00001f)return 7; mass+=dst[j];}
    if(mass<1)return 8;fprintf(stderr,"batch %d: last masks sum=%.4f, time %.2f ms\n",start/B,mass,wall);
    printf("%d,%d,%d,%s,%d,%d,%.7f,%.7f\n",n,d,start/B,mode?"copy":"resident",rep,B*loops,wall/(B*loops),gpu/(B*loops));fflush(stdout);
   }
  }
 }
}
