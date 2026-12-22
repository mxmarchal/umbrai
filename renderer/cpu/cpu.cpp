#include <cmath>
#include <vector>
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <cstdlib>
using namespace std;
struct P{float x,y,z;};
struct V{float x,y;};
float cross(V a,V b,V p){return (b.x-a.x)*(p.y-a.y)-(b.y-a.y)*(p.x-a.x);}
int main(int argc, char**argv){
 if(argc!=4){fprintf(stderr,"usage: occlusion scene.geo resolution grid_side\n"); return 2;}
 int n=atoi(argv[2]), m=atoi(argv[3]);
 if(n<1||n>4096||m<1||m>64)return 2;
 float L[16], side;
 auto file=fopen(argv[1],"rb"); if(!file) return 1;
 if(fread(L,4,16,file)!=16||fread(&side,4,1,file)!=1)return 1;
 P v;vector<P> geom;
 while(fread(&v,sizeof(v),1,file)==1)geom.push_back(v);
 fclose(file);
 if(geom.size()%3)return 1;
 auto tick=chrono::steady_clock::now();
 float c=cos(1.099485993385315),s=sin(1.099485993385315);
 vector<float> den(n*n),occ(n*n);
 vector<unsigned char> mask(n*n);
 for(int k=0;k<m;k++)for(int h=0;h<m;h++){
   float u=side*((k+.5f)/m-.5f),v=side*((h+.5f)/m-.5f);
   P lamp{L[3]+u*L[0]+v*L[1],L[7]+u*L[4]+v*L[5],L[11]+u*L[8]+v*L[9]};
   auto project=[&](P p){
       float t=p.z/(lamp.z-p.z);
       float x=p.x+t*(p.x-lamp.x),y=p.y+t*(p.y-lamp.y);
       return V{n*(.5f+x/4.2f)-.5f,n*(.5f-(y*c-.45f*s)/4.2f)-.5f};};
   fill(mask.begin(),mask.end(),0);
   for(size_t i=0;i<geom.size();i+=3){
      auto a=project(geom[i]),b=project(geom[i+1]),d=project(geom[i+2]);
      float det=cross(a,b,d);
      if(det==0)continue;
      if(det<0)swap(b,d);
      int x0=max(0,(int)ceilf(min({a.x,b.x,d.x}))),x1=min(n-1,(int)floorf(max({a.x,b.x,d.x})));
      int y0=max(0,(int)ceilf(min({a.y,b.y,d.y}))),y1=min(n-1,(int)floorf(max({a.y,b.y,d.y})));
      for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
         V p{float(x),float(y)};
         if(cross(a,b,p)>=0&&cross(b,d,p)>=0&&cross(d,a,p)>=0)mask[y*n+x]=1;
      }
   }
   for(int y=0;y<n;y++){
    float dy=lamp.y-((.5f-(y+.5f)/n)*4.2f+.45f*s)/c;
    for(int x=0;x<n;x++){
       float dx=lamp.x-((x+.5f)/n-.5f)*4.2f;
       float rr=dx*dx+dy*dy+lamp.z*lamp.z;
       float w=lamp.z*max(0.f,dx*L[2]+dy*L[6]+lamp.z*L[10])/(rr*rr);
       den[y*n+x]+=w; occ[y*n+x]+=w*mask[y*n+x];
    }
   }
 }
 for(int i=0;i<n*n;i++)occ[i]/=max(den[i],1e-15f);
 for(int y=0;y<n/2;y++)for(int x=0;x<n/2;x++){
   int i=y*2*n+2*x;
   occ[y*(n/2)+x]=(occ[i]+occ[i+1]+occ[i+n]+occ[i+n+1])*.25f;
 }
 fprintf(stderr,"%.3f\n",chrono::duration<double,milli>(chrono::steady_clock::now()-tick).count());
 fwrite(occ.data(),4,n*n/4,stdout);
}
