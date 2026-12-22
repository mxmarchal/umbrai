#include <metal_stdlib>
using namespace metal;
struct Scene { float a[16]; float side; uint m; };
struct VertexOut { float4 pos [[position]]; uint layer [[render_target_array_index]]; };
inline float3 lamp(constant Scene &s,uint layer){
    float u=s.side*((float(layer/s.m)+.5f)/s.m-.5f);
    float v=s.side*((float(layer%s.m)+.5f)/s.m-.5f);
    return float3(s.a[3],s.a[7],s.a[11])+u*float3(s.a[0],s.a[4],s.a[8])+v*float3(s.a[1],s.a[5],s.a[9]);
}
constant float C=0.4540541479628524f;
constant float S=0.8909740909351563f;
vertex VertexOut project(uint vid [[vertex_id]],uint lid [[instance_id]],constant Scene &s [[buffer(0)]],device const packed_float3* vertices [[buffer(1)]]){
    float3 p=vertices[vid], l=lamp(s,lid);
    float2 q=p.xy+p.z/(l.z-p.z)*(p.xy-l.xy);
    return {float4(q.x/2.1f,(q.y*C-.45f*S)/2.1f,.5f,1.f),lid};
}
fragment half coverage(){return 1.h;}
kernel void integrate(texture2d_array<half,access::read> t [[texture(0)]],constant Scene &s [[buffer(0)]],device float* out [[buffer(1)]], uint2 q [[thread_position_in_grid]]){
    uint n=t.get_width();
    float sum=0;
    for(uint j=0;j<4;j++){
    uint2 p=q*2+uint2(j%2,j/2);
    float3 floorPt=float3(((p.x+.5f)/n-.5f)*4.2f,((.5f-(p.y+.5f)/n)*4.2f+.45f*S)/C,0);
    float3 axis=float3(s.a[2],s.a[6],s.a[10]);
    float total=0,hit=0;
    for(uint i=0;i<s.m*s.m;i++){
        float3 ray=lamp(s,i)-floorPt;
        float d=dot(ray,ray);
        float w=ray.z*max(0.f,dot(ray,axis))/(d*d);
        total+=w;
        hit+=w*float(t.read(p,i).r);
    }
    sum+=hit/max(total,1e-15f);
    }
    out[q.y*(n/2)+q.x]=sum*.25f;
}
