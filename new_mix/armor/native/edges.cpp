#include <cmath>
#include <algorithm>
#include <cstdint>
#if defined(_WIN32)
#define CPU_API extern "C" __declspec(dllexport)
#else
#define CPU_API extern "C" __attribute__((visibility("default")))
#endif
namespace {
struct Vec {float x,y;};
struct Line {float a,b,c;};
float length(Vec p){return std::sqrt(p.x*p.x+p.y*p.y);}
}
// cnt is OpenCV's Nx1x2 int32 CHAIN_APPROX_NONE output. The four initial
// vertices come from the same min-area rectangle as the Python reference.
CPU_API int fit_edges(const int32_t* cnt,int n,const float* corners,float* out){
    if(!cnt||!corners||!out||n<3||n>10000000)return -1;
    Vec q[4];for(int i=0;i<4;++i)q[i]={corners[2*i],corners[2*i+1]};
    if(q[0].x>q[1].x)std::swap(q[0],q[1]);
    if(q[2].x<q[3].x)std::swap(q[2],q[3]);
    std::swap(q[1],q[3]);
    float lengths[4];
    for(int i=0;i<4;++i){
        const Vec a=q[i],b=q[(i+1)&3];
        lengths[i]=length({a.x-b.x,a.y-b.y});
    }
    if(lengths[0]<=0 || lengths[1]/lengths[0]<.22 || lengths[1]/lengths[0]>1.49)return 0;
    const double width=double(*std::min_element(lengths,lengths+4))*.17+1.;
    Line ls[4];
    for(int i=0;i<4;++i){
        const auto a=q[i],b=q[(i+1)&3];
        float len=std::max(1.f,lengths[i]),tx=(b.x-a.x)/len,ty=(b.y-a.y)/len;
        double mx=0,my=0,mxx=0,mxy=0,myy=0;int count=0;
        for(int j=0;j<n;++j){
            const double x=cnt[2*j],y=cnt[2*j+1];
            const double u=(x-a.x)*tx+(y-a.y)*ty;
            if(u<=.15*len || u>=.85*len || std::abs(-(x-a.x)*ty+(y-a.y)*tx)>=width)continue;
            mx+=x;my+=y;mxx+=x*x;mxy+=x*y;myy+=y*y;++count;
        }
        float dx=tx,dy=ty,p=a.x,r=a.y;
        if(count>=4){
            mx/=count;my/=count;
            const double xx=mxx/count-mx*mx,xy=mxy/count-mx*my,yy=myy/count-my*my;
            const float theta=float(std::atan2(2*xy,xx-yy)*.5);
            const float ux=float(std::cos(double(theta))),uy=float(std::sin(double(theta)));
            if(std::abs(uy*tx-ux*ty)<=.28){dx=ux;dy=uy;p=float(mx);r=float(my);}
        }
        ls[i]={dy,-dx,dx*r-dy*p};
    }
    for(int i=0;i<4;++i){
        const auto a=ls[(i+3)&3],b=ls[i];
        float denom=a.a*b.b-a.b*b.a;
        if(std::abs(denom)<.5f){
            for(int j=0;j<4;++j){out[2*j]=q[j].x;out[2*j+1]=q[j].y;}
            return 2;
        }
        out[2*i]=(a.b*b.c-a.c*b.b)/denom;
        out[2*i+1]=(a.c*b.a-a.a*b.c)/denom;
    }
    return 1;
}
