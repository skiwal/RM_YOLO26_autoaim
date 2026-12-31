// C++17 BGR search front end. No OpenCV or ONNX dependency.
// One context per stream. Crop coordinates and the binary mask stay in the input grid.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cstring>
#include <new>
#if defined(_WIN32)
#define CPU_API extern "C" __declspec(dllexport)
#else
#define CPU_API extern "C" __attribute__((visibility("default")))
#endif
#if defined(__aarch64__) && !defined(RM_SCALAR)
#include <arm_neon.h>
#define ARM_VECTOR 1
#elif (defined(__SSSE3__) || defined(RM_SSSE3)) && !defined(RM_SCALAR)
#include <tmmintrin.h>
#define X86_VECTOR 1
#endif
namespace {
using Byte=std::uint8_t;
inline bool hot(const Byte* p) {
    return std::max(int(p[0]),int(p[2])) > int(p[1])+41;
}
struct Cell { int lo,hi,top,bot; };
struct Context {
    std::vector<Cell> grid;
    std::vector<int> stack;
};
#if X86_VECTOR
// Three interleaved 16-byte loads. Each channel is gathered into the same lane order.
template<int C,int Start> inline __m128i gather() {
#define IDX(n) ((3*(n)+C>=Start && 3*(n)+C<Start+16)?(3*(n)+C-Start):-1)
    return _mm_setr_epi8(IDX(0),IDX(1),IDX(2),IDX(3),IDX(4),IDX(5),IDX(6),IDX(7),IDX(8),IDX(9),IDX(10),IDX(11),IDX(12),IDX(13),IDX(14),IDX(15));
#undef IDX
}
template<int C> inline __m128i channel(__m128i a,__m128i b,__m128i c) {
    return _mm_or_si128(_mm_shuffle_epi8(a,gather<C,0>()),
        _mm_or_si128(_mm_shuffle_epi8(b,gather<C,16>()),_mm_shuffle_epi8(c,gather<C,32>())));
}
#endif
template<int Step> inline unsigned flags(const Byte* p) {
#if ARM_VECTOR
    auto v=vld3q_u8(p);
    static const Byte pat[8]={1,2,4,8,16,32,64,128};
    auto weights=vld1_u8(pat);
    if constexpr(Step==2) {
        auto b=vget_low_u8(vuzp1q_u8(v.val[0],v.val[0]));
        auto g=vget_low_u8(vuzp1q_u8(v.val[1],v.val[1]));
        auto r=vget_low_u8(vuzp1q_u8(v.val[2],v.val[2]));
        auto on=vcgt_u8(vqsub_u8(vmax_u8(b,r),g),vdup_n_u8(41));
        // Restore bit positions to full-resolution coordinates.
        unsigned x=vaddv_u8(vand_u8(on,weights));
        x=(x|(x<<4)) & 0x0f0fu;
        x=(x|(x<<2)) & 0x3333u;
        return (x|(x<<1)) & 0x5555u;
    }
    auto d=vqsubq_u8(vmaxq_u8(v.val[0],v.val[2]),v.val[1]);
    auto on=vcgtq_u8(d,vdupq_n_u8(41));
    return unsigned(vaddv_u8(vand_u8(vget_low_u8(on),weights))) |
           (unsigned(vaddv_u8(vand_u8(vget_high_u8(on),weights)))<<8);
#elif X86_VECTOR
    auto a=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    auto b=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+16));
    auto c=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+32));
    auto d=_mm_subs_epu8(_mm_max_epu8(channel<0>(a,b,c),channel<2>(a,b,c)),channel<1>(a,b,c));
    auto z=_mm_cmpeq_epi8(_mm_subs_epu8(d,_mm_set1_epi8(41)),_mm_setzero_si128());
    return unsigned(~_mm_movemask_epi8(z)) & (Step==1?65535u:0x5555u);
#else
    unsigned bits=0;
    for(int i=0;i<16;i+=Step) bits|=unsigned(hot(p+3*i))<<i;
    return bits;
#endif
}
inline int first(unsigned x) {
    int n=0;while(!(x&1)){++n;x>>=1;}return n;
}
inline int last(unsigned x) {
    int n=0;while(x>>=1)++n;return n;
}
template<int Step> int run(Context& work,const Byte* src,int w,int h,int stride,Byte* mask,int* stats) {
    // Accumulate sparse row spans in 16x8 cells. Adjacent occupied cells form a
    // conservative superset of any components a 3x3 close can connect.
    const int nx=(w+15)/16, ny=(h+7)/8, pitch=nx+2;
    const int cells=pitch*(ny+2);
    work.grid.assign(cells,Cell{w,-1,h,-1});
    auto* grid=work.grid.data();
    std::fill(stats,stats+6,0);
    stats[0]=((w+Step-1)/Step)*((h+Step-1)/Step);
    for(int y=0;y<h;y+=Step){
        auto* dst=grid+(1+y/8)*pitch+1;
        for(int x=0;x<w;x+=16,++dst) {
            const Byte* p=src+y*stride+3*x;
            unsigned f=0;
            if(x+16<=w) f=flags<Step>(p);
            else for(int j=0;j<w-x;j+=Step) f|=unsigned(hot(p+3*j))<<j;
            if(!f)continue;
            dst->lo=std::min(dst->lo,x+first(f));dst->hi=std::max(dst->hi,x+last(f));
            dst->top=std::min(dst->top,y);dst->bot=y;
            ++stats[1];
        }
    }
    std::memset(mask,0,size_t(w)*h);
    auto& stack=work.stack;
    const int neighbors[]={-pitch-1,-pitch,-pitch+1,-1,1,pitch-1,pitch,pitch+1};
    for(int start=pitch+1;start<cells-pitch;start++){
        if(grid[start].hi<0) continue;
        Cell b=grid[start];stack.clear();stack.push_back(start);grid[start].hi=-1;
        ++stats[2];
        while(!stack.empty()){
            int v=stack.back();stack.pop_back();
            for(int delta:neighbors){
                int i=v+delta;auto& q=grid[i];
                if(q.hi<0)continue;
                b.lo=std::min(b.lo,q.lo);b.hi=std::max(b.hi,q.hi);
                b.top=std::min(b.top,q.top);b.bot=std::max(b.bot,q.bot);
                stack.push_back(i);q.hi=-1;
            }
        }
        // Keep a safety margin for small components, including edge pixels.
        if(b.hi-b.lo+Step<3 || b.bot-b.top+Step<5){++stats[3];continue;}
        ++stats[4];
        int l=std::max(0,b.lo-4), r=std::min(w,b.hi+5);
        int t=std::max(0,b.top-4), d=std::min(h,b.bot+5);
        stats[5]+=(r-l)*(d-t);
        // Restore fine detail before morphology, fitting, warping and classification.
        for(int y=t;y<d;y++){
            const Byte* row=src+y*stride;
            auto* out=mask+y*w;
            for(int x=l;x<r;x++)out[x]=hot(row+3*x)?255:0;
        }
    }
    return 0;
}
}
CPU_API const char* search_backend() {
#if ARM_VECTOR
    return "aarch64-neon";
#elif X86_VECTOR
    return "x86-ssse3";
#else
    return "portable-scalar";
#endif
}
CPU_API void* search_new(){return new(std::nothrow) Context();}
CPU_API void search_free(void* ctx){delete static_cast<Context*>(ctx);}
CPU_API int search_mask(void* ctx,const Byte* input,int w,int h,int stride,int step,Byte* result,int* stats){
    if(!ctx||!input||!result||!stats||w<1||h<1||w>8192||h>4320||stride<w*3||stride>100000||(step!=1&&step!=2))return -1;
    try{
        auto& work=*static_cast<Context*>(ctx);
        return step==1?run<1>(work,input,w,h,stride,result,stats):run<2>(work,input,w,h,stride,result,stats);
    }catch(...){return -2;}
}
