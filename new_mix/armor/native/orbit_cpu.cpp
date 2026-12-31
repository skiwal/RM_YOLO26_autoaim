// Port of plus/orbit.py. All coordinates and solver operations use binary64.
// One handle per sequential stream. No global mutable parameters, image data or threads.
#include <algorithm>
#include <array>
#include <cmath>
#include <new>
#include <utility>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif

namespace {
using std::abs;
using std::max;
using std::min;
using std::sqrt;
using std::clamp;
using Vec = std::array<double,6>;
using Quad = std::array<double,8>;
constexpr double pi = 3.14159265358979323846;
constexpr Vec eps{.02,.02,.002,.0001,.0003,.0003};
inline double sq(double v) { return v*v; }
inline double length(double x,double y) { return sqrt(x*x+y*y); }

struct Camera {
    double f, ox, oy, s, c;
    Quad dx{},dy{},dz{};
    explicit Camera(const double *p):f(p[0]),ox(p[1]),oy(p[2]),s(p[3]),c(p[4]) {
        for(int j=0;j<4;++j) {
            dx[j]=p[5+j]; dy[j]=p[9+j]; dz[j]=p[13+j];
        }
    }
    Quad project(const Vec &b,int slot) const {
        Quad out;
        const double t=b[3]+slot*(pi/2), ct=std::cos(t), st=std::sin(t);
        for(int j=0;j<4;++j) {
            const double x=(b[4]+dz[j])*st+dx[j]*ct;
            const double d=-(b[4]+dz[j])*ct+dx[j]*st;
            const double y=dy[j]+b[5]*(.5-slot%2);
            const double k=f/(f+(c*d+s*y)*b[2]);
            out[2*j]=(b[0]-ox+b[2]*x)*k+ox;
            out[2*j+1]=(b[1]-oy+b[2]*(c*y-s*d))*k+oy;
        }
        return out;
    }
};
struct Observation {
    int id,index;
    double score,cx,cy,h,w;
    const double* q;
    bool read(const double *rows, int i, int key) {
        const double *p=rows+i*10;
        id=int(p[0]);
        if(key>=0 && id!=key) return false;
        index=i; score=p[1]; q=p+2;
        auto edge=[&](int j){
            return length(q[j]-q[(j+2)%8],q[j+1]-q[(j+3)%8]);
        };
        double l=edge(0),r=edge(4);
        h=.5*(l+r); w=.5*(edge(2)+edge(6));
        if(h<9 || !(w/h>.215 && w/h<1.43) || l<.55*r || r<.55*l) return false;
        cx=(q[0]+q[2]+q[4]+q[6])*.25;
        cy=(q[1]+q[3]+q[5]+q[7])*.25;
        return true;
    }
};
using Obs=std::array<Observation,2>;
struct Fit {
    Vec b{};
    int slot[2]{},n=0;
    double err=0;
};

// The strictly positive diagonal regularization keeps these 6x6 normal equations
// nonsingular. Partial pivoting mirrors the general solve of the reference.
bool solve(double a[6][7],Vec &d) {
    for(int k=0;k<6;k++) {
        int p=k;
        for(int i=k+1;i<6;i++) if(abs(a[i][k])>abs(a[p][k])) p=i;
        if(p!=k) for(int j=k;j<7;j++) std::swap(a[p][j],a[k][j]);
        if(!(abs(a[k][k])>1.e-18)) return false;
        for(int i=k+1;i<6;i++){
            const double scale=a[i][k]/a[k][k];
            for(int j=k+1;j<7;j++) a[i][j]-=scale*a[k][j];
        }
    }
    for(int i=5;i>=0;i--){
        double z=a[i][6];
        for(int j=i+1;j<6;j++) z-=a[i][j]*d[j];
        d[i]=z/a[i][i];
        if(!std::isfinite(d[i])) return false;
    }
    return true;
}

struct Record {double t;Vec x;int n;};
struct Orbit {
    Camera cam;
    int track=0,age=0,key=-1,head=0,count=0;
    double clock=0,missing=0;
    Vec x{},v{};
    Record hist[26]{};
    explicit Orbit(const double* p):cam(p){}
    void clear(){
        age=head=count=0; key=-1; clock=missing=0; v.fill(0);
    }
    int group(const double* rows,int n,Obs& o) const {
        double high=-1;
        Observation a{};
        for(int i=0;i<n;i++){
            if(!a.read(rows,i,key)) continue;
            const double z=a.w*sq(a.score);
            if(z>high){ high=z; o[0]=a; }
        }
        const auto& b=o[0];
        if(high<0 || b.w/b.h<.33 || (age && length(b.cx-x[0],b.cy-x[1])>4.7*x[2])) return 0;
        int k=1;
        double low=1.e100;
        for(int i=0;i<n;i++){
            if(i==b.index || !a.read(rows,i,b.id)) continue;
            const double dx=abs(a.cx-b.cx)/b.h,dy=abs(a.cy-b.cy)/b.h;
            if(dx>1.7 && dx<4.6 && dy<1.12 && a.h/b.h>.55 && a.h/b.h<1.48) {
                const double cost=abs(dx-3.25)+.4*dy+1-a.score;
                if(cost<low){low=cost;o[1]=a;k=2;}
            }
        }
        return k;
    }
    bool initialize(const Obs &o,int n,int side,Fit &f) const {
        f.slot[0]=0; f.slot[1]=(side+4)%4;
        double mx=0,my=0;
        for(int i=0;i<n;i++){ mx+=o[i].cx; my+=o[i].cy; }
        mx/=n;my/=n;
        double best=1.e100;
        const double angle=std::atan((o[0].cx-cam.ox)/cam.f);
        for(int deg=-74;deg<75;deg+=3) {
            double yaw=deg*pi/180-angle;
            if(n==2 && yaw*side>=-.055) continue;
            Vec b{mx,my,o[0].h,yaw,2.34,0};
            for(int it=0;it<2;it++){
                double u=0,w=0;
                Quad proj[2];
                for(int i=0;i<n;i++){
                    proj[i]=cam.project(b,f.slot[i]);
                    for(int j=0;j<8;j+=2){
                        u+=proj[i][j]; w+=proj[i][j+1];
                    }
                }
                u/=4*n;w/=4*n;
                b[0]+=mx-u; b[1]+=my-w;
                if(it==0) {
                    double num=0,den=0;
                    for(int i=0;i<n;i++) for(int j=0;j<8;j++) {
                        double z=proj[i][j]-(j%2?w:u);
                        num+=z*(o[i].q[j]-(j%2?my:mx));den+=z*z;
                    }
                    b[2]*=clamp(num/den,.8,1.28);
                }
            }
            double cost=0;
            for(int i=0;i<n;i++) {
                Quad pred=cam.project(b,f.slot[i]);
                for(int j=0;j<8;j++) cost+=sq(pred[j]-o[i].q[j]);
            }
            if(cost<best){ best=cost;f.b=b; }
        }
        return best<1.e100;
    }
    void assign(const Obs &o,int n,int side,const Vec &prior,Fit &f) const {
        f.b=prior;
        const double angle=std::atan((prior[0]-cam.ox)/cam.f);
        Quad pred[4];
        double penalty[4];
        for(int k=0;k<4;k++){
            pred[k]=cam.project(prior,k);
            penalty[k]=sq(min(0.,std::cos(prior[3]+k*(pi/2)+angle)));
        }
        double best=1.e100;
        for(int k=0;k<4;k++){
            double cost=0,neg=0;
            for(int i=0;i<n;i++){
                int z=(k+side*i+4)%4;
                neg+=penalty[z];
                for(int j=0;j<8;j++) cost+=sq(pred[z][j]-o[i].q[j]);
            }
            cost=cost/(n*8)+neg*sq(3*o[0].h);
            if(cost<best) { best=cost; f.slot[0]=k;f.slot[1]=(k+side+4)%4; }
        }
    }
    bool fit(const Obs &o,int n,const Vec &prior,Fit &f) const {
        const bool dual=n==2;
        const double h=o[0].h;
        const int side=dual?(o[1].cx>o[0].cx?1:-1):0;
        if(age) assign(o,n,side,prior,f);
        else if(!initialize(o,n,side,f)) return false;
        auto &b=f.b;
        const Vec target=b;
        const Vec reg=age ?
            Vec{.26,.26,1.75,max(4.,h*(dual?.19:.39)),dual?max(22.,h*1.3):10000.,dual?max(18.,h*.82):10000.} :
            Vec{.02,.02,.1,1.,7.,dual?6.:10000.};
        const double norm=max(2.,.075*h);
        double quality[2];
        for(int i=0;i<n;i++) quality[i]=(.35+.65*clamp(o[i].w/o[i].h/.58,0.,1.))*o[i].score;
        for(int it=0;it<(age?3:5);it++){
            double a[6][7]{};
            for(int i=0;i<n;i++){
                const auto base=cam.project(b,f.slot[i]);
                double jac[8][6];
                for(int k=0;k<6;k++){
                    Vec test=b;test[k]+=eps[k];
                    const auto q=cam.project(test,f.slot[i]);
                    for(int j=0;j<8;j++) jac[j][k]=(q[j]-base[j])/eps[k];
                }
                for(int j=0;j<8;j++){
                    const double r=o[i].q[j]-base[j];
                    const double w=quality[i]/sqrt(1+sq(r/norm));
                    for(int l=0;l<6;l++){
                        const double jt=jac[j][l]*w;
                        for(int k=0;k<6;k++) a[l][k]+=jt*jac[j][k];
                        a[l][6]+=jt*r;
                    }
                }
            }
            for(int j=0;j<6;j++){
                a[j][j]+=sq(reg[j]);a[j][6]+=sq(reg[j])*(target[j]-b[j]);
            }
            Vec move;
            if(!solve(a,move)) return false;
            for(int j=0;j<6;j++) b[j]+=move[j];
            b[2]=clamp(b[2],7.,220.);b[4]=clamp(b[4],1.75,2.96);b[5]=clamp(b[5],-.80,.80);
            if(sqrt(sq(move[0])+sq(move[1])+sq(move[2]))<.025) break;
        }
        double err=0;
        for(int i=0;i<n;i++){
            const auto q=cam.project(b,f.slot[i]);
            double e=0;
            for(int j=0;j<8;j+=2) e+=length(q[j]-o[i].q[j],q[j+1]-o[i].q[j+1]);
            e*=.25;
            if(!(e<=max(3.2,.145*h))) return false;
            err+=e;
        }
        f.n=n; f.err=err/n;
        return true;
    }
    Vec regression() const {
        Vec speed=v;
        if(count<5) return speed;
        double t[26],w[26],tw=0,wsum=0;
        const Record *kept[26]; int n=0;
        for(int i=0;i<count;i++){
            const auto &r=hist[(head-count+i+26)%26];
            if(r.t<clock-.15) continue;
            kept[n]=&r;t[n]=r.t-clock;
            w[n]=std::exp(t[n]/.085)*(r.n==2?1.:.65);
            tw+=w[n]*t[n]; wsum+=w[n]; ++n;
        }
        if(n<4) return speed;
        double avg=tw/wsum,den=0,num[4]{};
        for(int j=0;j<n;j++) {
            const double u=t[j]-avg,wu=w[j]*u;
            den+=wu*u;
            for(int i=0;i<4;i++) num[i]+=wu*kept[j]->x[i];
        }
        constexpr double blend[4]{.50,.60,.45,.48};
        for(int i=0;i<4;i++) speed[i]+=(num[i]/den-speed[i])*blend[i];
        return speed;
    }
    int step(const double *rows,int n,double dt,double *out){
        clock+=dt;
        Vec prior{};
        if(age) for(int j=0;j<6;j++) prior[j]=x[j]+v[j]*dt;
        Obs o{};
        int nobs=group(rows,n,o);
        Fit f{};
        bool ok=nobs && fit(o,nobs,prior,f);
        if(!ok && nobs==2) ok=fit(o,1,prior,f);
        if(!ok) {
            missing+=dt;
            if(!age || missing>.15){clear();return 0;}
            x=prior;
        } else {
            if(!age){x=f.b;key=o[0].id;track++;}
            else {
                bool dual=f.n==2;
                const Vec gain{.86,.79,.42,dual?.83:.67,.36,.5};
                const Vec beta{.19,.14,.046,dual?.19:.087,0.,0.};
                constexpr Vec limit{1900,1050,90,18,0.,0.};
                const double rate=dt*60;
                for(int j=0;j<6;j++){
                    const double change=f.b[j]-prior[j];
                    x[j]=prior[j]+(1-std::pow(1-gain[j],rate))*change;
                    v[j]=clamp(v[j]+beta[j]*60*rate*change,-limit[j],limit[j]);
                }
            }
            missing=0;age++;
            hist[head]=Record{clock,x,f.n};head=(head+1)%26;count=min(count+1,26);
        }
        // Output layout shared with fast.py: metadata, observations, states, 4 quads and 4 future centres.
        out[0]=track;out[1]=key;out[2]=age;out[3]=missing;out[4]=ok?f.err:-1.;out[5]=ok?f.n:0;
        for(int i=0;i<(ok?f.n:0);i++){out[6+2*i]=f.slot[i];out[7+2*i]=o[i].index;}
        Vec speed=regression(),ahead;
        for(int i=0;i<6;i++) {
            out[10+i]=x[i];out[16+i]=speed[i];out[22+i]=v[i];ahead[i]=x[i]+speed[i]*.1;
        }
        for(int k=0;k<4;k++){
            Quad q=cam.project(x,k);
            std::copy(q.begin(),q.end(),out+28+8*k);
            if(age>=6) {
                Quad p=cam.project(ahead,k);
                for(int j=0;j<2;j++) out[60+2*k+j]=(p[j]+p[j+2]+p[j+4]+p[j+6])*.25;
            }
        }
        return 1;
    }
};
}

API void *orbit_new(const double* params) noexcept {return new(std::nothrow) Orbit(params);}
API void orbit_free(void *ptr) noexcept {delete static_cast<Orbit*>(ptr);}
API void orbit_clear(void *ptr) noexcept {static_cast<Orbit*>(ptr)->clear();}
API int orbit_step(void *ptr,const double* rows,int n,double dt,double* out) noexcept {
    if(!ptr || !out || n<0 || (n && !rows) || !(dt>0 && dt<=.2)) return -1;
    return static_cast<Orbit*>(ptr)->step(rows,n,dt,out);
}
