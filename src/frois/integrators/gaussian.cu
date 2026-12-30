// Forward Gaussian pixel integrals, one image per row of (x, y, flux).
#include <cuda_runtime.h>
#include <cmath>
struct PSF { float p[3][5]; };

// PSF columns: integrated amplitude, dx, dy, reciprocal sigma x/y.
// Offsets and reciprocals are prepared once in double before conversion.
template<class T, int N, int M, int S=128>
__global__ void stamp(const T* __restrict__ stars,
    const __grid_constant__ PSF psf,
    T* __restrict__ dst,int B) {
    constexpr int span=N+(M==0),stride=span*6, lanes=128;
    int t=threadIdx.x,b=blockIdx.x;
    if(b>=B) return;
    __shared__ T a[stride],d[M==1?stride:1];
    const T* st=stars+size_t(b)*3;
    const T x0=st[0],y0=st[1],scale=st[2];
    for(int q=t;q<stride;q+=lanes){
        int axis=q/span,j=q%span,c=axis/2,dir=axis&1;
        T inv=psf.p[c][3+dir];
        T x=(T(j)-(dir?y0:x0))-psf.p[c][1+dir];
        if constexpr(M==0){
            a[q]=erf(x*(inv*T(0.7071067811865475244)));
        }else if constexpr(M==1){
            T g=0,r=0;
            #pragma unroll
            for(int k=0;k<8;k++){
                T z=(x+((T(k)+T(.5))*T(.125)))*inv;
                T u=exp(T(-.5)*z*z);
                g+=u; r+=u*(z*z-T(1));
            }
            a[q]=g*T(1./8); d[q]=r*(inv*inv*T(1./(8*24*64)));
        }else{
            T g=0;
            const T step=inv*T(1./S);
            // Re-anchor every eight samples. Two independent accumulators.
            if(step<=T(.125) && fabs(x)*inv<T(26) && fabs(x+T(1))*inv<T(26)){
                const T change=exp(-step*step);
                T u=0;
                #pragma unroll 2
                for(int k=0;k<S;k+=8){
                    T z=(x+(T(k)+T(.5))*T(1./S))*inv;
                    T y=exp(T(-.5)*z*z),r=exp(-step*(z+T(.5)*step));
                    #pragma unroll
                    for(int i=0;i<8;i++){
                        if(i%2==0)g+=y;else u+=y;
                        y*=r; r*=change;
                    }
                }
                g+=u;
            }else{
                #pragma unroll 8
                for(int k=0;k<S;k++){
                    T z=(x+(T(k)+T(.5))*T(1./S))*inv;
                    g+=exp(T(-.5)*z*z);
                }
            }
            a[q]=g*T(1./S);
        }
    }
    __syncthreads();
    for(int p=t;p<N*N;p+=lanes){
        int i=p/N,j=p%N;
        T v=0;
        #pragma unroll
        for(int c=0;c<3;c++){
            int x=2*c*span+j,y=(2*c+1)*span+i;
            T part;
            if constexpr(M==0) part=(a[x+1]-a[x])*(a[y+1]-a[y]);
            else {
                part=a[x]*a[y];
                if constexpr(M==1) part+=a[x]*d[y]+d[x]*a[y];
            }
            v+=psf.p[c][0]*part;
        }
        dst[size_t(b)*N*N+p]=v*scale;
    }
}

template<int N,int S>
__global__ void midpoint_pair(const float* stars,const __grid_constant__ PSF psf,float* dst){
    constexpr int W=S/32;
    int b=blockIdx.x, t=threadIdx.x, lane=t%32, warp=t/32;
    int row=blockIdx.y/(N/2),left=2*(blockIdx.y%(N/2));
    auto st=stars+size_t(b)*3;
    __shared__ float g[3][3][S],sums[2][W];
    #pragma unroll
    for(int c=0;c<3;c++){
        float ux=st[0]+psf.p[c][1],uy=st[1]+psf.p[c][2];
        float f=(t+.5f)/S;
        float x=(left-ux+f)/psf.p[c][3],v=(left+1-ux+f)/psf.p[c][3];
        float y=(row-uy+f)/psf.p[c][4];
        g[c][0][t]=expf(-.5f*x*x);
        g[c][1][t]=expf(-.5f*v*v);
        g[c][2][t]=expf(-.5f*y*y);
    }
    __syncthreads();
    float sum[2]={};
    #pragma unroll 1
    for(int c=0;c<3;c++){
        float x[2*W],acc[2*W]={};
        #pragma unroll
        for(int k=0;k<2*W;k++) x[k]=g[c][k/W][lane+32*(k%W)];
        #pragma unroll 16
        for(int r=0;r<32;r++){
            float y=g[c][2][32*warp+r];
            #pragma unroll
            for(int k=0;k<2*W;k++) acc[k]=fmaf(x[k],y,acc[k]);
        }
        #pragma unroll
        for(int j=0;j<2;j++){
            int k=W*j;
            float v=(acc[k]+acc[k+1])+(acc[k+2]+acc[k+3]);
            if constexpr(W==5) v+=acc[k+4];
            sum[j]+=psf.p[c][0]*v;
        }
    }
    #pragma unroll
    for(int d=16;d;d/=2){
        #pragma unroll
        for(int j=0;j<2;j++) sum[j]+=__shfl_down_sync(0xffffffffu,sum[j],d);
    }
    if(lane==0){sums[0][warp]=sum[0];sums[1][warp]=sum[1];}
    __syncthreads();
    if(t<2){
        float v=(sums[t][0]+sums[t][1])+(sums[t][2]+sums[t][3]);
        if constexpr(W==5) v+=sums[t][4];
        dst[(size_t(b)*N+row)*N+left+t]=st[2]*v/(S*S);
    }
}

// A 16x16 tile with one lane for each x quadrature node. The same x
// node and its preweighted derivative feed Rows independent pixel sums.
template<int N,int Rows>
__global__ void taylor_kernel(const float* stars,const __grid_constant__ PSF p,float* dst){
    constexpr int T=2048/Rows;
    int b=blockIdx.x,t=threadIdx.x,left=16*blockIdx.y,top=16*blockIdx.z;
    auto st=stars+size_t(b)*3;
    __shared__ float g[768],h[768];
    for(int q=t;q<768;q+=T){
        int c=q>>8,d=(q>>7)&1;
        float z=((d?top:left)-(st[d]+p.p[c][1+d])+((q&127)+.5f)*.125f)*p.p[c][3+d];
        float v=expf(-.5f*z*z)*(d?1.f:p.p[c][0]);
        float f=(z*z-1.f)*p.p[c][3+d]*p.p[c][3+d]*(1.f/1536);
        g[q]=v;
        h[q]=d?v*f:fmaf(v,f,v);
    }
    __syncthreads();
    float s[Rows]={};
    const int x=t%128, y=t/128;
    #pragma unroll 1
    for(int c=0;c<3;c++){
        float a=g[256*c+x],r=h[256*c+x];
        #pragma unroll
        for(int j=0;j<8;j++){
            #pragma unroll
            for(int k=0;k<Rows;k++){
                int q=c*256+128+8*(y+k*(16/Rows))+j;
                s[k]=fmaf(r,g[q],s[k]);
                s[k]=fmaf(a,h[q],s[k]);
            }
        }
    }
    #pragma unroll
    for(int k=0;k<Rows;k++){
        float v=s[k];
        #pragma unroll
        for(int j=4;j;j/=2)v+=__shfl_down_sync(0xffffffff,v,j,8);
        if(!(t&7))dst[(size_t(b)*N+top+y+k*(16/Rows))*N+left+x/8]=v*(st[2]/64.f);
    }
}

// Fold the same three bands for both FFT methods. Project onto the Hermitian part
// to keep the real image. At the double Nyquist retain Re(X * Y).
template<int L>
__device__ __forceinline__ float2 axis_kernel(int j,float sigma,float x){
    constexpr float pi=3.14159265358979323846f;
    float amp=sqrtf(2*pi)*sigma;
    if(j==0)return make_float2(amp,0);
    float u=pi*j/L,um=u-pi;
    bool ny=(2*j==L);
    float up=ny?u-2*pi:u+pi;
    float a=amp*sinf(u),k=-2*sigma*sigma;
    float g=a*expf(k*u*u)/u,gm=-a*expf(k*um*um)/um,gp=(ny?a:-a)*expf(k*up*up)/up;
    float sb,cb,ss,cs;
    sincosf(-2*u*x,&sb,&cb);
    sincosf(2*pi*x,&ss,&cs);
    float re=g+(gm+gp)*cs, im=(gm-gp)*ss;
    if(ny){re=g+gm*cs+gp*(cs*cs-ss*ss); im=gm*ss+gp*(2*cs*ss);}
    return make_float2(re*cb-im*sb,re*sb+im*cb);
}
template<int L>
__device__ __forceinline__ float2 pixel_kernel(const float2* ax,const PSF& p,int x,int y){
    float re=0,im=0;
    #pragma unroll
    for(int c=0;c<3;c++){
        float2 a=ax[(2*c)*L+x],d=ax[(2*c+1)*L+y];
        if(x==L/2&&y!=L/2)a.y=0;
        if(y==L/2&&x!=L/2)d.y=0;
        re+=p.p[c][0]*(a.x*d.x-a.y*d.y);
        im+=p.p[c][0]*(a.x*d.y+a.y*d.x);
    }
    if(x==L/2 && y==L/2) im=0;
    return make_float2(re,im);
}
template<int L>
__global__ void make_kernel(const float* st,const __grid_constant__ PSF p,float2* spec,int B){
    constexpr int H=L/2+1,K=2;
    int b=blockIdx.x*K;
    __shared__ float2 ax[K*6*L];
    for(int q=threadIdx.x;q<K*6*H;q+=blockDim.x){
        int i=q/H,j=q%H,c=(i%6)/2,d=i%2;
        int star=b+i/6;
        float2 v=make_float2(0,0);
        if(star<B)v=axis_kernel<L>(j,p.p[c][3+d],st[size_t(star)*3+d]+p.p[c][1+d]-.5f);
        ax[i*L+j]=v;
        if(j&&j!=L/2)ax[i*L+L-j]=make_float2(v.x,-v.y);
    }
    __syncthreads();
    for(int i=threadIdx.x;i<L*H;i+=blockDim.x){
        int x=i%H,y=i/H;
        float2 a=pixel_kernel<L>(ax,p,x,y);
        {
            float2 d=pixel_kernel<L>(ax+6*L,p,x,y);
            auto dst=spec+size_t(blockIdx.x)*L*L;
            dst[y*L+x]=make_float2(a.x-d.y,a.y+d.x);
            if(x&&x!=L/2)dst[(y?L-y:0)*L+L-x]=make_float2(a.x+d.y,d.x-a.y);
        }
    }
}
template<int N>
__global__ void crop_kernel(const float* st,const float* image,float* dst){
    constexpr int L=N+24;
    int b=blockIdx.x;
    float scale=st[size_t(b)*3+2]/(L*L);
    for(int i=threadIdx.x;i<N*N;i+=blockDim.x){
        int k=(i/N)*L+i%N;
        size_t pos=2*(size_t(b/2)*L*L+k)+(b%2);
        dst[size_t(b)*N*N+i]=scale*image[pos];
    }
}


template<int L>
__global__ void axis_spectrum(const float* st,const __grid_constant__ PSF p,float2* spec){
    constexpr int H=L/2+1;
    size_t b=blockIdx.x;
    for(int q=threadIdx.x;q<6*H;q+=blockDim.x){
        int i=q/H,j=q%H,c=i/2,d=i%2;
        float2 v=axis_kernel<L>(j,p.p[c][3+d],st[b*3+d]+p.p[c][1+d]-.5f);
        float2* a=spec+(b*6+i)*L;
        a[j]=v;
        if(j&&j!=L/2)a[L-j]=make_float2(v.x,-v.y);
    }
}
template<int N>
__global__ void axis_output(const float* st,const __grid_constant__ PSF p,const float2* spec,float* dst){
    constexpr int L=N+24;
    size_t b=blockIdx.x;
    for(int i=threadIdx.x;i<N*N;i+=blockDim.x){
        float v=0;
        #pragma unroll
        for(int c=0;c<3;c++){
            auto a=spec+(b*6+2*c)*L;
            float2 x=a[i%N],y=a[L+i/N];
            v+=p.p[c][0]*(x.x*y.x-x.y*y.y);
        }
        dst[b*N*N+i]=v*(st[b*3+2]/(L*L));
    }
}

template<int N>
int launch(int mode,int B,const float* st,const PSF& p,float* dst,float2* data,cudaStream_t stream){
    dim3 tiles(B,N/16,N/16),pairs(B,N*N/2);
    switch(mode){
        case 0: stamp<float,N,0><<<B,128,0,stream>>>(st,p,dst,B);break;
        case 1: stamp<float,N,1><<<B,128,0,stream>>>(st,p,dst,B);break;
        case 2: stamp<float,N,2><<<B,128,0,stream>>>(st,p,dst,B);break;
        case 3: taylor_kernel<N,8><<<tiles,256,0,stream>>>(st,p,dst);break;
        case 4: midpoint_pair<N,128><<<pairs,128,0,stream>>>(st,p,dst);break;
        case 5: axis_spectrum<N+24><<<B,128,0,stream>>>(st,p,data);break;
        case 6: make_kernel<N+24><<<(B-1)/2+1,256,0,stream>>>(st,p,data,B);break;
        case 7: axis_output<N><<<B,128,0,stream>>>(st,p,data,dst);break;
        case 8: crop_kernel<N><<<B,128,0,stream>>>(st,(float*)data,dst);break;
        case 9: stamp<float,N,2,160><<<B,128,0,stream>>>(st,p,dst,B);break;
        case 10: midpoint_pair<N,160><<<pairs,160,0,stream>>>(st,p,dst);break;
        default:return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
extern "C" int render(int mode,int n,int b,const float* st,const PSF* p,float* dst,float2* data,cudaStream_t stream){
    if(b<=0||!st||!p||!dst||(mode>=5&&mode<=8&&!data))return cudaErrorInvalidValue;
    if(n==16)return launch<16>(mode,b,st,*p,dst,data,stream);
    if(n==32)return launch<32>(mode,b,st,*p,dst,data,stream);
    return cudaErrorInvalidValue;
}
