// Spike v3: G=2 ring all-reduce (reduce-scatter + all-gather), bidirectional concurrent exchange of
// half-payloads over pinned host, vs the reduce-to-root baseline, plus a GPU P2P probe/measurement.
// Question: does the ring clear the ~100 us reduce-to-root critical-path cost at the 20 KB decode size?
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
__global__ void addk(float*a,const float*b,size_t n){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x; if(i<n)a[i]+=b[i];}

int main(int argc,char**argv){
  int nd=0; CK(cudaGetDeviceCount(&nd)); if(nd<2){fprintf(stderr,"need 2 GPUs\n");return 77;}
  size_t n=5120; if(n%2) n++; size_t H=n/2; size_t bytes=n*sizeof(float), hb=H*sizeof(float);
  int iters=1000; if(argc>1) iters=atoi(argv[1]);
  float *A,*B; CK(cudaSetDevice(0)); CK(cudaMalloc(&A,bytes)); CK(cudaSetDevice(1)); CK(cudaMalloc(&B,bytes));
  // pinned host staging, one per direction per phase
  float *h_a2b,*h_b2a; CK(cudaHostAlloc(&h_a2b,bytes,cudaHostAllocPortable)); CK(cudaHostAlloc(&h_b2a,bytes,cudaHostAllocPortable));
  cudaStream_t s0,s1; CK(cudaSetDevice(0)); CK(cudaStreamCreateWithFlags(&s0,cudaStreamNonBlocking));
  CK(cudaSetDevice(1)); CK(cudaStreamCreateWithFlags(&s1,cudaStreamNonBlocking));
  std::vector<float> iv(n);
  auto reset=[&](){ for(size_t i=0;i<n;i++) iv[i]=(float)(i%7); CK(cudaSetDevice(0)); CK(cudaMemcpy(A,iv.data(),bytes,cudaMemcpyHostToDevice));
    for(size_t i=0;i<n;i++) iv[i]=(float)(2*(i%7)); CK(cudaSetDevice(1)); CK(cudaMemcpy(B,iv.data(),bytes,cudaMemcpyHostToDevice)); };
  unsigned th=256, blH=(unsigned)((H+th-1)/th);
  auto check=[&](const char* tag){ std::vector<float> oA(n),oB(n);
    CK(cudaSetDevice(0)); CK(cudaMemcpy(oA.data(),A,bytes,cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(1)); CK(cudaMemcpy(oB.data(),B,bytes,cudaMemcpyDeviceToHost));
    size_t bad=0; for(size_t i=0;i<n;i++){ float w=(float)(3*(i%7)); if(oA[i]!=w||oB[i]!=w) bad++; }
    if(bad) printf("  [%s] CORRECTNESS FAIL (%zu)\n",tag,bad); return bad; };

  // ---- ring all-reduce over host, bidirectional concurrent halves ----
  auto ring_host=[&](){
    // reduce-scatter: dev0 owns half0 [0:H], dev1 owns half1 [H:n]
    // dev1 -> dev0 : B[0:H];   dev0 -> dev1 : A[H:n]   (concurrent, opposite halves)
    CK(cudaSetDevice(1)); CK(cudaMemcpyAsync(h_b2a, B, hb, cudaMemcpyDeviceToHost, s1));
    CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(h_a2b, A+H, hb, cudaMemcpyDeviceToHost, s0));
    CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1)); CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(s0));
    CK(cudaSetDevice(0)); { float* tmp; CK(cudaMalloc(&tmp,hb)); CK(cudaMemcpyAsync(tmp,h_b2a,hb,cudaMemcpyHostToDevice,s0)); addk<<<blH,th,0,s0>>>(A,tmp,H); CK(cudaStreamSynchronize(s0)); CK(cudaFree(tmp)); }
    CK(cudaSetDevice(1)); { float* tmp; CK(cudaMalloc(&tmp,hb)); CK(cudaMemcpyAsync(tmp,h_a2b,hb,cudaMemcpyHostToDevice,s1)); addk<<<blH,th,0,s1>>>(B+H,tmp,H); CK(cudaStreamSynchronize(s1)); CK(cudaFree(tmp)); }
    // all-gather: dev0 has reduced A[0:H], dev1 has reduced B[H:n]; swap
    CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(h_a2b, A, hb, cudaMemcpyDeviceToHost, s0));
    CK(cudaSetDevice(1)); CK(cudaMemcpyAsync(h_b2a, B+H, hb, cudaMemcpyDeviceToHost, s1));
    CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(s0)); CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1));
    CK(cudaSetDevice(1)); CK(cudaMemcpyAsync(B, h_a2b, hb, cudaMemcpyHostToDevice, s1));
    CK(cudaSetDevice(0)); CK(cudaMemcpyAsync(A+H, h_b2a, hb, cudaMemcpyHostToDevice, s0));
    CK(cudaSetDevice(1)); CK(cudaStreamSynchronize(s1)); CK(cudaSetDevice(0)); CK(cudaStreamSynchronize(s0));
  };
  reset(); ring_host(); size_t badr=check("ring-host");
  reset(); auto t0=std::chrono::high_resolution_clock::now(); for(int k=0;k<iters;k++) ring_host(); auto t1=std::chrono::high_resolution_clock::now();
  double ring_us=std::chrono::duration<double,std::micro>(t1-t0).count()/iters;
  printf("ring all-reduce (host-staged, bidirectional halves): %.1f us/reduce %s  -> token(120) %.1f ms, %.0f tok/s comm\n",
    ring_us, badr?"FAIL":"ok", ring_us*120/1000.0, 1e6/(ring_us*120));

  // ---- P2P probe + measurement ----
  int p01=0,p10=0; CK(cudaDeviceCanAccessPeer(&p01,0,1)); CK(cudaDeviceCanAccessPeer(&p10,1,0));
  printf("GPU P2P: dev0<-dev1=%d dev1<-dev0=%d\n", p01,p10);
  if(p01&&p10){
    CK(cudaSetDevice(0)); CK(cudaDeviceEnablePeerAccess(1,0)); CK(cudaSetDevice(1)); CK(cudaDeviceEnablePeerAccess(0,0));
    float *tmp0,*tmp1; CK(cudaSetDevice(0)); CK(cudaMalloc(&tmp0,hb)); CK(cudaSetDevice(1)); CK(cudaMalloc(&tmp1,hb));
    auto ring_p2p=[&](){
      CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(tmp0,0,B,1,hb,s0)); CK(cudaStreamSynchronize(s0)); addk<<<blH,th,0,s0>>>(A,tmp0,H); CK(cudaStreamSynchronize(s0));
      CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(tmp1,1,A+H,0,hb,s1)); CK(cudaStreamSynchronize(s1)); addk<<<blH,th,0,s1>>>(B+H,tmp1,H); CK(cudaStreamSynchronize(s1));
      CK(cudaSetDevice(1)); CK(cudaMemcpyPeerAsync(B,1,A,0,hb,s1)); CK(cudaStreamSynchronize(s1));
      CK(cudaSetDevice(0)); CK(cudaMemcpyPeerAsync(A+H,0,B+H,1,hb,s0)); CK(cudaStreamSynchronize(s0));
    };
    reset(); ring_p2p(); size_t badp=check("ring-p2p");
    reset(); auto u0=std::chrono::high_resolution_clock::now(); for(int k=0;k<iters;k++) ring_p2p(); auto u1=std::chrono::high_resolution_clock::now();
    double p2p_us=std::chrono::duration<double,std::micro>(u1-u0).count()/iters;
    printf("ring all-reduce (P2P peer copy): %.1f us/reduce %s  -> token(120) %.1f ms, %.0f tok/s comm\n", p2p_us, badp?"FAIL":"ok", p2p_us*120/1000.0, 1e6/(p2p_us*120));
  } else {
    printf("(P2P off: stock driver. The aikitoria open-gpu-kernel-modules patch would enable it.)\n");
  }
  return 0;
}
