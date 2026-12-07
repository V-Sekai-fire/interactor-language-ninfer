// Spike v2: evolve the working v1 all-reduce by removing per-op host syncs via a CUDA graph.
// Serial dependency D2H(peer)->H2D(root)->add->D2H(root)->H2D(peer) captured once across dev0/dev1
// non-blocking streams with fork/join events, then replayed. Compares eager (sync per op) vs graph
// replay at the 20 KB decode-residual size, where the BPF spike said driver submission dominates.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#define CK(x) do{cudaError_t e=(x); if(e!=cudaSuccess){fprintf(stderr,"cuda %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e));exit(2);}}while(0)
__global__ void add_inplace(float*a,const float*b,size_t n){size_t i=(size_t)blockIdx.x*blockDim.x+threadIdx.x; if(i<n)a[i]+=b[i];}

int main(int argc,char**argv){
  int nd=0; CK(cudaGetDeviceCount(&nd)); if(nd<2){fprintf(stderr,"need 2 GPUs\n");return 77;}
  const int root=0,peer=1; size_t n=5120; size_t bytes=n*sizeof(float); int iters=500;
  if(argc>1) iters=atoi(argv[1]);
  float *bR,*tmp,*bP,*h,*h2;
  CK(cudaSetDevice(root)); CK(cudaMalloc(&bR,bytes)); CK(cudaMalloc(&tmp,bytes));
  CK(cudaHostAlloc(&h,bytes,cudaHostAllocPortable)); CK(cudaHostAlloc(&h2,bytes,cudaHostAllocPortable));
  CK(cudaSetDevice(peer)); CK(cudaMalloc(&bP,bytes));
  cudaStream_t sR,sP; CK(cudaSetDevice(root)); CK(cudaStreamCreateWithFlags(&sR,cudaStreamNonBlocking));
  CK(cudaSetDevice(peer)); CK(cudaStreamCreateWithFlags(&sP,cudaStreamNonBlocking));
  cudaEvent_t e1,e2,e3; CK(cudaSetDevice(root)); CK(cudaEventCreateWithFlags(&e1,cudaEventDisableTiming));
  CK(cudaEventCreateWithFlags(&e3,cudaEventDisableTiming));
  CK(cudaSetDevice(peer)); CK(cudaEventCreateWithFlags(&e2,cudaEventDisableTiming));
  std::vector<float> iv(n); auto reset=[&](){ for(size_t i=0;i<n;i++) iv[i]=(float)(i%7);
    CK(cudaSetDevice(root)); CK(cudaMemcpy(bR,iv.data(),bytes,cudaMemcpyHostToDevice));
    for(size_t i=0;i<n;i++) iv[i]=(float)(2*(i%7)); CK(cudaSetDevice(peer)); CK(cudaMemcpy(bP,iv.data(),bytes,cudaMemcpyHostToDevice)); };
  unsigned th=256,bl=(unsigned)((n+th-1)/th);

  // one all-reduce issued onto the streams (no host sync); ordering by events across devices.
  auto issue=[&](){
    // Fork the peer stream into the (capturing) root stream first, so its work joins the capture.
    CK(cudaSetDevice(root)); CK(cudaEventRecord(e3,sR));
    CK(cudaSetDevice(peer)); CK(cudaStreamWaitEvent(sP,e3,0));
    CK(cudaMemcpyAsync(h,bP,bytes,cudaMemcpyDeviceToHost,sP)); CK(cudaEventRecord(e2,sP));
    CK(cudaSetDevice(root)); CK(cudaStreamWaitEvent(sR,e2,0));
    CK(cudaMemcpyAsync(tmp,h,bytes,cudaMemcpyHostToDevice,sR));
    add_inplace<<<bl,th,0,sR>>>(bR,tmp,n);
    CK(cudaMemcpyAsync(h2,bR,bytes,cudaMemcpyDeviceToHost,sR)); CK(cudaEventRecord(e1,sR));
    CK(cudaSetDevice(peer)); CK(cudaStreamWaitEvent(sP,e1,0)); CK(cudaMemcpyAsync(bP,h2,bytes,cudaMemcpyHostToDevice,sP));
    CK(cudaEventRecord(e2,sP)); CK(cudaSetDevice(root)); CK(cudaStreamWaitEvent(sR,e2,0)); // join
  };

  // ---- eager: issue + full sync each ----
  reset(); auto t0=std::chrono::high_resolution_clock::now();
  for(int k=0;k<iters;k++){ issue(); CK(cudaSetDevice(root)); CK(cudaStreamSynchronize(sR)); CK(cudaSetDevice(peer)); CK(cudaStreamSynchronize(sP)); }
  auto t1=std::chrono::high_resolution_clock::now();
  double eager_us=std::chrono::duration<double,std::micro>(t1-t0).count()/iters;

  // ---- graph: capture one all-reduce, replay ----
  reset(); cudaGraph_t g; cudaGraphExec_t gx;
  CK(cudaSetDevice(root)); CK(cudaStreamBeginCapture(sR,cudaStreamCaptureModeGlobal));
  issue();
  CK(cudaStreamEndCapture(sR,&g)); CK(cudaGraphInstantiate(&gx,g,0));
  // warm + correctness
  CK(cudaGraphLaunch(gx,sR)); CK(cudaStreamSynchronize(sR));
  std::vector<float> oR(n),oP(n); CK(cudaSetDevice(root)); CK(cudaMemcpy(oR.data(),bR,bytes,cudaMemcpyDeviceToHost));
  CK(cudaSetDevice(peer)); CK(cudaMemcpy(oP.data(),bP,bytes,cudaMemcpyDeviceToHost));
  size_t bad=0; for(size_t i=0;i<n;i++){ float w=(float)(3*(i%7)); if(oR[i]!=w||oP[i]!=w) bad++; }
  reset();
  CK(cudaSetDevice(root)); auto t2=std::chrono::high_resolution_clock::now();
  for(int k=0;k<iters;k++){ CK(cudaGraphLaunch(gx,sR)); CK(cudaStreamSynchronize(sR)); }
  auto t3=std::chrono::high_resolution_clock::now();
  double graph_us=std::chrono::duration<double,std::micro>(t3-t2).count()/iters;

  printf("20KB decode all-reduce: eager %.1f us  graph %.1f us  speedup %.2fx  (graph correctness: %s)\n",
    eager_us, graph_us, eager_us/graph_us, bad?"FAIL":"ok");
  printf("per-token estimate (60 layers x 1 reduce): eager %.0f us  graph %.0f us\n", eager_us*60, graph_us*60);
  // ---- whole-token graph: capture L=60 reduces (serial, as layers are), one launch/sync per token ----
  reset(); const int L=60; cudaGraph_t gt; cudaGraphExec_t gtx;
  CK(cudaSetDevice(root)); CK(cudaStreamBeginCapture(sR,cudaStreamCaptureModeGlobal));
  for(int l=0;l<L;l++) issue();
  CK(cudaStreamEndCapture(sR,&gt)); CK(cudaGraphInstantiate(&gtx,gt,0));
  CK(cudaGraphLaunch(gtx,sR)); CK(cudaStreamSynchronize(sR));
  int tok=iters/4; if(tok<50) tok=50;
  CK(cudaSetDevice(root)); auto t4=std::chrono::high_resolution_clock::now();
  for(int k=0;k<tok;k++){ CK(cudaGraphLaunch(gtx,sR)); CK(cudaStreamSynchronize(sR)); }
  auto t5=std::chrono::high_resolution_clock::now();
  double tok_us=std::chrono::duration<double,std::micro>(t5-t4).count()/tok;
  printf("whole-token graph (%d reduces, 1 launch/sync): %.0f us/token  -> %.0f reduce-tok/s comm ceiling  (%.1f us/reduce amortised)\n", L, tok_us, 1e6/tok_us, tok_us/L);

  return bad?1:0;
}
