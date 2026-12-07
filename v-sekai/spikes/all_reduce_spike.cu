// Standalone spike: 2-rank all-reduce over pinned-host staging (no GPU P2P), across dev0 and dev1.
// Mirrors ninfer all_reduce_sum: reduce-to-root(dev0) then broadcast. Validates exact sum and times
// the host-staged path that tensor parallel would run per layer. No ninfer deps: nvcc + cudart only.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>

#define CK(x) do{ cudaError_t e=(x); if(e!=cudaSuccess){ \
  fprintf(stderr,"cuda %s:%d %s\n",__FILE__,__LINE__,cudaGetErrorString(e)); exit(2);} }while(0)

__global__ void add_inplace(float* a, const float* b, size_t n){
  size_t i = (size_t)blockIdx.x*blockDim.x + threadIdx.x;
  if(i<n) a[i]+=b[i];
}

int main(int argc, char** argv){
  int ndev=0; CK(cudaGetDeviceCount(&ndev));
  if(ndev<2){ fprintf(stderr,"need 2 GPUs, have %d\n",ndev); return 77; }
  const int root=0, peer=1;
  size_t sizes[] = {1u<<16, 1u<<20, 1u<<23}; // 64Ki, 1Mi, 8Mi floats = 256KB,4MB,32MB
  int iters = 200;
  if(argc>1) iters=atoi(argv[1]);

  for(size_t n : sizes){
    size_t bytes=n*sizeof(float);
    // rank buffers
    float *bR,*bP,*tmp; float* h;
    CK(cudaSetDevice(root)); CK(cudaMalloc(&bR,bytes)); CK(cudaMalloc(&tmp,bytes));
    CK(cudaSetDevice(peer)); CK(cudaMalloc(&bP,bytes));
    CK(cudaSetDevice(root)); CK(cudaHostAlloc(&h,bytes,cudaHostAllocPortable));

    std::vector<float> init(n);
    for(size_t i=0;i<n;i++) init[i]=(float)(i%7);
    CK(cudaSetDevice(root)); CK(cudaMemcpy(bR,init.data(),bytes,cudaMemcpyHostToDevice));
    for(size_t i=0;i<n;i++) init[i]=(float)(2*(i%7));
    CK(cudaSetDevice(peer)); CK(cudaMemcpy(bP,init.data(),bytes,cudaMemcpyHostToDevice));

    unsigned th=256, bl=(unsigned)((n+th-1)/th);
    auto one=[&](){
      // reduce peer -> root via host staging
      CK(cudaSetDevice(peer)); CK(cudaMemcpyAsync(h,bP,bytes,cudaMemcpyDeviceToHost,0)); CK(cudaStreamSynchronize(0));
      CK(cudaSetDevice(root)); CK(cudaMemcpyAsync(tmp,h,bytes,cudaMemcpyHostToDevice,0)); CK(cudaStreamSynchronize(0));
      add_inplace<<<bl,th>>>(bR,tmp,n); CK(cudaGetLastError()); CK(cudaStreamSynchronize(0));
      // broadcast root -> peer via host staging
      CK(cudaSetDevice(root)); CK(cudaMemcpyAsync(h,bR,bytes,cudaMemcpyDeviceToHost,0)); CK(cudaStreamSynchronize(0));
      CK(cudaSetDevice(peer)); CK(cudaMemcpyAsync(bP,h,bytes,cudaMemcpyHostToDevice,0)); CK(cudaStreamSynchronize(0));
    };
    one(); // warm + correctness
    std::vector<float> outR(n),outP(n);
    CK(cudaSetDevice(root)); CK(cudaMemcpy(outR.data(),bR,bytes,cudaMemcpyDeviceToHost));
    CK(cudaSetDevice(peer)); CK(cudaMemcpy(outP.data(),bP,bytes,cudaMemcpyDeviceToHost));
    size_t bad=0; for(size_t i=0;i<n;i++){ float want=(float)(3*(i%7)); if(outR[i]!=want||outP[i]!=want) bad++; }

    // reset peer (root grew during warm); re-init so timed loop is steady-state cost of one all-reduce
    auto t0=std::chrono::high_resolution_clock::now();
    for(int k=0;k<iters;k++) one();
    auto t1=std::chrono::high_resolution_clock::now();
    double us=std::chrono::duration<double,std::micro>(t1-t0).count()/iters;
    double moved=4.0*bytes; // 2 D2H + 2 H2D per all-reduce
    printf("N=%8zu floats (%6.2f MB)  %s  %8.1f us/all-reduce  %6.2f GB/s staged  mismatches=%zu\n",
      n, bytes/1e6, bad?"FAIL":"ok  ", us, moved/ (us*1e-6) /1e9, bad);

    CK(cudaSetDevice(root)); CK(cudaFree(bR)); CK(cudaFree(tmp)); CK(cudaFreeHost(h));
    CK(cudaSetDevice(peer)); CK(cudaFree(bP));
  }
  return 0;
}
