// [Claude] bandwidth/latency test between GPUs: direct P2P vs staged through host RAM. Build: nvcc -arch=sm_60 -o p2p p2p.cu
#include <cstdio>
#include <cuda_runtime.h>
#define CK(x) do{cudaError_t e=(x); if(e){printf("ERR %s @%d: %s\n",#x,__LINE__,cudaGetErrorString(e)); return 1;}}while(0)
__global__ void st(int*dst,int n,int v){int i=blockIdx.x*blockDim.x+threadIdx.x; for(;i<n;i+=gridDim.x*blockDim.x) dst[i]=v;}
int main(){int n; cudaGetDeviceCount(&n); const size_t B=64<<20, SM=64<<10;
 for(int a=0;a<n;a++){cudaSetDevice(a); for(int b=0;b<n;b++) if(a!=b){int c; cudaDeviceCanAccessPeer(&c,a,b); if(c) cudaDeviceEnablePeerAccess(b,0);}}
 void*buf[8]; void*h; CK(cudaHostAlloc(&h,B,cudaHostAllocPortable));
 for(int d=0;d<n;d++){cudaSetDevice(d); CK(cudaMalloc(&buf[d],B));}
 for(int a=0;a<n;a++) for(int b=0;b<n;b++) if(a!=b){int c; cudaDeviceCanAccessPeer(&c,a,b);
   cudaSetDevice(a); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
   float tb=0,tl=0,tk=0;
   for(int it=0;it<6;it++){ cudaEventRecord(e0); CK(cudaMemcpyPeerAsync(buf[b],b,buf[a],a,B)); cudaEventRecord(e1); cudaEventSynchronize(e1); float t; cudaEventElapsedTime(&t,e0,e1); if(it) tb+=t/5;}
   for(int it=0;it<21;it++){ cudaEventRecord(e0); CK(cudaMemcpyPeerAsync(buf[b],b,buf[a],a,SM)); cudaEventRecord(e1); cudaEventSynchronize(e1); float t; cudaEventElapsedTime(&t,e0,e1); if(it) tl+=t/20;}
   if(c){ for(int it=0;it<6;it++){ cudaEventRecord(e0); st<<<112,256>>>((int*)buf[b],B/4,it); cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float t; cudaEventElapsedTime(&t,e0,e1); if(it) tk+=t/5;} }
   printf("%d->%d peer=%d copy %.1f GB/s, 64KiB %.1f us%s", a,b,c, B/tb/1e6, tl*1e3, c?"":"\n");
   if(c) printf(", kernel stores %.1f GB/s\n", B/tk/1e6);
 }
 cudaSetDevice(0); cudaEvent_t e0,e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float t=0;
 for(int d=0;d<n;d++){cudaSetDevice(d); cudaEventCreate(&e0); cudaEventCreate(&e1); float a2=0,b2=0;
   for(int it=0;it<6;it++){cudaEventRecord(e0); cudaMemcpyAsync(h,buf[d],B,cudaMemcpyDeviceToHost); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&t,e0,e1); if(it) a2+=t/5;
     cudaEventRecord(e0); cudaMemcpyAsync(buf[d],h,B,cudaMemcpyHostToDevice); cudaEventRecord(e1); cudaEventSynchronize(e1); cudaEventElapsedTime(&t,e0,e1); if(it) b2+=t/5;}
   printf("card %d <-> RAM(NUMA0): D2H %.1f GB/s, H2D %.1f GB/s\n", d, B/a2/1e6, B/b2/1e6);}
 return 0;}
