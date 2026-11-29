
#include <hip/hip_runtime.h>
#include <dlfcn.h>
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv){
  void* h = dlopen(argv[1], RTLD_NOW | RTLD_GLOBAL);
  if (!h) { printf("dlopen failed: %s\n", dlerror()); return 1; }
  void* sym = dlsym(h, "addk");
  printf("sym=%p\n", sym);
  hipFunction_t f = nullptr;
  hipError_t e = hipGetFuncBySymbol(&f, sym);
  printf("getfunc %s f=%p\n", hipGetErrorString(e), (void*)f);
  float ha[3]={1,2,3}, hb[3]={4,5,6}, hc[3]={0,0,0};
  float *a,*b,*c; hipMalloc(&a,12); hipMalloc(&b,12); hipMalloc(&c,12);
  hipMemcpy(a,ha,12,hipMemcpyHostToDevice); hipMemcpy(b,hb,12,hipMemcpyHostToDevice);
  const float* pa=a; const float* pb=b; float* pc=c; int n=3;
  void* args[] = {&pa,&pb,&pc,&n};
  size_t sz[] = {8,8,8,4};
  e = hipModuleLaunchKernel(f, 1,1,1, 64,1,1, 0, nullptr, args, nullptr);
  printf("launch %s\n", hipGetErrorString(e));
  hipDeviceSynchronize();
  hipMemcpy(hc,c,12,hipMemcpyDeviceToHost);
  printf("%f %f %f\n", hc[0],hc[1],hc[2]);
  return 0;
}
