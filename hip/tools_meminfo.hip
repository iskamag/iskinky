
#include <hip/hip_runtime.h>
#include <cstdio>
int main(){ size_t f=0,t=0; hipMemGetInfo(&f,&t);
  printf("VRAM free %.2f GiB / total %.2f GiB\n", f/1073741824.0, t/1073741824.0); return 0; }
