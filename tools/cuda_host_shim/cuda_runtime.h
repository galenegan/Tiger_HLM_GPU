#pragma once
// Stand-in for <cuda_runtime.h> so that host-side checks (tools/check_hillslope_sediment.cpp)
// compile the model and I/O headers with an ordinary C++ compiler. Only for tools/.
#define __host__
#define __device__
#define __constant__
#define __global__
#define __forceinline__ inline
