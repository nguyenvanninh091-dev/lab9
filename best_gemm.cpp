#include <hip/hip_runtime.h>
#include <iostream>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <tuple>
#include <algorithm>
#include <string>
#include <cassert>

using namespace std;

typedef float v4f __attribute__((ext_vector_type(4)));


__global__ void sgemm_16x16_LDS(const float* __restrict__ A, const float* __restrict__ B, float* __restrict__ C, int M, int N, int K) 
{

    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    v4f dmn = {0.0f, 0.0f, 0.0f, 0.0f};

    int tile_col = blockIdx.x * 16;
    int tile_row = blockIdx.y * 16;

    int tid = threadIdx.y * 16 + threadIdx.x;
    

    int load_row = tid / 4;      
    int load_col = (tid % 4) * 4; 


    for (int k = 0; k < K; k += 16) {
        
        if (tile_row + load_row < M && k + load_col < K) {
             v4f tempA = reinterpret_cast<const v4f*>(&A[(tile_row + load_row) * K + (k + load_col)])[0];
             As[load_row][load_col + 0] = tempA.x;
             As[load_row][load_col + 1] = tempA.y;
             As[load_row][load_col + 2] = tempA.z;
             As[load_row][load_col + 3] = tempA.w;
        } else {
             As[load_row][load_col + 0] = 0.0f;
             As[load_row][load_col + 1] = 0.0f;
             As[load_row][load_col + 2] = 0.0f;
             As[load_row][load_col + 3] = 0.0f;
        }
        if (k + load_row < K && tile_col + load_col < N) {
             v4f tempB = reinterpret_cast<const v4f*>(&B[(k + load_row) * N + (tile_col + load_col)])[0];
             Bs[load_row][load_col + 0] = tempB.x;
             Bs[load_row][load_col + 1] = tempB.y;
             Bs[load_row][load_col + 2] = tempB.z;
             Bs[load_row][load_col + 3] = tempB.w;
        } else {
             Bs[load_row][load_col + 0] = 0.0f;
             Bs[load_row][load_col + 1] = 0.0f;
             Bs[load_row][load_col + 2] = 0.0f;
             Bs[load_row][load_col + 3] = 0.0f;
        }

        __syncthreads();


        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float amk = As[threadIdx.x][i * 4 + threadIdx.y];


            float bkn = Bs[i * 4 + threadIdx.y][threadIdx.x];


            dmn = __builtin_amdgcn_mfma_f32_16x16x4f32(amk, bkn, dmn, 0, 0, 0);
        }

        __syncthreads();
    }

    for (int i = 0; i < 4; ++i) {
        int global_row = tile_row + threadIdx.y * 4 + i;
        int global_col = tile_col + threadIdx.x;

        if (global_row < M && global_col < N) {
            C[global_row * N + global_col] = dmn[i];
        }
    }
}

template<typename T>
__host__ void deallocateMemory(T* d_a, T* d_b, T* d_c) {
  hipFree(d_a);
  hipFree(d_b);
  hipFree(d_c);
}

__host__ void cleanUpDevice() {
  hipDeviceReset();
}

template<typename T>
__host__ void verifyResult(T *a, T *b, T *c, int M, int N, int K) {
  for (int i = 0; i < M; i++) {
    for (int j = 0; j < N; j++) {
      T sum = 0;
      for (int k = 0; k < K; k++) {
        sum += a[i * K + k] * b[k * N + j];
      }
      assert(c[i * N + j] == sum);
    }
  }
  cout << "Result is correct!\n";
}

template<typename T> __host__ void copyFromHostToDevice(T *h_a, T *h_b, T *d_a, T *d_b, int M, int N, int K) {
    hipMemcpy(d_a, h_a, M*K*sizeof(float), hipMemcpyHostToDevice);
    hipMemcpy(d_b, h_b, K*N*sizeof(float), hipMemcpyHostToDevice);
}

template<typename T> __host__ void copyFromDeviceToHost(T *d_c, T *h_c, int M, int N) {
    hipMemcpy(h_c, d_c, M*N*sizeof(float), hipMemcpyDeviceToHost);
}

__host__ std::tuple<int, int, int> parseCmdLineArgs(int argc, char * argv[]) {
    int M=1024, N=1024, K=1024;
    for(int i=1; i<argc-1; i++) {
        std::string op(argv[i]);
        if(op=="-m") M=std::stoi(argv[i+1]);
        if(op=="-n") N=std::stoi(argv[i+1]);
        if(op=="-k") K=std::stoi(argv[i+1]);
    }
    return {M,N,K};
}

int main(int argc, char * argv[]) {
    auto args = parseCmdLineArgs(argc, argv);
    int M = std::get<0>(args), N = std::get<1>(args), K = std::get<2>(args);

    float *h_a = (float*)malloc(M*K*sizeof(float));
    float *h_b = (float*)malloc(K*N*sizeof(float));
    float *h_c = (float*)malloc(M*N*sizeof(float));

    srand(1);
    for (size_t i = 0; i < M; i++) {
        for (size_t j = 0; j < K; j++) {
            h_a[i * K + j] = rand() % 10;
        }
    }

     for (size_t i = 0; i < K; i++) {
        for (size_t j = 0; j < N; j++) {
            h_b[i * N + j] = rand() % 10;
        }
    }
    float *d_a, *d_b, *d_c;
    hipMalloc(&d_a, M*K*sizeof(float)); 
    hipMalloc(&d_b, K*N*sizeof(float)); 
    hipMalloc(&d_c, M*N*sizeof(float));

    copyFromHostToDevice(h_a, h_b, d_a, d_b, M, N, K);

    dim3 block(16, 4, 1);
    dim3 grid((N + 15)/16, (M + 15)/16);

    hipEvent_t start, stop;
    float time;
    hipEventCreate(&start);
    hipEventCreate(&stop);
    hipEventRecord( start, 0 );
    

    sgemm_16x16_LDS<<<grid, block>>>(d_a, d_b, d_c, M, N, K);
        
    hipEventRecord( stop, 0 );
    hipEventSynchronize( stop );
    hipEventElapsedTime( &time, start, stop );
    printf("Time taken for GEMM: %f ms\n", time);
    hipEventDestroy( start );
    hipEventDestroy( stop );
  
    std::cout << "Performance: " << 2LL*M*N*K/(time * 1e-3 * 1e9) << " GFLOP/s\n";

    copyFromDeviceToHost<float>(d_c, h_c, M, N);
    verifyResult<float>(h_a, h_b, h_c, M, N, K);
    deallocateMemory<float>(d_a, d_b, d_c);
    cleanUpDevice();
  
  free(h_a);
  free(h_b);
  free(h_c);
  
  return 0;
}