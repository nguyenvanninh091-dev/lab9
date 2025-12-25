#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <tuple>
#include <vector>
#include <string>
#include <hip/hip_runtime.h>
using namespace std;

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

template<typename T, const size_t bM, const size_t bN, const size_t bK>
__global__ void gemm_kernel(T* d_a, T* d_b, T* d_c, size_t M, size_t N, size_t K) {
  const size_t cRow = blockIdx.y;
  const size_t cCol = blockIdx.x;


  d_a += cRow * bM * K;
  d_b += cCol * bN;
  d_c += cRow * bM * N + cCol * bN;

  __shared__ T As[bM * bK]; 
  __shared__ T Bs[bK * bN]; 

  const size_t threadCol = threadIdx.x % bN; 
  const size_t threadRow = threadIdx.x / bN; 

  T tmp = 0.0;
  for (int bkIdx = 0; bkIdx < K; bkIdx += bK) {
    if (threadCol < bK) {
        As[threadRow * bK + threadCol] = d_a[threadRow * K + threadCol];
    }
    Bs[threadRow * bN + threadCol] = d_b[threadRow * N + threadCol];

    __syncthreads(); 

    // Advance pointers
    d_a += bK;
    d_b += bK * N;

    for (size_t dotIdx = 0; dotIdx < bK; dotIdx++) {
      tmp += As[threadRow * bK + dotIdx] * Bs[dotIdx * bN + threadCol];
    }
    __syncthreads();
  }

  d_c[threadRow * N + threadCol] = tmp;
}

template<typename T>
__host__ void copyFromHostToDevice(T* h_a, T* h_b, T* d_a, T* d_b, size_t M, size_t N , size_t K) {
  size_t a_bytes = sizeof(T) * M * K;
  size_t b_bytes = sizeof(T) * K * N;
  
  hipMemcpy(d_a, h_a, a_bytes, hipMemcpyHostToDevice);
  hipMemcpy(d_b, h_b, b_bytes, hipMemcpyHostToDevice);
}

template<typename T, const size_t bM, const size_t bN, const size_t bK>
__host__ void executeKernel(T* d_a, T* d_b, T* d_c, size_t M, size_t N, size_t K) {
  dim3 block(bM * bN, 1, 1);
  dim3 grid((N + bN - 1) / bN, (M + bM - 1) / bM, 1);

  gemm_kernel<T, bM, bN, bK><<<grid, block>>>(d_a, d_b, d_c, M, N, K);
  
  hipDeviceSynchronize();
  
  hipError_t err = hipGetLastError();
  if (err != hipSuccess) {
      fprintf(stderr, "Kernel launch failed: %s\n", hipGetErrorString(err));
      exit(EXIT_FAILURE);
  }
}

template<typename T>
__host__ void copyFromDeviceToHost(T* d_c, T* h_c, size_t M, size_t N) {
  size_t c_bytes = sizeof(T) * M * N;
  hipMemcpy(h_c, d_c, c_bytes, hipMemcpyDeviceToHost);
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

__host__ std::tuple<int, int, int> parseCmdLineArgs(int argc, char *argv[]) {
  int M = 1024;
  int N = 1024;
  int K = 1024;

  for (int i = 1; i < argc; i++){
    std::string option(argv[i]);
    if (i + 1 < argc) {
        std::string value(argv[i+1]);
        if (option.compare("-m") == 0) { M = std::stoi(value); i++; }
        else if (option.compare("-n") == 0) { N = std::stoi(value); i++; }
        else if (option.compare("-k") == 0) { K = std::stoi(value); i++; }
    }
  }
  return {M, N, K};
}

int main(int argc, char *argv[]) {
  std::tuple<int, int, int> parsedCmdLineArgsTuple = parseCmdLineArgs(argc, argv);
  int M = std::get<0>(parsedCmdLineArgsTuple);
  int N = std::get<1>(parsedCmdLineArgsTuple);
  int K = std::get<2>(parsedCmdLineArgsTuple);

  float* h_a = (float*)malloc(M * K * sizeof(float));
  float* h_b = (float*)malloc(K * N * sizeof(float));
  float* h_c = (float*)malloc(M * N * sizeof(float));

  srand(time(NULL));
  for (size_t i = 0; i < M; i++) {
    for (size_t j = 0; j < K; j++) {
      h_a[i * K + j] = static_cast<float>(rand() % 10);
    }
  }

  for (size_t i = 0; i < K; i++) {
    for (size_t j = 0; j < N; j++) {
      h_b[i * N + j] = static_cast<float>(rand() % 10);
    }
  }
  float *d_a, *d_b, *d_c;
  
  hipMalloc((void **)&d_a, M * K * sizeof(float));
  hipMalloc((void **)&d_b, K * N * sizeof(float));
  hipMalloc((void **)&d_c, M * N * sizeof(float));

  copyFromHostToDevice<float>(h_a, h_b, d_a, d_b, M, N, K);

  hipEvent_t start, stop;
  float time;
  hipEventCreate(&start);
  hipEventCreate(&stop);
  hipEventRecord( start, 0 );

  executeKernel<float, 16, 64, 16>(d_a, d_b, d_c, M, N, K);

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