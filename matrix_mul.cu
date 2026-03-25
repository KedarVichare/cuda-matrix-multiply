#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cuda_runtime.h>
#include <chrono>

#define CUDA_CHECK(call) do {                                      \
    cudaError_t err = call;                                        \
    if (err != cudaSuccess) {                                      \
        printf("CUDA error %s:%d: %s\n",                           \
               __FILE__, __LINE__, cudaGetErrorString(err));       \
        exit(1);                                                   \
    }                                                              \
} while(0)

#define BLOCK_SIZE 16

void matmul_cpu(const float* A, const float* B, float* C, int N) {
    for (int r = 0; r < N; r++) {
        for (int c = 0; c < N; c++) {
            float sum = 0.0f;
            for (int k = 0; k < N; k++) {
                sum += A[r * N + k] * B[k * N + c];
            }
            C[r * N + c] = sum;
        }
    }
}

__global__ void matmul_naive(const float* A, const float* B, float* C, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        float sum = 0.0f;
        for (int k = 0; k < N; k++) {
            sum += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = sum;
    }
}

__global__ void matmul_tiled(const float* A, const float* B, float* C, int N) {
    __shared__ float As[BLOCK_SIZE][BLOCK_SIZE];
    __shared__ float Bs[BLOCK_SIZE][BLOCK_SIZE];

    int col = blockIdx.x * BLOCK_SIZE + threadIdx.x;
    int row = blockIdx.y * BLOCK_SIZE + threadIdx.y;

    float sum = 0.0f;

    int numTiles = (N + BLOCK_SIZE - 1) / BLOCK_SIZE;

    for (int t = 0; t < numTiles; t++) {
        int Acol = t * BLOCK_SIZE + threadIdx.x;
        int Brow = t * BLOCK_SIZE + threadIdx.y;

        if (row < N && Acol < N) As[threadIdx.y][threadIdx.x] = A[row * N + Acol];
        else As[threadIdx.y][threadIdx.x] = 0.0f;

        if (Brow < N && col < N) Bs[threadIdx.y][threadIdx.x] = B[Brow * N + col];
        else Bs[threadIdx.y][threadIdx.x] = 0.0f;

        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BLOCK_SIZE; k++) {
            sum += As[threadIdx.y][k] * Bs[k][threadIdx.x];
        }

        __syncthreads();
    }

    if (row < N && col < N) {
        C[row * N + col] = sum;
    }
}

void fill_matrices(float* A, float* B, int N) {
    for (int i = 0; i < N * N; i++) {
        A[i] = 1.0f;
        B[i] = 2.0f;
    }
}

float max_abs_error(const float* X, const float* Y, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) {
        float e = fabsf(X[i] - Y[i]);
        if (e > m) m = e;
    }
    return m;
}

template <typename KernelLaunch>
float time_gpu_ms(KernelLaunch launch, int warmup = 3, int iters = 20) {
    cudaEvent_t start, stop;
    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    for (int i = 0; i < warmup; i++) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaEventRecord(start));
    for (int i = 0; i < iters; i++) {
        launch();
    }
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));

    float ms = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return ms / iters;
}

int main(int argc, char** argv) {
    int N = 1024;
    if (argc >= 2) N = atoi(argv[1]);
    if (N <= 0) { printf("N must be > 0\n"); return 1; }

    printf("Matrix multiplication: C = A x B, N = %d\n", N);

    size_t bytes = (size_t)N * N * sizeof(float);
    float* hA = (float*)malloc(bytes);
    float* hB = (float*)malloc(bytes);
    float* hC_cpu = (float*)malloc(bytes);
    float* hC_gpu = (float*)malloc(bytes);

    if (!hA || !hB || !hC_cpu || !hC_gpu) {
        printf("Host malloc failed\n");
        return 1;
    }

    fill_matrices(hA, hB, N);

    auto t0 = std::chrono::high_resolution_clock::now();
    matmul_cpu(hA, hB, hC_cpu, N);
    auto t1 = std::chrono::high_resolution_clock::now();
    double cpu_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("CPU time (ms): %.3f\n", cpu_ms);

    float *dA=nullptr, *dB=nullptr, *dC=nullptr;
    CUDA_CHECK(cudaMalloc(&dA, bytes));
    CUDA_CHECK(cudaMalloc(&dB, bytes));
    CUDA_CHECK(cudaMalloc(&dC, bytes));

    CUDA_CHECK(cudaMemcpy(dA, hA, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB, bytes, cudaMemcpyHostToDevice));

    const int BLOCK = 16;
    dim3 block(BLOCK, BLOCK);
    dim3 grid((N + BLOCK - 1) / BLOCK, (N + BLOCK - 1) / BLOCK);

    printf("Launch config:\n");
    printf("  blockDim = (%d, %d)\n", block.x, block.y);
    printf("  gridDim  = (%d, %d)\n", grid.x, grid.y);
    printf("  Total threads: %d\n", grid.x * grid.y * block.x * block.y);

    float naive_ms = time_gpu_ms([&](){
        matmul_naive<<<grid, block>>>(dA, dB, dC, N);
    });

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC_gpu, dC, bytes, cudaMemcpyDeviceToHost));
    float err_naive = max_abs_error(hC_cpu, hC_gpu, N*N);
    printf("Naive GPU kernel time (ms): %.6f | max abs error: %.6e\n", naive_ms, err_naive);

    float tiled_ms = time_gpu_ms([&](){
        matmul_tiled<<<grid, block>>>(dA, dB, dC, N);
    });

    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(hC_gpu, dC, bytes, cudaMemcpyDeviceToHost));
    float err_tiled = max_abs_error(hC_cpu, hC_gpu, N*N);
    printf("Tiled GPU kernel time (ms): %.6f | max abs error: %.6e\n", tiled_ms, err_tiled);

    CUDA_CHECK(cudaFree(dA));
    CUDA_CHECK(cudaFree(dB));
    CUDA_CHECK(cudaFree(dC));
    free(hA); free(hB); free(hC_cpu); free(hC_gpu);

    return 0;
}
