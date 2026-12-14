// Row-wise softmax in CUDA. NOT COMPILED OR RUN: no NVIDIA GPU here. Build: nvcc softmax.cu
#include <cstdio>
__global__ void softmax(const float* x, float* y, int cols) {
  const float* in = x + blockIdx.x * cols;
  float* out = y + blockIdx.x * cols;
  float top = in[0], sum = 0;
  for (int i = 1; i < cols; ++i) top = fmaxf(top, in[i]);
  for (int i = 0; i < cols; ++i) sum += out[i] = expf(in[i] - top);
  for (int i = 0; i < cols; ++i) out[i] /= sum;
}
int main() {
  float h[4] = {1, 2, 3, 4}, r[4], *x, *y;
  cudaMalloc(&x, sizeof h); cudaMalloc(&y, sizeof h);
  cudaMemcpy(x, h, sizeof h, cudaMemcpyHostToDevice);
  softmax<<<1, 1>>>(x, y, 4);
  cudaMemcpy(r, y, sizeof r, cudaMemcpyDeviceToHost);
  printf("%f %f %f %f\n", r[0], r[1], r[2], r[3]);
  cudaFree(x); cudaFree(y);
}
