#include "cuda_wrappers.hpp"
#include <iostream>

#define WARP_SIZE 32

__global__
void rgba_to_grayscale_kernel_simple(const uchar4* d_imageRGBA,
                              unsigned char* d_imageGray,
                              int numCols, int numRows)
{
    int y = blockDim.y * blockIdx.y + threadIdx.y;
    int x = blockDim.x * blockIdx.x + threadIdx.x;

    if (x >= numCols || y >= numRows) 
        return;

    const int offset = y * numCols + x;
    const uchar4 pixel = d_imageRGBA[offset];

    // d_imageGray[offset] = static_cast<unsigned char>(0.299f * pixel.x + 
    //     0.587f * pixel.y + 0.114f * pixel.z);

    d_imageGray[offset] = static_cast<unsigned char>((255 - (pixel.x > 127 ? 255 : 0)) + 
        (255 - (pixel.y > 127 ? 255 : 0)) + (255 - (pixel.z > 127 ? 255 : 0)));
}

__global__
void rgba_to_grayscale_kernel_optimized(const uchar4* const d_imageRGBA,
                                        unsigned char* const d_imageGray,
                                        int numRows, int numCols,
                                        int elemsPerThread)
{
    int pixel_index = blockIdx.x * blockDim.x + threadIdx.x;
    int total_threads = gridDim.x * blockDim.x;
    
    for (int idx = pixel_index; idx < numCols; idx += total_threads * elemsPerThread) {
        for (int i = 0; i < elemsPerThread && idx + i < numCols; i++) {
            int x = idx + i;
            
            for (int y = 0; y < numRows; y++) {
                int offset = y * numCols + x;
                const uchar4 pixel = d_imageRGBA[offset];
                d_imageGray[offset] = static_cast<unsigned char>(
                    0.299f * pixel.x + 0.587f * pixel.y + 0.114f * pixel.z
                );
            }
        }
    }
}

void RGBtoGrayscaleCUDA(const uchar4* const h_imageRGBA, 
                        unsigned char* const h_imageGray, 
                        size_t numRows, size_t numCols, _mode mode,int elemsPerThread)
{
    uchar4* d_imageRGBA;
    unsigned char* d_imageGray;
    const size_t numPixels = numCols * numRows;

    cudaSetDevice(0);
    checkCudaErrors(cudaGetLastError());

    checkCudaErrors(cudaMalloc(&d_imageRGBA, sizeof(uchar4) * numPixels));
    checkCudaErrors(cudaMalloc(&d_imageGray, sizeof(unsigned char) * numPixels));

    checkCudaErrors(cudaMemcpy(d_imageRGBA, h_imageRGBA, sizeof(uchar4) * numPixels, 
                               cudaMemcpyHostToDevice));

    dim3 blockSize, gridSize;

    blockSize = dim3(32, 32, 1);
    gridSize = dim3((numCols + blockSize.x - 1) / blockSize.x,
                     (numRows + blockSize.y - 1) / blockSize.y, 1);

    cudaEvent_t start, stop;

    cudaEventCreate(&start);
    cudaEventCreate(&stop);

    cudaEventRecord(start);
    if (mode == _mode::Simple) {
        dim3 blockSize(32, 32);
        dim3 gridSize((numCols + blockSize.x - 1) / blockSize.x,
                      (numRows + blockSize.y - 1) / blockSize.y);
        
        rgba_to_grayscale_kernel_simple<<<gridSize, blockSize>>>(d_imageRGBA, d_imageGray, numCols, numRows);
        
    } else if (mode == _mode::Optimized) {
        dim3 blockSize(32, 32);
        
        int blocksX = (numCols + blockSize.x * elemsPerThread - 1) / (blockSize.x * elemsPerThread);
        int blocksY = (numRows + blockSize.y - 1) / blockSize.y;
        
        dim3 gridSize(blocksX, blocksY);
        
        rgba_to_grayscale_kernel_optimized<<<gridSize, blockSize>>>(d_imageRGBA, d_imageGray, numCols, numRows, elemsPerThread);
    } else {
        std::cerr << "Mode: invalid mode" << std::endl;
        exit(1);
    }

    cudaEventRecord(stop);
    cudaEventSynchronize(stop);
    cudaDeviceSynchronize();
    checkCudaErrors(cudaGetLastError());

    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    std::cout << "CUDA time (ms): " << milliseconds << std::endl;

    checkCudaErrors(cudaMemcpy(h_imageGray, d_imageGray, 
                               sizeof(unsigned char) * numPixels, 
                               cudaMemcpyDeviceToHost));

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaFree(d_imageGray);
    cudaFree(d_imageRGBA);
}