#ifndef CUDA_WRAPPERS_HPP
#define CUDA_WRAPPERS_HPP

#include <iostream>
#include <cuda_runtime.h>
#include <vector_types.h>

enum class _mode{
    Simple,
    Optimized
};

enum class _operation {
    RGB_TO_GRAY,
    INVERT
};

#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)

template<typename T>
void check(T err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
        exit(1);
    }
}

void RGBtoGrayscaleCUDA(const uchar4* const h_imageRGBA, 
                        unsigned char* const h_imageGray, 
                        size_t numRows, size_t numCols, _mode mode, int elemsPerThread = 8);

#endif