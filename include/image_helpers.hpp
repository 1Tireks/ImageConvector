#ifndef IMAGE_HELPERS_HPP
#define IMAGE_HELPERS_HPP

#include <iostream>
#include <opencv2/opencv.hpp>

template <class T1, class T2>
void prepareImagePointers(const char * const inputImageFileName,
                          cv::Mat& inputImage, 
                          T1** inputImageArray, 
                          cv::Mat& outputImage,
                          T2** outputImageArray, 
                          const int outputImageType)
{
  using namespace std;
  using namespace cv;

  inputImage = imread(inputImageFileName, IMREAD_COLOR);

  if (inputImage.empty()) {
    cerr << "Couldn't open input file." << endl;
    exit(1);
  }

  outputImage.create(inputImage.rows, inputImage.cols, outputImageType);

  cvtColor(inputImage, inputImage, cv::COLOR_BGR2BGRA);

  *inputImageArray = (T1*)inputImage.ptr<char>(0);
  *outputImageArray = (T2*)outputImage.ptr<char>(0);

}

#endif