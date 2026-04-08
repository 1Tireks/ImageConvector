#include <iostream>
#include <cstring>
#include <string>

#include <opencv2/core/core.hpp>
#include <opencv2/highgui/highgui.hpp>
#include <opencv2/opencv.hpp>
#include <vector_types.h>

#include "cuda_wrappers.hpp"
#include "image_helpers.hpp"

using namespace cv;
using namespace std;

int main( int argc, char** argv )
{
  cout << "Program started!" << endl;

  if( argc != 2)
  {
    cout <<" Usage: ./grayscale.exe convert_to_grayscale_imagefile" << endl;
    return -1;
  }

  cout << "Loading image: " << argv[1] << endl;

  Mat image, imageGray;
  uchar4 *imageArray;
  unsigned char *imageGrayArray;

  // Подготовка указателей на изображения
  cout << "Calling prepareImagePointers..." << endl;
  prepareImagePointers(argv[1], image, &imageArray, imageGray, &imageGrayArray, CV_8UC1);

  if (image.empty()) {
    cout << "ERROR: image is empty!" << endl;
    return -1;
  }

  int numRows = image.rows;
  int numCols = image.cols;

  cout << "Image size: " << numRows << " x " << numCols << " (" 
       << (numRows * numCols / 1000000.0) << " MP)" << endl;
  cout << "================================" << endl;

  cout << "Choose mode: " << endl;
  cout << "1. Simple" << endl;
  cout << "2. Optimized" << endl;
  int choice;
  cin >> choice;

  _mode modes;
    int elemsPerThread = 4;  

  if (choice == 1) {
    modes = _mode::Simple;
  } else if (choice == 2) {
    modes = _mode::Optimized;
    
    cout << "Choose elemsPerThread (how many pixels per thread): " << endl;
    cout << "1. 1 pixel" << endl;
    cout << "2. 2 pixels" << endl;
    cout << "3. 4 pixels (recommended)" << endl;
    cout << "4. 8 pixels" << endl;
    cout << "5. 16 pixels" << endl;
    
    int elemChoice;
    cin >> elemChoice;
    
    switch(elemChoice) {
        case 1: elemsPerThread = 1; break;
        case 2: elemsPerThread = 2; break;
        case 3: elemsPerThread = 4; break;
        case 4: elemsPerThread = 8; break;
        case 5: elemsPerThread = 16; break;
        default: 
            cout << "Invalid choice, using default 4" << endl;
            elemsPerThread = 4;
    }
    
    cout << "Using elemsPerThread = " << elemsPerThread << endl;
  } else {
    cerr << "Error: wrong mode selected" << endl;
    return -1;
  }

  // Запуск ядра
  cout << "Calling RGBtoGrayscaleCUDA..." << endl;
  RGBtoGrayscaleCUDA(imageArray, imageGrayArray, numRows, numCols, modes, elemsPerThread);
  cout << "RGBtoGrayscaleCUDA completed!" << endl;

  // Проверка результата
  if (imageGray.empty()) {
    cout << "ERROR: imageGray is empty!" << endl;
    return -1;
  }

  cout << "imageGray size: " << imageGray.cols << " x " << imageGray.rows << endl;

  // Запись результата
  cout << "Saving image..." << endl;
  std::string filename = argv[1];
  size_t dotPos = filename.find_last_of('.');
  std::string nameWithoutExt = filename.substr(0, dotPos);
  std::string outputName = nameWithoutExt + "_gray.jpg";
  bool success = imwrite(outputName, imageGray);
  
  if (success) {
    cout << "Result saved to " << outputName << endl;
  } else {
    cout << "ERROR: Failed to save image!" << endl;
  }

  cout << "Program finished!" << endl;
  return 0;
}