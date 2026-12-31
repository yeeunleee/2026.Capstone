#include <rtabmap/core/Compression.h>
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char**argv){if(argc!=2)return 2;int count=0;for(const auto& f:std::filesystem::directory_iterator(argv[1])){auto p=f.path();if(p.extension()!=".bin")continue;std::ifstream in(p,std::ios::binary);std::vector<unsigned char> bytes((std::istreambuf_iterator<char>(in)),{});auto mat=rtabmap::uncompressImage(bytes);if(mat.empty()){std::cerr<<"decode failed "<<p<<std::endl;return 3;}if(mat.type()==CV_32FC1)mat.convertTo(mat,CV_16UC1,1000);if(mat.type()!=CV_16UC1)return 4;p.replace_extension(".png");if(!cv::imwrite(p.string(),mat))return 5;count++;}std::cout<<"decoded_depth_frames="<<count<<std::endl;}
