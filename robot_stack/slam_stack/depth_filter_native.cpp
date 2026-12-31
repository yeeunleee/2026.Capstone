#include <cmath>
#include <cstdint>
extern "C" int depth_support_mask(const float* z, uint8_t* keep,int h,int w,int minimum,int radius) {
 if(!z||!keep||h<=0||w<=0||minimum<1||radius<0||radius>8)return -1;
 for(int y=0;y<h;++y)for(int x=0;x<w;++x){
  const int i=y*w+x;const float center=z[i];keep[i]=0;
  if(!std::isfinite(center)||center<=0)continue;
  int count=1;const float tolerance=.015f+.01f*center;
  for(int dy=-radius;dy<=radius && count<minimum;++dy){
   const int yy=y+dy;if(yy<0||yy>=h)continue;
   for(int dx=-radius;dx<=radius && count<minimum;++dx){
    const int xx=x+dx;if(xx<0||xx>=w||(dx==0&&dy==0))continue;
    const float other=z[yy*w+xx];
    if(std::isfinite(other)&&other>0&&std::abs(center-other)<=tolerance)++count;
   }
  }
  keep[i]=count>=minimum;
 }
 return 0;
}
