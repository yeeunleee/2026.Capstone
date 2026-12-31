#include "navigation_rpp_debug/collision_checker.hpp"
#include "nav2_util/line_iterator.hpp"
#include <sstream>
#include <iomanip>
#include <set>
#include <vector>

namespace navigation_rpp_debug {
void CollisionChecker::publishCollision(double x,double y,double theta,double cost) {
  const auto now=clock_->now();
  if(last_event_.nanoseconds()!=0 && (now-last_event_).seconds()<0.1)return;
  last_event_=now;
  const auto footprint=costmap_ros_->getRobotFootprint();
  std::vector<std::pair<double,double>> polygon;
  const double c=std::cos(theta),s=std::sin(theta);
  for(const auto & p:footprint)polygon.emplace_back(x+c*p.x-s*p.y,y+s*p.x+c*p.y);
  std::set<unsigned int> cells;
  for(size_t i=0;i<polygon.size();++i) {
    unsigned int ax,ay,bx,by;
    const auto & a=polygon[i];const auto & b=polygon[(i+1)%polygon.size()];
    if(!costmap_->worldToMap(a.first,a.second,ax,ay)||!costmap_->worldToMap(b.first,b.second,bx,by))continue;
    for(nav2_util::LineIterator it(ax,ay,bx,by);it.isValid();it.advance()) {
      const auto gx=it.getX(),gy=it.getY();
      if(gx>=0&&gy>=0&&static_cast<unsigned>(gx)<costmap_->getSizeInCellsX()&&static_cast<unsigned>(gy)<costmap_->getSizeInCellsY()
          &&costmap_->getCost(gx,gy)>=nav2_costmap_2d::LETHAL_OBSTACLE)
        cells.insert(static_cast<unsigned>(gy)*costmap_->getSizeInCellsX()+static_cast<unsigned>(gx));
    }
  }
  std::ostringstream out;out<<std::setprecision(17);
  out<<"{\"event_id\":\""<<event_stamp_.nanoseconds()<<"\",\"stamp\":"<<event_stamp_.seconds()
     <<",\"frame\":\""<<costmap_ros_->getGlobalFrameID()<<"\",\"source\":\"rpp_footprint_collision\""
     <<",\"resolution\":"<<costmap_->getResolution()<<",\"cost\":"<<cost<<",\"pose\":["<<x<<","<<y<<","<<theta<<"],\"footprint\":[";
  for(size_t i=0;i<polygon.size();++i){if(i)out<<",";out<<"["<<polygon[i].first<<","<<polygon[i].second<<"]";}
  out<<"],\"cells\":[";
  bool first=true;
  for(auto index:cells) {
    if(!first){out<<",";}
    first=false;
    unsigned gx=index%costmap_->getSizeInCellsX(),gy=index/costmap_->getSizeInCellsX();
    double wx,wy;costmap_->mapToWorld(gx,gy,wx,wy);
    out<<"["<<wx<<","<<wy<<","<<static_cast<unsigned>(costmap_->getCost(gx,gy))<<"]";
  }
  out<<"]}";
  std_msgs::msg::String msg;msg.data=out.str();event_pub_->publish(msg);
}
}
