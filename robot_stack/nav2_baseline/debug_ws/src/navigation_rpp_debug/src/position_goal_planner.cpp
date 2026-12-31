#include "nav2_smac_planner/smac_planner_lattice.hpp"
#include "nav2_costmap_2d/footprint_collision_checker.hpp"
#include "nav2_util/geometry_utils.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <iomanip>
#include "std_msgs/msg/string.hpp"

namespace navigation_rpp_debug {
class PositionGoalPlanner : public nav2_smac_planner::SmacPlannerLattice {
public:
  void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr & node,std::string name,std::shared_ptr<tf2_ros::Buffer> tf,std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override {
    nav2_smac_planner::SmacPlannerLattice::configure(node,name,tf,costmap);
    diagnostic_=node.lock()->create_publisher<std_msgs::msg::String>("plan_diagnostic",10);diagnostic_->on_activate();
  }
  nav_msgs::msg::Path createPlan(const geometry_msgs::msg::PoseStamped & start,
      const geometry_msgs::msg::PoseStamped & goal,std::function<bool()> cancel) override {
    const auto began=std::chrono::steady_clock::now();
    int attempts=0,safe_alignments=0,blocked_alignments=0;
    const double dx=goal.pose.position.x-start.pose.position.x;
    const double dy=goal.pose.position.y-start.pose.position.y;
    const double distance=std::hypot(dx,dy),syaw=tf2::getYaw(start.pose.orientation);
    if(distance<=0.10) {
      std::unique_lock<std::mutex> guard(_mutex);
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*_costmap->getMutex());
      nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> check(_costmap);
      if(check.footprintCostAtPose(start.pose.position.x,start.pose.position.y,syaw,_costmap_ros->getRobotFootprint())<254) {
        nav_msgs::msg::Path path;path.header=start.header;path.poses={start,start};lock.unlock();guard.unlock();report(start,goal,&path,began,attempts,safe_alignments,blocked_alignments);return path;
      }
    }
    // A short, genuinely straight final approach needs no heading search.
    const double forward=dx*std::cos(syaw)+dy*std::sin(syaw);
    const double lateral=-dx*std::sin(syaw)+dy*std::cos(syaw);
    if(distance<=0.35 && forward>=0 && std::abs(lateral)<=0.005) {
      std::unique_lock<std::mutex> guard(_mutex);
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*_costmap->getMutex());
      nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> check(_costmap);
      nav_msgs::msg::Path path;path.header=start.header;
      const int count=std::max(1,static_cast<int>(std::ceil(forward/0.01)));
      bool safe=true;
      for(int i=0;i<=count;++i) {
        auto p=start;const double d=forward*i/count;
        p.pose.position.x+=d*std::cos(syaw);p.pose.position.y+=d*std::sin(syaw);
        unsigned int mx,my;
        if(!_costmap->worldToMap(p.pose.position.x,p.pose.position.y,mx,my)||
           _costmap->getCost(mx,my)>=254||
           check.footprintCostAtPose(p.pose.position.x,p.pose.position.y,syaw,_costmap_ros->getRobotFootprint())>=254) {
          safe=false;break;
        }
        path.poses.push_back(p);
      }
      if(safe){lock.unlock();guard.unlock();report(start,goal,&path,began,attempts,safe_alignments,blocked_alignments);return path;}
    }
    const double desired=std::atan2(dy,dx);
    std::vector<double> goal_headings{desired,desired+M_PI,desired+M_PI/2,desired-M_PI/2};
    auto headings=_metadata.heading_angles;
    auto diff=[](double a,double b){return std::abs(std::atan2(std::sin(a-b),std::cos(a-b)));};
    std::sort(headings.begin(),headings.end(),[&](double a,double b){return diff(a,desired)<diff(b,desired);});
    goal_headings.insert(goal_headings.end(),headings.begin(),headings.end());
    nav_msgs::msg::Path best;
    double best_score=std::numeric_limits<double>::infinity();
    // Try actual heading first, then a collision-checked initial pivot if needed.
    std::vector<double> starts{syaw,desired};
    starts.insert(starts.end(),headings.begin(),headings.end());
    for(size_t si=0;si<starts.size();++si) {
      const double delta=std::atan2(std::sin(starts[si]-syaw),std::cos(starts[si]-syaw));
      nav_msgs::msg::Path prefix;prefix.header=start.header;
      if(si>0) {
        if(std::abs(delta)<0.02)continue;
        std::unique_lock<std::mutex> guard(_mutex);
        std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*_costmap->getMutex());
        nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> check(_costmap);
        bool safe=true;const int count=std::max(1,static_cast<int>(std::ceil(std::abs(delta)/0.01745329252)));
        for(int i=0;i<=count;++i) {
          const double angle=syaw+delta*i/count;
          if(check.footprintCostAtPose(start.pose.position.x,start.pose.position.y,angle,_costmap_ros->getRobotFootprint())>=254){safe=false;break;}
          auto p=start;p.pose.orientation=nav2_util::geometry_utils::orientationAroundZAxis(angle);prefix.poses.push_back(p);
        }
        if(!safe){++blocked_alignments;continue;}
      }
      if(si==0) {
        std::unique_lock<std::mutex> guard(_mutex);
        std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*_costmap->getMutex());
        nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> check(_costmap);
        if(check.footprintCostAtPose(start.pose.position.x,start.pose.position.y,syaw,_costmap_ros->getRobotFootprint())>=254){++blocked_alignments;continue;}
      }
      ++safe_alignments;
      size_t tried=0;
      for(const double heading:goal_headings) {
        if(++tried>4)break;
        if(cancel())throw nav2_core::PlannerCancelled("Planning canceled");
        if(std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count()>5.0)break;
        auto s=start,g=goal;s.pose.orientation=nav2_util::geometry_utils::orientationAroundZAxis(starts[si]);
        g.pose.orientation=nav2_util::geometry_utils::orientationAroundZAxis(heading);
        try {
          ++attempts;
          auto path=nav2_smac_planner::SmacPlannerLattice::createPlan(s,g,cancel);
          double length=0;
          for(size_t i=1;i<path.poses.size();++i)length+=std::hypot(path.poses[i].pose.position.x-path.poses[i-1].pose.position.x,path.poses[i].pose.position.y-path.poses[i-1].pose.position.y);
          const double score=length+0.08*std::abs(delta);
          if(!path.poses.empty()&&score<best_score) {
            if(!prefix.poses.empty())path.poses.insert(path.poses.begin(),prefix.poses.begin(),prefix.poses.end());
            best=path;best_score=score;
          }
          if(!best.poses.empty()&&best_score<=distance*1.25+0.2){report(start,goal,&best,began,attempts,safe_alignments,blocked_alignments);return best;}
        } catch(const nav2_core::PlannerException &) {if(cancel())throw;}
      }
      if(std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count()>5.0)break;
    }
    if(!best.poses.empty()){report(start,goal,&best,began,attempts,safe_alignments,blocked_alignments);return best;}
    report(start,goal,nullptr,began,attempts,safe_alignments,blocked_alignments);
    throw nav2_core::NoValidPathCouldBeFound("No footprint-safe path or initial alignment exists");
  }  
private:
  rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::String>::SharedPtr diagnostic_;
  void report(const geometry_msgs::msg::PoseStamped & start,const geometry_msgs::msg::PoseStamped & goal,
      const nav_msgs::msg::Path * path,const std::chrono::steady_clock::time_point & began,int attempts,int safe,int blocked) {
    double start_cost=255,goal_cost=255,minx=1e9,maxx=-1e9,miny=1e9,maxy=-1e9,align=0;
    {
      std::unique_lock<std::mutex> guard(_mutex);
      std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*_costmap->getMutex());
      auto footprint=_costmap_ros->getRobotFootprint();
      nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> check(_costmap);
      start_cost=check.footprintCostAtPose(start.pose.position.x,start.pose.position.y,tf2::getYaw(start.pose.orientation),footprint);
      for(double a:_metadata.heading_angles)goal_cost=std::min(goal_cost,check.footprintCostAtPose(goal.pose.position.x,goal.pose.position.y,a,footprint));
      for(const auto & p:footprint){minx=std::min(minx,p.x);maxx=std::max(maxx,p.x);miny=std::min(miny,p.y);maxy=std::max(maxy,p.y);}
    }
    if(path&&!path->poses.empty()) {
      const auto & origin=path->poses.front().pose.position;
      for(const auto & p:path->poses) {
        if(std::hypot(p.pose.position.x-origin.x,p.pose.position.y-origin.y)>.015)break;
        align=tf2::getYaw(p.pose.orientation)-tf2::getYaw(start.pose.orientation);
      }
      align=std::atan2(std::sin(align),std::cos(align));
    }
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    std::string reason=path?"ready":start_cost>=254?"start_footprint_blocked":goal_cost>=254?"goal_footprint_blocked":elapsed>=5.0?"search_limit":"no_path_in_checked_candidates";
    std::ostringstream out;
    out<<R"({"stamp":)"<<std::setprecision(17)<<_clock->now().seconds()
       <<R"(,"goal":[)"<<goal.pose.position.x<<","<<goal.pose.position.y
       <<R"(],"reason":")"<<reason<<R"(","start_cost":)"<<start_cost<<R"(,"goal_min_cost":)"<<goal_cost
       <<R"(,"length_m":)"<<maxx-minx<<R"(,"width_m":)"<<maxy-miny<<R"(,"duration_s":)"<<elapsed
       <<R"(,"limit_s":5.0,"attempts":)"<<attempts<<R"(,"safe_alignments":)"<<safe
       <<R"(,"blocked_alignments":)"<<blocked<<R"(,"initial_alignment_rad":)"<<align<<"}";
    std_msgs::msg::String msg;msg.data=out.str();diagnostic_->publish(msg);
  }
};
}
PLUGINLIB_EXPORT_CLASS(navigation_rpp_debug::PositionGoalPlanner,nav2_core::GlobalPlanner)
