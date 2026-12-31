// Position-only Smac 2D planning with the same diagnostics as PositionGoalPlanner (lattice).
// Smac 2D ignores the goal heading and smooths its path; initial in-place alignment is left to
// the RotationShim controller, so the lattice wrapper's heading search is not needed here.
#include "nav2_smac_planner/smac_planner_2d.hpp"
#include "nav2_costmap_2d/footprint_collision_checker.hpp"
#include "pluginlib/class_list_macros.hpp"
#include "tf2/utils.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <sstream>
#include "std_msgs/msg/string.hpp"

namespace navigation_rpp_debug {
class PositionGoalPlanner2D : public nav2_smac_planner::SmacPlanner2D {
public:
  void configure(const rclcpp_lifecycle::LifecycleNode::WeakPtr & node,std::string name,std::shared_ptr<tf2_ros::Buffer> tf,std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap) override {
    nav2_smac_planner::SmacPlanner2D::configure(node,name,tf,costmap);
    costmap_ros_=costmap;
    diagnostic_=node.lock()->create_publisher<std_msgs::msg::String>("plan_diagnostic",10);diagnostic_->on_activate();
  }
  nav_msgs::msg::Path createPlan(const geometry_msgs::msg::PoseStamped & start,
      const geometry_msgs::msg::PoseStamped & goal,std::function<bool()> cancel) override {
    const auto began=std::chrono::steady_clock::now();
    const double dx=goal.pose.position.x-start.pose.position.x,dy=goal.pose.position.y-start.pose.position.y;
    const double distance=std::hypot(dx,dy),syaw=tf2::getYaw(start.pose.orientation);
    const double start_cost=footprintCost(start.pose.position.x,start.pose.position.y,syaw);
    if(start_cost>=254){report(start,goal,nullptr,began,0);throw nav2_core::StartOccupied("Start footprint overlaps an obstacle");}
    if(distance<=0.10) {  // already within the goal tolerance: hold position, no yaw change
      nav_msgs::msg::Path path;path.header=start.header;path.poses={start,start};
      report(start,goal,&path,began,0);return path;
    }
    nav_msgs::msg::Path path;
    try {path=nav2_smac_planner::SmacPlanner2D::createPlan(start,goal,cancel);}
    catch(const nav2_core::PlannerCancelled &){throw;}
    catch(const nav2_core::PlannerException &){report(start,goal,nullptr,began,0);throw;}
    if(!path.poses.empty())path.poses.front().pose.orientation=start.pose.orientation;
    int overlaps=0;
    for(const auto & p:path.poses)
      if(footprintCost(p.pose.position.x,p.pose.position.y,tf2::getYaw(p.pose.orientation))>=254)++overlaps;
    report(start,goal,&path,began,overlaps);
    return path;
  }
private:
  std::shared_ptr<nav2_costmap_2d::Costmap2DROS> costmap_ros_;
  rclcpp_lifecycle::LifecyclePublisher<std_msgs::msg::String>::SharedPtr diagnostic_;
  double footprintCost(double x,double y,double yaw) {
    std::unique_lock<nav2_costmap_2d::Costmap2D::mutex_t> lock(*_costmap->getMutex());
    nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> check(_costmap);
    return check.footprintCostAtPose(x,y,yaw,costmap_ros_->getRobotFootprint());
  }
  void report(const geometry_msgs::msg::PoseStamped & start,const geometry_msgs::msg::PoseStamped & goal,
      const nav_msgs::msg::Path * path,const std::chrono::steady_clock::time_point & began,int overlaps) {
    double goal_cost=255,minx=1e9,maxx=-1e9,miny=1e9,maxy=-1e9,align=0,length=0;
    const double start_cost=footprintCost(start.pose.position.x,start.pose.position.y,tf2::getYaw(start.pose.orientation));
    for(int i=0;i<16;++i)goal_cost=std::min(goal_cost,footprintCost(goal.pose.position.x,goal.pose.position.y,i*M_PI/8));
    for(const auto & p:costmap_ros_->getRobotFootprint()){minx=std::min(minx,p.x);maxx=std::max(maxx,p.x);miny=std::min(miny,p.y);maxy=std::max(maxy,p.y);}
    if(path&&path->poses.size()>1) {
      const auto & a=path->poses[0].pose.position;
      for(size_t i=1;i<path->poses.size();++i) {
        const auto & p=path->poses[i].pose.position,&q=path->poses[i-1].pose.position;
        length+=std::hypot(p.x-q.x,p.y-q.y);
        if(align==0&&std::hypot(p.x-a.x,p.y-a.y)>.05)align=std::atan2(p.y-a.y,p.x-a.x)-tf2::getYaw(start.pose.orientation);
      }
      align=std::atan2(std::sin(align),std::cos(align));
    }
    const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-began).count();
    const std::string reason=path?"ready":start_cost>=254?"start_footprint_blocked":goal_cost>=254?"goal_footprint_blocked":"no_path_in_checked_candidates";
    std::ostringstream out;
    out<<R"({"stamp":)"<<std::setprecision(17)<<_clock->now().seconds()
       <<R"(,"planner":"smac_2d","goal":[)"<<goal.pose.position.x<<","<<goal.pose.position.y
       <<R"(],"reason":")"<<reason<<R"(","start_cost":)"<<start_cost<<R"(,"goal_min_cost":)"<<goal_cost
       <<R"(,"length_m":)"<<maxx-minx<<R"(,"width_m":)"<<maxy-miny<<R"(,"duration_s":)"<<elapsed
       <<R"(,"limit_s":)"<<_max_planning_time<<R"(,"attempts":1,"safe_alignments":1,"blocked_alignments":0)"
       <<R"(,"initial_alignment_rad":)"<<align<<R"(,"path_length_m":)"<<length<<R"(,"footprint_overlap_poses":)"<<overlaps<<"}";
    std_msgs::msg::String msg;msg.data=out.str();diagnostic_->publish(msg);
  }
};
}
PLUGINLIB_EXPORT_CLASS(navigation_rpp_debug::PositionGoalPlanner2D,nav2_core::GlobalPlanner)
