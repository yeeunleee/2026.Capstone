// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <cmath>
#include <mutex>
#include <vector>

#include "angles/angles.h"
#include "nav2_behaviors/plugins/drive_on_heading.hpp"
#include "nav2_behaviors/plugins/spin.hpp"
#include "geometry_msgs/msg/polygon_stamped.hpp"
#include "nav2_costmap_2d/cost_values.hpp"
#include "nav2_msgs/msg/costmap.hpp"
#include "pluginlib/class_list_macros.hpp"

namespace navigation_rpp_debug
{
namespace
{
using Region = geometry_msgs::msg::PolygonStamped;
using Grid = nav2_msgs::msg::Costmap;
using Pose = geometry_msgs::msg::Pose2D;
using nav2_costmap_2d::FREE_SPACE;
using nav2_costmap_2d::LETHAL_OBSTACLE;

constexpr double kMaxStep = 0.180001;
constexpr double kMaxSpeed = 0.080001;
constexpr double kMaxTurn = 0.174534;  // Ten degrees, including float32 rounding.
constexpr double kFineTurnSpeed = 0.12;
constexpr double kTurnSample = 0.0174533;  // One degree.
constexpr double kTurnOverrun = 0.015;
constexpr double kRegionAge = 0.4;
constexpr size_t kRegionVertices = 32;

bool contains(const std::vector<geometry_msgs::msg::Point32> & points, double x, double y)
{
  for (size_t i = 0; i < points.size(); ++i) {
    const auto & a = points[i];
    const auto & b = points[(i + 1) % points.size()];
    if ((static_cast<double>(b.x) - a.x) * (y - a.y) <
      (static_cast<double>(b.y) - a.y) * (x - a.x))
    {
      return false;
    }
  }
  return true;
}

bool validRegion(const std::vector<geometry_msgs::msg::Point32> & points)
{
  if (points.size() != kRegionVertices) {
    return false;
  }
  for (size_t i = 0; i < points.size(); ++i) {
    const auto & a = points[i];
    const auto & b = points[(i + 1) % points.size()];
    const auto & c = points[(i + 2) % points.size()];
    const auto dx = static_cast<double>(b.x) - a.x, dy = static_cast<double>(b.y) - a.y;
    if (!std::isfinite(a.x) || !std::isfinite(a.y) ||
      !(dx * (static_cast<double>(c.y) - b.y) > dy * (static_cast<double>(c.x) - b.x)))
    {
      return false;
    }
  }
  return true;
}
}  // namespace

class FineApproachClearance
{
public:
  FineApproachClearance(
    const rclcpp_lifecycle::LifecycleNode::WeakPtr & parent, tf2_ros::Buffer & tf,
    const std::string & local_frame, const std::string & robot_base_frame, double transform_tolerance)
  : local_frame_(local_frame), clock_(parent.lock()->get_clock()), logger_(parent.lock()->get_logger())
  {
    auto node = parent.lock();
    const auto costmap_topic = node->get_parameter("local_costmap_topic").as_string();
    const auto footprint_topic = node->get_parameter("local_footprint_topic").as_string();
    footprint_sub_ = std::make_unique<nav2_costmap_2d::FootprintSubscriber>(
      parent, footprint_topic, tf, robot_base_frame, transform_tolerance);
    grid_sub_ = node->create_subscription<Grid>(
      costmap_topic, rclcpp::QoS(1).transient_local(),
      [this](Grid::ConstSharedPtr message) {
        std::lock_guard<std::mutex> lock(input_mutex_);
        grid_ = message;
      });
    region_sub_ = node->create_subscription<Region>(
      "/navigation/fine_collision_region", rclcpp::QoS(1),
      [this](Region::ConstSharedPtr message) {
        std::lock_guard<std::mutex> lock(input_mutex_);
        region_ = message;
      });
  }

  bool clearInTargetRegion(const Pose & pose, double forward, double turn = 0.0)
  {
    Grid::ConstSharedPtr grid;
    Region::ConstSharedPtr region;
    {
      std::lock_guard<std::mutex> lock(input_mutex_);
      grid = grid_;
      region = region_;
    }
    if (!region || region->header.frame_id != local_frame_ ||
      !fresh(region->header, kRegionAge) || !validRegion(region->polygon.points) ||
      !grid || grid->header.frame_id != local_frame_ || !fresh(grid->header, 0.6))
    {
      return false;
    }
    std_msgs::msg::Header footprint_header;
    std::vector<geometry_msgs::msg::Point> footprint;
    if (!footprint_sub_->getFootprintInRobotFrame(footprint, footprint_header) ||
      !fresh(footprint_header, 0.6) || footprint.size() < 3)
    {
      return false;
    }
    const auto & meta = grid->metadata;
    const auto size = static_cast<size_t>(meta.size_x) * meta.size_y;
    if (size == 0 || size > 1000000 || size != grid->data.size() ||
      !(meta.resolution > 0.0) || std::abs(tf2::getYaw(meta.origin.orientation)) > 1e-6)
    {
      return false;
    }

    // Filter only this action's copy. The local costmap keeps the original obstacle observations.
    nav2_costmap_2d::Costmap2D map(
      meta.size_x, meta.size_y, meta.resolution, meta.origin.position.x, meta.origin.position.y);
    auto * costs = map.getCharMap();
    std::copy(grid->data.begin(), grid->data.end(), costs);
    size_t cleared = 0;
    for (size_t i = 0; i < size; ++i) {
      if (costs[i] != LETHAL_OBSTACLE) {
        continue;
      }
      double x, y;
      map.mapToWorld(i % meta.size_x, i / meta.size_x, x, y);
      if (contains(region->polygon.points, x, y)) {
        costs[i] = FREE_SPACE;
        ++cleared;
      }
    }
    if (cleared == 0) {
      return false;
    }

    nav2_costmap_2d::FootprintCollisionChecker<nav2_costmap_2d::Costmap2D *> checker(&map);
    const auto samples = std::max(
      1, static_cast<int>(std::ceil(std::max(forward / .01, std::abs(turn) / kTurnSample))));
    const double dx = std::cos(pose.theta) * forward, dy = std::sin(pose.theta) * forward;
    for (int i = 0; i <= samples; ++i) {
      const double fraction = static_cast<double>(i) / samples;
      if (checker.footprintCostAtPose(
          pose.x + dx * fraction, pose.y + dy * fraction, pose.theta + turn * fraction,
          footprint) >= LETHAL_OBSTACLE)
      {
        return false;
      }
    }
    RCLCPP_INFO_THROTTLE(
      logger_, *clock_, 1000, "Fine approach: ignored %zu obstacle cells around the target", cleared);
    return true;
  }

private:
  bool fresh(const std_msgs::msg::Header & header, double limit) const
  {
    const auto age = (clock_->now() - rclcpp::Time(header.stamp, clock_->get_clock_type())).seconds();
    return 0.0 <= age && age <= limit;
  }

  std::string local_frame_;
  rclcpp::Clock::SharedPtr clock_;
  rclcpp::Logger logger_;
  std::mutex input_mutex_;
  Grid::ConstSharedPtr grid_;
  Region::ConstSharedPtr region_;
  std::unique_ptr<nav2_costmap_2d::FootprintSubscriber> footprint_sub_;
  rclcpp::Subscription<Grid>::SharedPtr grid_sub_;
  rclcpp::Subscription<Region>::SharedPtr region_sub_;
};

template<typename Behavior>
class FineApproachBehavior : public Behavior
{
public:
  void onConfigure() override
  {
    Behavior::onConfigure();
    clearance_ = std::make_unique<FineApproachClearance>(
      this->node_, *this->tf_, this->local_frame_,
      this->robot_base_frame_, this->transform_tolerance_);
  }

  void onCleanup() override
  {
    clearance_.reset();
    Behavior::onCleanup();
  }

protected:
  bool currentPose(Pose & pose)
  {
    geometry_msgs::msg::PoseStamped current;
    if (!nav2_util::getCurrentPose(
        current, *this->tf_, this->local_frame_, this->robot_base_frame_, this->transform_tolerance_))
    {
      return false;
    }
    pose.x = current.pose.position.x;
    pose.y = current.pose.position.y;
    pose.theta = tf2::getYaw(current.pose.orientation);
    return true;
  }

  std::unique_ptr<FineApproachClearance> clearance_;
};

using nav2_behaviors::ResultStatus;
using nav2_behaviors::Status;

class FineDriveOnHeading : public FineApproachBehavior<nav2_behaviors::DriveOnHeading<>>
{
  using Action = nav2_msgs::action::DriveOnHeading;
  using Base = nav2_behaviors::DriveOnHeading<>;

public:
  ResultStatus onRun(const std::shared_ptr<const Action::Goal> goal) override
  {
    if (!(0.0 < goal->target.x && goal->target.x <= kMaxStep &&
      0.0 < goal->speed && goal->speed <= kMaxSpeed))
    {
      return {Status::FAILED, Action::Result::INVALID_INPUT};
    }
    return Base::onRun(goal);
  }

  ResultStatus onCycleUpdate() override
  {
    if (command_time_allowance_.seconds() > 0.0 && clock_->now() > end_time_) {
      stopRobot();
      return {Status::FAILED, Action::Result::TIMEOUT};
    }
    Pose pose;
    if (!currentPose(pose)) {
      stopRobot();
      return {Status::FAILED, Action::Result::TF_ERROR};
    }
    const double distance = std::hypot(
      initial_pose_.pose.position.x - pose.x, initial_pose_.pose.position.y - pose.y);
    feedback_->distance_traveled = distance;
    action_server_->publish_feedback(feedback_);
    const double remaining = command_x_ - distance;
    if (remaining <= 0.0) {
      stopRobot();
      return {Status::SUCCEEDED, Action::Result::NONE};
    }

    auto command = std::make_unique<geometry_msgs::msg::TwistStamped>();
    command->twist.linear.x = command_speed_;
    Pose simulated = pose;
    if (!Base::isCollisionFree(distance, command->twist, simulated) &&
      !clearance_->clearInTargetRegion(pose, remaining))
    {
      stopRobot();
      RCLCPP_WARN(logger_, "Collision Ahead - Exiting FineDriveOnHeading");
      return {Status::FAILED, Action::Result::COLLISION_AHEAD};
    }
    vel_pub_->publish(std::move(command));
    return {Status::RUNNING, Action::Result::NONE};
  }
};

class FineSpin : public FineApproachBehavior<nav2_behaviors::Spin>
{
  using Action = nav2_msgs::action::Spin;
  using Base = nav2_behaviors::Spin;

public:
  ResultStatus onRun(const std::shared_ptr<const Action::Goal> goal) override
  {
    const auto angle = std::abs(goal->target_yaw);
    if (!(angle > 0.0 && angle <= kMaxTurn)) {
      return {Status::FAILED, Action::Result::UNKNOWN};
    }
    return Base::onRun(goal);
  }

  ResultStatus onCycleUpdate() override
  {
    if (command_time_allowance_.seconds() > 0.0 && clock_->now() > end_time_) {
      stopRobot();
      return {Status::FAILED, Action::Result::TIMEOUT};
    }
    Pose pose;
    if (!currentPose(pose)) {
      stopRobot();
      return {Status::FAILED, Action::Result::TF_ERROR};
    }
    relative_yaw_ += angles::shortest_angular_distance(prev_yaw_, pose.theta);
    prev_yaw_ = pose.theta;
    feedback_->angular_distance_traveled = relative_yaw_;
    action_server_->publish_feedback(feedback_);
    const double direction = std::copysign(1.0, cmd_yaw_);
    const double remaining = direction * (cmd_yaw_ - relative_yaw_);
    if (remaining <= 0.0) {
      stopRobot();
      return {Status::SUCCEEDED, Action::Result::NONE};
    }

    auto command = std::make_unique<geometry_msgs::msg::TwistStamped>();
    command->twist.angular.z = direction * kFineTurnSpeed;
    Pose simulated = pose;
    if (!Base::isCollisionFree(relative_yaw_, command->twist, simulated) &&
      (remaining > kMaxTurn ||
      !clearance_->clearInTargetRegion(pose, 0.0, direction * (remaining + kTurnOverrun))))
    {
      stopRobot();
      RCLCPP_WARN(logger_, "Collision Ahead - Exiting FineSpin");
      return {Status::FAILED, Action::Result::COLLISION_AHEAD};
    }
    vel_pub_->publish(std::move(command));
    return {Status::RUNNING, Action::Result::NONE};
  }
};
}  // namespace navigation_rpp_debug

PLUGINLIB_EXPORT_CLASS(navigation_rpp_debug::FineDriveOnHeading, nav2_core::Behavior)
PLUGINLIB_EXPORT_CLASS(navigation_rpp_debug::FineSpin, nav2_core::Behavior)
