#include <atomic>
#include <cstdint>
#include <chrono>
#include "behaviortree_cpp/bt_factory.h"
#include "behaviortree_cpp/decorator_node.h"
#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"
namespace navigation_input_wait {
class FreshInputs : public BT::DecoratorNode {
public:
 FreshInputs(const std::string &name,const BT::NodeConfiguration &config):BT::DecoratorNode(name,config){
  auto node=config.blackboard->get<rclcpp::Node::SharedPtr>("node");
  callback_group_=node->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive,false);
  rclcpp::SubscriptionOptions options;options.callback_group=callback_group_;
  executor_.add_callback_group(callback_group_,node->get_node_base_interface());
  subscription_=node->create_subscription<std_msgs::msg::Bool>("/navigation/nav_inputs_ready",rclcpp::QoS(1).reliable(),[this](const std_msgs::msg::Bool::SharedPtr m){ready_=m->data;seen_=now();},options);
 }
 static BT::PortsList providedPorts(){return {};}
 BT::NodeStatus tick() override {
  executor_.spin_some();
  if(!ready_ || now()-seen_.load()>600000000LL){haltChild();return BT::NodeStatus::RUNNING;}
  return child_node_->executeTick();
 }
private:
 static int64_t now(){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();}
 rclcpp::CallbackGroup::SharedPtr callback_group_;rclcpp::executors::SingleThreadedExecutor executor_;
 std::atomic<bool> ready_{false};std::atomic<int64_t> seen_{0};rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr subscription_;
};
class TransientTFError : public BT::ConditionNode {
public:
 TransientTFError(const std::string&name,const BT::NodeConfiguration&config):BT::ConditionNode(name,config){}
 static BT::PortsList providedPorts(){return {BT::InputPort<uint16_t>("planner_error",0,"Planner error"),BT::InputPort<uint16_t>("controller_error",0,"Controller error")};}
 BT::NodeStatus tick() override {
  uint16_t planner=0,controller=0;
  try{getInput("planner_error",planner);getInput("controller_error",controller);}catch(const std::exception&){return BT::NodeStatus::FAILURE;}
  return (planner==202 || (planner==0 && controller==102))?BT::NodeStatus::SUCCESS:BT::NodeStatus::FAILURE;
 }
};
}
BT_REGISTER_NODES(factory){factory.registerNodeType<navigation_input_wait::FreshInputs>("FreshNavigationInputs");factory.registerNodeType<navigation_input_wait::TransientTFError>("TransientNavigationTFError");}
