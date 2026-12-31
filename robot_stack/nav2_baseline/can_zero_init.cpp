// Zero-only startup handshake through the installed vendor SDK. No motion input.
#include <chrono>
#include <csignal>
#include <cmath>
#include <iostream>
#include <thread>
#include "ugv_sdk/mobile_robot/scout_robot.hpp"
static volatile std::sig_atomic_t running=1;
int main(int argc,char**argv){
  if(argc!=2)return 2;
  std::signal(SIGINT,[](int){running=0;});std::signal(SIGTERM,[](int){running=0;});
  westonrobot::ScoutRobot robot(ProtocolVersion::AGX_V2,true);
  if(!robot.Connect(argv[1]))return 3;
  // Let the SDK receive current feedback before considering a mode change.
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  auto initial=robot.GetRobotState();
  auto s=initial.system_state;
  if(s.vehicle_state==1 || (s.error_code & ~uint16_t(4)) ||
     std::abs(initial.motion_state.linear_velocity)>.01 || std::abs(initial.motion_state.angular_velocity)>.02){
    std::cerr<<"Chassis not stationary or reports a non-RC fault; no mode change\n";return 4;
  }
  for(int i=0;i<15&&running;i++){robot.SetMotionCommand(0.,0.);std::this_thread::sleep_for(std::chrono::milliseconds(20));}
  if(!running)return 5;
  robot.EnableCommandedMode();
  int healthy=0;double max_v=0.,max_w=0.;
  for(int i=0;i<250&&running;i++){
    robot.SetMotionCommand(0.,0.);
    auto state=robot.GetRobotState();s=state.system_state;
    max_v=std::max(max_v,double(std::abs(state.motion_state.linear_velocity)));
    max_w=std::max(max_w,double(std::abs(state.motion_state.angular_velocity)));
    healthy=(s.control_mode==1&&s.vehicle_state==0&&s.error_code==0)?healthy+1:0;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  for(int i=0;i<15;i++){robot.SetMotionCommand(0.,0.);std::this_thread::sleep_for(std::chrono::milliseconds(20));}
  std::cout<<"{\"control_mode\":"<<int(s.control_mode)<<",\"vehicle_state\":"<<int(s.vehicle_state)
           <<",\"error_code\":"<<s.error_code<<",\"max_feedback_v\":"<<max_v<<",\"max_feedback_w\":"<<max_w
           <<",\"nonzero_commands_sent\":0,\"healthy_samples\":"<<healthy<<"}"<<std::endl;
  return healthy>=25&&max_v<.01&&max_w<.02?0:6;
}
