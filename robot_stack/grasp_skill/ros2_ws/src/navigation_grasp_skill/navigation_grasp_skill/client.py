"""JSON-goal client; Ctrl-C requests action cancellation and waits for its result."""
import argparse,json,time
import rclpy
from rclpy.action import ActionClient
from rclpy.utilities import remove_ros_args
from rclpy.signals import SignalHandlerOptions
from navigation_skill_interfaces.action import Grasp

def main(args=None):
    parser=argparse.ArgumentParser();parser.add_argument('request');parser.add_argument('--cancel-after',type=float)
    cli=parser.parse_args(remove_ros_args(args=args)[1:]);rclpy.init(args=args,signal_handler_options=SignalHandlerOptions.NO)
    node=rclpy.create_node('grasp_skill_client');client=ActionClient(node,Grasp,'/skills/grasp')
    if not client.wait_for_server(timeout_sec=10):raise RuntimeError('/skills/grasp server unavailable')
    goal=Grasp.Goal()
    with open(cli.request) as stream:request=json.load(stream)
    for k,v in request.items():setattr(goal,k,v)
    pending=client.send_goal_async(goal,feedback_callback=lambda m:print(json.dumps({'phase':m.feedback.phase,'message':m.feedback.message,'elapsed_s':round(m.feedback.elapsed_s,2)},ensure_ascii=False),flush=True))
    rclpy.spin_until_future_complete(node,pending);handle=pending.result()
    if not handle.accepted:
        print(json.dumps({'accepted':False}));node.destroy_node();rclpy.shutdown();return 2
    result=handle.get_result_async();started=time.monotonic();cancelled=False
    while not result.done():
        try:
            rclpy.spin_once(node,timeout_sec=.1)
            if cli.cancel_after is not None and time.monotonic()-started>=cli.cancel_after and not cancelled:
                handle.cancel_goal_async();cancelled=True
        except KeyboardInterrupt:
            if not cancelled:handle.cancel_goal_async();cancelled=True
    response=result.result();print(json.dumps({'status':response.status,'result':json.loads(response.result.report_json)},ensure_ascii=False,indent=2))
    node.destroy_node();rclpy.shutdown();return 0 if response.result.success else 2
