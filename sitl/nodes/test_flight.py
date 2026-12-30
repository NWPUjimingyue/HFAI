import math, time, sys, numpy as np, rclpy
from rclpy.node import Node
from rclpy.parameter import Parameter
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
class T(Node):
    def __init__(self):
        super().__init__('tf', parameter_overrides=[Parameter('use_sim_time', value=True)])
        self.pc=self.create_publisher(Twist,'/uav0/gazebo/command/twist',10); self.pe=self.create_publisher(Bool,'/uav0/enable',10)
        self.create_subscription(Odometry,'/model/uav0/odometry',self.od,10); self.p=None; self.v=None; self.log=[]
        self.create_timer(0.05,self.tick); self.t0=None
    def od(self,m):
        p=m.pose.pose.position; v=m.twist.twist.linear; q=m.pose.pose.orientation
        self.p=(p.x,p.y,p.z); self.v=(v.x,v.y,v.z); self.q=(q.w,q.x,q.y,q.z)
    def tick(self):
        t=self.get_clock().now().nanoseconds*1e-9
        if self.p is None: return
        if self.t0 is None: self.t0=t
        tt=t-self.t0
        b=Bool(); b.data=True; self.pe.publish(b)
        c=Twist(); z=self.p[2]
        w,x,y,zq=self.q; yaw=math.atan2(2*(w*zq+x*y),1-2*(y*y+zq*zq)); c.angular.z=float(np.clip(-yaw,-0.5,0.5))
        R=np.array([[1-2*(y*y+zq*zq),2*(x*y-w*zq),2*(x*zq+w*y)],[2*(x*y+w*zq),1-2*(x*x+zq*zq),2*(y*zq-w*x)],[2*(x*zq-w*y),2*(y*zq+w*x),1-2*(x*x+y*y)]])
        vw=np.array([min(30.0,(tt-20)*3) if tt>20 else 0.0, 0.0, float(np.clip(1.2*(100-z),-4,4))]); vb=R.T@vw
        c.linear.x,c.linear.y,c.linear.z=float(vb[0]),float(vb[1]),float(vb[2])
        self.pc.publish(c)
        self.log.append((tt,)+self.p+self.v)
        if tt>70:
            np.save(__import__('os').path.join(__import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__))), 'logs', 'test_flight.npy'),np.array(self.log)); raise SystemExit
rclpy.init(); n=T()
try: rclpy.spin(n)
except SystemExit: pass
