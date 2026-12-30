"""Straight cruise at 30 m/s: measures attitude oscillation and altitude hold."""
import math, sys, numpy as np, rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
import sitl_common as C
class S(Node):
    def __init__(self):
        super().__init__('cruise'); self.pc=self.create_publisher(Twist,'/uav0/gazebo/command/twist',10); self.pe=self.create_publisher(Bool,'/uav0/enable',10)
        self.create_subscription(Odometry,'/model/uav0/odometry',self.od,10); self.log=[]; self.v=np.zeros(2); self.lt=None; self.p0=None
    def od(self,m):
        t=m.header.stamp.sec+1e-9*m.header.stamp.nanosec; p=m.pose.pose.position; q=m.pose.pose.orientation
        w,x,y,z=q.w,q.x,q.y,q.z
        R=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
        P=np.array([p.x,p.y,p.z]); b=Bool(); b.data=True; self.pe.publish(b)
        if self.p0 is None: self.p0=P.copy()
        wp=self.p0[:2]+np.array([0.0, 30.0*max(t-5,0)+300]) if t>5 else self.p0[:2]
        dt=(t-self.lt) if self.lt else 0.1
        vw0=R@np.array([m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.linear.z]); v,vz=C.guidance(P,wp,10.0,vw0[:2],vmax=30.0)
        vb=R.T@np.array([v[0],v[1],vz]); c=Twist(); c.linear.x,c.linear.y,c.linear.z=float(vb[0]),float(vb[1]),float(vb[2])
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)); c.angular.z=float(np.clip(-yaw,-0.5,0.5)); self.pc.publish(c)
        vw=R@np.array([m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.linear.z])
        self.log.append((t,p.z,np.hypot(vw[0],vw[1]),math.degrees(math.acos(max(-1,min(1,R[2,2]))))))
        if t>90:
            a=np.array(self.log); m_=a[:,0]>30
            print('RESULT tilt mean %.1f sd %.1f max %.1f | z %.1f..%.1f | v %.1f'%(a[m_,3].mean(),a[m_,3].std(),a[m_,3].max(),a[m_,1].min(),a[m_,1].max(),a[m_,2].mean()), flush=True)
            raise SystemExit
rclpy.init(); n=S()
try: rclpy.spin(n)
except SystemExit: pass
