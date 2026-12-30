"""Stress test of vehicle + guidance: mission-like random cell-to-cell moves every 10 s."""
import math, sys, numpy as np, rclpy
from rclpy.node import Node
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool
import sitl_common as C
MOVES = [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)]
class S(Node):
    def __init__(self, u):
        super().__init__(f'stress{u}'); self.u=u
        self.pc=self.create_publisher(Twist,f'/uav{u}/gazebo/command/twist',10); self.pe=self.create_publisher(Bool,f'/uav{u}/enable',10)
        self.create_subscription(Odometry,f'/model/uav{u}/odometry',self.od,10); self.log=[]; self.v=np.zeros(2); self.lt=None
        self.rng=np.random.default_rng(u); self.k=-1; self.wp=None; self.prev=(0,0)
    def od(self,m):
        t=m.header.stamp.sec+1e-9*m.header.stamp.nanosec; p=m.pose.pose.position; q=m.pose.pose.orientation
        w,x,y,z=q.w,q.x,q.y,q.z
        R=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]])
        P=np.array([p.x,p.y,p.z]); b=Bool(); b.data=True; self.pe.publish(b)
        k=int(t//10)
        if self.wp is None: self.wp=P[:2].copy()
        if k!=self.k:
            self.k=k
            if t>10:
                mv=MOVES[self.rng.integers(9)] if self.rng.random()<0.6 else (-self.prev[0],-self.prev[1])   # frequent reversals
                self.prev=mv; self.wp=self.wp+250*np.array(mv)
        dt=(t-self.lt) if self.lt else 0.1
        vw0=R@np.array([m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.linear.z]); v,vz=C.guidance(P,self.wp,(k+1)*10-t,vw0[:2])
        vb=R.T@np.array([v[0],v[1],vz]); c=Twist(); c.linear.x,c.linear.y,c.linear.z=float(vb[0]),float(vb[1]),float(vb[2])
        yaw=math.atan2(2*(w*z+x*y),1-2*(y*y+z*z)); c.angular.z=float(np.clip(-yaw,-0.5,0.5)); self.pc.publish(c)
        vw=R@np.array([m.twist.twist.linear.x,m.twist.twist.linear.y,m.twist.twist.linear.z])
        tilt=math.degrees(math.acos(max(-1,min(1,R[2,2]))))
        err=np.hypot(*(P[:2]-self.wp))
        self.log.append((t,p.x,p.y,p.z,np.hypot(vw[0],vw[1]),tilt,err))
        if t>600: np.save(f'{C.OUTDIR}/stress{self.u}.npy',np.array(self.log)); raise SystemExit
rclpy.init(); n=S(int(sys.argv[1]) if len(sys.argv)>1 else 0)
try: rclpy.spin(n)
except SystemExit: pass
