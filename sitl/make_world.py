"""Generate the Gazebo (Harmonic) world for the ship-UAV SITL experiment."""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))

N_UAV = int(sys.argv[1]) if len(sys.argv) > 1 else 3
RTF = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
SHIP = (4500.0, 750.0)
ALT = 100.0
FC, MC = 1.3678e-05, 0.016          # motor constant x1.6 of the X3 model: thrust-to-weight 2.4


def motor(ns, i, d):
    return f"""
      <plugin filename="gz-sim-multicopter-motor-model-system" name="gz::sim::systems::MulticopterMotorModel">
        <robotNamespace>{ns}</robotNamespace><jointName>rotor_{i}_joint</jointName><linkName>rotor_{i}</linkName>
        <turningDirection>{d}</turningDirection><timeConstantUp>0.0125</timeConstantUp><timeConstantDown>0.025</timeConstantDown>
        <maxRotVelocity>1000.0</maxRotVelocity><motorConstant>{FC}</motorConstant><momentConstant>{MC}</momentConstant>
        <commandSubTopic>gazebo/command/motor_speed</commandSubTopic><actuator_number>{i}</actuator_number>
        <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient><rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
        <motorSpeedPubTopic>motor_speed/{i}</motorSpeedPubTopic><rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
        <motorType>velocity</motorType>
      </plugin>"""


def rotor_link(i, x, y):
    return f"""
      <link name="rotor_{i}">
        <pose>{x} {y} 0.023 0 0 0</pose>
        <inertial><mass>0.005</mass><inertia><ixx>9.75e-07</ixx><iyy>4.17041e-05</iyy><izz>4.26041e-05</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <visual name="v"><geometry><cylinder><radius>0.12</radius><length>0.005</length></cylinder></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.15 0.15 0.15 1</diffuse></material></visual>
        <enable_wind>true</enable_wind>
      </link>
      <joint name="rotor_{i}_joint" type="revolute"><child>rotor_{i}</child><parent>base_link</parent>
        <axis><xyz>0 0 1</xyz><limit><lower>-1e16</lower><upper>1e16</upper></limit></axis></joint>"""


def uav(u, x, y):
    ns = f"uav{u}"
    rot = [(0.13, -0.22, "ccw", 1), (-0.13, 0.2, "ccw", 1), (0.13, 0.22, "cw", -1), (-0.13, -0.2, "cw", -1)]
    links = "".join(rotor_link(i, rx, ry) for i, (rx, ry, _, _) in enumerate(rot))
    motors = "".join(motor(ns, i, d) for i, (_, _, d, _) in enumerate(rot))
    rc = "".join(f"<rotor><jointName>rotor_{i}_joint</jointName><forceConstant>{FC}</forceConstant><momentConstant>{MC}</momentConstant><direction>{s}</direction></rotor>"
                 for i, (_, _, _, s) in enumerate(rot))
    return f"""
    <model name="{ns}">
      <pose>{x} {y} {ALT} 0 0 0</pose>
      <link name="base_link">
        <inertial><mass>1.5</mass><inertia><ixx>0.0347563</ixx><iyy>0.07</iyy><izz>0.0977</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>
        <visual name="body"><geometry><box><size>0.47 0.47 0.11</size></box></geometry>
          <material><ambient>0.85 0.85 0.85 1</ambient><diffuse>0.9 0.9 0.9 1</diffuse></material></visual>
        <visual name="gimbal"><pose>0.1 0 -0.1 0 0 0</pose><geometry><sphere><radius>0.06</radius></sphere></geometry>
          <material><ambient>0.1 0.1 0.1 1</ambient><diffuse>0.1 0.1 0.1 1</diffuse></material></visual>
        <collision name="c"><geometry><box><size>0.47 0.47 0.11</size></box></geometry></collision>
        <enable_wind>true</enable_wind>
      </link>{links}{motors}
      <plugin filename="gz-sim-multicopter-control-system" name="gz::sim::systems::MulticopterVelocityControl">
        <robotNamespace>{ns}</robotNamespace><commandSubTopic>gazebo/command/twist</commandSubTopic><enableSubTopic>enable</enableSubTopic>
        <comLinkName>base_link</comLinkName><velocityGain>2.7 2.7 2.7</velocityGain><attitudeGain>2 3 0.15</attitudeGain>
        <angularRateGain>0.4 0.52 0.18</angularRateGain><maximumLinearAcceleration>6 6 6</maximumLinearAcceleration>
        <maximumLinearVelocity>40 40 40</maximumLinearVelocity>
        <rotorConfiguration>{rc}</rotorConfiguration>
      </plugin>
      <plugin filename="gz-sim-odometry-publisher-system" name="gz::sim::systems::OdometryPublisher">
        <dimensions>3</dimensions><odom_publish_frequency>10</odom_publish_frequency>
      </plugin>
    </model>"""


def ship():
    x, y = SHIP
    return f"""
    <model name="ship"><static>true</static><pose>{x} {y} 0 0 0 1.5708</pose>
      <link name="hull">
        <visual name="hull"><pose>0 0 2 0 0 0</pose><geometry><box><size>130 17 8</size></box></geometry>
          <material><ambient>0.35 0.37 0.40 1</ambient><diffuse>0.42 0.44 0.47 1</diffuse></material></visual>
        <visual name="bow"><pose>65 0 2 0 0 0.7854</pose><geometry><box><size>12 12 8</size></box></geometry>
          <material><ambient>0.35 0.37 0.40 1</ambient><diffuse>0.42 0.44 0.47 1</diffuse></material></visual>
        <visual name="deck"><pose>-10 0 9 0 0 0</pose><geometry><box><size>40 13 6</size></box></geometry>
          <material><ambient>0.6 0.62 0.64 1</ambient><diffuse>0.7 0.72 0.74 1</diffuse></material></visual>
        <visual name="bridge"><pose>-5 0 14 0 0 0</pose><geometry><box><size>16 12 5</size></box></geometry>
          <material><ambient>0.6 0.62 0.64 1</ambient><diffuse>0.72 0.74 0.76 1</diffuse></material></visual>
        <visual name="mast"><pose>-5 0 24 0 0 0</pose><geometry><cylinder><radius>0.8</radius><length>16</length></cylinder></geometry>
          <material><ambient>0.5 0.5 0.5 1</ambient><diffuse>0.55 0.55 0.55 1</diffuse></material></visual>
        <visual name="radar"><pose>-5 0 32.5 0 0 0</pose><geometry><box><size>1.2 9 1.2</size></box></geometry>
          <material><ambient>0.2 0.2 0.2 1</ambient><diffuse>0.25 0.25 0.25 1</diffuse></material></visual>
        <visual name="helipad"><pose>-48 0 6.1 0 0 0</pose><geometry><cylinder><radius>7</radius><length>0.2</length></cylinder></geometry>
          <material><ambient>0.25 0.5 0.3 1</ambient><diffuse>0.3 0.55 0.35 1</diffuse></material></visual>
      </link>
    </model>"""


uavs = "".join(uav(u, SHIP[0] - 40 + 20 * u, SHIP[1] - 30 + 3 * u) for u in range(N_UAV))
world = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="maritime">
    <physics name="4ms" type="ignored"><max_step_size>0.004</max_step_size><real_time_factor>{RTF}</real_time_factor></physics>
    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-wind-effects-system" name="gz::sim::systems::WindEffects">
      <force_approximation_scaling_factor>0.10</force_approximation_scaling_factor>
      <horizontal><magnitude><time_for_rise>10</time_for_rise><sin><amplitude_percent>0.15</amplitude_percent><period>60</period></sin>
        <noise type="gaussian"><mean>0</mean><stddev>0.5</stddev></noise></magnitude>
        <direction><time_for_rise>30</time_for_rise><sin><amplitude>8</amplitude><period>40</period></sin>
        <noise type="gaussian"><mean>0</mean><stddev>2</stddev></noise></direction></horizontal>
      <vertical><noise type="gaussian"><mean>0</mean><stddev>0.1</stddev></noise></vertical>
    </plugin>
    <wind><linear_velocity>6 2 0</linear_velocity></wind>
    <gravity>0 0 -9.8</gravity>
    <scene><ambient>0.6 0.65 0.7 1</ambient><background>0.75 0.85 0.95 1</background><grid>false</grid></scene>
    <light type="directional" name="sun"><cast_shadows>true</cast_shadows><pose>0 0 100 0 0 0</pose>
      <diffuse>0.9 0.9 0.85 1</diffuse><specular>0.3 0.3 0.3 1</specular><direction>-0.4 0.3 -0.85</direction></light>
    <model name="sea"><static>true</static><pose>4500 4500 0 0 0 0</pose>
      <link name="l">
        <collision name="c"><geometry><plane><normal>0 0 1</normal><size>12000 12000</size></plane></geometry></collision>
        <visual name="v"><geometry><plane><normal>0 0 1</normal><size>12000 12000</size></plane></geometry>
          <material><ambient>0.05 0.22 0.38 1</ambient><diffuse>0.08 0.3 0.5 1</diffuse><specular>0.4 0.4 0.4 1</specular></material></visual>
      </link></model>{ship()}{uavs}
  </world>
</sdf>"""
open(f"{HERE}/worlds/maritime_{N_UAV}uav.sdf", "w").write(world)
print("written")
