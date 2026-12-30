"""Create the ROS 2 Jazzy / Gazebo Harmonic environment of the software-in-the-loop tests.

Uses the RoboStack packages on conda-forge (https://robostack.github.io) through
py-rattler (pip install py-rattler), so that no conda installation is needed.
The same environment can be made with micromamba:

    micromamba create -p ENV -c conda-forge -c robostack-jazzy python=3.12 \
        ros-jazzy-ros-base ros-jazzy-ros-gz ros-jazzy-rmw-cyclonedds-cpp numpy scipy psutil libabseil=20260526

Usage: python install_env.py ENV_PREFIX
"""
import asyncio, sys
from rattler import solve, install, Platform, VirtualPackage

SPECS = ["python=3.12", "ros-jazzy-ros-base", "ros-jazzy-ros-gz", "ros-jazzy-rmw-cyclonedds-cpp",
         "numpy", "scipy", "psutil",
         "libabseil=20260526"]      # the abseil the ros_gz bridge was built with


async def main(prefix):
    recs = await solve(["conda-forge", "robostack-jazzy"], SPECS, platforms=[Platform.current(), Platform("noarch")],
                       virtual_packages=VirtualPackage.detect())
    print(len(recs), "packages", flush=True)
    await install(recs, target_prefix=prefix)
    print("installed in", prefix)


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1]))
