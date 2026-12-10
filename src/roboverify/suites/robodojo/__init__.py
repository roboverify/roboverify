"""RoboVerify on RoboDojo-220."""
import os

# The library search path as this process started. Importing OpenCV later prepends its own entries in this process;
# the simulator server is started with the original value (see evaluator._start_server).
LAUNCH_LD_LIBRARY_PATH = os.environ.get("LD_LIBRARY_PATH")
