from pathlib import Path
import numpy as np
from reach_avoid.acceleration_boundaries import ReachAvoidAccelerationBoundaries
from reach_avoid.reach_avoid_set import ReachAvoidSet

PARAMETERS_FILE = Path(__file__).resolve().parents[1] / "data" / "parameters.txt"
if __name__ == "__main__":
    q_start = np.array([0, 0])
    q_end = np.array([150, 90])
    q_s = lambda s: q_start + s * (q_end - q_start)
    q_s_rad = lambda s: np.deg2rad(q_s(s))
    angle_unit = "radians"
    path_type = "linear"

    reachAvoidSet = ReachAvoidSet(PARAMETERS_FILE, q_s_rad, angle_unit, path_type, debug=True)
    
    X_T = [0.8, 0.05, 4]
    reachAvoidSet.compute(X_T)
    acceleration_boundaries = ReachAvoidAccelerationBoundaries(reachAvoidSet)
    acceleration_boundaries.plot(q_s, angle_unit, path_type)
    