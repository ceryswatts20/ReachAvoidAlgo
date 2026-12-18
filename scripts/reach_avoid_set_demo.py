from pathlib import Path
from typing import Callable
from numpy.typing import NDArray

import numpy as np
from reach_avoid.reach_avoid_set import ReachAvoidSet

PARAMETERS_FILE = Path(__file__).resolve().parents[1] / "data" / "parameters.txt"

if __name__ == "__main__":
    q_start = np.array([0, 0])
    q_end = np.array([150, 90])
    q_s: Callable[[float], NDArray[np.float64]] = lambda s: q_start + s * (q_end - q_start)
    q_s_rad: Callable[[float], NDArray[np.float64]] = lambda s: np.deg2rad(q_s(s))
    angle_unit = "radians"
    path_type = "linear"

    reachAvoidSet = ReachAvoidSet(PARAMETERS_FILE, q_s_rad, angle_unit, path_type, debug=True)
    
    X_T = [0.8, 0.05, 4]
    R_X_T = reachAvoidSet.compute(X_T)
    reachAvoidSet.plot(True, False, True, True, X_T, R_X_T)
    
    qB_start = np.array([0, 108])
    qB_end = np.array([108, 0])
    qB_s = lambda s: qB_start + s * (qB_end - qB_start)
    qB_s_rad = lambda s: np.deg2rad(qB_s(s))

    reachAvoidSetB = ReachAvoidSet(PARAMETERS_FILE, qB_s_rad, angle_unit, path_type, debug=True)
    X_Tb = [1, 0.05, 80]
    R_X_Tb = reachAvoidSetB.compute(X_Tb)
    reachAvoidSetB.plot(True, True, True, True, X_Tb, R_X_Tb)