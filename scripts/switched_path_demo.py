import numpy as np
from reach_avoid.switched_path_planner import SwitchedPathPlanner

if __name__ == "__main__":
    try:
        qA_start = np.array([0, 0])
        qA_end = np.array([108, 108])
        qB_start = np.array([108, 108])
        qB_end = np.array([216, 0])
        qAs = lambda s: qA_start + s * (qA_end - qA_start)
        qBs = lambda s: qB_start + s * (qB_end - qB_start)
        
        print(qAs(0), qAs(1))

        waypoints = [
            np.array([27, 27]),
            np.array([108, 108]),
            np.array([162, 54]),
            np.array([189, 81]),
            np.array([256.5, 13.5]),
        ]
        
        planner = SwitchedPathPlanner(
            qAs=qAs,
            qBs=qBs,
            angle_unit="degrees",
            path_types=["linear", "linear"],
            switching_waypoints=waypoints,
            theta_A=np.array([108, 0]),
            theta_B=np.array([54, 0]),
        ).run()

    except (FileNotFoundError, ValueError) as e:
        print(f"Exiting due to parameter loading or processing error: {e}")