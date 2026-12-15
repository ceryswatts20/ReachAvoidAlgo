from collections.abc import Callable
from pathlib import Path
from numpy.typing import NDArray
import numpy as np
import matplotlib.pyplot as plt
from reach_avoid.reach_avoid_set import ReachAvoidSet
from reach_avoid.acceleration_boundaries import ReachAvoidAccelerationBoundaries
from reach_avoid import helper_functions as HelperFunctions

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
    reachAvoidSet.compute(X_T)
    
    acceleration_boundaries = ReachAvoidAccelerationBoundaries(reachAvoidSet, True)
    fig, (ras_ax, accel_ax) = acceleration_boundaries.plot(q_s, angle_unit, path_type, False)
    upper_speed_boundary = lambda s: np.sqrt(acceleration_boundaries.H(s))
    lower_speed_boundary = lambda s: np.sqrt(acceleration_boundaries.L(s))
    
    # Create nominal controller
    blending_factor = lambda t, x: HelperFunctions.basicController(t, x, upper_speed_boundary, lower_speed_boundary)
    # Define the stop events the trajectory
    events = [X_T[0], upper_speed_boundary, lower_speed_boundary]
    x0 = np.array([0, 0])  # Initial state
    # Compute the trajectory using the computed control input
    trajectory = reachAvoidSet.reach_calc.integrate(x0, blending_factor, events=events, direction='forward')
    
    # Plot the trajectory given by the nominal controller
    ras_ax.plot(trajectory[:, 0], trajectory[:, 1] ** 2, label="Basic Controller Trajectory", color="black")
    ras_ax.legend()
    
    # Plot the path acceleration along the trajectory.
    u_values = np.array([blending_factor(0.0, state) for state in trajectory])
    trajectory_accelerations = []
    for state, u in zip(trajectory, u_values):
        accel_min, accel_max = reachAvoidSet.simulator.get_accel_bounds(
            state[0], state[1], q_s_rad, angle_unit, path_type
        )
        trajectory_accelerations.append(accel_min + u * (accel_max - accel_min))
        
    accel_ax.plot(
        trajectory[:, 0],
        trajectory_accelerations,
        color="tab:purple",
        label="u (Nominal Controller) Acceleration",
    )
    u_ax = accel_ax.twinx()
    # u_ax.plot(trajectory[:, 0], u_values, color="tab:green", label="Control blend $u$")
    lines, labels = accel_ax.get_legend_handles_labels()
    u_lines, u_labels = u_ax.get_legend_handles_labels()
    accel_ax.legend(lines + u_lines, labels + u_labels)
    plt.tight_layout()
    plt.show()