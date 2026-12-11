from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from reach_avoid.reach_avoid_set import ReachAvoidSet
from reach_avoid.acceleration_boundaries import ReachAvoidAccelerationBoundaries
from reach_avoid import helper_functions as HelperFunctions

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
    fig, (ras_ax, accel_ax) = acceleration_boundaries.plot(q_s, angle_unit, path_type, False)
    upper_boundary = acceleration_boundaries.H
    lower_boundary = acceleration_boundaries.L
    
    # Create controller
    u = lambda t, x: HelperFunctions.basicController(t, x, upper_boundary, lower_boundary)
    # Define the stop events the trajectory
    events = [X_T[0], upper_boundary, lower_boundary]
    x0 = np.array([0, 0])  # Initial state
    # Compute the trajectory using the computed control input
    trajectory = reachAvoidSet.reach_calc.integrate(x0, u, events=events, direction='forward')
    
    s_values = np.linspace(0, X_T[0], 500)
    upper_values = [upper_boundary(s) for s in s_values]
    lower_values = [lower_boundary(s) for s in s_values]
    ras_ax.plot(trajectory[:, 0], trajectory[:, 1], label="Basic Controller Trajectory", color='orange')
    ras_ax.legend()
    
    u_values = np.array([u(0.0, state) for state in trajectory])
    u_ax = accel_ax.twinx()
    u_ax.plot(trajectory[:, 0], u_values, color="tab:purple", label="Basic Controller $u$")
    u_ax.set_ylabel("Controller $u$")
    u_ax.set_ylim(0, 1)
    lines, labels = accel_ax.get_legend_handles_labels()
    u_lines, u_labels = u_ax.get_legend_handles_labels()
    accel_ax.legend(lines + u_lines, labels + u_labels)
    plt.tight_layout()
    plt.show()