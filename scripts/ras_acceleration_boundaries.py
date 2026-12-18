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
    # Convert the reach-avoid set to terms of velocity squared (w = v^2) for acceleration boundary calculations.
    acceleration_boundaries = ReachAvoidAccelerationBoundaries(reachAvoidSet, True)
    # Plot the reach-avoid set and acceleration boundaries.
    fig, (ras_ax, accel_ax) = acceleration_boundaries.plot(q_s_rad, angle_unit, path_type, False)
    # RK45 may evaluate trial states past the terminal event before locating its root.
    boundary_s = lambda s: float(np.clip(s, 0.0, X_T[0]))
    upper_speed_boundary: Callable[[float], float] = lambda s: np.sqrt(acceleration_boundaries.H(boundary_s(s)))
    lower_speed_boundary: Callable[[float], float] = lambda s: np.sqrt(max(acceleration_boundaries.L(boundary_s(s)), 0.0))
    
    # Create nominal controller
    blending_factor = lambda t, x: HelperFunctions.basicController(t, x, upper_speed_boundary, lower_speed_boundary)
    # Define the stop events the trajectory
    events = [X_T[0], upper_speed_boundary, lower_speed_boundary]
    # Initial state
    x0 = np.array([0, 0])
    # Compute the trajectory using the computed control input
    trajectory = reachAvoidSet.reach_calc.integrate(x0, blending_factor, events=events, direction='forward')
    # Convert a copy to (s, w = velocity^2), keeping velocity for control evaluation.
    trajectory_w = trajectory.copy()
    trajectory_w[:, 1] = trajectory_w[:, 1] ** 2
    
    # Plot the trajectory given by the nominal controller
    ras_ax.plot(trajectory_w[:, 0], trajectory_w[:, 1], label="Basic Controller Trajectory", color="black")
    ras_ax.legend()
    
    # Plot the path acceleration along the trajectory.
    # Compute the blending factor values along the trajectory
    blending_factor_values = np.array([blending_factor(0.0, state) for state in trajectory])
    trajectory_accelerations = []
    for state, y in zip(trajectory, blending_factor_values):
        # Compute the acceleration bounds at the current state
        L, U = reachAvoidSet.simulator.get_accel_bounds(
            state[0], state[1], q_s_rad, angle_unit, path_type
        )
        # Compute the acceleration along the trajectory using the blending factor
        trajectory_accelerations.append(L + y * (U - L))

    controller_intervals = []
    for state in trajectory:
        # Extract the path position and velocity from the state
        s, velocity = map(float, state)
        # Compute the lower compatibility interval J_l
        j_l = acceleration_boundaries.J_l(s, q_s_rad, angle_unit, path_type)
        # Compute the upper compatibility interval J_h
        j_h = acceleration_boundaries.J_h(s, q_s_rad, angle_unit, path_type)
        # TODO: This should never happen
        # If either interval is None, append None to the controller_intervals list and continue to the next state
        if j_l is None or j_h is None:
            controller_intervals.append(None)
            continue
        # Compute the admissible controller values K(s, w) for the current state
        controller_intervals.append(
            acceleration_boundaries.K(
                s, velocity**2, q_s_rad, angle_unit, path_type
            )
        )
    # Find the lower and upper endpoints of the admissible controller intervals along the trajectory
    k_low, k_high = HelperFunctions.findIntervalEndpoints(controller_intervals)
    # Plot the trajectory acceleration along the path/reach-avoid set
    accel_ax.plot(
        trajectory[:, 0],
        trajectory_accelerations,
        color="tab:purple",
        label="Nominal-controller path acceleration",
    )
    # Plot the admissible controller intervals along the path/reach-avoid set
    accel_ax.fill_between(
        trajectory[:, 0],
        k_low,
        k_high,
        color="tab:cyan",
        alpha=0.2,
        label="$K(s,w)$ along trajectory",
    )
    
    u_ax = accel_ax.twinx()
    lines, labels = accel_ax.get_legend_handles_labels()
    u_lines, u_labels = u_ax.get_legend_handles_labels()
    accel_ax.legend(lines + u_lines, labels + u_labels)
    plt.tight_layout()
    plt.show()