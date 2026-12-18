from collections.abc import Callable
from typing import Literal
from numpy.typing import NDArray

import numpy as np
import matplotlib.pyplot as plt

from .manipulator_dynamics import ManipulatorDynamics
from .simulator import Simulator
from .reachability_calculator import ReachabilityCalculator
from . import helper_functions as HelperFunctions


class ReachAvoidSet:
    """
    Computes the reach-avoid set R(X_T) for a robotic manipulator
    given a parameters file and a target set X_T.
    """

    def __init__(
        self,
        params_file: str,
        q_s: Callable[[float], NDArray[np.float64]],
        angle_unit: Literal["degrees", "radians"],
        path_type: Literal["linear"],
        reachAvoidSet: "ReachAvoidSet | None" = None,
        *,
        debug: bool = False,
    ):
        """
        Initialises the class by loading the system parameters and initilising the dynamics, simulator and reachability classes.

        Args:
            params_file (str): Path to the parameters text file.
            q_s (Callable[[float], NDArray[np.float64]]): Path function that maps a scalar s in [0, 1] to a point in the configuration space. The function should return a numpy array of shape (N_joints, ) representing the configuration at s.
            angle_unit: Required input unit for q_s: "degrees" or "radians".
            path_type: Type of path, currently only "linear" is supported.
            reachAvoidSet: Optional ReachAvoidSet instance to reuse boundaries and dynamics.
            debug: If True, prints debug information during computation.
        """

        if angle_unit not in ("degrees", "radians"):
            raise ValueError("angle_unit must be 'degrees' or 'radians'.")

        # Initialise variables to store results
        self._T_star_u_arr = None
        self._T_star_l_arr = None
        self._x_d: tuple[float, float] = (0.0, 0.0)
        self._x_a: tuple[float, float] = (0.0, 0.0)
        self.ras: dict[str, list[tuple[float, float]]] | None = None
        self.interior_partition_u: dict[str, list[tuple[float, float]]] | None = None
        self.interior_partition_l: dict[str, list[tuple[float, float]]] | None = None
        self._C_u_coeffs = None
        self._C_l_coeffs = None
        self.path_type: Literal["linear", "quadratic"] = path_type
        self.angle_unit: Literal["degrees", "radians"] = angle_unit
        
        self._debug: bool = debug
        
        # If a reachAvoidSet instance is provided, use it to initialise the class to save computation. This is useful for computing reach-avoid sets for different target sets without having to recompute the boundaries and dynamics.
        if reachAvoidSet is not None:
            if self._debug:
                print("Initializing ReachAvoidSet with provided reachAvoidSet instance.")
            # Copy parameters from the provided reachAvoidSet instance
            self.lipschitz_const: float = reachAvoidSet.lipschitz_const
            # Path function
            self.q_s: Callable[[float], np.ndarray[np.float64]] = reachAvoidSet.q_s
            # Robot Dynamics
            self._robot_dynamics = reachAvoidSet._robot_dynamics
            # Simulator
            self.simulator = reachAvoidSet.simulator
            # Reachability Calculator
            self.reach_calc = reachAvoidSet.reach_calc
            # Velocity Limit Curves
            self._C_u = self.reach_calc.C_u
            self._C_l = self.reach_calc.C_l
            self._C_u_coeffs = reachAvoidSet._C_u_coeffs
            self._C_l_coeffs = reachAvoidSet._C_l_coeffs
        else:
            (
                robot_type,
                m,
                L,
                _,
                _,
                min_tau,
                max_tau,
            ) = HelperFunctions.load_parameters_from_file(params_file)
            
            self.q_s: Callable[[float], NDArray[np.float64]] = q_s if angle_unit == "radians" else lambda s: np.deg2rad(q_s(s))
            q_start = self.q_s(0)
            q_end = self.q_s(1)
            
            if self._debug:
                print("\n--- Loaded Parameters ---")
                print("Robot Type:", robot_type)
                print("Masses (m):", m)
                print("Lengths (L):", L)
                print("Path Start (q_start):", q_start)
                print("Path End (q_end):", q_end)
                print("Min Torques (min_tau):", min_tau)
                print("Max Torques (max_tau):", max_tau)

            # Check Lipschitz continuity of the path
            lipschitz: tuple[bool, float | None] = HelperFunctions.is_lipschitz_continuous(self.q_s)
            # If the path is not Lipschitz continuous, raise an error as the algorithm relies on this property
            if not lipschitz[0]:
                raise ValueError("Path is not Lipschitz continuous.")
            # Store the Lipschitz constant for later use in boundary adjustments
            self.lipschitz_const: float = lipschitz[1]

            # Robot Dynamics and Simulator
            self._robot_dynamics = ManipulatorDynamics(m, L, robot_type)
            self.simulator = Simulator(min_tau, max_tau, self._robot_dynamics, self._debug)

            # Compute the VLC, V_u and V_l and the boundary functions C_u(x1) and C_l(x1)
            self._x1_star: NDArray[np.float64] = np.linspace(0, 1, 101)
            self._setup_boundaries()

            # Reachability calculator
            self.reach_calc = ReachabilityCalculator(
                self._C_u,
                self._C_l,
                self.simulator,
                self._C_u_coeffs,
                self._C_l_coeffs,
                self.q_s,
                self.angle_unit,
                self.path_type
            )

    def _setup_boundaries(self, poly_degree: int = 10):
        """
        Computes the upper and lower boundary sets V_u and V_l for the reach-avoid set, and fits polynomial functions to define the upper and lower boundary functions C_u(x1) and C_l(x1) for the reach-avoid set. C_u is adjusted to ensure safety by subtracting a margin based on the Lipschitz constant.
            
        Args:
            poly_degree: Degree of the polynomial to fit for the upper boundary C_u.
        """
        
        x1_star = self._x1_star
        # Calculate the upper boundary set
        V_u = self.simulator.calculate_upper_boundary(x1_star, 30.0, self.q_s, self.angle_unit, self.path_type)
        # Set lower boundary set to zero
        V_l = np.zeros_like(V_u)
        # Fit polynomial to upper boundary set to get C_u(x1) with a safety margin based on the Lipschitz constant
        self._C_u, self._C_u_coeffs = self.simulator.create_boundary_function(V_u, True, self.lipschitz_const, x1_star)
        
        self._C_l = lambda x1: np.zeros_like(np.asarray(x1, dtype=float))
        self._C_l_coeffs = np.zeros(poly_degree + 1)
        self._V_u = V_u
        self._V_l = V_l
        
        if self._debug:
            print(f"Lipschitz constant: {self.lipschitz_const:.4f}")

    def compute(self, X_T: list, boundaries: list[Callable[[float], float]] | None = None) -> dict[str, list[tuple[float, float]]]:
        """
        Computes the reach-avoid set for a given target set i.e R(X_T).

        Args:
            X_T (list): Target set [x1_target, x2_min, x2_max].
            boundaries (list[Callable], optional): Optional list containing the upper and lower boundary functions. If provided, these boundaries will be used instead of the default VLC boundaries. Used to reuse boundaries if they overlap with the new reach-avoid set's boundaries.

        Returns:
            dict[str, list[tuple[float, float]]]: The reach-avoid set R(X_T) as a dictionary with keys 'Z_u' and 'Z_l' for the upper and lower reach-avoid sets boundaries respectively. Stored as lists of tuples containing (x1, x2) pairs. e.g {"Z_u": [(0.0, 1.0), (0.5, 4.0)]}
        """
        # Initialise the reachability calculator
        reach_calc = self.reach_calc
        # If boundaries are provided (i.e the reach-avoid set boundaries of a path) use them instead of the VLC boundaries.
        # This allows us to reuse the boundaries if they overlap with the new reach-avoid set's boundaries. GitHub issue #14
        if boundaries is not None:
            C_u, C_l = boundaries
            lower_roots = upper_roots = [0, 1]
            # Partition is all I_in like C_l
            I_lower = I_upper = ([[1, 0]], [], [[1, 0]])
        else:
            C_u = self._C_u
            C_l = self._C_l
            # Find roots of S(x)
            lower_roots, upper_roots, _ = reach_calc.find_S_roots(self._x1_star)
            I_lower = reach_calc.generate_partition_I(lower_roots, C_l)
            I_upper = reach_calc.generate_partition_I(upper_roots, C_u)
        
        x1, x2_min, x2_max = X_T
        # Initial conditions - top of the target set
        x0_u = np.array([x1, x2_max])
        # Initial conditions - bottom of the target set
        x0_l = np.array([x1, x2_min])
        # Define events for the ODE solver to stop integration when reaching the boundaries C_u and C_l
        events = [0, C_u, C_l]
        # Initialise sets Z_u and Z_l
        Z_u: set[tuple[float, float]] = set()
        Z_l: set[tuple[float, float]] = set()
        
        # Line 3: Backward trajectories from top of target set. Array of (x1, x2) pairs.
        T_star_u_arr = self.reach_calc.integrate(x0_u, u=0, events=events, direction="backward")
        # Convert trajectory to a set of tuples of floats for easier set operations
        T_star_u: set[tuple[float, float]] = set(map(tuple, T_star_u_arr))
        # Line 4: Find the leftmost points in the upper trajectory to determine x_d
        x_d: tuple[float, float] = min(T_star_u, key=lambda point: point[0])
        self._x_d = x_d
        # Line 5: Backward trajectories from bottom of target set. Array of (x1, x2) pairs.
        T_star_l_arr = self.reach_calc.integrate(x0_l, u=1, events=events, direction="backward")
        # Convert trajectory to a set of tuples of floats for easier set operations
        T_star_l: set[tuple[float, float]] = set(map(tuple, T_star_l_arr))
        # Line 6: Find the leftmost points in the lower trajectory to determine x_a
        x_a: tuple[float, float] = min(T_star_l, key=lambda point: point[0])
        self._x_a = x_a
        
        if self._debug:
            print(f"x0_l: {x0_l} \t x0_u: {x0_u}")
            print(f"x_a: {tuple(map(float, x_a))} \t x_d: {tuple(map(float, x_d))}")
            print(f"upper_roots: {upper_roots} \t lower_roots: {lower_roots}")
            print(f"I_lower: {I_lower} \n I_upper: {I_upper}")
        # Store the backward trajectories for later use in plotting
        self._T_star_u_arr = T_star_u_arr
        self._T_star_l_arr = T_star_l_arr
        
        # Line 7: TODO
        # Initialise the interior partition for Z_u and Z_l
        # sigma_boundary_u are the intervals where Z_u is defined by the upper boundary
        sigma_boundary_u: list[tuple[float, float]] = []
        # sigma_trajectory_u are the intervals where Z_u is defined by extreme the trajectory needed to reach the target set
        sigma_trajectory_u: list[tuple[float, float]] = [(x1, float(x_d[0]))]
        # sigma_u are the interior partition points for Z_u. The first point is always x1, the x1 value of the target set.
        sigma_u: list[float] = [x1]
        # sigma_boundary_l are the intervals where Z_l is defined by the lower boundary
        sigma_boundary_l: list[tuple[float, float]] = []
        # sigma_trajectory_l are the intervals where Z_l is defined by the extreme trajectory needed to reach the target set
        sigma_trajectory_l: list[tuple[float, float]] = [(x1, float(x_a[0]))]
        # sigma_l are the interior partition points for Z_l. The first point is always x1, the x1 value of the target set.
        sigma_l: list[float] = [x1]
        
        # Check which boundaries x_a and x_d are on to determine how to construct Z_u and Z_l
        on_lower_a = reach_calc.is_on_lower_boundary(x_a, C_l)
        on_lower_d = reach_calc.is_on_lower_boundary(x_d, C_l)
        on_upper_a = reach_calc.is_on_upper_boundary(x_a, C_u)
        on_upper_d = reach_calc.is_on_upper_boundary(x_d, C_u) 
        
        # TODO: Believe the x_d and x_a points should be the other way around for both on upper boundary. Implemented. Confirm with Nikos
        # Line 8: If x_a and x_d are both on the lower boundary
        if on_lower_a and on_lower_d:
            if self._debug: print("Both x_a and x_d are on the lower boundary.")
            # Line 9: Z_l = T_star_l and extended trajectory
            Z_l, sigma_extend, sigma_boundary, sigma_trajectory = T_star_l.union(reach_calc.extend(C_l, "lower", I_lower, x_d, x_a, u=1, debug=self._debug))
            # Line 10: 
            sigma_l.extend(sigma_extend)
            # The final interior partition point is always 0.
            sigma_l.append(0.0)
            sigma_boundary_l.extend(sigma_boundary)
            # The final interior parition is always defined by the boundary function when extend is called.
            sigma_boundary_l.append((sigma_l[-2], sigma_l[-1]))
            sigma_trajectory_l.extend(sigma_trajectory)
            # Line 11
            Z_u = T_star_u
            # Line 12:
            sigma_u.append(float(x_d[0]))
            sigma_u.append(0.0)
        # Line 13: If x_a and x_d are both on the upper boundary
        elif on_upper_a and on_upper_d:
            if self._debug: print("Both x_a and x_d are on the upper boundary.")
            # Line 14: Z_u = T_star_u and extended trajectory
            Z, sigma_extend, sigma_boundary, sigma_trajectory = reach_calc.extend(C_u, "upper", I_upper, x_a, x_d, u=0, debug=self._debug)
            Z_u = T_star_u.union(Z)
            # Line 15:
            sigma_u.extend(sigma_extend)
            sigma_u.append(0.0)
            sigma_boundary_u.extend(sigma_boundary)
            # The final interior parition is always defined by the boundary function when extend is called.
            sigma_boundary_u.append((sigma_u[-2], sigma_u[-1]))
            sigma_trajectory_u.extend(sigma_trajectory)
            # Line 16
            Z_l = T_star_l
            # Line 17: 
            sigma_l.append(float(x_a[0]))
            sigma_l.append(0.0)
        else:
            if self._debug: print("x_a and x_d are on different boundaries.")
            # Line 19: If x_a is on the lower boundary
            if on_lower_a:
                if self._debug: print("x_a is on the lower boundary.")
                # Line 20: Z_l = T_star_l and extended trajectory
                Z, sigma_extend, sigma_boundary, sigma_trajectory = reach_calc.extend(C_l, "lower", I_lower, [0, 0], x_a, u=1, debug=self._debug)
                Z_l = T_star_l.union(Z)
                # Line 21:
                sigma_l.extend(sigma_extend)
                sigma_l.append(0.0)
                sigma_boundary_l.extend(sigma_boundary)
                # The final interior parition is always defined by the boundary function when extend is called.
                sigma_boundary_l.append((sigma_l[-2], sigma_l[-1])) 
                sigma_trajectory_l.extend(sigma_trajectory)
            else:
                if self._debug: print("x_a is not on the lower boundary.")
                # Line 23
                Z_l = T_star_l
                # Line 24:
                sigma_l.append(float(x_a[0]))
            
            # Line 25: If x_d is on the upper boundary
            if on_upper_d:
                if self._debug: print("x_d is on the upper boundary.")
                # Line 26: Z_u = T_star_u and extended trajectory
                Z, sigma_extend, sigma_boundary, sigma_trajectory = reach_calc.extend(C_u, "upper", I_upper, [0, 0], x_d, u=0, debug=self._debug)
                Z_u = T_star_u.union(Z)
                # Line 27:
                sigma_u.extend(sigma_extend)
                sigma_u.append(0.0)
                sigma_boundary_u.extend(sigma_boundary)
                # The final interior parition is always defined by the boundary function when extend is called.
                sigma_boundary_u.append((sigma_u[-2], sigma_u[-1]))
                sigma_trajectory_u.extend(sigma_trajectory)
            else:
                if self._debug: print("x_d is not on the upper boundary.")
                # Line 29
                Z_u = T_star_u
                # Line 30:
                sigma_u.append(float(x_d[0]))
        
        # Convert Z_u and Z_l to sorted lists for easier plotting and analysis
        Z_u = sorted(map(tuple, Z_u))
        Z_l = sorted(map(tuple, Z_l))
        if self._debug:
            print(f"Z_u[0]: ({float(Z_u[0][0])}, {float(Z_u[0][1])}) \t Z_u[-1]: ({float(Z_u[-1][0])}, {float(Z_u[-1][1])})")
            print(f"Z_l[0]: ({float(Z_l[0][0])}, {float(Z_l[0][1])}) \t Z_l[-1]: ({float(Z_l[-1][0])}, {float(Z_l[-1][1])})")
            print(f"sigma_u: {sigma_u} \n sigma_boundary_u: {sigma_boundary_u} \n sigma_u_trajectory: {sigma_trajectory_u}")
            print(f"sigma_l: {sigma_l} \n sigma_boundary_l: {sigma_boundary_l} \n sigma_trajectory_l: {sigma_trajectory_l}")
            
        # Store the reach-avoid set.
        self.ras = {
            'Z_u': Z_u,
            'Z_l': Z_l
        }
        # Store the interior partition
        self.interior_partition_u = {
            'sigma_u': sigma_u, 
            'sigma_u_boundary': sigma_boundary_u,
            'sigma_u_trajectory': sigma_trajectory_u
        }
        self.interior_partition_l = {
            'sigma_l': sigma_l,
            'sigma_l_boundary': sigma_boundary_l,
            'sigma_l_trajectory': sigma_trajectory_l
        }
        
        # Line 22: Return the reach-avoid set as a dictionary with keys 'Z_u' and 'Z_l' for the upper and lower reach-avoid sets boundaries respectively. Stored as lists of tuples containing (x1, x2) pairs.
        return self.ras
        
    def getTargetSet(self, x1: float | int, boundaries: list[Callable]=None, tol=1e-2) -> list[float | int]:
        """Creates the maxmimum feasible target set at a given x1 point. By default the boundaries are Cu(x1) and Cl(x1).
        
        Args:
            x1 (float | int):
            boundaries (list[Callable]): A list containing the upper and lower boundaries as functions. By default, [self._C_u, self._C_l]
            tol (float):
            
        Returns:
            list[float | int]: The maximum feasible target set at x1 within the given boundaries.
        
        """
        debug = self._debug
        # If no boundaries are passed, use the VLC boundaries
        if boundaries is None:
            # Get the minimum x2 value at x1
            min_x2 = float(self._C_l(x1)) + tol
            # Get the maximum x2 value at x1
            max_x2 = float(self._C_u(x1)) - tol
        else:
            upper, lower = boundaries
            if debug:
                print(f"lower(x1): {lower(x1)} \t upper(x1): {upper(x1)}")
            # Get the minimum x2 value at x1
            min_x2 = float(lower(x1)) + tol
            # Get the maximum x2 value at x1
            max_x2 = float(upper(x1)) - tol
        
        return [x1, min_x2, max_x2]

    def plot(self, 
            show_boundaries: bool, 
            show_intervals: bool, 
            show_trajectories: bool,
            show_interior_partition: bool = False,
            X_T: list | None = None, 
            ras : dict[str, tuple] | None = None, 
            trajectory: np.ndarray | None = None, 
            title: str = "Reach-Avoid Set $\\mathcal{R}(\\mathcal{X}_T)$", 
            ax: plt.Axes | None = None,
            ):
        """
        Plots the reach-avoid set and associated curves.

        Args:
            show_boundaries (bool): Whether to plot C_u and C_l.
            show_intervals (bool): Whether to shade S(x) sign intervals.
            show_trajectories (bool): Whether to plot the backward trajectories from the target set.
            show_interior_partition (bool): Whether to plot the interior partition sigma_u and sigma_l.
            X_T (list, optional): Target set [x1_target, x2_min, x2_max]. If provided, it will be plotted.
            ras (dict, optional): Reach-avoid set as returned by compute(). If provided, it will be plotted.
            trajectory (np.ndarray, optional): A trajectory to plot on top of the reach-avoid set. Should be an array of shape (N, 2) where N is the number of points in the trajectory.
            title (str): Title of the plot.
            

        Raises:
            RuntimeError: If compute() has not been called yet.
        """
        debug = self._debug
        # Create a new figure if no ax is provided
        if ax is None:
            fig, ax = plt.subplots(figsize=(10, 5))
            standalone = True
        else:
            standalone = False

        x1_fine = np.linspace(0, 1, 5000)

        ax.set_xlabel("$x_1$")
        ax.set_ylabel("$x_2$")
        ax.set_title(title)
        ax.grid(True)
        
        # Plot the boundary functions C_u and C_l if requested
        if show_boundaries:
            ax.plot(x1_fine, self._C_u(x1_fine), "r-", label="$C_u(x_1)$")
            ax.plot(x1_fine, self._C_l(x1_fine), "m-", label="$C_l(x_1)$")
            
        # Plot the backward trajectories from the top and bottom of the target set if requested
        if show_trajectories:
            ax.plot(self._T_star_u_arr[:, 0], self._T_star_u_arr[:, 1], "c-", label="$T^*_u$")
            ax.plot(self._T_star_l_arr[:, 0], self._T_star_l_arr[:, 1], "y-", label="$T^*_l$")
            ax.plot(*self._x_d, "ks", label="$x_d$")
            ax.plot(*self._x_a, "k^", label="$x_a$")
        
        # Plot shaded intervals of S(x) sign if requested
        if show_intervals:
            x1_star = self._x1_star
            # Find the roots of S(x)
            lower_roots, upper_roots, roots = self.reach_calc.find_S_roots(x1_star)
            # Generate intervals of x1 where S(x) is positive or negative based on the roots
            I_in_lower, I_out_lower, _ = self.reach_calc.generate_partition_I(lower_roots, self._C_l)
            I_in_upper, I_out_upper, _ = self.reach_calc.generate_partition_I(upper_roots, self._C_u)
            
            if debug:
                print(f"{roots}")
                print(f"Found lower roots: {lower_roots}")
                print(f"I_in lower boundary: {I_in_lower}")
                print(f"I_out lower boundary: {I_out_lower}")
                print(f"Found upper roots: {upper_roots}")
                print(f"I_in upper boundary: {I_in_upper}")
                print(f"I_out upper boundary: {I_out_upper}")
            
            # Draw the vertical lines from y=0 to halfway to C_u curve for lower roots
            ax.vlines(x=lower_roots, ymin=0, ymax=(self._C_u(np.array(lower_roots))/2), colors='green', linestyles='solid', label='Roots of $S(x) on lower boudnary$')
            # Draw the vertical lines from halfway to C_u curve to the C_u curve for upper roots
            ax.vlines(x=upper_roots, ymax=self._C_u(np.array(upper_roots)), ymin=(self._C_u(np.array(roots))/2), colors='red', linestyles='solid', label='Roots of $S(x) on upper boudnary$')
            
            # Shade intervals where S(x) <= 0 in light green
            # For each interval in I_in_lower, fill between C_l and halfway to C_u
            for i, interval in enumerate(I_in_lower):
                mask = (x1_fine >= interval[1]) & (x1_fine <= interval[0])
                ax.fill_between(
                    x1_fine,
                    self._C_l(x1_fine),
                    self._C_u(x1_fine)/2,
                    where=mask,
                    color="lightgreen",
                    alpha=0.3,
                    # Only label the first interval to avoid duplicate labels in the legend
                    label="$S(x)\\leq 0$" if i == 0 else "",
                )
            # For each interval in I_in_upper, fill between halfway to C_u and C_u
            for i, interval in enumerate(I_in_upper):
                mask = (x1_fine >= interval[1]) & (x1_fine <= interval[0])
                ax.fill_between(
                    x1_fine,
                    self._C_u(x1_fine)/2,
                    self._C_u(x1_fine),
                    where=mask,
                    color="lightgreen",
                    alpha=0.3,
                    # Only label the first interval to avoid duplicate labels in the legend
                    label="$S(x)\\leq 0$" if i == 0 else "",
                )
            # Shade intervals where S(x) > 0 in light coral
            # For each interval in I_out_lower, fill between C_l and halfway to C_u
            for i, interval in enumerate(I_out_lower):
                mask = (x1_fine >= interval[1]) & (x1_fine <= interval[0])
                ax.fill_between(
                    x1_fine,
                    self._C_l(x1_fine),
                    self._C_u(x1_fine)/2,
                    where=mask,
                    color="lightcoral",
                    alpha=0.3,
                    # Only label the first interval to avoid duplicate labels in the legend
                    label="$S(x)>0$" if i == 0 else "",
                )
            # For each interval in I_out_upper, fill between halfway to C_u and C_u
            for i, interval in enumerate(I_out_upper):
                mask = (x1_fine >= interval[1]) & (x1_fine <= interval[0])
                ax.fill_between(
                    x1_fine,
                    self._C_u(x1_fine)/2,
                    self._C_u(x1_fine),
                    where=mask,
                    color="lightcoral",
                    alpha=0.3,
                    # Only label the first interval to avoid duplicate labels in the legend
                    label="$S(x)>0$" if i == 0 else "",
                )
        
        if X_T is not None:
            # Target set
            ax.vlines(X_T[0], X_T[1], X_T[2], colors="orange", label="$\\mathcal{X}_T$")
            ax.plot(X_T[0], X_T[2], "ko")
            ax.plot(X_T[0], X_T[1], "ko")
        
        if ras is not None:
            Z_u = ras['Z_u']
            Z_l = ras['Z_l']
            # Z boundaries as functions, to allow shading
            z_u, _ = self.simulator.create_boundary_function(Z_u, True, self.lipschitz_const)
            z_l, _ = self.simulator.create_boundary_function(Z_l, False, self.lipschitz_const)
            
            # Fill between the upper and lower boundaries to show the reach-avoid set
            mask = (x1_fine >= 0) & (x1_fine <= X_T[0])
            ax.fill_between(
                x1_fine,
                z_l(x1_fine),
                z_u(x1_fine),
                where=mask,
                color="gray",
                alpha=0.75,
                label="$\\mathcal{R}(\\mathcal{X}_T)$",
            )
            
            if show_interior_partition and self.interior_partition is not None:
                sigma_u, sigma_l = self.interior_partition["sigma_u"], self.interior_partition["sigma_l"]
                ax.vlines(sigma_u, z_l(np.array(sigma_u)), z_u(np.array(sigma_u)), colors="blue", linestyles="dashed", label="$\\sigma_u$")
                ax.vlines(sigma_l, z_l(np.array(sigma_l)), z_u(np.array(sigma_l)), colors="purple", linestyles="dashed", label="$\\sigma_l$")
        else:
            if self._debug:
                print("Reach-avoid set not computed yet. Call compute() first.")
        
        if trajectory is not None:
            if show_interior_partition and self.interior_partition is not None:
                sigma_u, sigma_l = self.interior_partition
                ax.vlines(sigma_u, self._C_l(np.array(sigma_u)), self._C_u(np.array(sigma_u)), colors="blue", linestyles="dashed", label="$\\sigma_u$")
                ax.vlines(sigma_l, self._C_l(np.array(sigma_l)), self._C_u(np.array(sigma_l)), colors="purple", linestyles="dashed", label="$\\sigma_l$")

        # Set the legend and show the plot
        ax.legend()
        if standalone:
            plt.tight_layout()
            plt.show()
        
    
