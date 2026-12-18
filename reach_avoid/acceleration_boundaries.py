from typing import Callable, Literal
from numpy.typing import NDArray

import matplotlib.pyplot as plt
import numpy as np

from .reach_avoid_set import ReachAvoidSet
from .reach_avoid_set import HelperFunctions

class ReachAvoidAccelerationBoundaries:
    """
    Express reach-avoid and acceleration boundaries in w = s_dot^2.

    The ReachAvoidSet must have completed compute() before this class is created.
    """

    def __init__(self, reach_avoid_set: ReachAvoidSet, debug: bool = False) -> None:
        """
        Initialize 

        Args:
            reach_avoid_set (ReachAvoidSet): The reach-avoid set of a path.
            debug (bool): If True, print debug information.

        Raises:
            TypeError: If reach_avoid_set is not a ReachAvoidSet instance.
            RuntimeError: If the ReachAvoidSet instance does not have computed reach-avoid boundaries (Z_u and Z_l).
            ValueError: If the ReachAvoidSet does not provide a finite, non-negative Lipschitz constant, or if Z_u and Z_l do not overlap over the entire s interval.
        """
        if not isinstance(reach_avoid_set, ReachAvoidSet):
            raise TypeError("reach_avoid_set must be a ReachAvoidSet instance.")
        if (
            reach_avoid_set.ras is None
            or "Z_u" not in reach_avoid_set.ras
            or "Z_l" not in reach_avoid_set.ras
            or reach_avoid_set.interior_partition is None
        ):
            raise RuntimeError(
                "ReachAvoidSet.compute() must be called before creating "
                "ReachAvoidAccelerationBoundaries."
            )
        # Set a small tolerance for numerical comparisons.
        self._tol: float = 1e-12
        # Set the debug flag for printing debug information.
        self._debug: bool = debug
        # Extract the simulator and reach calculator from the ReachAvoidSet for use in this class.
        self._simulator = reach_avoid_set.simulator
        self._reach_calc = reach_avoid_set.reach_calc
        # Extract the interior partitions of Z_u and Z_l to compute the derivatives of H(s) and L(s).
        self.interior_partition_u: dict[str, list[tuple[float, float]]] = reach_avoid_set.interior_partition_u
        self.interior_partition_l: dict[str, list[tuple[float, float]]] = reach_avoid_set.interior_partition_l
        # lipschitz_const = float(reach_avoid_set.lipschitz_const)
        # if not np.isfinite(lipschitz_const) or lipschitz_const < 0:
        #     raise ValueError("ReachAvoidSet must provide a finite, non-negative Lipschitz constant.")
        # Convert reach-avoid boundaries from (s, velocity) to (s, w = velocity^2).
        # Extract the upper and lower reach-avoid set boundaries and convert them to w-space.
        self.w_ras: dict[str, list[tuple[float, float]]] = {
            "H": self._to_w(reach_avoid_set.ras["Z_u"]),
            "L": self._to_w(reach_avoid_set.ras["Z_l"]),
        }
        # Confirm that the upper and lower reach-avoid boundaries overlap over the entire s interval.
        H_min = min(point[0] for point in self.w_ras["H"])
        L_min = min(point[0] for point in self.w_ras["L"])
        H_max = max(point[0] for point in self.w_ras["H"])
        L_max = max(point[0] for point in self.w_ras["L"])
        if H_min != L_min or H_max != L_max:
            if self._debug:
                print(f"min(point[0] for point in self.w_ras['H']) = {H_min}")
                print(f"min(point[0] for point in self.w_ras['L']) = {L_min}")
                print(f"max(point[0] for point in self.w_ras['H']) = {H_max}")
                print(f"max(point[0] for point in self.w_ras['L']) = {L_max}")
            raise ValueError("Z_u and Z_l must overlap over the entire s interval.")
        self._s_min = max(H_min, L_min)
        self._s_max = min(H_max, L_max)
        
        if self._debug:
            print(f"ReachAvoidAccelerationBoundaries initialized with s_min={self._s_min}, s_max={self._s_max}")
            print(f"ReachAvoidSet.ras type : {type(reach_avoid_set.ras)}")
            print(f"ReachAvoidSet.ras Z_u/Z_l type : {type(reach_avoid_set.ras['Z_u'])}/{type(reach_avoid_set.ras['Z_l'])}")
            print(f"ReachAvoidSet.ras Z_u[0]/Z_l[0] type : = {type(reach_avoid_set.ras['Z_u'][0])}/{type(reach_avoid_set.ras['Z_l'][0])}")
            print(f"ReachAvoidSet.ras Z_u[0][0]/Z_l[0][0] type : = {type(reach_avoid_set.ras['Z_u'][0][0])}/{type(reach_avoid_set.ras['Z_l'][0][0])}")
        
        # TODO: Work out saftey margin. L and H should be lipschitz continuous so we should be able to get a lipschitz constant.
        # Verify that L and H are Lipschitz continuous on each partition interval.
        H_continuous, H_lip_const = HelperFunctions.is_lipschitz_continuous(self.w_ras["H"])
        L_continuous, L_lip_const = HelperFunctions.is_lipschitz_continuous(self.w_ras["L"])
        # if not H_continuous or not L_continuous:
        #     raise ValueError("Reach-avoid boundaries must be Lipschitz continuous.")
        # if self._debug:
        #     print(f"ReachAvoidAccelerationBoundaries H Lipschitz constant: {H_lip_const}")
        #     print(f"ReachAvoidAccelerationBoundaries L Lipschitz constant: {L_lip_const}")
            
        # Create polynomial approximations of the upper and lower reach-avoid boundaries in terms of w.
        self._H, self._H_coeffs = self._simulator.create_boundary_function(
            self.w_ras["H"],
            is_upper=True,
            lipschitz_const=0,
        )
        self._L, self._L_coeffs = self._simulator.create_boundary_function(
            self.w_ras["L"],
            is_upper=False,
            lipschitz_const=0,
        )
        if self._debug:
            print(f"ReachAvoidAccelerationBoundaries H_coeffs: {self._H_coeffs}")
            print(f"ReachAvoidAccelerationBoundaries L_coeffs: {self._L_coeffs}")
        
        # TODO: Compute the derivate of H(s) and L(s) depending on whether it was formed as part of the VLC or an extreme trajectory. These transistions happen at the interior partition points. The partition alternates between boundary and extereme trajectory segments.
        sigma_u = self.interior_partition["sigma_u"]
        sigma_boundary_u = self.interior_partition["sigma_u_boundary"]
        sigma_trajectory_u = self.interior_partition["sigma_u_trajectory"]
        sigma_l = self.interior_partition["sigma_l"]
        sigma_boundary_l = self.interior_partition["sigma_l_boundary"]
        sigma_trajectory_l = self.interior_partition["sigma_l_trajectory"]
        
        if self._debug:
            print(f"ReachAvoidAccelerationBoundaries interior partition sigma_u: {sigma_u}")
            print(f"ReachAvoidAccelerationBoundaries interior partition sigma_boundary_u: {sigma_boundary_u}")
            print(f"ReachAvoidAccelerationBoundaries interior partition sigma_trajectory_u: {sigma_trajectory_u}")
            print(f"ReachAvoidAccelerationBoundaries interior partition sigma_l: {sigma_l}")
            print(f"ReachAvoidAccelerationBoundaries interior partition sigma_boundary_l: {sigma_boundary_l}")
            print(f"ReachAvoidAccelerationBoundaries interior partition sigma_trajectory_l: {sigma_trajectory_l}")
        
        for sigma in sigma_u:
            # If H(s) at the interior partition point is on C_u(x1), then compute the derivative of C_u(x1)^2 from this partition point to the next.
            if self._reach_calc.is_on_upper_boundary(
                [sigma, float(np.sqrt(max(self.H(sigma), 0.0)))],
                reach_avoid_set._C_u,
            ):
                print(f"ReachAvoidAccelerationBoundaries H(s) at s={sigma} is on C_u(x1). Computing derivative of C_u(x1)^2.")
            # If H(s) at the interior partition point is not on C_u(x1), the it is an exterme trajectory segment and H'(s) is the controller value used to generate the extreme trajectory segment.
            else:
                print(f"ReachAvoidAccelerationBoundaries H(s) at s={sigma} is an extreme trajectory segment. H'(s) is the controller value used to generate the extreme trajectory segment.")
                print("H'(s) = 0 for this extreme trajectory segment.")
        for sigma in sigma_l:
            # If L(s) at the interior partition point is on C_l(x1), then compute the derivative of C_l(x1)^2 from this partition point to the next.
            if self._reach_calc.is_on_lower_boundary(
                [sigma, float(np.sqrt(max(self.L(sigma), 0.0)))],
                reach_avoid_set._C_l,
            ):
                print(f"ReachAvoidAccelerationBoundaries L(s) at s={sigma} is on C_l(x1). Computing derivative of C_l(x1)^2.")
            # If L(s) at the interior partition point is not on C_l(x1), the it is an exterme trajectory segment and L'(s) is the controller value used to generate the extreme trajectory segment.
            else:
                print(f"ReachAvoidAccelerationBoundaries L(s) at s={sigma} is an extreme trajectory segment. L'(s) is the controller value used to generate the extreme trajectory segment.")
                print("L'(s) = 1 for this extreme trajectory segment.")
        
        # Compute the derivative of H(s) for geometric conditions.
        self._dH_coeffs: NDArray[np.float64] = np.polyder(self._H_coeffs)
        self._H_prime: Callable[[float], float] = lambda s: float(np.polyval(self._dH_coeffs, s))
        # Compute the derivative of L(s) for geometric conditions.
        self._dL_coeffs: NDArray[np.float64] = np.polyder(self._L_coeffs)
        self._L_prime: Callable[[float], float] = lambda s: float(np.polyval(self._dL_coeffs, s))
        if self._debug:
            print(f"ReachAvoidAccelerationBoundaries H'(s) coefficients: {self._dH_coeffs}")
            print(f"ReachAvoidAccelerationBoundaries L'(s) coefficients: {self._dL_coeffs}")
        
        # Define the geometric conditions for the upper and lower half-lines.
        self._G_h: Callable[[float], tuple[float, float]] = lambda s: (-np.inf, self._H_prime(self._validate_s(s)) / 2)
        self._G_l: Callable[[float], tuple[float, float]] = lambda s: (self._L_prime(self._validate_s(s)) / 2, np.inf)
            
    @staticmethod
    def _to_w(points: list[tuple[float, float]]) -> list[tuple[float, float]]:
        """
        Convert reach-avoid boundaries from (s, velocity) to (s, w = velocity^2) and sort by s.

        Args:
            points (list[tuple[float, float]]): Reach-avoid set boundary points in (s, velocity).

        Raises:
            ValueError: Boundary points must be non-empty, finite, and contain non-negative velocities to convert to w.

        Returns:
            list[tuple[float, float]]: s, w pairs sorted by s, where w = velocity^2.
        """
        if not points:
            raise ValueError("Reach-avoid boundaries must not be empty.")
        
        # Convert the list of points to a NumPy array
        values = np.asarray(list(points), dtype=float)
        # Check the array shape and that all values are not NaN, infinity or -infinity.
        if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
            raise ValueError("Each reach-avoid boundary must contain finite (s, velocity) points.")
        # Check that all velocities are non-negative to convert to w.
        if np.any(values[:, 1] < -1e-10):
            raise ValueError("Reach-avoid velocities must be non-negative to convert to w.")
        
        # Convert velocities to w = velocity^2 for the second column of the array.
        # Use np.maximum to ensure that any small negative values due to numerical errors are treated as zero before squaring.
        values[:, 1] = np.maximum(values[:, 1], 0.0) ** 2
        
        # Return the converted values as a sorted list of tuples by s.
        return sorted(map(tuple, values))

    def _validate_s(self, s: float) -> float:
        """
        Confirms that s is within the part of the path covered by the reach avoid set.

        Args:
            s (float): x1 value to validate.

        Raises:
            ValueError: If s is not finite or outside the range of [s_min, s_max].

        Returns:
            float: The validated s value.
        """
        s = float(s)
        # If s is NaN, infinity, -infinity or outside the range of [s_min, s_max], raise a ValueError.
        if not np.isfinite(s) or s < self._s_min or s > self._s_max:
            raise ValueError(
                f"s must be finite and within [{self._s_min}, {self._s_max}]."
            )
        return s
    
    def H(self, s: float) -> float:
        """Return the upper reach-avoid boundary in w."""
        return float(self._H(self._validate_s(s)))

    def L(self, s: float) -> float:
        """Return the lower reach-avoid boundary in w."""
        return float(self._L(self._validate_s(s)))

    def G_h(self, s: float) -> tuple[float, float]:
            """
            Return the upper half-line geometric condition - (-infinity, H'(s)/2].
            
            Args:
                s (float): The path position.
            
            Returns:
                tuple[float, float]: The upper half-line geometric condition (-infinity, H'(s)/2] at s.
            """
            return self._G_h(self._validate_s(s))
        
    def G_l(self, s: float) -> tuple[float, float]:
        """
        Return lower half-line geometric condition - [L'(s)/2, infinity).
        
        Args:
            s (float): The path position.
            
        Raises:
            ValueError: If s is not finite or outside the range of [s_min, s_max].
        
        Returns:
            tuple[float, float]: The lower half-line geometric condition [L'(s)/2), infinity) at s.
        """
        return self._G_l(self._validate_s(s))

    def A(self, s: float, w: float, q_s: Callable[[float], NDArray[np.float64]], angle_unit: Literal["degrees", "radians"], path_type: Literal["linear", "quadratic"]) -> tuple[float, float] | None:
        """
        Find the torque-feasible acceleration interval at (s, w) along a given path q(s).
        
        Args:
            s (float): The path position.
            w (float): The squared path velocity (w = s_dot^2).
            q_s (Callable[[float], NDArray[np.float64]]): Path function that maps a scalar s in [0, 1] to a point in the configuration space. The function should return a numpy array of shape (N_joints, ) representing the configuration at s.
            angle_unit (Literal["degrees", "radians"]): The unit of angles for the path function.
            path_type (Literal["linear", "quadratic"]): The type of path.
            
        Raises:
            ValueError: If w is not finite or negative.
            
        Returns:
            tuple[float, float] | None: The torque-feasible acceleration interval (min_u, max_u) at (s, w), or None if no feasible acceleration exists along q(s).
        """
        s = self._validate_s(s)
        w = float(w)
        # Check w is not NaN, infinity, -infinity or negative.
        if not np.isfinite(w) or w < 0:
            raise ValueError("w must be a finite, non-negative value.")

        # Simulator uses path velocity; convert from w = s_dot^2.
        min_u, max_u = self._simulator.get_accel_bounds(s, float(np.sqrt(w)), q_s, angle_unit, path_type)
        if min_u > max_u:
            print(f"Warning: No torque-feasible acceleration at (s={s}, w={w}).")
            return None
        # Return the torque-feasible min and max acceleration at s as a tuple of floats.
        return float(min_u), float(max_u)
    
    def J_l(self, s: float, q_s: Callable[[float], NDArray[np.float64]], angle_unit: Literal["degrees", "radians"], path_type: Literal["linear", "quadratic"]) -> tuple[float, float] | None:
        """
        Find the lower compatibility interval - where A(s, L(s)) intersects with G_l(s)
        
        Args:
            s (float): The path position.
            q_s (Callable[[float], NDArray[np.float64]]): Path function that maps a scalar s in [0, 1] to a point in the configuration space. The function should return a numpy array of shape (N_joints, ) representing the configuration at s.
            angle_unit (Literal["degrees", "radians"]): The unit of angles for the path function.
            path_type (Literal["linear", "quadratic"]): The type of path.
        
        Returns:
            tuple[float, float] | None: The lower compatibility interval (l_l, r_l) at s, or None if no feasible acceleration exists.
        """
        s = self._validate_s(s)
        L_s = self.L(s)
        # Polynomial fitting can leave a tiny negative residual at a zero-speed boundary.
        if -self._tol <= L_s < 0:
            L_s = 0.0
            
        # If the L(s) < 0 or H(s) <= L(s), the set is empty at s.
        if L_s < 0 or self.H(s) <= L_s:
            return None
        
        return HelperFunctions.findIntervalIntersection(self.A(s, L_s, q_s, angle_unit, path_type), self.G_l(s))

    def J_h(self, s: float, q_s: Callable[[float], NDArray[np.float64]], angle_unit: Literal["degrees", "radians"], path_type: Literal["linear", "quadratic"]) -> tuple[float, float] | None:
        """
        Find the upper compatibility interval - where A(s, H(s)) intersects with G_h(s)
        
        Args:
            s (float): The path position.
            q_s (Callable[[float], NDArray[np.float64]]): Path function that maps a scalar s in [0, 1] to a point in the configuration space. The function should return a numpy array of shape (N_joints, ) representing the configuration at s.
            path_type (Literal["linear", "quadratic"]): The type of path.
            angle_unit (Literal["degrees", "radians"]): The unit of angles for the path function.
            path_type (Literal["linear", "quadratic"]): The type of path.
        
        Returns:
            tuple[float, float] | None: The upper compatibility interval (l_h, r_h) at s, or None if no feasible acceleration exists.
        """
        s = self._validate_s(s)
        H_s = self.H(s)
        
        # Polynomial fitting can leave a tiny negative residual at a zero-speed boundary.
        if -self._tol <= H_s < 0:
            H_s = 0.0
        # If H(s) < 0, then no feasible acceleration exists.
        # If H(s) <= L(s), then the reach-avoid set is empty at this s, and no feasible acceleration exists.
        if H_s < 0 or H_s <= self.L(s):
            return None
        
        return HelperFunctions.findIntervalIntersection(self.A(s, H_s, q_s, angle_unit, path_type), self.G_h(s))

    def K(self, s: float, w: float, q_s: Callable[[float], NDArray[np.float64]], angle_unit: Literal["degrees", "radians"], path_type: Literal["linear", "quadratic"]) -> tuple[float, float]:
        """
        Find the admissible controller values (i.e u) throughout the compatibility intervals for a given path, that keeps it within the nominal reach-avoid set.

        Args:
            s (float): The path position.
            w (float): The squared path velocity (w = s_dot^2).
            q_s (Callable[[float], NDArray[np.float64]]): Path function that maps a scalar s in [0, 1] to a point in the configuration space. The function should return a numpy array of shape (N_joints, ) representing the configuration at s.
            angle_unit (Literal["degrees", "radians"]): The unit of angles for the path function.
            path_type (Literal["linear", "quadratic"]): The type of path.

        Raises:
            ValueError: If s >= 1, since K(s, w) is defined only for s < 1.
            ValueError: If w is not finite or outside the range of [L(s), H(s)].
            ValueError: If no feasible controller exists at (s, w) due to empty compatibility intervals.

        Returns:
            tuple[float, float]: The admissible controller values (u_lower, u_upper) at (s, w).
        """
        s = self._validate_s(s)
        if s >= 1:
            raise ValueError("K(s, w) is defined only for s < 1.")
        # Check if w is within the reach-avoid boundaries.
        lower_w = self.L(s)
        upper_w = self.H(s)
        if upper_w <= lower_w:
            return None
        w = float(w)
        if not np.isfinite(w) or w < lower_w or w > upper_w:
            raise ValueError("w must lie between L(s) and H(s).")
        # Compute the interpolation factor (how close to L(s) or H(s) w is) for w between L(s) and H(s).
        theta = (w - lower_w) / (upper_w - lower_w)

        # Check if the compatibility intervals are non-empty at s.
        j_l = self.J_l(s, q_s, angle_unit,  path_type)
        j_h = self.J_h(s, q_s, angle_unit, path_type)
        if j_l is None or j_h is None:
            raise ValueError(f"Warning: No feasible controller at (s={s}, w={w}). \n J_l(s) = {j_l}, J_h(s) = {j_h}")
        l_l, r_l = j_l
        l_h, r_h = j_h

        # Return a weighted Minikowski sum of the lower and upper compatibility intervals.
        return (
            (1 - theta) * l_l + theta * l_h,
            (1 - theta) * r_l + theta * r_h,
        )

    def plot(self, q_s: Callable[[float], NDArray[np.float64]], angle_unit: Literal["degrees", "radians"], path_type: Literal["linear", "quadratic"], show: bool = True) -> tuple[plt.Figure, tuple[plt.Axes, plt.Axes]]:
        """
        Plot reach-avoid boundaries in (s, w) and acceleration intervals.
        
        Args:
            q_s (Callable[[float], NDArray[np.float64]]): Path function that maps a scalar s in [0, 1] to a point in the configuration space. The function should return a numpy array of shape (N_joints, ) representing the configuration at s.
            angle_unit (Literal["degrees", "radians"]): The unit of angles for the path function.
            path_type (Literal["linear", "quadratic"]): The type of path.
            show (bool): If True, display the plot. If False, return the figure and axes objects for further customization.
            
        Returns:
            tuple: The figure and axes for the squared-velocity and acceleration plots.
        """
        # np.nextafter returns the next representable floating-point value after 1.0 towards -inf, ensuring we don't include s=1 in the plot.
        s_max = min(self._s_max, np.nextafter(1.0, -np.inf))
        if s_max <= self._s_min:
            raise ValueError("The reach-avoid boundaries have no plotting interval below s = 1.")

        # Generate a dense set of s values for plotting the reach-avoid boundaries and acceleration intervals.
        s_values = np.linspace(self._s_min, s_max, 100)
        # Compute the reach-avoid boundaries in terms of w.
        L = np.array([self.L(s) for s in s_values])
        H = np.array([self.H(s) for s in s_values])
        
        # Compute the upper and lower geometric conditions i.e half-lines
        G_l = np.array([self.G_l(s)[0] for s in s_values])
        G_h = np.array([self.G_h(s)[1] for s in s_values])
        # Compute the torque-feasible acceleration intervals at the lower and upper reach-avoid boundaries.
        A_l = [self.A(s, self.L(s), q_s, angle_unit, path_type) if self.L(s) >= 0 else None for s in s_values]
        A_h = [self.A(s, self.H(s), q_s, angle_unit, path_type) if self.H(s) >= 0 else None for s in s_values]
        # Compute the lower and upper compatibility intervals i.e intersections of A(s, L(s)) with G_l(s) and A(s, H(s)) with G_h(s)
        J_l = [self.J_l(s, q_s, angle_unit, path_type) for s in s_values]
        J_h = [self.J_h(s, q_s, angle_unit, path_type) for s in s_values]
        
        # Extract the lower and upper bounds of the compatibility intervals for plotting.
        j_l_low, j_l_high = HelperFunctions.findIntervalEndpoints(J_l)
        j_h_low, j_h_high = HelperFunctions.findIntervalEndpoints(J_h)
        # Extract the lower and upper bounds of the torque-feasible acceleration intervals for plotting.
        a_l_low, a_l_high = HelperFunctions.findIntervalEndpoints(A_l)
        a_h_low, a_h_high = HelperFunctions.findIntervalEndpoints(A_h)

        overlap_low = np.maximum(j_l_low, j_h_low)
        overlap_high = np.minimum(j_l_high, j_h_high)
        overlap_mask = (
            np.isfinite(overlap_low)
            & np.isfinite(overlap_high)
            & (overlap_low <= overlap_high)
        )
        overlap_low = np.where(overlap_mask, overlap_low, np.nan)
        overlap_high = np.where(overlap_mask, overlap_high, np.nan)

        fig, (ax_w, ax_accel) = plt.subplots(1, 2, figsize=(12, 5))
        # Plot the reach-avoid boundaries directly in (s, w) space.
        ax_w.fill_between(
            s_values,
            L,
            H,
            where=(L >= 0) & (H >= L),
            color="lightgray",
            alpha=0.6,
            label="Reach-avoid set",
        )
        ax_w.plot(s_values, H, label="$H(s)$", color="tab:orange")
        ax_w.plot(s_values, L, label="$L(s)$", color="tab:blue")
        ax_w.axhline(0.0, color="black", linewidth=0.8, alpha=0.6)
        ax_w.set(
            xlabel="$s$",
            ylabel="$w = \\dot{s}^2$",
            title="Reach-avoid set in $(s, w)$",
        )
        ax_w.grid(True)
        ax_w.legend()

        # Plot the acceleration intervals in (s, ddot{s}) space.
        finite_accelerations = np.concatenate([
            array[np.isfinite(array)]
            # Only include finite values from the acceleration intervals for plotting.
            for array in (
                G_l, G_h, j_l_low, j_l_high, j_h_low, j_h_high,
                a_l_low, a_l_high, a_h_low, a_h_high,
            )
        ])
        # If there are finite acceleration values, determine the y-axis limits for plotting and fill the areas corresponding to the geometric conditions, compatibility intervals, and torque-feasible acceleration intervals.
        if finite_accelerations.size:
            span = float(np.ptp(finite_accelerations))
            padding = 0.05 * span if span > 0 else 1.0
            u_min = float(np.min(finite_accelerations) - padding)
            u_max = float(np.max(finite_accelerations) + padding)
            
            # Shade the areas corresponding to the half-lines
            # ax_accel.plot(s_values, G_h, color="tab:orange", linestyle="--")
            # ax_accel.fill_between(
            #     s_values, u_min, G_h, color="tab:orange", alpha=0.08,
            #     label="$G_h(s)$",
            # )
            # ax_accel.plot(s_values, G_l, color="tab:blue", linestyle="--")
            # ax_accel.fill_between(
            #     s_values, G_l, u_max, color="tab:blue", alpha=0.08,
            #     label="$G_l(s)$",
            # )
            # Shade the areas corresponding to the torque-feasible acceleration intervals
            # ax_accel.fill_between(
            #     s_values, a_l_low, a_l_high, color="tab:purple", alpha=0.12,
            #     label="$A(s,L(s))$",
            # )
            # ax_accel.fill_between(
            #     s_values, a_h_low, a_h_high, color="tab:brown", alpha=0.12,
            #     label="$A(s,H(s))$",
            # )
            # Shade the areas corresponding to the compatibility intervals
            ax_accel.fill_between(
                s_values, j_l_low, j_l_high, color="tab:green", alpha=0.18,
                label="$J_l(s)$",
            )
            ax_accel.fill_between(
                s_values, j_h_low, j_h_high, color="tab:red", alpha=0.18,
                label="$J_h(s)$",
            )
            # The overlap is a diagnostic: K interpolates between J_l and J_h,
            # so a shared acceleration at both boundaries is not required.
            # ax_accel.fill_between(
            #     s_values,
            #     overlap_low,
            #     overlap_high,
            #     where=overlap_mask,
            #     color="gold",
            #     alpha=0.65,
            #     label="$J_l \\cap J_h$ (shared values)",
            # )
            # ax_accel.set_ylim(y_min, y_max)

        # Solid lines mark lower endpoints; dashed lines mark upper endpoints.
        # ax_accel.plot(s_values, a_l_low, color="tab:purple", linestyle="-",
        #               label="$A(s,L(s))$ lower")
        # ax_accel.plot(s_values, a_l_high, color="tab:purple", linestyle="--",
        #               label="$A(s,L(s))$ upper")
        # ax_accel.plot(s_values, a_h_low, color="tab:brown", linestyle="-",
        #               label="$A(s,H(s))$ lower")
        # ax_accel.plot(s_values, a_h_high, color="tab:brown", linestyle="--",
        #               label="$A(s,H(s))$ upper")
        # These boundary curves indicate which side of each half-line is allowed.
        
        # # These boundary curves indicate the lower and upper endpoints of the compatibility intervals.
        # ax_accel.plot(s_values, j_l_low, color="tab:green", linestyle="-",
        #               label="$J_l(s)$ lower")
        # ax_accel.plot(s_values, j_l_high, color="tab:green", linestyle="--",
        #               label="$J_l(s)$ upper")
        # ax_accel.plot(s_values, j_h_low, color="tab:red", linestyle="-",
        #               label="$J_h(s)$ lower")
        # ax_accel.plot(s_values, j_h_high, color="tab:red", linestyle="--",
        #               label="$J_h(s)$ upper")
        ax_accel.set(xlabel="$s$", ylabel="$\\ddot{s}$", title="Acceleration intervals")
        ax_accel.grid(True)
        ax_accel.legend(ncol=2, fontsize="small")

        fig.tight_layout()
        if show:
            plt.show()
        return fig, (ax_w, ax_accel)
