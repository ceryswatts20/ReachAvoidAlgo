from typing import Callable, Set

import matplotlib.pyplot as plt
import numpy as np

from .reach_avoid_set import ReachAvoidSet
from .reach_avoid_set import HelperFunctions


class ReachAvoidAccelerationBoundaries:
    """Express reach-avoid and acceleration boundaries in w = s_dot^2.

    The ReachAvoidSet must have completed compute() before this class is created.
    """

    def __init__(self, reach_avoid_set: ReachAvoidSet):
        if not isinstance(reach_avoid_set, ReachAvoidSet):
            raise TypeError("reach_avoid_set must be a ReachAvoidSet instance.")
        if (
            reach_avoid_set.ras is None
            or "Z_u" not in reach_avoid_set.ras
            or "Z_l" not in reach_avoid_set.ras
        ):
            raise RuntimeError(
                "ReachAvoidSet.compute() must be called before creating "
                "ReachAvoidAccelerationBoundaries."
            )

        self._simulator = reach_avoid_set.simulator
        lipschitz_const = float(reach_avoid_set.lipschitz_const)
        if not np.isfinite(lipschitz_const) or lipschitz_const < 0:
            raise ValueError("ReachAvoidSet must provide a finite, non-negative Lipschitz constant.")

        self.w_ras = {
            "H": self._to_w(reach_avoid_set.ras["Z_u"]),
            "L": self._to_w(reach_avoid_set.ras["Z_l"]),
        }
        self._s_min = max(
            min(point[0] for point in self.w_ras["H"]),
            min(point[0] for point in self.w_ras["L"]),
        )
        self._s_max = min(
            max(point[0] for point in self.w_ras["H"]),
            max(point[0] for point in self.w_ras["L"]),
        )
        if self._s_min >= self._s_max:
            raise ValueError("Z_u and Z_l must overlap over a non-zero s interval.")
        
        # Create polynomial approximations of the upper and lower reach-avoid boundaries in terms of w.
        self._H, self._H_coeffs = self._simulator.create_boundary_function(
            set(self.w_ras["H"]),
            is_upper=True,
            lipschitz_const=lipschitz_const,
        )
        self._L, self._L_coeffs = self._simulator.create_boundary_function(
            set(self.w_ras["L"]),
            is_upper=False,
            lipschitz_const=lipschitz_const,
        )

    @staticmethod
    def _to_w(points: Set[tuple]) -> list[tuple[float, float]]:
        """
        Convert reach-avoid boundaries from (s, velocity) to (s, w = velocity^2) and sort by s.

        Args:
            points (Set[tuple]): Reach-avoid set boundary points in (s, velocity).

        Raises:
            ValueError: Boundary points must be non-empty, finite, and contain non-negative velocities to convert to w.

        Returns:
            list[tuple[float, float]]: s, w pairs sorted by s, where w = velocity^2.
        """
        
        if not points:
            raise ValueError("Reach-avoid boundaries must not be empty.")

        values = np.asarray(list(points), dtype=float)
        if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
            raise ValueError("Each reach-avoid boundary must contain finite (s, velocity) points.")
        
        if np.any(values[:, 1] < -1e-10):
            raise ValueError("Reach-avoid velocities must be non-negative to convert to w.")

        values[:, 1] = np.maximum(values[:, 1], 0.0) ** 2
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
        if not np.isfinite(s) or s < self._s_min or s > self._s_max:
            raise ValueError(
                f"s must be finite and within [{self._s_min}, {self._s_max}]."
            )
        return s
    
    def H(self, s: float) -> float:
        """Return the upper reach-avoid boundary in w."""
        return float(np.polyval(self._H_coeffs, self._validate_s(s)))

    def L(self, s: float) -> float:
        """Return the lower reach-avoid boundary in w."""
        return float(np.polyval(self._L_coeffs, self._validate_s(s)))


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
        s = self._validate_s(s)
        G_l = lambda s: float(np.polyval(np.polyder(self._L_coeffs), s) / 2)
        
        return G_l(s), np.inf

    def G_h(self, s: float) -> tuple[float, float]:
        """
        Return the upper half-line geometric condition - (-infinity, H'(s)/2].
        
        Args:
            s (float): The path position.
            
        Raises:
            ValueError: If s is not finite or outside the range of [s_min, s_max].
        
        Returns:
            tuple[float, float]: The upper half-line geometric condition (-infinity, H'(s)/2] at s.
        """
        s = self._validate_s(s)
        G_h = lambda s: float(np.polyval(np.polyder(self._H_coeffs), s) / 2)
        
        return -np.inf, G_h(s)
    
    def A(self, s: float, w: float) -> tuple[float, float] | None:
        """
        Find the torque-feasible acceleration interval at (s, w).
        
        Args:
            s (float): The path position.
            w (float): The squared path velocity (w = s_dot^2).
            
        Raises:
            ValueError: If w is not finite or negative.
            
        Returns:
            tuple[float, float] | None: The torque-feasible acceleration interval (min_u, max_u) at (s, w), or None if no feasible acceleration exists.
        """
        s = self._validate_s(s)
        w = float(w)
        
        if not np.isfinite(w) or w < 0:
            raise ValueError("w must be a finite, non-negative value.")

        # Simulator uses path velocity; convert from w = s_dot^2.
        min_u, max_u = self._simulator.get_accel_bounds(s, float(np.sqrt(w)))
        if min_u > max_u:
            print(f"Warning: No torque-feasible acceleration at (s={s}, w={w}).")
            return None
        
        return float(min_u), float(max_u)
    
    def J_l(self, s: float) -> tuple[float, float] | None:
        """
        Find the lower compatibility interval - A(s, L(s)) intersected with G_l(s)
        
        Args:
            s (float): The path position.
        
        Raises:
            ValueError: If s is not finite or outside the range of [s_min, s_max].
        
        Returns:
            tuple[float, float] | None: The lower compatibility interval (l_l, r_l) at s, or None if no feasible acceleration exists.
        """
        s = self._validate_s(s)
        # If L(s) < 0, then the lower reach-avoid boundary is below the path, and no feasible acceleration exists.
        # If H(s) <= L(s), then the reach-avoid set is empty at this s, and no feasible acceleration exists.
        if self.L(s) < 0 or self.H(s) <= self.L(s):
            return None
        
        return HelperFunctions.findIntervalIntersection(self.A(s, self.L(s)), self.G_l(s))

    def J_h(self, s: float) -> tuple[float, float] | None:
        """
        Find the upper compatibility interval - A(s, H(s)) intersected with G_h(s)
        
        Args:
            s (float): The path position.
        
        Raises:
            ValueError: If s is not finite or outside the range of [s_min, s_max].
        
        Returns:
            tuple[float, float] | None: The upper compatibility interval (l_h, r_h) at s, or None if no feasible acceleration exists.
        """
        s = self._validate_s(s)
        # If H(s) < 0, then the upper reach-avoid boundary is below the path, and no feasible acceleration exists.
        # If H(s) <= L(s), then the reach-avoid set is empty at this s, and no feasible acceleration exists.
        if self.H(s) < 0 or self.H(s) <= self.L(s):
            return None
        
        return HelperFunctions.findIntervalIntersection(self.A(s, self.H(s)), self.G_h(s))

    def K(self, s: float, w: float) -> tuple[float, float] | None:
        """
        Find the admissible controller values (i.e u) throughout the compatibility intervals.

        Args:
            s (float): The path position.
            w (float): The squared path velocity (w = s_dot^2).

        Raises:
            ValueError: If s is not finite or outside the range of [s_min, s_max], or if w is not finite or outside the range of [L(s), H(s)].

        Returns:
            tuple[float, float] | None: The admissible controller values (lower, upper) at (s, w), or None if no feasible controller exists.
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
        j_l = self.J_l(s)
        j_h = self.J_h(s)
        if j_l is None or j_h is None:
            return None
        l_l, r_l = j_l
        l_h, r_h = j_h

        # Return a weighted Minikowski sum of the lower and upper compatibility intervals.
        return (
            (1 - theta) * l_l + theta * l_h,
            (1 - theta) * r_l + theta * r_h,
        )

    def plot(self, show: bool = True):
        """
        Plot reach-avoid boundaries in (x1, x2) and acceleration intervals.
        
        Args:
            show (bool): If True, display the plot. If False, return the figure and axes objects for further customization.
            
        Returns:
            tuple[matplotlib.figure.Figure, tuple[matplotlib.axes.Axes, matplotlib.axes.Axes]]: The figure and axes objects for the reach-avoid set and acceleration intervals.
        """
        # np.nextafter returns the next representable floating-point value after 1.0 towards -inf, ensuring we don't include s=1 in the plot.
        s_max = min(self._s_max, np.nextafter(1.0, -np.inf))
        if s_max <= self._s_min:
            raise ValueError("The reach-avoid boundaries have no plotting interval below s = 1.")

        # Generate a dense set of s values for plotting the reach-avoid boundaries and acceleration intervals.
        s_values = np.linspace(self._s_min, s_max, 100)
        # Compute the reach-avoid boundaries in terms of w and the corresponding x2 values for plotting.
        L = np.array([self.L(s) for s in s_values])
        H = np.array([self.H(s) for s in s_values])
        lower_x2 = np.sqrt(np.maximum(L, 0.0))
        upper_x2 = np.where(H >= 0.0, np.sqrt(np.maximum(H, 0.0)), np.nan)
        
        # Compute the upper and lower geometric conditions i.e half-lines
        G_l = np.array([self.G_l(s)[0] for s in s_values])
        G_h = np.array([self.G_h(s)[1] for s in s_values])
        # Compute the torque-feasible acceleration intervals at the lower and upper reach-avoid boundaries.
        A_l = [self.A(s, self.L(s)) if self.L(s) >= 0 else None for s in s_values]
        A_h = [self.A(s, self.H(s)) if self.H(s) >= 0 else None for s in s_values]
        # Compute the lower and upper compatibility intervals i.e intersections of A(s, L(s)) with G_l(s) and A(s, H(s)) with G_h(s)
        J_l = [self.J_l(s) for s in s_values]
        J_h = [self.J_h(s) for s in s_values]
        
        # Extract the lower and upper bounds of the compatibility intervals for plotting.
        j_l_low, j_l_high = HelperFunctions.findIntervalEndpoints(J_l)
        j_h_low, j_h_high = HelperFunctions.findIntervalEndpoints(J_h)
        # Extract the lower and upper bounds of the torque-feasible acceleration intervals for plotting.
        a_l_low, a_l_high = HelperFunctions.findIntervalEndpoints(A_l)
        a_h_low, a_h_high = HelperFunctions.findIntervalEndpoints(A_h)
        

        fig, (ax_state, ax_accel) = plt.subplots(1, 2, figsize=(12, 5))
        # Plot the reach-avoid boundaries in (x1, x2) space.
        ax_state.fill_between(
            s_values,
            lower_x2,
            upper_x2,
            where=(L >= 0) & (H >= L),
            color="lightgray",
            alpha=0.6,
        )
        ax_state.plot(s_values, upper_x2, label="$\\sqrt{H(s)}$")
        ax_state.plot(s_values, lower_x2, label="$\\sqrt{L(s)}$")
        ax_state.set(
            xlabel="$x_1 = s$",
            ylabel="$x_2 = \\dot{s}$",
            title="Reach-avoid set in $(x_1, x_2)$",
        )
        ax_state.grid(True)
        ax_state.legend()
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
            y_min = float(np.min(finite_accelerations) - padding)
            y_max = float(np.max(finite_accelerations) + padding)
            
            # Shade the areas corresponding to the half-lines
            ax_accel.fill_between(
                s_values, G_l, y_max, color="tab:blue", alpha=0.08,
                label="$G_l(s)$",
            )
            ax_accel.fill_between(
                s_values, y_min, G_h, color="tab:orange", alpha=0.08,
                label="$G_h(s)$",
            )
            # Shade the areas corresponding to the compatibility intervals
            ax_accel.fill_between(
                s_values, j_l_low, j_l_high, color="tab:green", alpha=0.25,
                label="$J_l(s)$",
            )
            ax_accel.fill_between(
                s_values, j_h_low, j_h_high, color="tab:red", alpha=0.25,
                label="$J_h(s)$",
            )
            # Shade the areas corresponding to the torque-feasible acceleration intervals
            ax_accel.fill_between(
                s_values, a_l_low, a_l_high, color="tab:purple", alpha=0.12,
                label="$A(s,L(s))$",
            )
            ax_accel.fill_between(
                s_values, a_h_low, a_h_high, color="tab:brown", alpha=0.12,
                label="$A(s,H(s))$",
            )
            ax_accel.set_ylim(y_min, y_max)
            
        # Plot the half-lines representing the geometric conditions G_l(s) and G_h(s).
        ax_accel.plot(s_values, G_l, color="tab:blue", linestyle="--")
        ax_accel.plot(s_values, G_h, color="tab:orange", linestyle="--")
        ax_accel.set(xlabel="$s$", ylabel="$\\ddot{s}$", title="Acceleration intervals")
        ax_accel.grid(True)
        ax_accel.legend()

        fig.tight_layout()
        if show:
            plt.show()
        return fig, (ax_state, ax_accel)
