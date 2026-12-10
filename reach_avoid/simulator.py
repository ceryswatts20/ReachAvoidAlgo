import select
from typing import Callable, Set

import numpy as np

from scipy.optimize import minimize, LinearConstraint, fsolve
from .manipulator_dynamics import ManipulatorDynamics

"""
Simulates the system to calculate various system boundaries
"""
class Simulator:
    """
    Initialises Simulator.
    
    Args:
        min_tau (np.ndarray): Minimum joint torques.
        max_tau (np.ndarray): Maximum joint torques.
        manipulator_dynamics_instance (ManipulatorDynamics): Instance of ManipulatorDynamics for dynamics calculations.
    """
    def __init__(self, min_tau: np.ndarray, max_tau: np.ndarray, manipulator_dynamics_instance: ManipulatorDynamics, debug: bool = False):
        
        self.min_tau = min_tau
        self.max_tau = max_tau
        self.dynamics = manipulator_dynamics_instance
        self._debug = debug
    
    """
    Calculates the joint acceleration bounds at a given (x1, x2)
    
    Args:
        x1 (float): The path parameter, [0, 1].
        x2 (float): The path velocity.
        
    Returns:
        tuple[float, float]: The acceleration bounds (L, U).
    """
    def get_accel_bounds(self, x1: float, x2: float) -> tuple[float, float]:
        lower_joint_accels = np.zeros(2)
        upper_joint_accels = np.zeros(2)
        
        m_s, c_s, g_s = self.dynamics.get_2_rev_dynamics(x1, x2)
        
        for i in range(2):
            m_val = m_s[i, 0]
            c_val = c_s[i, 0]
            g_val = g_s[i, 0]
            if m_val > 0:
                lower_joint_accels[i] = (self.min_tau[i] - c_val - g_val) / m_val
                upper_joint_accels[i] = (self.max_tau[i] - c_val - g_val) / m_val
            elif m_val < 0:
                lower_joint_accels[i] = (self.max_tau[i] - c_val - g_val) / m_val
                upper_joint_accels[i] = (self.min_tau[i] - c_val - g_val) / m_val
            else:
                lower_joint_accels[i] = -np.inf
                upper_joint_accels[i] = np.inf
        
        
        L = np.max(lower_joint_accels)
        U = np.min(upper_joint_accels)
        
        return L, U
    
    
    # Define the upper boundary function once to avoid redefining it in the loop
    def _upper_bound_function(self, x2_to_solve, x1):
        L, U= self.get_accel_bounds(x1, x2_to_solve)
        vlc = L - U
        
        return vlc
        
    """
    Calculate the upper boundary values by solving for x2 using fsolve for each x1 in x1_array.

    Args:
        x1_array (np.ndarray): Array of x1 values to solve for.
        initial_x2_guess (float): Initial guess for x2.

    Returns:
        np.ndarray: Array of x2 values corresponding to each x1 in x1_array.
    """
    def calculate_upper_boundary(self, x1_array: np.ndarray, initial_x2_guess: float) -> np.ndarray:
        # Array to store found x2 values
        V_u = np.array([])
        
        # Iterate through each x1 value and solve for x2
        current_x2_guess = initial_x2_guess
        for x1_val in x1_array:
            try:
                # Use fsolve to find x2 where VLC = 0
                x2_found = fsolve(self._upper_bound_function, current_x2_guess, args=(x1_val,),full_output=False, factor=0.1)[0]
                
                # Append the found x2 to the result array
                V_u = np.append(V_u, x2_found)
                
                # Update the initial guess for the next iteration
                current_x2_guess = x2_found
                
            except Exception as e:
                print(f"Warning: fsolve failed to converge for x1 = {x1_val:.3f}.")
                # Optionally, append a NaN or other placeholder
                V_u = np.append(V_u, np.nan)
        
        return V_u
    
    
    def get_double_integrator_dynamics(self, t, x: np.ndarray, direction, u: int | float | Callable) -> np.ndarray:
        # Matrix A (2x2)
        A = np.array([[0, 1],
                      [0, 0]])
        # Matrix B (2x1 column vector)
        B = np.array([0, 1])
        # Ensure x is 1D (SciPy passes a 1D y)
        x = np.asarray(x).reshape(2,)
        
        # Acceleration bounds
        L, U = self.get_accel_bounds(x[0], x[1])
        L = float(L)
        U = float(U)
        # Evaluate u at current x if callable
        u = float(u(t, x) if callable(u) else u)
        
        # Integrating forwards in time
        if direction == 'forward':
            return A @ x + B * (L + u*(U - L))
        # Integrating backwards in time
        elif direction == 'backward':
            return -A @ x - B * (L + u*(U - L))
        else:
            raise ValueError("Simulator.get_double_integrator_dynamics(): Direction must be 'forward' or 'backward' for this function.")
    
    """
    Creates a polynomial approximation P(x1) for a given set, v_data, at x1 using
    constrained least squares, ensuring P(x1_i) <= v_data[i] for all i.
    
    Args:
        x1_data (np.ndarray): Discrete x1 values.
        v_data (np.ndarray): Corresponding x2 values from boundary sets V (e.g., velocity limits).
        degree (int): Degree of the polynomial to fit.
        fit_below_data (bool): If true constrain P <= v_data; otherwise P >= v_data.
    Returns:
        A callable function representing the polynomial and its coefficients.
    """
    @staticmethod
    def _create_constrained_polynomial(
        x1_data: np.ndarray,
        v_data: np.ndarray,
        degree: int,
        fit_below_data: bool = True,
    ):
        # Create the Vandermonde matrix A, where A @ c gives the polynomial values
        A = np.vander(x1_data, degree + 1)
        
        # Define the objective function for least squares with a small regularization term
        func = lambda c, A=A, v_data=v_data: np.sum((v_data - A @ c)**2) + 0.0005 * np.linalg.norm(c)**2

        # Define the linear inequality constraints: A @ c <= v_data
        # This ensures the polynomial is always at or below the data points
        if fit_below_data:
            data_constraint = LinearConstraint(A, lb=-np.inf, ub=v_data)
        else:
            data_constraint = LinearConstraint(A, lb=v_data, ub=np.inf)

        # P(x1) >= 0 
        num_points = np.linspace(x1_data[0], x1_data[-1], 200)
        A_lower = np.vander(num_points, degree + 1)
        # We express P(x1) >= 0 as: 0 <= P(x1) <= infinity
        lower_bound_constraint = LinearConstraint(A_lower, lb=0, ub=np.inf)
        
        # Set the initial coefficients guess for the optimiser to be all zeros
        c_initial = np.zeros((degree + 1 ))
        
        # Perform the constrained optimization
        result = minimize(
            func,
            c_initial,
            args=(A, v_data),
            method="SLSQP",
            constraints=[data_constraint, lower_bound_constraint],
        )
        if not result.success:
            raise RuntimeError(
                f"Constrained polynomial optimization failed: {result.message}"
            )
        
        c_optimal = result.x
        if not np.isfinite(c_optimal).all():
            raise RuntimeError("Constrained polynomial optimization returned non-finite coefficients.")

        tolerance = 1e-8 * max(1.0, float(np.max(np.abs(v_data))))
        fitted = A @ c_optimal
        violation = fitted - v_data if fit_below_data else v_data - fitted
        if np.max(violation) > tolerance:
            raise RuntimeError("Constrained polynomial violates its data-point constraints.")
        if np.min(A_lower @ c_optimal) < -tolerance:
            raise RuntimeError("Constrained polynomial violates its non-negativity constraints.")
        
        # Return both the function and its coefficients
        return lambda x1: np.polyval(c_optimal, x1), c_optimal

    def create_boundary_function(
        self,
        boundary_pts: np.ndarray | Set,
        is_upper: bool,
        lipschitz_const: float,
        x1_pts: np.ndarray = None,
        degree: int = 10,
    ) -> tuple[Callable, np.ndarray]:
        """
        Create a polynomial boundary function with a safety margin.
        
        Fits a polynomial to boundary points and applies a safety margin based on
        the Lipschitz constant. For upper boundaries, the margin pushes the 
        polynomial downward; for lower boundaries, upward.
        
        Args:
            boundary_pts (np.ndarray | Set): Boundary points. Either a numpy array
                of x2 values or a set of (x1, x2) tuples. If set, tuples are 
                automatically sorted and unpacked.
            is_upper (bool): True if boundary_pts is an upper boundary, False if lower.
            lipschitz_const (float): Lipschitz constant for safety margin calculation.
            x1_pts (np.ndarray, optional): x1 coordinate points. Required if 
                boundary_pts is a numpy array. Defaults to None.
            degree (int, optional): Polynomial degree. Defaults to 10.
        
        Returns:
            tuple: A tuple containing:
                - boundary (callable): Adjusted boundary polynomial function.
                - coeffs_adjusted (np.ndarray): Polynomial coefficients with margin applied.
        
        Raises:
            ValueError: If x1_pts is None when boundary_pts is a numpy array.
        
        """
        
        # If boundary_pts is a set
        if isinstance(boundary_pts, set):
            # Convert set of (x1, x2) tuples to 2 arrays of x1 and x2 pts
            x1_pts, boundary_pts = np.array(list(zip(*sorted(boundary_pts))))
            
        # If there are no x1_pts then a polynomial can't be created
        if x1_pts is None:
            raise ValueError("Simulator.create_boundary_function(): x1_pts required when boundary_pts is ndarray")
        
        _, coeffs = self._create_constrained_polynomial(x1_pts, boundary_pts, degree)
        
        # Safety margin based on Lipschitz constant that accounts for the gap between the polynomial approximation and the true VLC. 
        # This is a conservative estimate of how much the function values could change between the sampled points, which helps ensure that our computed boundaries are safe.
        safety_diff = lipschitz_const * (x1_pts[1] - x1_pts[0]) / 2
        
        if self._debug:
            print("Upper boundary" if is_upper else "Lower boundary")
            print(f"Safety_diff: {safety_diff}")
        
        
        coeffs_adjusted = coeffs.copy()
        if is_upper:
            # Subtract safety margin from the constant term of the polynomial to ensure the polynomial is below the upper boundary by at least the safety margin
            coeffs_adjusted[-1] -= safety_diff
        # else:
        #     # Add safety margin to the constant term of the polynomial to ensure the polynomial is above the lower boundary by at least the safety margin
        #     coeffs_adjusted[-1] += safety_diff

        if self._debug:
            print(f"Original coefficients: {coeffs}")
            print(f"Adjusted coefficients: {coeffs_adjusted}")

        # Create the adjusted boundary function with the safety margin
        boundary = lambda x1: np.polyval(coeffs_adjusted, x1)
        
        return boundary, coeffs_adjusted
    
