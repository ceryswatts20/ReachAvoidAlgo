import math
from typing import Callable, Literal
import numpy as np

"""
Generates the parameterised Lagrangian dynamics for robotic manipulators.
Currently supports a 2-link manipulator with revolute joints."""
class ManipulatorDynamics:
    
    GRAVITATIONAL_CONSTANT = 9.81
    
    """
    Initialises the ManipulatorDynamics class with link masses, lengths,
    and start/end joint angles in radians.
    """
    def __init__(self, m, L, type_of_dynamics: str):
        
        self.m = m
        self.L = L
        self.type_of_dynamics = type_of_dynamics
        
    """
    Creates the mass matrix for a 2 Link, revolute joint robotic manipulator with gravity acting on the plane of motion.
    """
    def _mass_matrix_2_rev(self, q: np.ndarray) -> np.ndarray:
        
        m1, m2 = self.m
        L1, L2 = self.L
        # q1 = 1st row, 1st column; q2 = 2nd row, 1st column
        q1, q2 = q[0, 0], q[1, 0]

        M11 = m1 * L1**2 + m2 * (L1**2 + 2 * L1 * L2 * math.cos(q2) + L2**2)
        M12 = m2 * (L1 * L2 * math.cos(q2) + L2**2)
        M21 = M12
        M22 = m2 * L2**2

        return np.array([[M11, M12], [M21, M22]])
    
    def _mass_matrix_2_rev_no_grav(self, q: np.ndarray) -> np.ndarray:
        return self._mass_matrix_2_rev(q)
    
    """
    Create the c vector containing the Coriolis and centripetal torques
    of a 2 Link, revolute joint robotic manipulator with gravity acting on the plane of motion.
    """
    def _c_vector_2_rev(self, q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        
        _, m2 = self.m
        L1, L2 = self.L
        # q1 = 1st row, 1st column; q2 = 2nd row, 1st column
        q1, q2 = q[0, 0], q[1, 0]
        # q1 = 1st row, 1st column; q2 = 2nd row, 1st column
        qdot1, qdot2 = qdot[0, 0], qdot[1, 0]

        c1 = -m2 * L1 * L2 * math.sin(q2) * (2 * qdot1 * qdot2 + qdot2**2)
        c2 = m2 * L1 * L2 * qdot1**2 * math.sin(q2)

        return np.array([[c1], [c2]])
    
    """
    
    """
    def _c_vector_2_rev_no_grav(self, q: np.ndarray, qdot: np.ndarray) -> np.ndarray:
        _, m2 = self.m
        L1, L2 = self.L
        # q1 = 1st row, 1st column; q2 = 2nd row, 1st column
        q1, q2 = q[0, 0], q[1, 0]
        qdot1, qdot2 = qdot[0, 0], qdot[1, 0]
        
        c1 = -m2 * L1 * L2 * math.sin(q2) * (2 * qdot1 * qdot2 + qdot2**2)
        c2 = m2 * L1 * L2 * math.sin(q2) *(qdot1**2 + qdot1 * qdot2)
        
        return np.array([[c1], [c2]])

    """
    Creates the gravitational torque vector for a 2 Link, revolute joint robotic manipulator.
    """
    def _gravitational_vector_2_rev(self, q: np.ndarray) -> np.ndarray:
        m1, m2 = self.m
        L1, L2 = self.L
        # q1 = 1st row, 1st column; q2 = 2nd row, 1st column
        q1, q2 = q[0, 0], q[1, 0]
        g = self.GRAVITATIONAL_CONSTANT

        g1 = (m1 + m2) * L1 * g * math.cos(q1) + m2 * g * L2 * math.cos(q1 + q2)
        g2 = m2 * g * L2 * math.cos(q1 + q2)

        return np.array([[g1], [g2]])
    
    def get_2_rev_dynamics(self, s: float, sdot: float, q_s: Callable, angle_unit: Literal["degrees", "radians"], path_type: Literal["linear", "quadratic"]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
            Generates the path-parameterized Lagrangian dynamics for the 2 Link manipulator with revolute joints.
        """
        if angle_unit not in ("degrees", "radians"):
            raise ValueError("angle_unit must be 'degrees' or 'radians'.")
        
        if angle_unit == "degrees":
            # Convert q_s to radians if it's in degrees
            q_s = lambda s: np.deg2rad(q_s(s))
            
        # Paramterized joint positions and velocities
        if path_type == "linear":
            # Ensure q_start and q_end are column vectors
            q_start = q_s(0).reshape(-1, 1)
            q_end = q_s(1).reshape(-1, 1)
            q_s_dot_path = q_end - q_start
            q = q_start + s * q_s_dot_path
            qdot = q_s_dot_path * sdot
            # print(f"q_start: {q_start}, q_end: {q_end}, q_s_dot_path: {q_s_dot_path}, q: {q}, qdot: {qdot}")
        
        if self.type_of_dynamics == '2rev_no_g':
            M = self._mass_matrix_2_rev_no_grav(q)
            c = self._c_vector_2_rev_no_grav(q, qdot)
            g = np.zeros((2, 1))
        elif self.type_of_dynamics == '2rev_g':
            M = self._mass_matrix_2_rev(q)
            c = self._c_vector_2_rev(q, qdot)
            g = self._gravitational_vector_2_rev(q)
        else:
            raise ValueError(f"Unknown dynamics type: {self.type_of_dynamics}")

        m_s = M @ q_s_dot_path
        c_s = c
        g_s = g

        return m_s, c_s, g_s