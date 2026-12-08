from typing import Callable, Dict, Literal
import numpy as np

from .reach_avoid_set import ReachAvoidSet

class PathSwitching:
    """
    Generates a path for a given start and end point using 2 given paths.
    """

    def __init__(
        self,
        start: np.ndarray,
        end: np.ndarray,
        qAs: Callable,
        qBs: Callable,
        angle_unit: Literal["degrees", "radians"],
        debug: bool = False,
        velocity_tol: float = 1e-2,
    ):
        
        if angle_unit not in ("degrees", "radians"):
            raise ValueError("angle_unit must be 'degrees' or 'radians'.")
        
        self.start = start
        self.end = end
        self._debug = debug
        self.velocity_tol = velocity_tol
        
        if angle_unit == "radians":
            self.qAs = qAs
            self.qBs = qBs
        else:
            self.qAs = lambda s: np.deg2rad(qAs(s))
            self.qBs = lambda s: np.deg2rad(qBs(s))

    def findX1(self, qStart, qEnd, p, theta=np.array([0, 0])):
        direction = qEnd - qStart
        x1 = np.dot(p - qStart - theta, direction) / np.dot(direction, direction)
        return x1

    def pathsIntersect(self, qA: Callable, qB: Callable, point: np.ndarray = None):
        min_q2 = max(min(qA(0)[1], qA(1)[1]), min(qB(0)[1], qB(1)[1]))
        max_q2 = min(max(qA(0)[1], qA(1)[1]), max(qB(0)[1], qB(1)[1]))

        if point is not None:
            point_q2 = point[1]
            return min_q2 <= point_q2 <= max_q2

        return min_q2 <= max_q2

    def validSwichedPath(
        self,
        qStart: np.ndarray,
        qEnd: np.ndarray,
        qA: Callable,
        qB: Callable,
    ):
        if self.pathsIntersect(qA, qB):
            min_q2A = min(qA(0)[1], qA(1)[1])
            min_q2B = min(qB(0)[1], qB(1)[1])
            max_q2A = max(qA(0)[1], qA(1)[1])
            max_q2B = max(qB(0)[1], qB(1)[1])

            min_q2 = min(min_q2A, min_q2B)
            max_q2 = max(max_q2A, max_q2B)

            if min_q2A == min_q2B and max_q2A == max_q2B:
                return self.pathsIntersect(
                    qA, qB, qStart
                ) and self.pathsIntersect(qA, qB, qEnd)
            elif min_q2 <= qStart <= max_q2 and min_q2 <= qEnd <= max_q2:
                for pt, value in {"qStart": qStart, "qEnd": qEnd}:
                    if min_q2A <= pt < min_q2B or max_q2B < pt <= max_q2A:
                        print(f"{value} is on qA")
                    elif min_q2B <= pt < min_q2A or max_q2A < pt <= max_q2B:
                        print(f"{value} is on qB")
                    else:
                        print(
                            f"validSwichedPath error: max_q2A: {max_q2A}, min_q2B: {max_q2B}"
                        )
                return True
            else:
                print("qStart and/or qEnd not within range of given paths:")
                print(f"\t min_q2: {min_q2}, \t max_q2: {max_q2}")
                print(f"\t qStart: {qStart}, \t qEnd: {qEnd}")
                return False
        else:
            print("Paths don't intersect.")
            return False

    def find_overlapping_velocities(
        self,
        qA: Callable,
        qB: Callable,
        switchingPoint: Dict,
        reachAvoidSetA: ReachAvoidSet,
        reachAvoidSetB: ReachAvoidSet,
        boundaries: list,
        tol: float = 1e-10,
        epsilon: float = 1e-8,
    ) -> list[float]:
        
        """
        
            Args:
                qA (Callable): Path A function that takes a scalar input and returns a point in the joint space.
                qB (Callable): Path B function that takes a scalar input and returns a point in the joint space.
                switchingPoint (Dict): The x1 values of the switching point on each path.
                reachAvoidSetA (ReachAvoidSet): Reach-avoid set for path A.
                reachAvoidSetB (ReachAvoidSet): Reach-avoid set for path B.
                boundaries (list): List of upper and lower boundary functions for each path.
                tol (float): Tolerance for zero-length vectors and parallelism.
                epsilon (float): Step size for numerical differentiation.
    
            Returns:
                list[float]: [[x1, min_x2, max_x2], [y1, min_y2, max_y2]] for overlapping velocities.
        """
        
        x1 = switchingPoint["A"]
        y1 = switchingPoint["B"]
        z_A = boundaries[0]
        z_B = boundaries[1]

        direction_A = (qA(x1 + epsilon) - qA(x1 - epsilon)) / (2 * epsilon)
        direction_B = (qB(y1 + epsilon) - qB(y1 - epsilon)) / (2 * epsilon)

        norm_A = float(np.linalg.norm(direction_A))
        norm_B = float(np.linalg.norm(direction_B))

        if norm_A < tol or norm_B < tol:
            print(
                "One or both paths have zero-length tangent vectors at the switching point. Treating as parallel."
            )
            return [[x1, 0, self.velocity_tol], [y1, 0, self.velocity_tol]]

        cos_angle = float(
            np.dot(direction_A, direction_B) / (norm_A * norm_B)
        )

        if np.isclose(cos_angle, 1.0):
            print("Paths are parallel at this point.")
            _, min_x2, max_x2 = reachAvoidSetA.getTargetSet(x1, z_A)
            _, min_y2, max_y2 = reachAvoidSetB.getTargetSet(y1, z_B)

            idx = np.argmax(np.abs(direction_B))
            k = float(direction_A[idx] / direction_B[idx])

            scaled_min_x2 = min_x2 * k
            scaled_max_x2 = max_x2 * k

            overlap_min = max(scaled_min_x2, min_y2)
            overlap_max = min(scaled_max_x2, max_y2)

            if overlap_min > overlap_max:
                raise RuntimeError(
                    f"No overlapping velocities between path A and path B at the switching point {switchingPoint}. "
                    "Paths are parallel but have disjoint velocity ranges."
                )

            X_Ta = [x1, overlap_min / k, overlap_max / k]
            X_Tb = [y1, overlap_min, overlap_max]
            return [X_Ta, X_Tb]
        elif np.isclose(cos_angle, -1.0):
            print("Paths are anti-parallel at this point.")
        else:
            print("Paths are not parallel at this point.")
            return [[x1, 0, self.velocity_tol], [y1, 0, self.velocity_tol]]
