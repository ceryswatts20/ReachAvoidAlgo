from os import path
from typing import Callable, Dict, Literal
import numpy as np
import matplotlib.pyplot as plt

import HelperFunctions
from ReachAvoidSet import ReachAvoidSet

velocity_tol = 1e-2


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
    ):
        
        if angle_unit not in ("degrees", "radians"):
            raise ValueError("angle_unit must be 'degrees' or 'radians'.")
        
        self.start = start
        self.end = end
        self._debug = debug
        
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
            return [[x1, 0, velocity_tol], [y1, 0, velocity_tol]]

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
            return [[x1, 0, velocity_tol], [y1, 0, velocity_tol]]


class SwitchedPathPlanner:
    """
    Plans and simulates a switched path across two parameterised joint-space
    paths, computing reach-avoid sets and trajectories for each segment.
    """

    def __init__(
        self,
        qAs: Callable,
        qBs: Callable,
        angle_unit: Literal["degrees", "radians"],
        path_types: list[str],
        switching_waypoints: list[np.ndarray],
        theta_A: np.ndarray = None,
        theta_B: np.ndarray = None,
        parameters_file: str = "parameters.txt",
    ):
        """
        Args:
            qAs: Function mapping [0,1] to points on path A in joint space.
            qBs: Function mapping [0,1] to points on path B in joint space.
            angle_unit: Required input unit for q_s and switching_waypoints: "degrees" or "radians".
            path_types: List of path types for [path A, path B].
            switching_waypoints: List of waypoints [start, p1, ..., end defining the switched path.
            theta_A: Optional translation offset for path A segments.
            theta_B: Optional translation offset for path B segments.
            parameters_file: Path to the parameters file for ReachAvoidSet.
        """
        
        if angle_unit not in ("degrees", "radians"):
            raise ValueError("angle_unit must be 'degrees' or 'radians'.")
        
        
        self.theta_A = theta_A if theta_A is not None else np.array([0, 0])
        self.theta_B = theta_B if theta_B is not None else np.array([0, 0])
        
        if angle_unit == "radians":
            self.qAs = qAs
            self.qBs = qBs
            self.waypoints = switching_waypoints
        else:
            self.qAs = lambda s: np.deg2rad(qAs(s))
            self.qBs = lambda s: np.deg2rad(qBs(s))
            self.waypoints = [np.deg2rad(p) for p in switching_waypoints]
            self.theta_A = [np.deg2rad(p) for p in theta_A]
            self.theta_B = [np.deg2rad(p) for p in theta_B]
            
        
        self.path_types = path_types
        self.parameters_file = parameters_file
        self.angle_unit = angle_unit

        self._path_switching = PathSwitching(
            switching_waypoints[0], switching_waypoints[-1], self.qAs, self.qBs, self.angle_unit)

        self.switching_points: list[dict] = []
        self.switched_path: list[list] = []
        self.X_T: dict = {}
        self.trajectories: list = []
        self.R_P: list = []
        self._boundary_functions: dict = {"z_u": [], "z_l": []}

        # Initialised in _setup_reach_avoid_sets
        self.reachAvoidSetA: ReachAvoidSet = None
        self.reachAvoidSetB: ReachAvoidSet = None
        self._z_A: list = None
        self._z_B: list = None

    # ------------------------------------------------------------------
    # Setup helpers
    # ------------------------------------------------------------------

    def _compute_switching_points(self):
        """Converts waypoints to pseudo-state-space x1 coordinates on each path."""
        names = [
            "start",
            *[f"p{i}" for i in range(1, len(self.waypoints) - 1)],
            "end",
        ]
        self.switching_points = [
            {"point": name, "A": None, "B": None} for name in names
        ]

        n = len(self.waypoints)
        for i, p in enumerate(self.waypoints):
            # Assign A coordinate
            if i <= 1:
                self.switching_points[i]["A"] = float(
                    self._path_switching.findX1(self.qAs(0), self.qAs(1), p)
                )
            elif i >= 2 and i <= n - 2:
                self.switching_points[i]["A"] = float(
                    self._path_switching.findX1(
                        self.qAs(0), self.qAs(1), p, self.theta_A
                    )
                )

            # Assign B coordinate
            if i >= 1 and i <= n - 3:
                self.switching_points[i]["B"] = float(
                    self._path_switching.findX1(self.qBs(0), self.qBs(1), p)
                )
            elif i >= n - 2:
                self.switching_points[i]["B"] = float(
                    self._path_switching.findX1(
                        self.qBs(0), self.qBs(1), p, self.theta_B
                    )
                )

        print("Switching points on paths A and B:")
        for sp in self.switching_points:
            print(f"  {sp['point']}: A={sp['A']}, B={sp['B']}")

    def _build_switched_path(self):
        """Determines path alternation (A/B) for each segment."""
        start_path = "A" if self.switching_points[0]["A"] is not None else "B"
        self.switched_path = []
        for i in range(len(self.switching_points) - 1):
            offset = 0 if start_path == "A" else 1
            current_path = "A" if (i + offset) % 2 == 0 else "B"
            seg_start = self.switching_points[i][current_path]
            seg_end = self.switching_points[i + 1][current_path]
            self.switched_path.append([seg_start, seg_end, current_path])
        print(f"Switched path: {self.switched_path}")

    def _setup_reach_avoid_sets(self):
        """Instantiates ReachAvoidSet objects and computes boundary functions."""
        self.reachAvoidSetA = ReachAvoidSet(
            self.parameters_file, self.qAs, self.path_types[0], angle_unit="degrees"
        )
        self.reachAvoidSetB = ReachAvoidSet(
            self.parameters_file, self.qBs, self.path_types[1], angle_unit="degrees"
        )

        lipschitz_A = self.reachAvoidSetA.lipschitz_const
        lipschitz_B = self.reachAvoidSetB.lipschitz_const
        simA = self.reachAvoidSetA.simulator
        simB = self.reachAvoidSetB.simulator

        X_Ta = self.reachAvoidSetA.getTargetSet(1)
        X_Tb = self.reachAvoidSetB.getTargetSet(1)
        print(f"X_Ta: {X_Ta}\nX_Tb: {X_Tb}")

        R_A = self.reachAvoidSetA.compute(X_Ta)
        R_B = self.reachAvoidSetB.compute(X_Tb)

        z_u_A, _ = simA.create_boundary_function(R_A["Z_u"], True, lipschitz_A)
        z_l_A, _ = simA.create_boundary_function(R_A["Z_l"], False, lipschitz_A)
        z_u_B, _ = simB.create_boundary_function(R_B["Z_u"], True, lipschitz_B)
        z_l_B, _ = simB.create_boundary_function(R_B["Z_l"], False, lipschitz_B)

        self._z_A = [z_u_A, z_l_A]
        self._z_B = [z_u_B, z_l_B]
        self._R_A = R_A
        self._R_B = R_B
        self._X_Ta = X_Ta
        self._X_Tb = X_Tb

    def _compute_target_sets(self):
        """Computes target sets for each path segment via overlapping velocities."""
        self.X_T = {"Start": [[0, 0, 0]], "End": []}

        for i in range(1, len(self.switching_points) - 1):
            x_Ta, x_Tb = self._path_switching.find_overlapping_velocities(
                self.qAs,
                self.qBs,
                self.switching_points[i],
                self.reachAvoidSetA,
                self.reachAvoidSetB,
                [self._z_A, self._z_B],
            )
            if self.switched_path[i - 1][2] == "A":
                self.X_T["Start"].append(x_Tb)
                self.X_T["End"].append(x_Ta)
            elif self.switched_path[i - 1][2] == "B":
                self.X_T["Start"].append(x_Ta)
                self.X_T["End"].append(x_Tb)
            else:
                raise ValueError(
                    f"Invalid path type for segment {i}: {self.switched_path[i][2]}"
                )
            print(f"X_T{i}a: {x_Ta}\nX_T{i}b: {x_Tb}")

        # Final segment ends at rest
        last_seg = self.switched_path[-1]
        last_sp = self.switching_points[-1]
        if last_seg[2] == "A":
            self.X_T["End"].append([last_sp["A"], 0, velocity_tol])
        elif last_seg[2] == "B":
            self.X_T["End"].append([last_sp["B"], 0, velocity_tol])
        else:
            raise ValueError(f"Invalid path type for final segment: {last_seg[2]}")

        print(f"X_T = {self.X_T}")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def _validate_geometry(self):
        """Checks geometric feasibility of the switched path."""
        ps = self._path_switching

        if ps.pathsIntersect(self.qAs, self.qBs):
            print("Paths qA and qB intersect in the joint space.")

        if not ps.validSwichedPath(
            self.waypoints[0], self.waypoints[-1], self.qAs, self.qBs
        ):
            raise ValueError("Switched path start/end are not geometrically feasible.")

        for sp in self.switching_points:
            if sp["A"] is not None:
                point_on_A = self.qAs(sp["A"])
                if ps.pathsIntersect(self.qAs, self.qBs, point_on_A):
                    print(
                        f"Paths qA and qB intersect at {sp['point']} on path A."
                    )
            if sp["B"] is not None:
                point_on_B = self.qBs(sp["B"])
                if ps.pathsIntersect(self.qAs, self.qBs, point_on_B):
                    print(
                        f"Paths qA and qB intersect at {sp['point']} on path B."
                    )

    # ------------------------------------------------------------------
    # Trajectory computation
    # ------------------------------------------------------------------

    def _compute_trajectories(self):
        """Computes the reach-avoid set and trajectory for each path segment."""
        simA = self.reachAvoidSetA.simulator
        simB = self.reachAvoidSetB.simulator
        lipschitz_A = self.reachAvoidSetA.lipschitz_const
        lipschitz_B = self.reachAvoidSetB.lipschitz_const

        x0_list = []
        x_end_list = []

        for i, seg in enumerate(self.switched_path):
            x0 = [seg[0], 0]
            x_end = [seg[1], 0]
            x0_list.append(x0)
            x_end_list.append(x_end)
            print(f"x0_{i+1}: {x0}\tx_end_{i+1}: {x_end}")

            end_target = self.X_T["End"][i]
            path = seg[2]

            if path == "A":
                print(f"Computing trajectory for segment {i+1} on path A...")
                R_seg = self.reachAvoidSetA.compute(
                    end_target, [self._z_A[0], self._z_A[1]]
                )
                z_u_seg = simA.create_boundary_function(
                    R_seg["Z_u"], True, lipschitz_A
                )[0]
                z_l_seg = simA.create_boundary_function(
                    R_seg["Z_l"], False, lipschitz_A
                )[0]
            elif path == "B":
                print(f"Computing trajectory for segment {i+1} on path B...")
                R_seg = self.reachAvoidSetB.compute(end_target, self._z_B)
                z_u_seg = simB.create_boundary_function(
                    R_seg["Z_u"], True, lipschitz_B
                )[0]
                z_l_seg = simB.create_boundary_function(
                    R_seg["Z_l"], False, lipschitz_B
                )[0]
            else:
                raise ValueError(
                    f"Invalid path type for segment {i+1}: {path}"
                )

            self.R_P.append(R_seg)
            self._boundary_functions["z_u"].append(z_u_seg)
            self._boundary_functions["z_l"].append(z_l_seg)

            u = lambda t, x, _zu=z_u_seg, _zl=z_l_seg: HelperFunctions.basicController(
                t, x, _zu, _zl
            )
            events = [x_end[0], z_u_seg, z_l_seg]

            reach_calc = (
                self.reachAvoidSetA.reach_calc
                if path == "A"
                else self.reachAvoidSetB.reach_calc
            )
            traj = reach_calc.integrate(
                x0, u, events=events, direction="forward"
            )
            self.trajectories.append(traj)
            print(f"Trajectory {i+1} completed.")

    # ------------------------------------------------------------------
    # Plotting
    # ------------------------------------------------------------------

    def _plot(self):
        """Plots reach-avoid sets and trajectories for all segments."""
        n_segs = len(self.switched_path)
        n_rows = (n_segs // 2) + 1  # +1 header row, ceiling for segments
        fig, axes = plt.subplots(n_rows, 2, figsize=(12, 4 * n_rows))

        self.reachAvoidSetA.plot(
            True,
            False,
            False,
            self._X_Ta,
            self._R_A,
            title=r"Reach-Avoid Set $\mathcal{R}(\mathcal{X}_T^A)$",
            ax=axes[0, 0],
        )
        self.reachAvoidSetB.plot(
            True,
            False,
            False,
            self._X_Tb,
            self._R_B,
            title=r"Reach-Avoid Set $\mathcal{R}(\mathcal{X}_T^B)$",
            ax=axes[0, 1],
        )

        for i, seg in enumerate(self.switched_path):
            ax = axes[(i // 2) + 1, i % 2]
            end_target = self.X_T["End"][i]
            ras = (
                self.reachAvoidSetA if seg[2] == "A" else self.reachAvoidSetB
            )
            ras.plot(
                True,
                False,
                False,
                end_target,
                self.R_P[i],
                self.trajectories[i],
                f"Trajectory for Path Segment {i+1}",
                ax,
            )

        plt.tight_layout()
        plt.show()

    # ------------------------------------------------------------------
    # Public entry point
    # ------------------------------------------------------------------

    def run(self):
        """Runs the full switched path planning pipeline."""
        self._compute_switching_points()
        self._build_switched_path()
        self._validate_geometry()
        self._setup_reach_avoid_sets()
        self._compute_target_sets()
        self._compute_trajectories()
        self._plot()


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