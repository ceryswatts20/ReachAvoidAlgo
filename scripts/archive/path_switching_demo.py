from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import reach_avoid.helper_functions as HelperFunctions
from reach_avoid.path_switching import PathSwitching
from reach_avoid.reach_avoid_set import ReachAvoidSet

PARAMETERS_FILE = Path(__file__).resolve().parents[2] / "data" / "parameters.txt"

if __name__ == "__main__":
    try:
        # Given paths
        qA_start = np.array([0, 0])
        qA_end = np.array([108, 108])
        qAs = lambda s: qA_start + s * (qA_end - qA_start)
        qB_start = np.array([108, 108])
        qB_end = np.array([216, 0])
        # qB(s) = -qA(s) + theta (216 degrees)
        qBs = lambda s: qB_start + s * (qB_end - qB_start)
        # Dummy path used to test parallel paths method
        qCs = lambda s : qA_start + s * (qA_end/2 - qA_start)
        
        # Swithing path points in joint space
        start = np.array([27, 27])
        end = np.array([256.5, 13.5])
        
        pathSwitching = PathSwitching(
            start,
            end,
            qAs,
            qBs,
            angle_unit="degrees",
        )
        
        # TODO: Find switching points automatically.
        # Desired switching points (on path A, on path B)
        # 1st switching point
        p1 = np.array([108, 108])
        # 2nd switching point
        p2 = np.array([162, 54])
        # 3rd switching point
        p3 = np.array([189, 81])
        # Switching path
        qSwitch = [start, p1, p2, p3, end]
        
        # 3rd segment: qA(s) + thetaA
        thetaA = np.array([108, 0])
        # 4th segment: qB(s) + thetaB
        thetaB = np.array([54, 0])
        
        names = ["start", "p1", "p2", "p3", "end"]
        switching_points = [{"point": name, "A": None, "B": None} for name in names]
        # Convert path switching points to psuedo-state space
        for i, p in enumerate(qSwitch):
            if i == 0 or i == 1:
                switching_points[i]["A"] = float(pathSwitching.findX1(qA_start, qA_end, p))
            elif i == 2 or i == 3:
                switching_points[i]["A"] = float(pathSwitching.findX1(qA_start, qA_end, p, thetaA))

            if i == 1 or i == 2:
                switching_points[i]["B"] = float(pathSwitching.findX1(qB_start, qB_end, p))
            elif i == 3 or i == 4:
                switching_points[i]["B"] = float(pathSwitching.findX1(qB_start, qB_end, p, thetaB))
            
        print("Switching points on paths A and B:")
        for sp in switching_points:
            print(f"{sp['point']}: A: {sp['A']}, B: {sp['B']}")
            
        ################################################################
        ### Check points geometrically intersect in the joint space. ###
        ################################################################
        # Check if qA and qB intersect in the joint space
        if pathSwitching.pathsIntersect(qAs, qBs):
            print("Paths qA and qB intersect in the joint space.")
        # Check if proposed switched path start and end points are feasible
        if not pathSwitching.validSwichedPath(start, end, qAs, qBs):
            exit()
        # Check if the path segments geometrically interset (the switching point).
        for sp in switching_points:
            if sp["A"] is not None:
                point_on_A = qAs(sp["A"])
                if pathSwitching.pathsIntersect(qAs, qBs, point_on_A):
                    print(f"Paths qA and qB intersect at {sp['point']} on path A.")
            
            if sp["B"] is not None:
                point_on_B = qBs(sp["B"])
                if pathSwitching.pathsIntersect(qAs, qBs, point_on_B):
                    print(f"Paths qA and qB intersect at {sp['point']} on path B.")
        
        # Define path segments dynamically based on starting path
        # If START is on A -> segment order should be A, B, A, B
        # If START is on B -> segment order should be B, A, B, A
        # P1: START -> p1 on A
        # P2: p1 -> p2 on B
        # P3: p2 -> p3 on A
        # P4: p3 -> end on B
        # Determine if START is on path A or B
        start_path = "A" if switching_points[0]["A"] is not None else "B"
        # Build switched path by alternating between A and B at each switching point
        switched_path = []
        for i in range(len(switching_points) - 1):
            # Offset alternation to respect the starting path
            offset = 0 if start_path == "A" else 1
            # Use path A if (i + offset) is even, otherwise use path B
            # This alternates between paths, starting with start_path
            current_path = "A" if (i + offset) % 2 == 0 else "B"

            # Get the x1 coordinates for segment endpoints on current path.
            start = switching_points[i][current_path]
            end = switching_points[i+1][current_path]
            
            switched_path.append([start, end, current_path])
        
        print(f"switched path: {switched_path}")
        
        # Calculate the reach-avoid set for given paths - used to create path segment target sets
        reachAvoidSetA = ReachAvoidSet(PARAMETERS_FILE, qAs, angle_unit="degrees")
        reachAvoidSetB = ReachAvoidSet(PARAMETERS_FILE, qBs, angle_unit="degrees")
        reachAvoidSetC = ReachAvoidSet(PARAMETERS_FILE, qCs, angle_unit="degrees")
        lipschitz_A = reachAvoidSetA.lipschitz_const
        lipschitz_B = reachAvoidSetB.lipschitz_const
        lipschitz_C = reachAvoidSetC.lipschitz_const
        simA = reachAvoidSetA.simulator
        simB = reachAvoidSetB.simulator
        simC = reachAvoidSetC.simulator
        # Create target sets
        X_Ta = reachAvoidSetA.getTargetSet(1)
        X_Tb = reachAvoidSetB.getTargetSet(1)
        X_Tc = reachAvoidSetC.getTargetSet(1)
        print(f"X_Ta: {X_Ta} \nX_Tb: {X_Tb}")
        # Compute the reach avoid set
        R_A = reachAvoidSetA.compute(X_Ta)
        R_B = reachAvoidSetB.compute(X_Tb)
        R_C = reachAvoidSetC.compute(X_Tc)
        # Create boundary functions for reach-avoid set A
        z_u_A, _ = simA.create_boundary_function(R_A['Z_u'], True, lipschitz_A)
        z_l_A, _ = simA.create_boundary_function(R_A['Z_l'], False, lipschitz_A)
        z_A = [z_u_A, z_l_A]
        # Create boundary functions for reach-avoid set B
        z_u_B, _ = simB.create_boundary_function(R_B['Z_u'], True, lipschitz_B)
        z_l_B, _ = simB.create_boundary_function(R_B['Z_l'], False, lipschitz_B)
        z_B = [z_u_B, z_l_B]
        # Create boundary functions for reach-avoid set C
        z_u_C, _ = simC.create_boundary_function(R_C['Z_u'], True, lipschitz_C)
        z_l_C, _ = simC.create_boundary_function(R_C['Z_l'], False, lipschitz_C)
        z_C = [z_u_C, z_l_C]
        
        # Create target sets for each path segment
        X_T = {"Start": [[0,0,0]], "End": []}
        # Loop through the switching points excluding START and END
        # range(1, len(switching_points)-1) -> 1 to len(switching_points)-2
        for i in range(1, len(switching_points) - 1):
            # For each switching point, find the overlapping velocity range for the paths that intersect at that point to create the target set for the path segment.
            x_Ta, x_Tb = pathSwitching.find_overlapping_velocities(qAs, qBs, switching_points[i], reachAvoidSetA, reachAvoidSetB, [z_A, z_B])
            # If the path segment is on path A, use X_Ta as the target set
            if switched_path[i-1][2] == "A":
                # Target set for the start of the next path segment
                X_T["Start"].append(x_Tb)
                # Target set for the end of path segment
                X_T["End"].append(x_Ta)
            # If the path segment is on path B, use X_Tb as the target set
            elif switched_path[i-1][2] == "B":
                # Target set for the start of the next path segment
                X_T["Start"].append(x_Ta)
                # Target set for the end of path segment
                X_T["End"].append(x_Tb)
            else:
                raise ValueError(f"Invalid path segment {i} path type: {switched_path[i][2]}")
            print(f"X_T{i}a: {x_Ta} \nX_T{i}b: {x_Tb}")
            
            # For testing parallel paths method
            # xta1, xtc = find_overlapping_velocities(qAs, qCs, switching_points[i], reachAvoidSetA, reachAvoidSetC, [z_A, z_C])
            # print(f"X_T{i}a1: {xta1} \nX_T{i}c: {xtc}")
            
        # Create target set for final path segment, which is always x2=0 as we want to end at rest.
        if switched_path[-1][2] == "A":
            X_T["End"].append([switching_points[4]["A"], 0, pathSwitching.velocity_tol])
        elif switched_path[-1][2] == "B":
            X_T["End"].append([switching_points[4]["B"], 0, pathSwitching.velocity_tol])
        else:
            raise ValueError(f"Invalid path segment {i} path type: {switched_path[i][2]}")
        print(f"X_T = {X_T}")
        
        # Plot all path-switching trajectories on 1 figure.
        fig, axes = plt.subplots(3, 2)
        # Reach Avoid Set A
        reachAvoidSetA.plot(True, False, False, X_Ta, R_A, title= "Reach-Avoid Set $\\mathcal{R}(\\mathcal{X}_T^A)$",ax=axes[0, 0])
        # # Reach Avoid Set B
        reachAvoidSetB.plot(True, False, False, X_Tb, R_B, title="Reach-Avoid Set $\\mathcal{R}(\\mathcal{X}_T^B)$", ax=axes[0, 1])
        
        # Path segments
        R_P = []
        # Path segment initial states, end states, and boundary functions
        x0 = []
        x_end = []
        # TODO: Dictionary or lists to store boundary functions???
        z_u = []
        z_l = []
        z = {'z_u': [], 'z_l': []}
        # Trajectories for each path segment
        trajectories = []
        # Compute the trajectory for each path segment
        for i in range(len(switched_path)):
            # Compute the initial state for each path segment, starting at minimum velocity
            x0.append([switched_path[i][0], 0])
            # Compute the end state for each path segment, at rest (x2=0)
            x_end.append([switched_path[i][1], 0])
            print(f"x0_{i+1}: {x0[i]} \tx_end_{i+1}: {x_end[i]}")
            
            # Check if the path segment is on path A or B
            # Compute the path segment reach-avoid set
            # Create boundary functions for the path segment's reach-avoid set
            if switched_path[i][2] == "A":
                print(f"Computing trajectory for path segment {i+1} on path A...")
                R_P.append(reachAvoidSetA.compute(X_T["End"][i], [z_u_A, z_l_A]))
                z_u.append(simA.create_boundary_function(R_P[i]['Z_u'], True, lipschitz_A)[0])
                z_l.append(simA.create_boundary_function(R_P[i]['Z_l'], False, lipschitz_A)[0])
            elif switched_path[i][2] == "B":
                print(f"Computing trajectory for path segment {i+1} on path B...")
                R_P.append(reachAvoidSetB.compute(X_T["End"][i], z_B))
                z_u.append(simB.create_boundary_function(R_P[i]['Z_u'], True, lipschitz_B)[0])
                z_l.append(simB.create_boundary_function(R_P[i]['Z_l'], False, lipschitz_B)[0])
            else:
                raise ValueError(f"Invalid path segment {i+1} path type: {switched_path[i][2]}")
            # Add to boundary function to dictionary
            z['z_u'].append(z_u[i])
            z['z_l'].append(z_l[i])
            
            # Create controller for each path segment's trajectory
            u = lambda t, x: HelperFunctions.basicController(t, x, z_u[i], z_l[i])
            # Define the stop events for each path segment's trajectory
            events = [x_end[i][0], z_u[i], z_l[i]]
            # Compute the trajectory using the computed control input
            if switched_path[i][2] == "A":
                trajectories.append(reachAvoidSetA.reach_calc.integrate(x0[i], u, events=events, direction='forward'))
            elif switched_path[i][2] == "B":
                trajectories.append(reachAvoidSetB.reach_calc.integrate(x0[i], u, events=events, direction='forward'))
            else:
                raise ValueError(f"Invalid path segment {i+1} path type: {switched_path[i][2]}")
            print(f"Trajectory {i+1} completed.")
            
            # Plot the path segment
            if switched_path[i][2] == "A":
                reachAvoidSetA.plot(True, False, False, X_T["End"][i], R_P[i], trajectories[i], f"Trajectory for Path Segment {i+1}", axes[(i//2)+1, i%2])
                # reachAvoidSetA.plot(True, False, False, X_T["End"][i], R_P[i], title=f"Trajectory for Path Segment {i+1}", ax=axes[(i//2)+1, i%2])
            elif switched_path[i][2] == "B":
                reachAvoidSetB.plot(True, False, False, X_T["End"][i], R_P[i], trajectories[i], f"Trajectory for Path Segment {i+1}", axes[(i//2)+1, i%2])
                # reachAvoidSetB.plot(True, False, False, X_T["End"][i], R_P[i], title=f"Trajectory for Path Segment {i+1}", ax=axes[(i//2)+1, i%2])
        
        plt.tight_layout()
        plt.show()
    
    except (FileNotFoundError, ValueError) as e:
        print(f"Exiting due to parameter loading or processing error: {e}")