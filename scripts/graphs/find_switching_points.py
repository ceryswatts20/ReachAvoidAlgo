import math
import matplotlib.pyplot as plt
import numpy as np

# Path A: origin to (4, 5)
A_start = (0.0, 0.0)
A_end = (4.0, 5.0)

# Path B: (1, 6) to (b_x, 1), with b_x chosen so its length matches Path A
B_start = (1.0, 6.0)
B_end_y = 1.0
length_A = math.dist(A_start, A_end)
b_dx = math.sqrt(length_A**2 - (B_start[1] - B_end_y) ** 2)
B_end = (B_start[0] + b_dx, B_end_y)

START = (1.0, 0.5)
END = (8.0, 4.0)

x_max = max(A_end[0], B_end[0], END[0]) + 1.0


def add_arrow(ax, p0, p1, color, frac=0.6, half_len=0.04):
    """Draw a direction arrow along the segment p0 -> p1."""
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    start = (p0[0] + (frac - half_len) * dx, p0[1] + (frac - half_len) * dy)
    end = (p0[0] + (frac + half_len) * dx, p0[1] + (frac + half_len) * dy)
    ax.annotate(
        "",
        xy=end,
        xytext=start,
        arrowprops=dict(arrowstyle="-|>", color=color, lw=2, mutation_scale=20),
    )


fig, ax = plt.subplots(figsize=(10, 6))

# Shaded regions: X_A between q_A(0)=0 and q_B(1)=1,
#                 X_B between q_B(0)=6 and q_A(1)=5,
#                 X_S between q_B(1)=1 and q_A(1)=5
ax.fill_between([0, x_max], 0, 1, color="tab:blue", alpha=0.3)
ax.fill_between([0, x_max], 5, 6, color="tab:red", alpha=0.3)
ax.fill_between([0, x_max], 1, 5, color="tab:grey", alpha=0.3)
ax.text(6, 0.5, r"$\mathcal{X}_A$", ha="center", va="center", fontsize=14)
ax.text(6, 5.5, r"$\mathcal{X}_B$", ha="center", va="center", fontsize=14)
ax.text(6, 4.5, r"$\mathcal{X}_S$", ha="center", va="center", fontsize=14)

# Dashed horizontal reference lines
dashed = [
    (0, r"$q_A(0)$"),
    (5, r"$q_A(1)$"),
    (6, r"$q_B(0)$"),
    (1, r"$q_B(1)$"),
]
for y, label in dashed:
    ax.plot([0, x_max], [y, y], linestyle="--", color="grey", lw=1)
    ax.text(x_max, y, f" {label}", ha="right", va="bottom", fontsize=11)

# Paths
ax.plot(
    [A_start[0], A_end[0]],
    [A_start[1], A_end[1]],
    color="tab:blue",
    lw=2,
    label="Path A",
)
ax.plot(
    [B_start[0], B_end[0]],
    [B_start[1], B_end[1]],
    color="tab:red",
    lw=2,
    label="Path B",
)
add_arrow(ax, A_start, A_end, "tab:blue")
add_arrow(ax, B_start, B_end, "tab:red")

# Points
ax.plot(*START, "ko")
ax.annotate("START", START, xytext=(8, -12), textcoords="offset points")
ax.plot(*END, "ko")
ax.annotate("END", END, xytext=(8, -12), textcoords="offset points")

# Translation that moves each path's end onto END
shift_A = (END[0] - A_end[0], END[1] - A_end[1])
shift_B = (END[0] - B_end[0], END[1] - B_end[1])

# Start points of the translated paths
A_start_t = (A_start[0] + shift_A[0], A_start[1] + shift_A[1])
B_start_t = (B_start[0] + shift_B[0], B_start[1] + shift_B[1])

# Boundary lines from END towards each translated start,
# stopping where y equals the original start's y
i=0
for start_orig, start_t in ((A_start, A_start_t), (B_start, B_start_t)):
    i = i + 1
    t = (END[1] - start_orig[1]) / (END[1] - start_t[1])
    stop = (
        END[0] + t * (start_t[0] - END[0]),
        END[1] + t * (start_t[1] - END[1]),
    )
    if i == 1:
        ax.plot(
            [END[0], stop[0]],
            [END[1], stop[1]],
            color="orange",
            linestyle="--",
            lw=1.5,
            label="Boundary Lines",

        )
    else:
        ax.plot(
            [END[0], stop[0]],
            [END[1], stop[1]],
            color="orange",
            linestyle="--",
            lw=1.5,
        )
    add_arrow(ax, stop, END, "orange", frac=0.5)

# Path A translated so it starts at START and runs until y = 5
vecA = np.subtract(A_end, A_start)
vecB = np.subtract(B_end, B_start)
START_np = np.array(START)
END_np = np.array(END)

t1 = (5 - START[1]) / vecA[1]
P1 = START_np + t1 * vecA  # (4.6, 5)

# Path B translated to start at P1, running until it meets the
# dashed line from END to the translated start of Path A
dA = np.subtract(A_start_t, END)
M = np.column_stack((vecB, -dA))
s, u = np.linalg.solve(M, END_np - P1)
P2 = P1 + s * vecB  # (6.7, 2.375)

# Plot switching points
ax.plot(*P1, "ko")
ax.plot(*P2, "ko")
ax.annotate(r"$\mathcal{p}_1$", P1, xytext=(8, 5), textcoords="offset points")
ax.annotate(r"$\mathcal{p}_2$", P2, xytext=(8, -2), textcoords="offset points")

# Plot Switched Path: black dashed, labelled "Switched Path"
ax.plot(
    [START[0], P1[0], P2[0]],
    [START[1], P1[1], P2[1]],
    [P2[0], END[0]],
    [P2[1], END[1]],
    color="black",
    linestyle="--",
    lw=2,
    label="Switched Path",
)
add_arrow(ax, START, P1, "black", frac=0.5)
add_arrow(ax, P1, P2, "black", frac=0.5)
add_arrow(ax, P2, END, "black", frac=0.5)
ax.text(2.3, 1.5, r"$\mathcal{P}_1$", ha="center", va="center", fontsize=14)
ax.text(5.5, 3.3, r"$\mathcal{P}_2$", ha="center", va="center", fontsize=14)
ax.text(7.5, 3.0, r"$\mathcal{P}_3$", ha="center", va="center", fontsize=14)

# Axes
ax.set_xlabel(r"$q_1$", fontsize=13)
ax.set_ylabel(r"$q_2$", fontsize=13)
ax.set_xlim(-0.5, x_max + 0.5)
ax.set_ylim(-0.5, 6.5)
#ax.set_aspect("equal")  # equal scaling so equal lengths look equal
ax.legend(loc="upper left")
ax.grid(False)

plt.tight_layout()
plt.show()