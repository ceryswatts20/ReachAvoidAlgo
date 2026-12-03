import tkinter as tk
from math import comb
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

START = np.array([0.0, 0.0])
END = np.array([10.0, 0.0])
T = np.linspace(0, 1, 401)
NOMINAL = START + T[:, None] * (END - START)

DEGREES = {"Quadratic": 2, "Cubic": 3}
DEFAULT_OFFSETS = {
    2: [(0, 0), (0, 3), (0, 0)],
    3: [(0, 0), (0, 3), (0, 3), (0, 0)],
}
BASIS = {
    n: np.column_stack(
        [comb(n, i) * T**i * (1 - T)**(n - i) for i in range(n + 1)]
    )
    for n in DEGREES.values()
}


def main():
    root = tk.Tk()
    root.title("Bernstein Path Deformation")

    controls = ttk.Frame(root, padding=12)
    controls.pack(side="left", fill="y")

    mode = tk.StringVar(value="Quadratic")
    ttk.Label(controls, text="Polynomial").pack(anchor="w")
    dropdown = ttk.Combobox(
        controls, textvariable=mode, values=list(DEGREES), state="readonly"
    )
    dropdown.pack(fill="x", pady=(2, 12))

    ttk.Label(controls, text="Control-point offsets").pack(anchor="w")
    fields = ttk.Frame(controls)
    fields.pack(fill="x", pady=(2, 12))

    offsets = {
        n: [tuple(tk.StringVar(value=str(v)) for v in point) for point in points]
        for n, points in DEFAULT_OFFSETS.items()
    }

    pinned = tk.BooleanVar(value=False)
    status = tk.StringVar()

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    ax = figure.add_subplot()
    ax.set(xlabel="x", ylabel="y")
    ax.grid(alpha=0.25)

    ax.plot(*NOMINAL.T, color="0.45", linestyle=":", label="Nominal path")
    (live,) = ax.plot([], [], color="tab:blue", label="Live deformation")
    (reference,) = ax.plot(
        [], [], "--", color="tab:orange", linewidth=2.5,
        label="Maximum deformation", visible=False, zorder=3,
    )

    canvas = FigureCanvasTkAgg(figure, master=root)
    canvas.get_tk_widget().pack(side="right", fill="both", expand=True)

    def read_path():
        n = DEGREES[mode.get()]
        try:
            points = np.array(
                [[float(value.get()) for value in point] for point in offsets[n]]
            )
        except ValueError:
            points = None

        if points is None or not np.isfinite(points).all():
            status.set("Enter a valid number in each field.")
            return None

        status.set("")
        return NOMINAL + BASIS[n] @ points

    def redraw():
        ax.relim(visible_only=True)
        ax.autoscale_view()
        visible = [line for line in ax.lines if line.get_visible()]
        ax.legend(handles=visible, loc="best")
        canvas.draw_idle()

    def update_live(*_):
        path = read_path()
        if path is not None:
            live.set_data(*path.T)
            redraw()

    def rebuild_fields(*_):
        for widget in fields.winfo_children():
            widget.destroy()

        ttk.Label(fields, text="Point").grid(row=0, column=0, sticky="w")
        ttk.Label(fields, text="Δx").grid(row=0, column=1)
        ttk.Label(fields, text="Δy").grid(row=0, column=2)

        for i, point in enumerate(offsets[DEGREES[mode.get()]]):
            ttk.Label(fields, text=f"P{i}").grid(row=i + 1, column=0, sticky="w")
            for col, value in enumerate(point, start=1):
                ttk.Entry(fields, textvariable=value, width=8).grid(
                    row=i + 1, column=col, padx=3, pady=2
                )

        update_live()

    def save_reference():
        path = read_path()
        if path is None:
            if not reference.get_visible():
                pinned.set(False)
            return

        reference.set_data(*path.T)
        reference.set_visible(True)
        replace_button.state(["!disabled"])
        redraw()

    def toggle_reference():
        if pinned.get():
            save_reference()
        else:
            reference.set_visible(False)
            replace_button.state(["disabled"])
            redraw()

    ttk.Checkbutton(
        controls,
        text="Maximum deformation",
        variable=pinned,
        command=toggle_reference,
    ).pack(anchor="w")

    replace_button = ttk.Button(
        controls, text="Replace reference", command=save_reference
    )
    replace_button.pack(anchor="w", pady=(4, 8))
    replace_button.state(["disabled"])
    ttk.Label(controls, textvariable=status, wraplength=190).pack(anchor="w")

    for points in offsets.values():
        for point in points:
            for value in point:
                value.trace_add("write", update_live)

    dropdown.bind("<<ComboboxSelected>>", rebuild_fields)
    rebuild_fields()
    root.mainloop()


if __name__ == "__main__":
    main()