import tkinter as tk
from math import comb
from tkinter import ttk

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

Q_START = np.array([0.0, 0.0])
Q_END = np.array([10.0, 0.0])
E2 = np.array([0.0, 1.0])
OFFSET_LIMIT = 5.0

DEGREES = {"Quadratic": 2, "Cubic": 3}
S = np.linspace(0.0, 1.0, 401)
NOMINAL = (1.0 - S[:, None]) * Q_START + S[:, None] * Q_END

# Only the interior Bernstein basis functions contribute to deformation.
BASIS = {
    n: np.column_stack(
        [comb(n, i) * S**i * (1.0 - S) ** (n - i) for i in range(n + 1)]
    )
    for n in DEGREES.values()
}


def vector_text(values):
    entries = r",\, ".join(f"{value:g}" for value in values)
    return rf"\left[{entries}\right]^{{\mathsf{{T}}}}"


def math_label(parent, lines, *, pady=(0, 0)):
    style = ttk.Style(parent)
    background = style.lookup("TFrame", "background") or "#f0f0f0"
    foreground = style.lookup("TLabel", "foreground") or "#000000"

    def rgb(colour):
        return tuple(channel / 65535 for channel in parent.winfo_rgb(colour))

    count = len(lines)
    figure = Figure(figsize=(3.4, 0.25 * count), facecolor=rgb(background))
    texts = [
        figure.text(
            0.01,
            1 - (i + 0.5) / count,
            line,
            va="center",
            fontsize=11,
            color=rgb(foreground),
        )
        for i, line in enumerate(lines)
    ]

    canvas = FigureCanvasTkAgg(figure, master=parent)
    widget = canvas.get_tk_widget()
    widget.pack(anchor="w", pady=pady)

    def set_lines(new_lines):
        for text, line in zip(texts, new_lines):
            text.set_text(line)
        canvas.draw_idle()

    return widget, set_lines


MIDPOINT = (Q_START + Q_END) / 2.0


def scaled_parameters(n, parameters, scale, *, anchor=MIDPOINT):
    parameters = np.asarray(parameters, dtype=float)
    if n == 2:
        return anchor + scale * (parameters - anchor)
    return scale * parameters


def deformed_path(n, parameters, scale=1.0, *, anchor=MIDPOINT):
    control_points = np.linspace(Q_START, Q_END, n + 1)
    scaled = scaled_parameters(n, parameters, scale, anchor=anchor)

    if n == 2:
        control_points[1] = scaled
    else:
        control_points[1:-1, 1] = scaled

    return BASIS[n] @ control_points


def main():
    root = tk.Tk()
    root.title("Normalised Bernstein Path Deformation")

    controls = ttk.Frame(root, padding=12)
    controls.pack(side="left", fill="y")

    mode = tk.StringVar(value="Quadratic")
    ttk.Label(controls, text="Bernstein polynomial degree").pack(anchor="w")
    dropdown = ttk.Combobox(
        controls, textvariable=mode, values=list(DEGREES), state="readonly"
    )
    dropdown.pack(fill="x", pady=(2, 12))

    ttk.Label(
        controls, text="Deformation vector η (Interior control points)"
    ).pack(anchor="w")
    slider_frame = ttk.Frame(controls)
    slider_frame.pack(fill="x", pady=(2, 12))

    q2_control_vars = {
        n: [tk.DoubleVar(value=3.0) for _ in range(n - 1)]
        for n in DEGREES.values()
    }
    quadratic_q1 = tk.DoubleVar(value=float(MIDPOINT[0]))
    scales = {n: tk.DoubleVar(value=1.0) for n in DEGREES.values()}
    scaled_controls = [tk.DoubleVar(), tk.DoubleVar()]
    pinned_reference = None
    
    anchor_value = tk.DoubleVar(value=0.5)
    anchor_text = tk.StringVar(value="0.50")

    def quadratic_anchor():
        return Q_START + anchor_value.get() * (Q_END - Q_START)

    def apply_anchor(_event=None):
        try:
            candidate = float(anchor_text.get())
            if not 0.0 <= candidate <= 1.0:
                raise ValueError
        except ValueError:
            root.bell()
            anchor_text.set(f"{anchor_value.get():.2f}")
            return

        anchor_value.set(round(candidate, 2))
        anchor_text.set(f"{anchor_value.get():.2f}")
        update_live()

    def move_anchor(value):
        anchor_text.set(f"{float(value):.2f}")
        update_live()

    math_label(
        controls,
        (
            r"Nominal path · $s\in[0,1]$",
            r"$\mathbf{q}(s)=(1-s)\mathbf{q}_{\mathrm{start}}"
            r"+s\mathbf{q}_{\mathrm{end}}$",
        ),
        pady=(0, 12),
    )
    _, set_live_math = math_label(controls, ("",) * 8, pady=(0, 12))

    figure = Figure(figsize=(7, 4.5), layout="constrained")
    ax = figure.add_subplot()
    ax.set(xlabel=r"$q_1$", ylabel=r"$q_2$", aspect="equal")
    ax.grid(alpha=0.25)

    lower = np.minimum(Q_START, Q_END)
    upper = np.maximum(Q_START, Q_END)
    ax.set_xlim(lower[0] - 0.5, upper[0] + 0.5)
    ax.set_ylim(lower[1] - OFFSET_LIMIT - 0.5, upper[1] + OFFSET_LIMIT + 0.5)

    ax.plot(*NOMINAL.T, ":", color="0.35", label=r"Nominal $\mathbf{q}(s)$")
    (live,) = ax.plot([], [], color="tab:blue", label="Deformed path")
    (reference,) = ax.plot(
        [],
        [],
        "--",
        color="tab:orange",
        linewidth=2,
        visible=False,
        label="Maximum deformation",
        zorder=3,
    )

    canvas = FigureCanvasTkAgg(figure, master=root)
    canvas.get_tk_widget().pack(side="right", fill="both", expand=True)

    def is_locked(n):
        return pinned_reference is not None and pinned_reference[0] == n

    def current_parameters():
        n = DEGREES[mode.get()]
        if is_locked(n):
            return n, pinned_reference[1], scales[n].get()

        if n == 2:
            parameters = [quadratic_q1.get(), q2_control_vars[2][0].get()]
        else:
            parameters = [value.get() for value in q2_control_vars[n]]

        return n, np.array(parameters), 1.0

    def update_live(*_):
        n, parameters, scale = current_parameters()
        anchor = quadratic_anchor()
        live.set_data(*deformed_path(n, parameters, scale, anchor=anchor).T)

        locked = is_locked(n)
        arguments = r"s,\boldsymbol{\eta}"
        scale_formula = ""

        if locked:
            scaled = scaled_parameters(n, parameters, scale, anchor=anchor)
            for slider_value, value in zip(scaled_controls, scaled):
                slider_value.set(float(value))
            arguments += r",\lambda"
            scale_formula = rf"$\lambda={scale:.2f}$"

        path = rf"\tilde{{\mathbf{{q}}}}({arguments})"
        c1 = r"C_1(\lambda)" if locked else "C_1"

        if n == 3:
            c2 = r"C_2(\lambda)" if locked else "C_2"
            path_lines = (
                rf"${path}=(1-s)^3 q_{{start}}$",
                rf"$\quad + 3s(1-s)^2 {c1} + 3s^2(1-s) {c2}$",
                r"$\quad + s^3 q_{end}$",
            )
            control_formula = (
                r"$C_i(\lambda)=(q_{1,i},\,\lambda q_{2,i})^\mathsf{T},"
                r"\quad i=1,2$"
                if locked
                else r"$C_i=(q_{1,i},\,q_{2,i})^\mathsf{T},\quad i=1,2$"
            )
        else:
            path_lines = (
                rf"${path}=(1-s)^2 q_{{start}}$",
                rf"$\quad + 2s(1-s) {c1}$",
                r"$\quad + s^2 q_{end}$",
            )
            control_formula = (
                r"$C_1(\lambda)=P+\lambda(C_{1,\mathrm{ref}}-P)$"
                if locked
                else r"$C_1=(q_1,\,q_2)^\mathsf{T}$"
            )

        set_live_math(
            (
                r"Deformed path · $s\in[0,1]$",
                *path_lines,
                control_formula,
                r"$\boldsymbol{\eta}=" + vector_text(parameters) + "$",
                scale_formula,
            )
        )
        canvas.draw_idle()

    def rebuild_sliders(*_):
        for widget in slider_frame.winfo_children():
            widget.destroy()

        def add_slider(label, value, lower, upper, step, *, locked=False):
            math_label(slider_frame, (label,))
            tk.Scale(
                slider_frame,
                variable=value,
                from_=lower,
                to=upper,
                resolution=step,
                digits=5 if locked else 0,
                orient="horizontal",
                length=220,
                state="disabled" if locked else "normal",
                command=None if locked else update_live,
            ).pack(anchor="w")

        n = DEGREES[mode.get()]
        locked = is_locked(n)

        # Each entry is (joint index, control-point index, variable, centre).
        if n == 2:
            entries = (
                (1, 1, quadratic_q1, float(MIDPOINT[0])),
                (2, 1, q2_control_vars[2][0], float(MIDPOINT[1])),
            )
        else:
            entries = tuple(
                (2, i, value, 0.0)
                for i, value in enumerate(q2_control_vars[3], start=1)
            )

        for j, (axis, i, value, centre) in enumerate(entries):
            if locked:
                label = rf"$C(\lambda): q_{i}$ co-ordinate"
                value = scaled_controls[j]
            else:
                label = rf"$C: q_{i}$ co-ordinate"

            add_slider(
                label,
                value,
                centre - OFFSET_LIMIT,
                centre + OFFSET_LIMIT,
                -1 if locked else 0.1,
                locked=locked,
            )
            
        if n == 2:
            anchor_row = ttk.Frame(slider_frame)
            anchor_row.pack(fill="x", pady=(4, 2))

            ttk.Label(anchor_row, text="Anchor fraction (0–1)").pack(side="left")
            entry = ttk.Entry(anchor_row, textvariable=anchor_text, width=7)
            entry.pack(side="left", padx=5)
            entry.bind("<Return>", apply_anchor)

            ttk.Button(
                anchor_row, text="Apply", command=apply_anchor
            ).pack(side="left")
            
            tk.Scale(
                slider_frame,
                variable=anchor_value,
                from_=0.0,
                to=1.0,
                resolution=0.01,
                orient="horizontal",
                length=220,
                showvalue=False,
                command=move_anchor,
            ).pack(anchor="w")
            
        if locked:
            add_slider(
                rf"Scaling factor, $\lambda$", scales[n], 0.0, 1.0, 0.01
            )

        if n == 3:
            replace_button.pack_forget()
        else:
            replace_button.pack(
                after=maximum_checkbox, anchor="w", pady=(4, 4)
            )
            can_replace = pinned.get() and is_locked(2)
            replace_button.state(["!disabled"] if can_replace else ["disabled"])

        update_live()

    pinned = tk.BooleanVar(value=False)

    def update_legend():
        visible_lines = [line for line in ax.lines if line.get_visible()]
        ax.legend(handles=visible_lines, loc="upper right")
        canvas.draw_idle()

    def update_reference():
        nonlocal pinned_reference

        if pinned.get():
            n, parameters, scale = current_parameters()
            if n == 2 and is_locked(3):
                return

            # If replacing the reference, pin the current blue curve.
            parameters = scaled_parameters(n, parameters, scale, anchor=quadratic_anchor())
            pinned_reference = (n, parameters.copy())
            scales[n].set(1.0)

            if n == 2:
                quadratic_q1.set(float(parameters[0]))
                q2_control_vars[2][0].set(float(parameters[1]))

            reference.set_data(*deformed_path(n, parameters).T)
            reference.set_visible(True)
            set_reference_math(
                (
                    f"Pinned reference: {mode.get()}",
                    r"$\boldsymbol{\eta}_{\mathrm{ref}}="
                    + vector_text(parameters)
                    + "$",
                )
            )
            reference_label.pack(anchor="w")
        else:
            pinned_reference = None
            reference.set_visible(False)
            reference_label.pack_forget()

        rebuild_sliders()
        update_legend()

    maximum_checkbox = ttk.Checkbutton(
        controls,
        text="Maximum deformation",
        variable=pinned,
        command=update_reference,
    )
    maximum_checkbox.pack(anchor="w")

    replace_button = ttk.Button(
        controls, text="Replace reference", command=update_reference
    )
    replace_button.state(["disabled"])
    reference_label, set_reference_math = math_label(controls, ("", ""))
    reference_label.pack_forget()

    dropdown.bind("<<ComboboxSelected>>", rebuild_sliders)
    rebuild_sliders()
    update_legend()
    root.mainloop()


if __name__ == "__main__":
    main()