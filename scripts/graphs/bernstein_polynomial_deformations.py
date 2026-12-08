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


def deformed_path(n, q2_controls, scale=1.0):
    control_points = np.linspace(Q_START, Q_END, n + 1)
    control_points[1:-1, 1] = q2_controls * (scale if n == 3 else 1.0)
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

    ttk.Label(controls, text="Deformation vector η (Interior control points)").pack(anchor="w")
    slider_frame = ttk.Frame(controls)
    slider_frame.pack(fill="x", pady=(2, 12))

    q2_control_vars = {
        n: [tk.DoubleVar(value=3.0) for _ in range(n - 1)]
        for n in DEGREES.values()
    }
    cubic_scale = tk.DoubleVar(value=1.0)
    cubic_reference_q2 = None
    scaled_cubic_q2 = [tk.DoubleVar(), tk.DoubleVar()]

    math_label(controls,
        (
            r"Nominal path · $s\in[0,1]$",
            r"$\mathbf{q}(s)=(1-s)\mathbf{q}_{\mathrm{start}}"
            r"+s\mathbf{q}_{\mathrm{end}}$",
            # r"$\mathbf{q}_{\mathrm{start}}=" + vector_text(Q_START) + "$",
            # r"$\mathbf{q}_{\mathrm{end}}=" + vector_text(Q_END) + "$",
        ), pady=(0, 12),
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
    (live,) = ax.plot(
        [], [], color="tab:blue",
        label=r"Deformed path",
    )
    (reference,) = ax.plot(
        [], [], "--", color="tab:orange", linewidth=2, visible=False,
        label=r"Maximum deformation",
        zorder=3,
    )

    canvas = FigureCanvasTkAgg(figure, master=root)
    canvas.get_tk_widget().pack(side="right", fill="both", expand=True)

    def current_parameters():
        n = DEGREES[mode.get()]
        if n == 3 and cubic_reference_q2 is not None:
            return n, cubic_reference_q2, cubic_scale.get()

        q2_controls = np.array([value.get() for value in q2_control_vars[n]])
        return n, q2_controls, 1.0

    def update_live(*_):
        n, q2_controls, scale = current_parameters()
        live.set_data(*deformed_path(n, q2_controls, scale).T)

        cubic_locked = n == 3 and cubic_reference_q2 is not None
        arguments = r"s,\boldsymbol{\eta}"
        scale_formula = ""

        if cubic_locked:
            for slider_value, q2 in zip(scaled_cubic_q2, q2_controls):
                slider_value.set(scale * q2)
            arguments += r",\lambda"
            scale_formula = rf"$\lambda={scale:.2f}$"

        path = rf"\tilde{{\mathbf{{q}}}}({arguments})"

        if n == 3:
            c1 = r"C_1(\lambda)" if cubic_locked else "C_1"
            c2 = r"C_2(\lambda)" if cubic_locked else "C_2"
            path_lines = (
                rf"${path}=(1-s)^3 C_0$",
                rf"$\quad + 3s(1-s)^2 {c1} + 3s^2(1-s) {c2}$",
                r"$\quad + s^3 C_3$",
            )
            control_formula = (
                r"$C_i(\lambda)=(q_{1,i},\,\lambda q_{2,i})^\mathsf{T},"
                r"\quad i=1,2$"
                if cubic_locked
                else r"$C_i=(q_{1,i},\,q_{2,i})^\mathsf{T},\quad i=1,2$"
            )
        else:
            path_lines = (
                rf"${path}=(1-s)^2 C_0$",
                r"$\quad + 2s(1-s) C_1$",
                r"$\quad + s^2 C_2$",
            )
            control_formula = r"$C_1=(q_{1,1},\,q_{2,1})^\mathsf{T}$"

        set_live_math(
            (
                r"Deformed path · $s\in[0,1]$",
                *path_lines,
                rf"$C_0=\mathbf{{q}}_{{\mathrm{{start}}}},\quad"
                rf"C_{n}=\mathbf{{q}}_{{\mathrm{{end}}}}$",
                control_formula,
                r"$\boldsymbol{\eta}=" + vector_text(q2_controls) + "$",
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
        cubic_locked = n == 3 and cubic_reference_q2 is not None

        if cubic_locked:
            for i, value in enumerate(scaled_cubic_q2, start=1):
                add_slider(
                    rf"$C_{i}(\lambda)$: scaled $q_{{2,{i}}}$",
                    value,
                    -OFFSET_LIMIT,
                    OFFSET_LIMIT,
                    -1,  # Don't round scaled values to the editable step.
                    locked=True,
                )
            add_slider(r"Cubic scale $\lambda$", cubic_scale, 0.0, 1.0, 0.01)
        else:
            for i, value in enumerate(q2_control_vars[n], start=1):
                add_slider(
                    rf"$C_{i}$: unscaled $q_{{2,{i}}}$",
                    value,
                    -OFFSET_LIMIT,
                    OFFSET_LIMIT,
                    0.1,
                )

        # A quadratic replacement must not unlock the cubic controls.
        if n == 3:
            replace_button.pack_forget()
        else:
            replace_button.pack(
                after=maximum_checkbox, anchor="w", pady=(4, 4)
            )
            can_replace = pinned.get() and cubic_reference_q2 is None
            replace_button.state(["!disabled"] if can_replace else ["disabled"])

        update_live()

    pinned = tk.BooleanVar(value=False)

    def update_legend():
        visible_lines = [line for line in ax.lines if line.get_visible()]
        ax.legend(handles=visible_lines, loc="upper right")
        canvas.draw_idle()

    def update_reference():
        nonlocal cubic_reference_q2

        if pinned.get():
            n, q2_controls, _ = current_parameters()
            if n != 3 and cubic_reference_q2 is not None:
                return

            if n == 3:
                cubic_reference_q2 = q2_controls.copy()
                cubic_scale.set(1.0)

            reference.set_data(*deformed_path(n, q2_controls, 1.0).T)
            reference.set_visible(True)
            set_reference_math(
                (
                    f"Pinned reference: {mode.get()}",
                    r"$\boldsymbol{\eta}_{\mathrm{ref}}="
                    + vector_text(q2_controls)
                    + "$",
                )
            )
            reference_label.pack(anchor="w")
        else:
            cubic_reference_q2 = None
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