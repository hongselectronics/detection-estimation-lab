"""One plotting style, so that a colour means the same thing in every tutorial and demo."""
INK, MUTED, GRID = "#14213d", "#6b7686", "#dde3e8"
BLUE, ORANGE, AQUA, VIOLET = "#2a78d6", "#eb6834", "#1baf7a", "#4a3aa7"
H0, H1 = BLUE, ORANGE                      # detection: noise only / signal present
TRUTH, DATA, EST, ALT = INK, "#9aa5b1", BLUE, ORANGE  # estimation: truth, data, main and rival filter


def use():
    """Apply the style and return ``matplotlib.pyplot``."""
    import matplotlib.pyplot as plt
    from cycler import cycler

    plt.rcParams.update({
        "figure.figsize": (8.4, 3.6), "figure.dpi": 110, "figure.constrained_layout.use": True,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
        "axes.labelcolor": INK, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "lines.linewidth": 1.8,
        "legend.frameon": False, "font.size": 10,
        "axes.prop_cycle": cycler(color=[BLUE, ORANGE, AQUA, VIOLET]),
    })
    return plt
