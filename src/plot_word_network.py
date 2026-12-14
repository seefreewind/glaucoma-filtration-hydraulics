"""Word network figure with explicit net inflow; source copied from existing diagram."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
FIG_DIR=Path("outputs/word_validation_20261209")

def build_fig1_schematic_and_early_fit() -> None:
    """Fig 1: Panel A = 0D Hydraulic Network Vector Schematic; Panel B = Early-Phase Transient Fit."""
    fig = plt.figure(figsize=(11.5, 4.8), constrained_layout=True)
    gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.15])

    # Panel A: Clean 0D hydraulic network schematic
    ax = fig.add_subplot(gs[0, 0])
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.set_title("A. 0D Lumped-Parameter Outflow & Transient Fibrosis Network", fontweight="bold", loc="left", pad=8)

    def box(x, y, w, h, text, fc="#F0F4F8", ec="#1D3557", lw=1.4, fontsize=8.0):
        rect = mpatches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.18",
            facecolor=fc, edgecolor=ec, linewidth=lw
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize, color="#111111")

    # Nodes & components
    box(0.2, 3.0, 1.8, 1.1, "Net Inflow\n$Q_{\\mathrm{in}}(N_{\\mathrm{med}})-Q_u$", fc="#E8F4FD", ec="#0072B2")
    box(2.5, 3.0, 1.3, 1.1, "Anterior\nChamber\n$\\mathrm{IOP}(t)$", fc="#FFF3CD", ec="#E69F00")

    # Native branch (top)
    box(4.6, 5.1, 2.3, 1.05, "Native Outflow\n$R_{\\mathrm{TM},j}$ (fixed baseline)", fc="#F5F5F5", ec="#555555")
    box(7.7, 5.1, 1.8, 1.05, "Episcleral\nVenous Pressure\n$P_{\\mathrm{ev}} = 9$ mmHg", fc="#EFEFEF", ec="#555555")

    # Surgical shunt / flap branch (middle-bottom)
    box(4.4, 2.8, 2.7, 1.5, "Device / Scleral Flap\nMIGS: $R_{\\mathrm{shunt}} \\parallel G_{\\mathrm{leak}}e^{-t/\\tau_{\\mathrm{leak}}}$\nTrab: $R_{\\mathrm{flap},\\infty} + \\Delta R_{\\mathrm{sut}}e^{-t/\\tau_{\\mathrm{lysis}}}$", fc="#E8F8F5", ec="#009E73", fontsize=7.3)
    box(4.25, 0.65, 3.0, 1.35, "Subconjunctival Bleb\n$R_{\\mathrm{bleb}}(t) = R_0 + \\Delta R_{\\max}(\\mathrm{MMC,Route})$\n$\\times (1 - e^{-k_{\\mathrm{fib}} t})$", fc="#FDEDEC", ec="#D55E00", fontsize=6.8)
    box(7.7, 0.8, 1.8, 1.05, "Subconjunctival\nTissue Pressure\n$P_{\\mathrm{sub}} = 2$ mmHg", fc="#EFEFEF", ec="#555555")

    # Arrows
    kw = dict(arrowstyle="-|>", color="#222222", lw=1.3, mutation_scale=11)
    ax.annotate("", xy=(2.48, 3.55), xytext=(2.02, 3.55), arrowprops=kw)
    ax.annotate("", xy=(4.58, 5.62), xytext=(3.82, 3.95), arrowprops=kw)
    ax.annotate("", xy=(7.68, 5.62), xytext=(6.92, 5.62), arrowprops=kw)
    ax.annotate("", xy=(4.38, 3.55), xytext=(3.82, 3.55), arrowprops=kw)
    ax.annotate("", xy=(5.75, 2.04), xytext=(5.75, 2.78), arrowprops=kw)
    ax.annotate("", xy=(7.68, 1.32), xytext=(7.12, 1.32), arrowprops=kw)

    # Hagen-Poiseuille callout box
    ax.text(
        0.25, 0.55,
        "Exact Hagen–Poiseuille Lumen Resistance:\n"
        "$R_{\\mathrm{shunt}} = 128\\mu L / (\\pi d^4)$\n"
        "• XEN 45: 5.59 mmHg·min/µL\n"
        "• XEN 63: 1.46 mmHg·min/µL\n"
        "• PreserFlo: 1.35 mmHg·min/µL",
        fontsize=7.3, va="bottom", ha="left",
        bbox=dict(boxstyle="round,pad=0.35", fc="#FAFAFA", ec="#BBBBBB", lw=0.9),
    )

    # Panel B: Embed Gate 3A early transient fit diagnostic (crop internal Gate 3A suptitle)
    ax2 = fig.add_subplot(gs[0, 1])
    img = plt.imread("outputs/gate3a/transient_vs_rigid_early_fit.png")
    crop_top = int(img.shape[0] * 0.065)
    ax2.imshow(img[crop_top:, :, :])
    ax2.axis("off")
    ax2.set_title("B. Early-Phase Transient Resolution vs. Static Rigid-Tube Baseline", fontweight="bold", loc="left", pad=8)

    fig.savefig(FIG_DIR / "Fig1_biophysical_network_and_early_fit.png", dpi=300)
    plt.close(fig)

