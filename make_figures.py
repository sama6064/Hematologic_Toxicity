import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "font.size": 11})
R = "results"
flow = pd.read_csv(f"{R}/flow.csv", index_col=0)["value"]
cohorts = [v for k, v in flow.items() if k.startswith("RQ3 cohort")]
ns = [int(c.split("/")[0]) for c in cohorts]
ev = [int(c.split("/")[1]) for c in cohorts]


def box(ax, x, y, w, h, text, color="#eef1f6"):
    ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.01,rounding_size=0.02",
                                fc=color, ec="#33334a", lw=1.4))
    ax.text(x, y, text, ha="center", va="center", fontsize=9.5, family="sans-serif")


def arrow(ax, x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle="->", lw=1.4, color="#33334a"))


fig, ax = plt.subplots(figsize=(10, 4.8))
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1); ax.axis("off")
box(ax, 0.35, 0.89, 0.46, 0.11, f"CALGB 40603 patients with treatment data\nn = {flow['Patients in the dataset']}")
box(ax, 0.165, 0.63, 0.32, 0.14, f"Excluded: grade ≥3 hematologic\nevent on or before day 28\nn = {flow['Grade >=3 haematologic event on or before day 28 (excluded)']}", "#f6eded")
box(ax, 0.51, 0.63, 0.26, 0.14, f"At risk at the\nday-28 landmark\nn = {flow['At risk at day 28']}")
box(ax, 0.835, 0.63, 0.33, 0.14, f"RQ3: one landmark cohort\nper outcome from all {flow['Patients in the dataset']}\nn = {min(ns)}–{max(ns)} ({min(ev)}–{max(ev)} events)")
arrow(ax, 0.30, 0.835, 0.19, 0.70); arrow(ax, 0.40, 0.835, 0.51, 0.70); arrow(ax, 0.50, 0.835, 0.81, 0.70)
ev_rate = float(flow["Event rate"])
box(ax, 0.51, 0.36, 0.72, 0.13, f"Primary analysis (RQ1–RQ2): {flow['Events after day 28']} events after day 28 ({ev_rate:.1%})\n"
    f"{flow['At risk with no AE report after day 28']} patients without an AE report after day 28 ({flow['  of whom with an event']} events)")
arrow(ax, 0.51, 0.56, 0.51, 0.43)
win = pd.read_csv(f"{R}/outcome_window.csv", index_col=0)
box(ax, 0.51, 0.10, 0.78, 0.13, "Sensitivity analyses: early AEs to day 21 or 14; events on days 29–140;\n"
    f"completed treatment (n = {int(win.loc['Completed treatment (end code 18)', 'n'])}); "
    f"AE report after day 56 (n = {int(win.loc['AE report after day 56', 'n'])})", "#f4f4f4")
arrow(ax, 0.51, 0.29, 0.51, 0.17)
plt.savefig(f"{R}/paper_fig1_flow.png", dpi=200, bbox_inches="tight"); plt.close()

tiers = pd.read_csv(f"{R}/tiers_by_carboplatin.csv")
dca = pd.read_csv(f"{R}/dca.csv", index_col=0)
fig, ax = plt.subplots(2, 1, figsize=(7, 8.4))
order = ["1 low", "2 intermediate", "3 high"]
for j, (arm, col, lab) in enumerate([("no", "#9b9b9b", "No carboplatin"), ("yes", "#204e78", "Carboplatin")]):
    t = tiers[tiers.carboplatin == arm].set_index("tier").reindex(order)
    for i, (rate, n) in enumerate(zip(t["event rate"], t["mean patients"])):
        x = i + (j - 0.5) * 0.4
        small = n < 5
        ax[0].bar(x, 100 * rate, 0.4, color="white" if small else col, edgecolor=col, hatch="//" if small else None,
                  lw=1.5, label=lab if i == 0 else None)
        ax[0].text(x, 100 * rate + 1, f"n={n:.0f}", ha="center", va="bottom", fontsize=10)
ax[0].bar(0, 0, 0, color="white", edgecolor="#204e78", hatch="//", label="n < 5")
ax[0].set_xticks(range(3)); ax[0].set_xticklabels(["Low", "Intermediate", "High"])
ax[0].set_ylabel("Observed event rate (%)"); ax[0].set_ylim(0, 80); ax[0].legend(loc="upper left", frameon=False)
ax[0].set_title("a", loc="left", fontweight="bold")
styles = {"Model (Platt)": ("#c0392b", "-", "Model"), "Carboplatin arms": ("#204e78", "--", "Carboplatin arms"),
          "Early-cytopenia rule": ("#7d3c98", ":", "Early-cytopenia rule"), "Flag everyone": ("#8c8c8c", "-.", "Treat all")}
for c, (col, ls, lab) in styles.items():
    ax[1].plot(dca.index, dca[c], color=col, ls=ls, lw=2, label=lab)
ax[1].axhline(0, color="k", lw=1, label="Treat none")
ax[1].set_xlim(0.05, 0.7); ax[1].set_ylim(-0.03, 0.36)
ax[1].set_xlabel("Threshold probability"); ax[1].set_ylabel("Net benefit"); ax[1].legend(frameon=False)
ax[1].set_title("b", loc="left", fontweight="bold")
plt.tight_layout(); plt.savefig(f"{R}/paper_fig2_tiers_dca.png", dpi=200); plt.close()
print("saved paper_fig1_flow.png and paper_fig2_tiers_dca.png")
