"""Plot the HB_NORTH day-ahead vs real-time chart (Jan 13-17, 2025).
Run download_data.py first.   pip install pandas matplotlib
"""
import pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D
import matplotlib.dates as mdates

df = pd.read_csv("data/chart_data_hb_north_2025-01-13_to_16.csv")
df["t"] = pd.to_datetime(df["hour_start_central"].str[:19])
da = df["day_ahead_usd_per_mwh"].values
rt = df["real_time_usd_per_mwh_hourly_avg_of_5min_lmp"].values
t = list(df["t"]) + [pd.Timestamp("2025-01-17 00:00")]
da = list(da) + [da[-1]]; rt = list(rt) + [rt[-1]]

BLUE, TEAL, INK, GRID, MUTED = "#1c55d9", "#2cd1c6", "#222222", "#e6e6e6", "#555555"
fig = plt.figure(figsize=(12.5, 9.1), dpi=100)
fig.patch.set_facecolor("white")
card = FancyBboxPatch((0.008, 0.008), 0.984, 0.984, boxstyle="round,pad=0,rounding_size=0.012",
                      transform=fig.transFigure, fc="white", ec="#dcdcdc", lw=1.5, zorder=-10)
fig.add_artist(card)
fig.text(0.026, 0.938, "Locational Marginal Price - ERCOT", fontsize=19, color=INK, va="center")

ax = fig.add_axes([0.098, 0.175, 0.84, 0.695])
ax.step(t, da, where="post", color=BLUE, lw=2.4, solid_joinstyle="miter", label="Day Ahead", zorder=3)
ax.step(t, rt, where="post", color=TEAL, lw=2.4, solid_joinstyle="miter", label="Real Time", zorder=4)
ax.set_xlim(pd.Timestamp("2025-01-13"), pd.Timestamp("2025-01-17"))
ax.set_ylim(-60, 2500)
ax.set_yticks([0, 500, 1000, 1500, 2000, 2500])
ax.set_yticklabels(["$0", "$500", "$1,000", "$1,500", "$2,000", "$2,500"], fontsize=15, color=INK)
ax.set_xticks(pd.to_datetime(["2025-01-13","2025-01-14","2025-01-15","2025-01-16","2025-01-17"]))
ax.set_xticklabels(["Jan 13","Jan 14","Jan 15","Jan 16","Jan 17"], fontsize=15, color=INK)
ax.grid(True, color=GRID, lw=1, ls=(0,(3,3)), zorder=0)
ax.set_axisbelow(True)
for s in ["top","right","left"]: ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color("#999999")
ax.tick_params(axis="both", length=5, color="#999999", pad=6)

# legend pills
lx = fig.add_axes([0.0, 0.0, 1.0, 1.0], facecolor="none"); lx.axis("off")
lx.set_xlim(0, 1); lx.set_ylim(0, 1)
def pill(x0, w, color, label):
    lx.add_patch(FancyBboxPatch((x0, 0.026), w, 0.053, boxstyle="round,pad=0,rounding_size=0.008",
                 transform=lx.transData, fc="white", ec="#cfcfcf", lw=1.5))
    lx.plot([x0+0.014, x0+0.05], [0.0525, 0.0525], color=color, lw=4, solid_capstyle="round")
    lx.text(x0+0.064, 0.0525, label, fontsize=15, color=INK, va="center")
pill(0.300, 0.200, BLUE, "Day Ahead"); pill(0.510, 0.200, TEAL, "Real Time")

fig.savefig("ercot_hb_north_lmp_2025-01-13_to_16.png", dpi=100, facecolor="white")
