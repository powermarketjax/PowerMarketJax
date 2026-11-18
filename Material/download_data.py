"""Download ERCOT HB_NORTH day-ahead and real-time prices from GridStatus and
build the hourly CSV that reproduces the GridStatus "Locational Marginal Price - ERCOT" chart.

Setup:   pip install gridstatusio pandas tzdata
Run:     GRIDSTATUS_API_KEY=<your key> python download_data.py
Output:  ./data/*.csv
"""
import os
import pandas as pd
from gridstatusio import GridStatusClient

LOCATION = "HB_NORTH"
START, END = "2025-01-01", "2025-02-01"          # END is exclusive
PLOT_START, PLOT_END = "2025-01-13", "2025-01-17"  # window used in the chart
TZ = "America/Chicago"                            # ERCOT local time
OUT = "data"

os.makedirs(OUT, exist_ok=True)
API_KEY = os.environ["GRIDSTATUS_API_KEY"]
client = GridStatusClient(api_key=API_KEY)
kw = dict(start=START, end=END, filter_column="location", filter_value=LOCATION,
          timezone="market", verbose=False)

# Day-ahead: hourly settlement point price at the hub (ERCOT NP4-190-CD)
da = client.get_dataset("ercot_spp_day_ahead_hourly", **kw)
da.to_csv(f"{OUT}/ercot_hb_north_da_hourly_2025-01.csv", index=False)

# Real-time: 5-minute LMP from SCED (ERCOT "LMPs by Resource Nodes, Load Zones and Trading Hubs")
rt = client.get_dataset("ercot_lmp_by_settlement_point", **kw)
rt.to_csv(f"{OUT}/ercot_hb_north_rt_5min_lmp_2025-01.csv", index=False)

# Optional raw 15-minute real-time SPP (ERCOT NP6-905-CD)
spp15 = client.get_dataset("ercot_spp_real_time_15_min", **kw)
spp15.to_csv(f"{OUT}/ercot_hb_north_rt_15min_spp_2025-01.csv", index=False)

# Hourly table used by the chart:
#   real time = simple mean of all 5-min LMP records in the local hour
#   day ahead = hourly price
da["t"] = pd.to_datetime(da["interval_start_utc"], utc=True).dt.tz_convert(TZ)
rt["t"] = pd.to_datetime(rt["interval_start_utc"], utc=True).dt.tz_convert(TZ)
rt_s = rt.set_index("t")["lmp"]
rt_h = rt_s.groupby(rt_s.index.floor("h")).agg(["mean", "count"])

out = pd.DataFrame({
    "day_ahead_usd_per_mwh": da.set_index("t")["spp"],
    "real_time_usd_per_mwh_hourly_avg_of_5min_lmp": rt_h["mean"].round(4),
    "n_5min_intervals": rt_h["count"],
})
out.index.name = "hour_start_central"
out = out.reset_index()
out.insert(1, "location", LOCATION)
out["hour_start_central"] = out["hour_start_central"].dt.strftime("%Y-%m-%d %H:%M:%S%z")

out.to_csv(f"{OUT}/chart_data_hb_north_2025-01_full.csv", index=False)
sub = out[(out.hour_start_central >= PLOT_START) & (out.hour_start_central < PLOT_END)]
sub.to_csv(f"{OUT}/chart_data_hb_north_2025-01-13_to_16.csv", index=False)

peak = out.loc[out.real_time_usd_per_mwh_hourly_avg_of_5min_lmp.idxmax()]
print(f"rows: full={len(out)}, plot window={len(sub)}")
print("peak hour:", peak.hour_start_central, peak.real_time_usd_per_mwh_hourly_avg_of_5min_lmp)
