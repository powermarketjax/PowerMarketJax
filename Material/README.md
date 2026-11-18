# ERCOT HB_NORTH day-ahead and real-time prices, 13–16 January 2025

![Day-ahead and real-time locational marginal price at ERCOT HB_NORTH, 13–16 January 2025](ercot_hb_north_lmp_2025-01-13_to_16.png)

Hourly day-ahead price and hourly average of the 5-minute real-time locational marginal price at the ERCOT North Hub (HB_NORTH). On 15 January the real-time average reached $2,053.53/MWh in the hour starting 07:00, against a day-ahead price of $59.98/MWh.

Source: GridStatus, <https://www.gridstatus.io/live/ercot?date=2025-01-13to2025-01-17>.

## Files

| File | Content |
|---|---|
| `data/chart_data_hb_north_2025-01-13_to_16.csv` | The 96 hourly values plotted |
| `make_chart.py` | Draws the figure from the CSV |
| `download_data.py` | Downloads the prices from the GridStatus API and builds the CSV |
| `ercot_hb_north_lmp_2025-01-13_to_16.png` | The figure |

## Columns

| Column | Meaning |
|---|---|
| `hour_start_central` | Start of the hour, US Central time (UTC−6) |
| `location` | Settlement point (HB_NORTH) |
| `day_ahead_usd_per_mwh` | Day-ahead hourly settlement point price (ERCOT NP4-190-CD), $/MWh |
| `real_time_usd_per_mwh_hourly_avg_of_5min_lmp` | Mean of the 5-minute real-time LMPs from SCED in the hour, $/MWh |
| `n_5min_intervals` | Number of 5-minute records in the hour |

## Reproduce

```bash
pip install gridstatusio pandas tzdata matplotlib
GRIDSTATUS_API_KEY=<your key> python download_data.py   # rebuilds data/ from the API
python make_chart.py                                     # draws the figure from data/
```

`make_chart.py` runs on the CSV included here, so the download step is only needed to rebuild the data.
