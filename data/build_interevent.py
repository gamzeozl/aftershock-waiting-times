"""Build data/afad_interevent_times_m25.csv from the event file. Run from the repository root."""
import pandas as pd
e = pd.read_csv('data/afad_2023_11il_m25.csv', parse_dates=['eventDate']).sort_values(['analysisProvince', 'eventDate'], kind='stable')
e['interval_seconds'] = e.groupby('analysisProvince').eventDate.diff().dt.total_seconds()
e[e.interval_seconds > 1].to_csv('data/afad_interevent_times_m25.csv', index=False)
