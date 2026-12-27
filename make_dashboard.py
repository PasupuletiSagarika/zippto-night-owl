import json
import numpy as np
import pandas as pd

df = pd.read_csv('cleaned_orders_enriched.csv')
with open('cost_sheet.json') as f:
  cost_sheet = json.load(f)


def get_hour_band(h):
  if 0 <= h < 4:
    return '00:00-04:00 (Night Owl)'
  elif 4 <= h < 6:
    return '04:00-06:00 (Early Morning)'
  elif 6 <= h < 12:
    return '06:00-12:00 (Morning)'
  elif 12 <= h < 18:
    return '12:00-18:00 (Afternoon)'
  elif 18 <= h < 22:
    return '18:00-22:00 (Evening Peak)'
  else:
    return '22:00-24:00 (Late Evening)'


df['hour_band'] = df['hour'].apply(get_hour_band)
df['experiment_group'] = df['experiment_group'].fillna('unassigned')
df['period'] = np.where(
    df['since_launch'], 'Post-Launch (W9-16)', 'Pre-Launch (W1-8)'
)

night_mask = (df['since_launch']) & (df['is_night'])
city_week_night_orders = (
    df[night_mask]
    .groupby(['city_clean', 'week_num'])['order_id']
    .transform('count')
)
df['allocated_store_cost'] = 0.0
df.loc[night_mask, 'allocated_store_cost'] = (
    4 * 7 * cost_sheet['night_store_cost_per_store_per_night_inr']
) / city_week_night_orders
df['net_cm'] = df['cm_before_store'] - df['allocated_store_cost']

dash = df.groupby(
    [
        'period',
        'week_num',
        'order_date',
        'city_clean',
        'day_part',
        'hour_band',
        'experiment_group',
    ],
    as_index=False,
).agg(
    delivered_orders=('order_id', 'count'),
    gmv=('gmv', 'sum'),
    refunded_gmv=('refunded_gmv', 'sum'),
    net_gmv=('net_gmv', 'sum'),
    discount=('discount', 'sum'),
    delivery_fee=('delivery_fee', 'sum'),
    net_revenue=('net_revenue', 'sum'),
    rider_cost=('rider_cost', 'sum'),
    packaging_cost=('packaging_cost', 'sum'),
    allocated_store_cost=('allocated_store_cost', 'sum'),
    net_cm=('net_cm', 'sum'),
    on_time_orders=('on_time', 'sum'),
)

dash.to_csv('looker_dashboard_data.csv', index=False)
print('DONE! Created looker_dashboard_data.csv')
