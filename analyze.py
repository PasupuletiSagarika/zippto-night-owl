import json
import numpy as np
import pandas as pd
from scipy import stats

orders_raw = pd.read_csv('orders.csv')
customers = pd.read_csv('customers.csv')
stores = pd.read_csv('stores.csv')
exp = pd.read_csv('experiment_assignment.csv')
rider_cost_df = pd.read_csv('cost_rider_by_hour.csv')
with open('cost_sheet.json') as f:
  cost_sheet = json.load(f)

print('=== M1: DATA QUALITY AUDIT ===')
print(f'Raw rows: {len(orders_raw):,}')

utc_mask_raw = (orders_raw['source_system'] == 'legacy_pos') | (
    orders_raw['created_at'].astype(str).str.endswith('Z')
)
q11_utc = int(utc_mask_raw.sum())
print(f'[Q11] Raw UTC rows: {q11_utc:,}')

city_map = {
    'bengaluru': 'Bengaluru',
    'bangalore': 'Bengaluru',
    'blr': 'Bengaluru',
    'mumbai': 'Mumbai',
    'bombay': 'Mumbai',
    'gurugram': 'Gurugram',
    'gurgaon': 'Gurugram',
    'ggn': 'Gurugram',
    'hyderabad': 'Hyderabad',
    'hyd': 'Hyderabad',
}
df = orders_raw.copy()
df['city_clean'] = (
    df['city']
    .astype(str)
    .str.strip()
    .str.lower()
    .map(city_map)
    .fillna(df['city'])
)
print(f"City spellings fixed: {int((df['city'] != df['city_clean']).sum()):,}")

is_utc = (df['source_system'] == 'legacy_pos') | (
    df['created_at'].astype(str).str.endswith('Z')
)
df['created_at_ist'] = pd.NaT
df['created_at_ist'] = df['created_at_ist'].dt.tz_localize('Asia/Kolkata')
df.loc[is_utc, 'created_at_ist'] = pd.to_datetime(
    df.loc[is_utc, 'created_at'], utc=True
).dt.tz_convert('Asia/Kolkata')
df.loc[~is_utc, 'created_at_ist'] = pd.to_datetime(
    df.loc[~is_utc, 'created_at']
).dt.tz_localize('Asia/Kolkata')

exact_dups = int(orders_raw.duplicated().sum())
cross_dups = int(
    df.drop_duplicates().duplicated(subset=['order_id', 'status']).sum()
)
q10_dups = exact_dups + cross_dups
df = (
    df.sort_values('source_system')
    .drop_duplicates(subset=['order_id', 'status'], keep='first')
    .copy()
)
print(
    f'[Q10] Duplicates removed: {q10_dups:,} ({exact_dups:,} exact +'
    f' {cross_dups:,} cross-system)'
)

test_cnt = int(df['is_test'].sum())
df = df[~df['is_test']].copy()
print(f'Test orders removed: {test_cnt:,}')

refunds_df = df[df['status'] == 'REFUNDED'].copy()
refunds_df['orig_order_id'] = (
    refunds_df['order_id'].astype(str).str.replace('-R', '', regex=False)
)
refund_agg = refunds_df.groupby('orig_order_id', as_index=False).agg(
    refunded_gmv=('gmv', lambda s: abs(s.sum()))
)

orders_only = df[df['status'] != 'REFUNDED'].merge(
    refund_agg, left_on='order_id', right_on='orig_order_id', how='left'
)
orders_only['refunded_gmv'] = orders_only['refunded_gmv'].fillna(0.0)
orders_only['net_gmv'] = orders_only['gmv'] - orders_only['refunded_gmv']

delivered = orders_only[orders_only['status'] == 'DELIVERED'].copy()
print(
    'Matched refunded delivered orders:'
    f" {int((delivered['refunded_gmv'] > 0).sum()):,}"
)

launch_ts = pd.Timestamp('2026-09-28 00:00:00', tz='Asia/Kolkata')
start_ts = pd.Timestamp('2026-08-03 00:00:00', tz='Asia/Kolkata')
delivered['order_date'] = delivered['created_at_ist'].dt.date
delivered['hour'] = delivered['created_at_ist'].dt.hour
delivered['is_night'] = delivered['hour'].between(0, 3)
delivered['day_part'] = np.where(delivered['is_night'], 'Night', 'Day')
delivered['since_launch'] = delivered['created_at_ist'] >= launch_ts
delivered['week_num'] = (
    (delivered['created_at_ist'] - start_ts).dt.days // 7
) + 1
delivered['on_time'] = (
    delivered['delivered_minutes'] <= delivered['promised_minutes']
)

rider_map = dict(
    zip(rider_cost_df['hour'], rider_cost_df['rider_cost_per_order'])
)
delivered['rider_cost'] = delivered['hour'].map(rider_map)
delivered['packaging_cost'] = cost_sheet['packaging_cost_per_order']
delivered['net_revenue'] = (
    cost_sheet['gross_margin_on_goods']
    * (delivered['gmv'] - delivered['discount'])
    + delivered['delivery_fee']
)
delivered['net_rev_post_ref'] = (
    cost_sheet['gross_margin_on_goods']
    * (delivered['net_gmv'] - delivered['discount'])
    + delivered['delivery_fee']
)
delivered['cm_before_store'] = (
    delivered['net_revenue']
    - delivered['rider_cost']
    - delivered['packaging_cost']
)
delivered['cm_before_store_post_ref'] = (
    delivered['net_rev_post_ref']
    - delivered['rider_cost']
    - delivered['packaging_cost']
)

sl = delivered[delivered['since_launch']].copy()
sl_night = sl[sl['is_night']]
sl_day = sl[~sl['is_night']]

night_stores = stores[stores['night_enabled'] == True]
num_nights = len(
    pd.date_range(pd.Timestamp('2026-09-28').date(), sl['order_date'].max())
)
total_store_cost = (
    len(night_stores)
    * num_nights
    * cost_sheet['night_store_cost_per_store_per_night_inr']
)

print('\n=== M3: THE 12 ANSWERS ===')
print(f'Q1 Delivered (16w): {len(delivered):,}')
print(
    'Q2 Net GMV by city:\n',
    sl.groupby('city_clean')['net_gmv'].sum().sort_values(ascending=False),
)
print(f"Q3 Night share: {sl['is_night'].mean()*100:.2f}%")
print('Q4 AOV (GMV):\n', sl.groupby('day_part')['gmv'].mean())
print('Q5 On-time %:\n', sl.groupby('day_part')['on_time'].mean() * 100)
print(
    'Q6 CM/order (cost_sheet): Night ='
    f" {(sl_night['cm_before_store'].sum() - total_store_cost)/len(sl_night):.2f},"
    f" Day = {sl_day['cm_before_store'].mean():.2f}"
)
print(
    'Q6 CM/order (post-refund): Night ='
    f" {(sl_night['cm_before_store_post_ref'].sum() - total_store_cost)/len(sl_night):.2f},"
    f" Day = {sl_day['cm_before_store_post_ref'].mean():.2f}"
)

c_night = sl_night.groupby('city_clean').agg(
    orders=('order_id', 'count'), cm_pre=('cm_before_store', 'sum')
)
c_night['store_cost'] = (
    c_night.index.map(night_stores.groupby('city')['store_id'].count())
    * num_nights
    * cost_sheet['night_store_cost_per_store_per_night_inr']
)
c_night['cm_per_order'] = (c_night['cm_pre'] - c_night['store_cost']) / c_night[
    'orders'
]
print('Q7 City Night CM/order:\n', c_night.sort_values('cm_per_order'))

cust_cnt = sl_night.groupby('customer_id')['order_id'].count()
print(f'Q8 Night repeat rate: {(cust_cnt >= 2).mean()*100:.2f}%')
print(
    'Q9 Refund rate %:\n',
    sl.groupby('day_part').apply(
        lambda g: g['refunded_gmv'].sum() / g['gmv'].sum() * 100
    ),
)
print(f'Q10 Duplicates removed: {q10_dups:,}')
print(f'Q11 Raw UTC rows: {q11_utc:,}')

exp_m = exp.merge(
    sl_night.groupby('customer_id')['order_id']
    .count()
    .reset_index(name='night_orders'),
    on='customer_id',
    how='left',
).fillna({'night_orders': 0})
grp = exp_m.groupby('experiment_group')['night_orders'].agg(['count', 'mean'])
lift = (
    (grp.loc['free_delivery', 'mean'] - grp.loc['control', 'mean'])
    / grp.loc['control', 'mean']
    * 100
)
print('Q12 Experiment:\n', grp)
print(f'Q12 Lift: +{lift:.2f}%')

print('\n=== M4: EXPERIMENT & BONUS ===')
fd = exp_m[exp_m['experiment_group'] == 'free_delivery']['night_orders']
ct = exp_m[exp_m['experiment_group'] == 'control']['night_orders']
t_stat, p_val = stats.ttest_ind(fd, ct, equal_var=False)
diff = fd.mean() - ct.mean()
se = np.sqrt(fd.var() / len(fd) + ct.var() / len(ct))
print(
    f'Diff: {diff:.4f}, 95% CI: [{diff-1.96*se:.4f}, {diff+1.96*se:.4f}], p:'
    f' {p_val:.4e}'
)

sl_n_exp = sl_night.merge(
    exp[['customer_id', 'experiment_group']], on='customer_id', how='left'
)
print(
    'Exp Unit Econ:\n',
    sl_n_exp.groupby('experiment_group')[
        ['gmv', 'delivery_fee', 'cm_before_store']
    ].mean(),
)
wk = (
    sl_n_exp.groupby(['week_num', 'experiment_group'])['order_id']
    .count()
    .unstack()
)
wk['lift_pct'] = (wk['free_delivery'] - wk['control']) / wk['control'] * 100
print('Weekly Lift:\n', wk)

night_users = set(sl_night['customer_id'].unique())
bonus = (
    customers[['customer_id']]
    .assign(night_user=lambda d: d['customer_id'].isin(night_users))
    .merge(
        sl_day.groupby('customer_id')['order_id']
        .count()
        .reset_index(name='day_orders'),
        on='customer_id',
        how='left',
    )
    .fillna({'day_orders': 0})
)
print(
    'Bonus Daytime Orders:\n',
    bonus.groupby('night_user')['day_orders'].agg(['count', 'mean']),
)

delivered.merge(
    exp[['customer_id', 'experiment_group']], on='customer_id', how='left'
).to_csv('cleaned_orders_enriched.csv', index=False)
print('\nSaved cleaned_orders_enriched.csv!')
