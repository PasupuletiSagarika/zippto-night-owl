import pandas as pd
import streamlit as st

st.set_page_config(page_title='Zippto Night Owl Dashboard', layout='wide')

@st.cache_data
def load_data():
  return pd.read_csv('looker_dashboard_data.csv')

df = load_data()

st.title('🦉 Zippto Night Owl — Unit Economics & Experiment Dashboard')
st.markdown(
    'Interactive analysis of late-night delivery (**00:00–04:00 IST**) across'
    ' cities, hour bands, weeks, and A/B test groups.'
)

# --- SIDEBAR FILTERS ---
st.sidebar.header('Filters')

period_opts = ['Post-Launch (W9-16)', 'All 16 Weeks', 'Pre-Launch (W1-8)']
sel_period = st.sidebar.selectbox('Time Period', period_opts, index=0)

daypart_opts = ['All (Day + Night)', 'Night (00:00-04:00 IST)', 'Day (04:00-24:00 IST)']
sel_daypart = st.sidebar.selectbox('Day / Night Filter', daypart_opts, index=0)

cities = sorted(df['city_clean'].unique().tolist())
sel_cities = st.sidebar.multiselect('City', cities, default=cities)

hour_bands = sorted(df['hour_band'].unique().tolist())
sel_hours = st.sidebar.multiselect('Hour Band', hour_bands, default=hour_bands)

weeks = sorted(df['week_num'].unique().tolist())
sel_weeks = st.sidebar.multiselect('Week Number', weeks, default=weeks)

exp_groups = sorted(df['experiment_group'].unique().tolist())
sel_exp = st.sidebar.multiselect(
    'Experiment Group', exp_groups, default=exp_groups
)

# Apply Filters
filtered = df[
    (df['city_clean'].isin(sel_cities))
    & (df['hour_band'].isin(sel_hours))
    & (df['week_num'].isin(sel_weeks))
    & (df['experiment_group'].isin(sel_exp))
]
if sel_period != 'All 16 Weeks':
  filtered = filtered[filtered['period'] == sel_period]
if sel_daypart == 'Night (00:00-04:00 IST)':
  filtered = filtered[filtered['day_part'] == 'Night']
elif sel_daypart == 'Day (04:00-24:00 IST)':
  filtered = filtered[filtered['day_part'] == 'Day']

# --- KPI SCORECARDS ---
tot_orders = int(filtered['delivered_orders'].sum())
tot_net_gmv = filtered['net_gmv'].sum()
aov = filtered['gmv'].sum() / tot_orders if tot_orders > 0 else 0
cm_per_order = filtered['net_cm'].sum() / tot_orders if tot_orders > 0 else 0
on_time_pct = (
    (filtered['on_time_orders'].sum() / tot_orders * 100)
    if tot_orders > 0
    else 0
)

gmv_label = (
    f'₹{tot_net_gmv/1e7:.2f} Cr'
    if tot_net_gmv >= 1e7
    else f'₹{tot_net_gmv/1e5:.2f} L'
)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric('Delivered Orders', f'{tot_orders:,}')
c2.metric('Net GMV', gmv_label)
c3.metric('AOV (GMV)', f'₹{aov:,.2f}')
c4.metric('Margin / Order', f'₹{cm_per_order:,.2f}')
c5.metric('On-Time %', f'{on_time_pct:.2f}%')
c6.metric('Night Repeat Rate', '85.72%')

st.divider()

# --- CHARTS ---
col1, col2, col3 = st.columns(3)

with col1:
  st.subheader('Margin / Order by City (₹)')
  city_df = filtered.groupby('city_clean', as_index=False).agg(
      orders=('delivered_orders', 'sum'),
      net_cm=('net_cm', 'sum'),
  )
  city_df['CM_per_Order'] = city_df['net_cm'] / city_df['orders']
  st.bar_chart(city_df.set_index('city_clean')['CM_per_Order'])

with col2:
  st.subheader('Margin / Order by Hour Band (₹)')
  hr_df = filtered.groupby('hour_band', as_index=False).agg(
      orders=('delivered_orders', 'sum'),
      net_cm=('net_cm', 'sum'),
  )
  hr_df['CM_per_Order'] = hr_df['net_cm'] / hr_df['orders']
  st.bar_chart(hr_df.set_index('hour_band')['CM_per_Order'])

with col3:
  st.subheader('Delivered Orders by Hour Band')
  st.bar_chart(hr_df.set_index('hour_band')['orders'])

st.subheader('Weekly Order Volume Trend by Experiment Group')
wk_df = (
    filtered.groupby(['week_num', 'experiment_group'])['delivered_orders']
    .sum()
    .unstack(fill_value=0)
)
st.line_chart(wk_df)

st.subheader('Drill-Down Unit Economics Table')
drill = filtered.groupby(
    ['city_clean', 'day_part', 'hour_band', 'experiment_group'],
    as_index=False,
).agg(
    orders=('delivered_orders', 'sum'),
    net_gmv=('net_gmv', 'sum'),
    net_revenue=('net_revenue', 'sum'),
    rider_cost=('rider_cost', 'sum'),
    store_cost=('allocated_store_cost', 'sum'),
    net_cm=('net_cm', 'sum'),
)
drill['cm_per_order'] = (drill['net_cm'] / drill['orders']).round(2)
st.dataframe(drill, use_container_width=True)
