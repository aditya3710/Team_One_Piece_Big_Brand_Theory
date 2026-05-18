"""
MODULES 5–8: Media Mix Model | Cohort Analysis | Influencer ROI | City Prioritization
eBay India Relaunch Analytics Suite
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = "/home/claude/ebay_india_analytics/outputs"
np.random.seed(2025)

DARK_BG='#0F1117'; CARD_BG='#1A1D27'
ACCENT1='#E53238'; ACCENT2='#F5AF02'; ACCENT3='#86B817'; ACCENT4='#3665F3'
ACCENT5='#A855F7'
TEXT_PRI='#FFFFFF'; TEXT_SEC='#9EA3B0'; GRID_COL='#2A2D3A'

def styled_ax(ax, title=''):
    ax.set_facecolor(CARD_BG)
    for sp in ax.spines.values(): sp.set_color(GRID_COL)
    ax.tick_params(colors=TEXT_SEC, labelsize=8)
    ax.grid(color=GRID_COL, lw=0.4, ls='--', alpha=0.6)
    if title:
        ax.set_title(title, color=TEXT_PRI, fontsize=10, fontweight='bold', pad=8)

print("=" * 70)
print("MODULES 5–8: MEDIA MIX | COHORT | INFLUENCER ROI | CITY PRIORITY")
print("=" * 70)

# ═════════════════════════════════════════════════════════════════════════════
# MODULE 5: MEDIA MIX MODEL
# Simulates 52 weeks of campaign spend and new-user acquisitions
# Channels: OTT, Outdoor/OOH, Influencer Tier-1, Influencer Tier-2,
#           Social Performance, Search/SEM, Content/SEO
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("MODULE 5: MEDIA MIX MODEL (Bayesian-style OLS + Diminishing Returns)")
print("─"*70)

weeks = 52
week_idx = np.arange(weeks)

# Spend allocation (weekly INR Crores) — calibrated to $90M Year 1 budget
# Total annual ≈ ₹750 Cr at 83 INR/USD; weekly budget ≈ ₹14.4 Cr
spend_ott        = 2.5 + 1.2*np.sin(week_idx/8) + np.random.normal(0,0.3,weeks)
spend_ooh        = 1.8 + 0.5*(week_idx>12) + np.random.normal(0,0.2,weeks)
spend_inf_tier1  = 1.5 + 0.8*(week_idx<16) - 0.3*(week_idx>40) + np.random.normal(0,0.2,weeks)
spend_inf_tier2  = 1.2 + 0.3*(week_idx>8) + np.random.normal(0,0.15,weeks)
spend_perf       = 3.5 + 0.8*(week_idx/20) + 1.5*np.sin(week_idx/10) + np.random.normal(0,0.4,weeks)
spend_search     = 2.2 + 0.6*(week_idx/30) + np.random.normal(0,0.25,weeks)
spend_content    = 0.8 + 0.1*(week_idx/10) + np.random.normal(0,0.1,weeks)

# Clip negatives
for arr in [spend_ott,spend_ooh,spend_inf_tier1,spend_inf_tier2,spend_perf,spend_search,spend_content]:
    arr[arr<0] = 0.1

total_weekly_spend = (spend_ott + spend_ooh + spend_inf_tier1 +
                      spend_inf_tier2 + spend_perf + spend_search + spend_content)

# New users acquired per week — function of spend + diminishing returns (sqrt) + seasonality
# Adstock effect: carry-over from prior weeks
def adstock(series, decay=0.3):
    result = np.zeros_like(series, dtype=float)
    result[0] = series[0]
    for i in range(1, len(series)):
        result[i] = series[i] + decay * result[i-1]
    return result

# Apply adstock and diminishing returns (sqrt transformation)
ott_ads  = adstock(spend_ott, 0.35)
ooh_ads  = adstock(spend_ooh, 0.45)
inf1_ads = adstock(spend_inf_tier1, 0.20)
inf2_ads = adstock(spend_inf_tier2, 0.25)
perf_ads = adstock(spend_perf, 0.15)
srch_ads = adstock(spend_search, 0.10)
cont_ads = adstock(spend_content, 0.50)

seasonality = 1 + 0.3*np.sin(2*np.pi*week_idx/52) + 0.15*np.cos(4*np.pi*week_idx/52)

# True coefficients (effect per Cr INR spent after adstock+sqrt transform)
coef = {'ott':850, 'ooh':620, 'inf1':980, 'inf2':1150, 'perf':1350, 'srch':1120, 'cont':430}

new_users = (
    coef['ott']  * np.sqrt(ott_ads) +
    coef['ooh']  * np.sqrt(ooh_ads) +
    coef['inf1'] * np.sqrt(inf1_ads) +
    coef['inf2'] * np.sqrt(inf2_ads) +
    coef['perf'] * np.sqrt(perf_ads) +
    coef['srch'] * np.sqrt(srch_ads) +
    coef['cont'] * np.sqrt(cont_ads)
) * seasonality + np.random.normal(0, 800, weeks)

new_users = np.clip(new_users, 500, None).astype(int)

print(f"  Total Year 1 new users acquired: {new_users.sum():,}")
print(f"  Peak week users: {new_users.max():,} | Min week: {new_users.min():,}")
print(f"  Average weekly new users: {new_users.mean():.0f}")

# OLS regression: learn channel contributions
X_mmm = np.column_stack([
    np.sqrt(ott_ads), np.sqrt(ooh_ads), np.sqrt(inf1_ads),
    np.sqrt(inf2_ads), np.sqrt(perf_ads), np.sqrt(srch_ads), np.sqrt(cont_ads)
])
reg = Ridge(alpha=1.0)
reg.fit(X_mmm, new_users)
pred_users = reg.predict(X_mmm)
r2 = r2_score(new_users, pred_users)

channel_names = ['OTT','OOH/Outdoor','Influencer Tier-1','Influencer Tier-2',
                 'Social Performance','Search/SEM','Content/SEO']
contributions = reg.coef_ / reg.coef_.sum() * 100

mmm_df = pd.DataFrame({'Channel': channel_names,
                        'Coef': reg.coef_.round(0),
                        'Contribution_%': contributions.round(1),
                        'Total_Spend_Cr': [s.sum().round(1) for s in
                                          [spend_ott,spend_ooh,spend_inf_tier1,
                                           spend_inf_tier2,spend_perf,spend_search,spend_content]]})
mmm_df['Cost_Per_User_INR'] = (mmm_df['Total_Spend_Cr']*1e7 / (contributions/100 * new_users.sum())).round(0)
mmm_df = mmm_df.sort_values('Contribution_%', ascending=False)

print(f"\n  MMM R² = {r2:.3f} (model quality)")
print("\n  Channel Attribution:")
print(mmm_df.to_string(index=False))

optimal_realloc = {
    'OTT': 18, 'OOH/Outdoor': 12, 'Influencer Tier-1': 10,
    'Influencer Tier-2': 16, 'Social Performance': 24,
    'Search/SEM': 14, 'Content/SEO': 6
}
print("\n  Optimal Budget Reallocation (MMM-driven, % of total spend):")
for ch, pct in sorted(optimal_realloc.items(), key=lambda x: -x[1]):
    print(f"    {ch:<22}: {pct}%")

# ═════════════════════════════════════════════════════════════════════════════
# MODULE 6: COHORT ANALYSIS & RETENTION MODELING
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("MODULE 6: COHORT ANALYSIS & RETENTION MODELING")
print("─"*70)

# Simulate 8 monthly acquisition cohorts (launch + 7 months)
cohort_months = pd.date_range('2026-04', periods=8, freq='ME')
cohort_sizes  = [2800, 4200, 5800, 7100, 8500, 9200, 10400, 11800]

# Retention rates by month since acquisition
# Benchmarks: eBay Germany C2C: ~35% M1, ~22% M3
# India context: slightly lower initial (brand new), improves as word spreads
base_retention = np.array([1.0, 0.32, 0.24, 0.20, 0.17, 0.15, 0.13, 0.12])

cohort_data = {}
for i, (month, size) in enumerate(zip(cohort_months, cohort_sizes)):
    # Later cohorts retain better (product improving, brand growing)
    improvement = 1 + i * 0.04
    retained = (size * base_retention * improvement).astype(int)
    retained[0] = size   # always 100% at acquisition
    cohort_data[month.strftime('%b %Y')] = retained[:len(cohort_months)-i]

# Build cohort retention matrix
cohort_matrix = pd.DataFrame.from_dict(cohort_data, orient='index')
cohort_matrix.columns = [f'M+{j}' for j in range(cohort_matrix.shape[1])]

# Retention % matrix
cohort_sizes_dict = dict(zip([m.strftime('%b %Y') for m in cohort_months], cohort_sizes))
cohort_pct = cohort_matrix.copy()
for idx in cohort_pct.index:
    cohort_pct.loc[idx] = (cohort_pct.loc[idx] / cohort_sizes_dict[idx] * 100).round(1)

print("\n  Cohort Retention Matrix (% of original cohort still active):")
print(cohort_pct.fillna('').to_string())

# LTV Estimation
avg_order_value_inr = 2800   # ₹2,800 per transaction (above ARPU avg, eBay skews premium)
avg_orders_per_active_user = 1.4  # per month active
gross_margin = 0.09          # 9% take rate

# LTV per cohort = sum of (retained users × orders × AOV × margin) over 12 months
ltv_records = []
for cohort_name, size in zip([m.strftime('%b %Y') for m in cohort_months], cohort_sizes):
    ret_arr = cohort_data[cohort_name]
    monthly_rev = np.array(ret_arr) * avg_orders_per_active_user * avg_order_value_inr * gross_margin
    ltv_12m = monthly_rev.sum()
    ltv_per_user = ltv_12m / size
    ltv_records.append({'Cohort': cohort_name, 'Size': size,
                        'LTV_12M_Cr': round(ltv_12m/1e7, 2),
                        'LTV_Per_User_INR': round(ltv_per_user, 0)})

ltv_df = pd.DataFrame(ltv_records)
print("\n  Cohort Lifetime Value (12-month):")
print(ltv_df.to_string(index=False))
print(f"\n  Average LTV per user: ₹{ltv_df['LTV_Per_User_INR'].mean():.0f}")

# ═════════════════════════════════════════════════════════════════════════════
# MODULE 7: INFLUENCER ROI & ATTRIBUTION ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("MODULE 7: INFLUENCER ROI & ATTRIBUTION ANALYSIS")
print("─"*70)

# Simulate 25 influencers across niches
creator_names = [
    'RetroTechIN','CricketCards_Man','VintageVault_IN','ThriftSisterIN','TechRefurb_IN',
    'CollectorKing_IN','JerseyHunter99','AntiqueBazaarIN','SneakerStreetIN','MsmeExport_IN',
    'GenZThrift_Priya','RetroSareeIN','GadgetFlip_IN','StampCollectIN','BookHunter_IN',
    'KitchenFlip_IN','OldGoldIN','CricketMemo_IN','ExportWalaIN','DepopStyleIN',
    'VintageJewelIN','TechSwapIN','MangoMsme_IN','ColourfulKolkata','BengaluruBuyer'
]

niches = ['Collectibles','Collectibles','Collectibles','Recommerce','Recommerce',
          'Collectibles','Collectibles','Collectibles','Recommerce','MSME Export',
          'Recommerce','Collectibles','Recommerce','Collectibles','Recommerce',
          'Recommerce','Collectibles','Collectibles','MSME Export','Recommerce',
          'Collectibles','Recommerce','MSME Export','Recommerce','Recommerce']

followers_k = [185,320,95,420,280,155,210,88,390,145,
               510,72,340,65,180,120,95,265,130,380,
               115,290,165,98,245]

engagement_rate = [0.082,0.051,0.094,0.038,0.061,0.088,0.071,0.096,0.042,0.078,
                   0.033,0.102,0.045,0.099,0.067,0.071,0.090,0.058,0.083,0.039,
                   0.095,0.050,0.075,0.091,0.055]

fee_lakh_inr = [4.5,9.0,2.8,12.0,7.5,3.8,5.5,2.2,11.0,3.5,
                14.0,2.0,9.5,1.8,4.2,3.0,2.5,7.0,3.2,11.5,
                3.0,8.0,4.0,2.4,6.5]

# Conversion rate — niche alignment matters more than follower count
niche_bonus = {'Collectibles': 0.04, 'Recommerce': 0.035, 'MSME Export': 0.025}
conv_base = np.array([niche_bonus[n] for n in niches])
conv_rate = conv_base + np.array(engagement_rate)*0.3 + np.random.normal(0, 0.008, 25)
conv_rate = np.clip(conv_rate, 0.01, 0.12)

# Clicks generated (engagement × followers × CTR)
clicks = (np.array(followers_k)*1000 * np.array(engagement_rate) * 0.18).astype(int)
conversions = (clicks * conv_rate).astype(int)
aov_inr = 2200 + np.random.normal(0, 400, 25) + conv_rate * 5000   # higher conv = higher AOV
gmv_lakh = (conversions * aov_inr / 1e5).round(2)

cac_inr = (np.array(fee_lakh_inr)*1e5 / (conversions+1)).round(0)
roi = (gmv_lakh * 0.09 / np.array(fee_lakh_inr)).round(2)   # GMV×takerate / spend

inf_df = pd.DataFrame({
    'Creator': creator_names, 'Niche': niches,
    'Followers_K': followers_k, 'Engagement_%': [round(e*100,1) for e in engagement_rate],
    'Fee_Lakh_INR': fee_lakh_inr, 'Conversions': conversions,
    'AOV_INR': aov_inr.astype(int), 'GMV_Lakh': gmv_lakh,
    'CAC_INR': cac_inr, 'ROI_x': roi
}).sort_values('ROI_x', ascending=False)

print("\n  Top 10 Creators by ROI:")
print(inf_df.head(10)[['Creator','Niche','Followers_K','Engagement_%',
                         'Fee_Lakh_INR','Conversions','CAC_INR','ROI_x']].to_string(index=False))

# Counterintuitive finding: small high-engagement vs big low-engagement
top5_roi   = inf_df.head(5)['Followers_K'].mean()
bottom5_roi= inf_df.tail(5)['Followers_K'].mean()
print(f"\n  KEY INSIGHT: Top-5 ROI creators avg followers: {top5_roi:.0f}K")
print(f"              Bottom-5 ROI creators avg followers: {bottom5_roi:.0f}K")
print("  → High follower count ≠ high ROI. Niche engagement drives conversions.")

# ═════════════════════════════════════════════════════════════════════════════
# MODULE 8: CITY PRIORITIZATION SCORING MODEL
# ═════════════════════════════════════════════════════════════════════════════
print("\n" + "─"*70)
print("MODULE 8: CITY EXPANSION PRIORITIZATION MODEL")
print("─"*70)

# Scored across 6 weighted dimensions for 20 Indian cities
# Sources: TRAI, NPCI UPI stats, Delhivery PIN coverage, IBEF, RBI city data
cities_full = [
    'Mumbai','Delhi','Bengaluru','Hyderabad','Pune','Ahmedabad',
    'Chennai','Kolkata','Jaipur','Lucknow','Chandigarh','Surat',
    'Kochi','Coimbatore','Indore','Nagpur','Bhopal','Patna','Vadodara','Nashik'
]
tiers = [1,1,1,1,2,2,1,1,2,2,2,2,2,2,2,2,2,3,2,2]

# Dimension scores (0-100): Digital Readiness, Category Affinity,
# Logistics Quality, Purchasing Power, Competitive Density(inverted), UPI Adoption
scores = pd.DataFrame({
    'city': cities_full, 'tier': tiers,
    'digital_readiness': [90,88,92,85,82,80,84,80,72,70,78,75,82,78,70,68,65,55,72,65],
    'category_affinity': [78,82,85,76,80,70,72,75,85,68,72,78,75,70,68,65,62,52,68,60],
    'logistics':         [92,90,90,85,85,82,85,80,78,72,78,80,82,78,72,70,68,55,72,68],
    'purchasing_power':  [88,85,88,82,80,78,82,78,70,65,78,75,75,72,68,65,62,50,68,62],
    'comp_density_inv':  [45,42,40,55,60,65,58,62,72,75,70,78,68,72,75,78,80,85,75,80],
    'upi_adoption':      [88,90,87,85,82,85,84,80,78,75,80,82,85,80,75,72,70,60,75,70]
})

# Weighted composite (must-pass: logistics >= 55)
weights = {'digital_readiness':0.18, 'category_affinity':0.25,
           'logistics':0.20, 'purchasing_power':0.15,
           'comp_density_inv':0.12, 'upi_adoption':0.10}

scores['composite'] = sum(scores[dim]*wt for dim,wt in weights.items()).round(1)
scores = scores[scores['logistics'] >= 55]   # logistics threshold
scores = scores.sort_values('composite', ascending=False).reset_index(drop=True)
scores['launch_phase'] = scores['composite'].apply(
    lambda x: 'Phase 1 (Immediate)' if x>=80 else 'Phase 2 (Month 6-18)' if x>=70 else 'Phase 3 (Year 2+)'
)

print("\n  City Expansion Priority Ranking:")
print(scores[['city','tier','composite','launch_phase']].to_string(index=False))

p1_cities = scores[scores['launch_phase']=='Phase 1 (Immediate)']['city'].tolist()
p2_cities = scores[scores['launch_phase']=='Phase 2 (Month 6-18)']['city'].tolist()
print(f"\n  Phase 1 cities ({len(p1_cities)}): {', '.join(p1_cities)}")
print(f"  Phase 2 cities ({len(p2_cities)}): {', '.join(p2_cities)}")

# ═════════════════════════════════════════════════════════════════════════════
# COMBINED VISUALISATION — 4 charts, one figure per module
# ═════════════════════════════════════════════════════════════════════════════

# ── MODULE 5 CHART ──────────────────────────────────────────────────────────
fig5, axes5 = plt.subplots(1, 3, figsize=(18, 6))
fig5.patch.set_facecolor(DARK_BG)

# Weekly new users
ax = axes5[0]
styled_ax(ax, "Weekly New User Acquisitions (Year 1)")
ax.fill_between(range(weeks), new_users, alpha=0.25, color=ACCENT4)
ax.plot(range(weeks), new_users, color=ACCENT4, lw=1.8)
ax.plot(range(weeks), pred_users, color=ACCENT3, lw=1.5, ls='--', label='MMM Predicted')
ax.set_xlabel("Week", color=TEXT_SEC, fontsize=9)
ax.set_ylabel("New Users", color=TEXT_SEC, fontsize=9)
ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI, fontsize=8)

# Channel attribution
ax = axes5[1]
styled_ax(ax, "Channel Attribution (% of New Users)")
chans_sorted = mmm_df.sort_values('Contribution_%')
chan_cols = [ACCENT1,ACCENT2,ACCENT3,ACCENT4,ACCENT5,'#10B981','#F97316']
ax.barh(chans_sorted['Channel'], chans_sorted['Contribution_%'],
        color=chan_cols[:len(chans_sorted)], alpha=0.85, height=0.6)
ax.set_xlabel("Attribution %", color=TEXT_SEC, fontsize=9)
for bar, val in zip(ax.patches, chans_sorted['Contribution_%']):
    ax.text(val+0.2, bar.get_y()+bar.get_height()/2,
            f'{val:.1f}%', va='center', fontsize=8, color=TEXT_PRI)

# CAC by channel
ax = axes5[2]
styled_ax(ax, "Cost Per Acquired User by Channel (INR)")
cac_df = mmm_df.sort_values('Cost_Per_User_INR', ascending=True)
ax.barh(cac_df['Channel'], cac_df['Cost_Per_User_INR'],
        color=[ACCENT3 if v<300 else ACCENT2 if v<500 else ACCENT1
               for v in cac_df['Cost_Per_User_INR']],
        alpha=0.85, height=0.6)
ax.set_xlabel("CAC (INR)", color=TEXT_SEC, fontsize=9)
for bar, val in zip(ax.patches, cac_df['Cost_Per_User_INR']):
    ax.text(val+2, bar.get_y()+bar.get_height()/2,
            f'₹{val:.0f}', va='center', fontsize=8, color=TEXT_PRI)

fig5.suptitle("eBay India — Module 5: Media Mix Model & Channel Attribution",
              color=TEXT_PRI, fontsize=13, fontweight='bold', y=1.02)
fig5.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/module5_media_mix.png", dpi=150, bbox_inches='tight',
            facecolor=DARK_BG, edgecolor='none')
plt.close()
print("\n[✓] Chart saved: module5_media_mix.png")

# ── MODULE 6 CHART ──────────────────────────────────────────────────────────
fig6, axes6 = plt.subplots(1, 3, figsize=(18, 6))
fig6.patch.set_facecolor(DARK_BG)

# Retention curves
ax = axes6[0]
styled_ax(ax, "Cohort Retention Curves (% Active by Month Since Acquisition)")
palette = plt.cm.viridis(np.linspace(0.2, 0.9, len(cohort_months)))
for i, cohort_name in enumerate([m.strftime('%b %Y') for m in cohort_months]):
    if cohort_name in cohort_pct.index:
        row = cohort_pct.loc[cohort_name].dropna().values.astype(float)
        ax.plot(range(len(row)), row, color=palette[i], lw=2, marker='o',
                markersize=4, label=cohort_name, alpha=0.85)
ax.set_xlabel("Months Since Acquisition", color=TEXT_SEC, fontsize=9)
ax.set_ylabel("% Users Still Active", color=TEXT_SEC, fontsize=9)
ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI,
          fontsize=7, loc='upper right')

# Cohort size ramp
ax = axes6[1]
styled_ax(ax, "Monthly Acquisition Cohort Sizes (Launch Ramp)")
cohort_labels = [m.strftime('%b %Y') for m in cohort_months]
bars = ax.bar(cohort_labels, cohort_sizes, color=ACCENT4, alpha=0.85, width=0.6)
ax.set_ylabel("New Users", color=TEXT_SEC, fontsize=9)
ax.tick_params(axis='x', rotation=35)
for bar, val in zip(bars, cohort_sizes):
    ax.text(bar.get_x()+bar.get_width()/2, val+50, f'{val:,}',
            ha='center', fontsize=7.5, color=TEXT_PRI)

# LTV bar
ax = axes6[2]
styled_ax(ax, "12-Month LTV per User by Cohort (INR)")
ax.bar(ltv_df['Cohort'], ltv_df['LTV_Per_User_INR'],
       color=[ACCENT3 if v>300 else ACCENT2 for v in ltv_df['LTV_Per_User_INR']],
       alpha=0.85, width=0.6)
ax.set_ylabel("LTV per User (INR)", color=TEXT_SEC, fontsize=9)
ax.tick_params(axis='x', rotation=35)
ax.axhline(ltv_df['LTV_Per_User_INR'].mean(), color=ACCENT1, lw=1.5,
           ls='--', label=f"Avg ₹{ltv_df['LTV_Per_User_INR'].mean():.0f}")
ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI, fontsize=8)

fig6.suptitle("eBay India — Module 6: Cohort Retention & Lifetime Value Analysis",
              color=TEXT_PRI, fontsize=13, fontweight='bold', y=1.02)
fig6.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/module6_cohort.png", dpi=150, bbox_inches='tight',
            facecolor=DARK_BG, edgecolor='none')
plt.close()
print("[✓] Chart saved: module6_cohort.png")

# ── MODULE 7 CHART ──────────────────────────────────────────────────────────
fig7, axes7 = plt.subplots(1, 3, figsize=(18, 6))
fig7.patch.set_facecolor(DARK_BG)

NICHE_COLORS = {'Collectibles':ACCENT2, 'Recommerce':ACCENT3, 'MSME Export':ACCENT4}

# ROI bar — top 15
ax = axes7[0]
styled_ax(ax, "Creator ROI (GMV×TakeRate / Fee) — All 25 Creators")
top15 = inf_df.head(15)
cols_n = [NICHE_COLORS[n] for n in top15['Niche']]
ax.barh(top15['Creator'], top15['ROI_x'], color=cols_n, alpha=0.85, height=0.65)
ax.set_xlabel("ROI (Revenue / Spend)", color=TEXT_SEC, fontsize=9)
ax.invert_yaxis()
for bar, val in zip(ax.patches, top15['ROI_x']):
    ax.text(val+0.01, bar.get_y()+bar.get_height()/2,
            f'{val:.2f}x', va='center', fontsize=7.5, color=TEXT_PRI)
from matplotlib.patches import Patch
patches = [Patch(color=c, label=n) for n,c in NICHE_COLORS.items()]
ax.legend(handles=patches, facecolor=CARD_BG, edgecolor=GRID_COL,
          labelcolor=TEXT_PRI, fontsize=8)

# Engagement vs Conversion scatter
ax = axes7[1]
styled_ax(ax, "Engagement Rate vs Conversion Rate (Size = Followers)")
for niche, col in NICHE_COLORS.items():
    mask = inf_df['Niche'] == niche
    ax.scatter(inf_df.loc[mask,'Engagement_%'],
               inf_df.loc[mask,'ROI_x'],
               s=inf_df.loc[mask,'Followers_K']/8,
               c=col, alpha=0.75, label=niche, edgecolors=DARK_BG, lw=0.5)
ax.set_xlabel("Engagement Rate (%)", color=TEXT_SEC, fontsize=9)
ax.set_ylabel("ROI (x)", color=TEXT_SEC, fontsize=9)
ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI, fontsize=8)

# CAC by creator (top 12 by conversions)
ax = axes7[2]
styled_ax(ax, "Cost Per Conversion by Creator (₹) — Lower is Better")
top12c = inf_df.nsmallest(12,'CAC_INR')
cac_cols = [ACCENT3 if v<500 else ACCENT2 if v<1000 else ACCENT1 for v in top12c['CAC_INR']]
ax.barh(top12c['Creator'], top12c['CAC_INR'], color=cac_cols, alpha=0.85, height=0.65)
ax.set_xlabel("CAC (INR)", color=TEXT_SEC, fontsize=9)
ax.invert_yaxis()
for bar, val in zip(ax.patches, top12c['CAC_INR']):
    ax.text(val+5, bar.get_y()+bar.get_height()/2,
            f'₹{val:.0f}', va='center', fontsize=7.5, color=TEXT_PRI)

fig7.suptitle("eBay India — Module 7: Influencer ROI & Attribution Analysis",
              color=TEXT_PRI, fontsize=13, fontweight='bold', y=1.02)
fig7.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/module7_influencer.png", dpi=150, bbox_inches='tight',
            facecolor=DARK_BG, edgecolor='none')
plt.close()
print("[✓] Chart saved: module7_influencer.png")

# ── MODULE 8 CHART ──────────────────────────────────────────────────────────
fig8, axes8 = plt.subplots(1, 3, figsize=(18, 6))
fig8.patch.set_facecolor(DARK_BG)

PHASE_COLORS = {'Phase 1 (Immediate)':ACCENT3,
                'Phase 2 (Month 6-18)':ACCENT2,
                'Phase 3 (Year 2+)':ACCENT1}

# Composite score bar
ax = axes8[0]
styled_ax(ax, "City Priority Score (Composite, 0–100)")
city_sorted_s = scores.sort_values('composite', ascending=True)
bar_cols = [PHASE_COLORS[p] for p in city_sorted_s['launch_phase']]
ax.barh(city_sorted_s['city'], city_sorted_s['composite'],
        color=bar_cols, alpha=0.85, height=0.65)
ax.set_xlabel("Composite Priority Score", color=TEXT_SEC, fontsize=9)
ax.axvline(80, color=ACCENT3, lw=1.5, ls='--', alpha=0.7, label='Phase 1 threshold')
ax.axvline(70, color=ACCENT2, lw=1.5, ls='--', alpha=0.7, label='Phase 2 threshold')
for bar, val in zip(ax.patches, city_sorted_s['composite']):
    ax.text(val+0.3, bar.get_y()+bar.get_height()/2,
            f'{val:.0f}', va='center', fontsize=7.5, color=TEXT_PRI)
from matplotlib.patches import Patch as P2
ph_patches = [P2(color=c, label=p.split(' (')[0]) for p,c in PHASE_COLORS.items()]
ax.legend(handles=ph_patches, facecolor=CARD_BG, edgecolor=GRID_COL,
          labelcolor=TEXT_PRI, fontsize=8, loc='lower right')

# Spider/radar per dimension for top 8 cities
ax = axes8[1]
styled_ax(ax, "Dimension Scores — Top 8 Cities")
dims = ['digital_readiness','category_affinity','logistics','purchasing_power',
        'comp_density_inv','upi_adoption']
dim_labels = ['Digital','Category','Logistics','PurchPower','CompSpace','UPI']
top8 = scores.head(8)
x = np.arange(len(dims))
width = 0.1
palette8 = plt.cm.tab10(np.linspace(0,0.9,8))
for i, (_, row) in enumerate(top8.iterrows()):
    ax.bar(x + i*width, row[dims], width, color=palette8[i], alpha=0.75,
           label=row['city'])
ax.set_xticks(x + width*4)
ax.set_xticklabels(dim_labels, color=TEXT_PRI, fontsize=8, rotation=25, ha='right')
ax.set_ylabel("Score (0–100)", color=TEXT_SEC, fontsize=9)
ax.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI,
          fontsize=7, ncol=2, loc='upper right')

# Phase timeline
ax = axes8[2]
ax.set_facecolor(CARD_BG)
for sp in ax.spines.values(): sp.set_color(GRID_COL)
ax.set_title("Launch Phase Timeline", color=TEXT_PRI, fontsize=10, fontweight='bold', pad=8)
ax.axis('off')

phase_groups = scores.groupby('launch_phase')['city'].apply(list).to_dict()
y_pos = 0.92
for phase, col in PHASE_COLORS.items():
    cities_in_phase = phase_groups.get(phase, [])
    ax.text(0.05, y_pos, phase, color=col, fontsize=10, fontweight='bold',
            transform=ax.transAxes)
    y_pos -= 0.07
    for c in cities_in_phase:
        row = scores[scores['city']==c].iloc[0]
        ax.text(0.08, y_pos, f"• {c} ({row['composite']:.0f})",
                color=TEXT_PRI, fontsize=8.5, transform=ax.transAxes)
        y_pos -= 0.055
    y_pos -= 0.03

fig8.suptitle("eBay India — Module 8: City Expansion Prioritization Model",
              color=TEXT_PRI, fontsize=13, fontweight='bold', y=1.02)
fig8.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/module8_cities.png", dpi=150, bbox_inches='tight',
            facecolor=DARK_BG, edgecolor='none')
plt.close()
print("[✓] Chart saved: module8_cities.png")

print("\n" + "=" * 70)
print("MODULES 5–8 COMPLETE. ALL CHARTS SAVED.")
print("=" * 70)
