"""
MODULE 1: eBay India Relaunch — Market Sizing & TAM/SAM/SOM Model
Data sources: Statista Dossier, PCMI India E-Commerce 2024-25, Bain & Company,
              DGFT MSME Export Data, Grand View Research (Collectibles),
              Market Research Future (Refurbished Electronics)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import warnings
warnings.filterwarnings('ignore')

OUTPUT_DIR = "/home/claude/ebay_india_analytics/outputs"

# ─────────────────────────────────────────────────────────────────────────────
# SECTION A: INDIA E-COMMERCE MARKET BASELINE (Statista + PCMI)
# ─────────────────────────────────────────────────────────────────────────────

years = [2022, 2023, 2024, 2025, 2026, 2027, 2028, 2029, 2030]

total_ecomm_gmv = [50, 60, 125, 145, 168, 195, 230, 265, 345]
online_shoppers_m = [220, 250, 280, 295, 330, 370, 415, 455, 500]
arpu_usd = [110, 132, 167, 183, 200, 218, 238, 260, 285]

baseline_df = pd.DataFrame({
    'Year': years,
    'Total_Ecomm_GMV_B_USD': total_ecomm_gmv,
    'Online_Shoppers_M': online_shoppers_m,
    'ARPU_USD': arpu_usd
})

print("=" * 70)
print("MODULE 1: MARKET SIZING — eBay India Relaunch")
print("=" * 70)
print("\n[A] India E-Commerce Baseline")
print(baseline_df.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION B: THREE-VERTICAL TAM/SAM/SOM MODEL
# ─────────────────────────────────────────────────────────────────────────────

# ── VERTICAL 1: Collectibles, Antiques & Authenticated Rare Goods ──────────
# Source: Grand View Research India Collectibles $25B by 2033 at 10.2% CAGR
# Collectibles CAGR confirmed across multiple sources
collectibles_tam_2025 = 18.0   # $B — current market, growing to $25B by 2033
collectibles_digital_penetration = 0.12   # 12% of collectibles trade is online (nascent)
collectibles_sam = collectibles_tam_2025 * collectibles_digital_penetration
# eBay's realistic share in Year 1: 8% of SAM (no competitor, brand building)
# Year 3: 25% of SAM as brand recognition grows (Germany model: 20% C2C uplift in 18 months)
collectibles_som_y1 = collectibles_sam * 0.08
collectibles_som_y3 = collectibles_sam * 0.25

# ── VERTICAL 2: Recommerce / C2C / Certified Refurbished Electronics ────────
# Source: Market Research Future — India Refurbished Electronics $14B 2025, CAGR 13.2%
# Amazon Renewed exit (March 2025) + Flipkart 2GUD closure = immediate market vacancy
refurb_tam_2025 = 14.0         # $B
# C2C recommerce (broader): OLX/Quikr unorganised market approx $5-6B additional
c2c_tam_2025 = 11.0            # $B — India recommerce (Bain projection)
total_recommerce_tam = refurb_tam_2025 + c2c_tam_2025  # $25B combined

# Organised/trusted digital: only ~15% currently has a credible platform
# Amazon Renewed exit freed up ~35% of the organised refurb share
recommerce_organised_share = 0.15
recommerce_vacancy_multiplier = 1.35   # 35% uplift from Amazon/Flipkart exit
recommerce_sam = total_recommerce_tam * recommerce_organised_share * recommerce_vacancy_multiplier
recommerce_som_y1 = recommerce_sam * 0.10   # 10% of SAM — entering a new market
recommerce_som_y3 = recommerce_sam * 0.28   # 28% — eBay's global C2C dominance + brand recovery

# ── VERTICAL 3: MSME Global Export Enablement ──────────────────────────────
# Source: DGFT — India ecommerce exports currently $3.5B vs target $200B by 2030
# Government building 5 ecommerce export hubs
# McKinsey: 53% of MSMEs favor D2C/marketplace export route
msme_current_exports_b = 3.5    # $B — actual 2024 ecommerce exports
msme_target_2030 = 200.0        # $B — government target
# Realistic: India reaches $25-30B ecommerce exports by 2028 at current trajectory
msme_realistic_2028 = 28.0      # $B

# TAM = realistic 2028 export market
# SAM = portion accessible via marketplace model (vs direct D2C website) ~45%
msme_sam = msme_realistic_2028 * 0.45
# eBay's share: starts small (brand trust, language tools) but grows fast
msme_som_y1 = msme_sam * 0.04   # 4% — infrastructure build year
msme_som_y3 = msme_sam * 0.14   # 14% — post-ONDC integration, Hindi listing tools

# ── Summary Table ──────────────────────────────────────────────────────────
tam_sam_som = pd.DataFrame({
    'Vertical': ['Collectibles & Auth. Goods', 'Recommerce & C2C', 'MSME Global Exports'],
    'TAM_2025_B': [collectibles_tam_2025, total_recommerce_tam, msme_current_exports_b],
    'SAM_B': [round(collectibles_sam, 2), round(recommerce_sam, 2), round(msme_sam, 2)],
    'SOM_Year1_M': [round(collectibles_som_y1*1000, 1), round(recommerce_som_y1*1000, 1), round(msme_som_y1*1000, 1)],
    'SOM_Year3_M': [round(collectibles_som_y3*1000, 1), round(recommerce_som_y3*1000, 1), round(msme_som_y3*1000, 1)],
})

print("\n[B] TAM / SAM / SOM by Vertical (USD Billions / Millions)")
print(tam_sam_som.to_string(index=False))

total_y1 = tam_sam_som['SOM_Year1_M'].sum()
total_y3 = tam_sam_som['SOM_Year3_M'].sum()
print(f"\n  → Combined eBay India GMV Target Year 1:  ${total_y1:.0f}M")
print(f"  → Combined eBay India GMV Target Year 3:  ${total_y3:.0f}M")

# ─────────────────────────────────────────────────────────────────────────────
# SECTION C: REVENUE PROJECTION MODEL (GMV → NET REVENUE)
# ─────────────────────────────────────────────────────────────────────────────
# eBay's global take rate: ~13.5% of GMV (mix of listing fees, FVF, ads, shipping)
# India: conservatively 9% Year 1 (lower fees to attract sellers — Germany model)
# Rising to 12% by Year 3 as advertising and shipping revenue scale

take_rates = [0.09, 0.10, 0.12]   # Year 1, 2, 3
gmv_y1 = total_y1    # $M
gmv_y2 = total_y1 * 1.55   # 55% GMV growth Year 2 (platform flywheel kicks in)
gmv_y3 = total_y3    # $M

revenue_y1 = gmv_y1 * take_rates[0]
revenue_y2 = gmv_y2 * take_rates[1]
revenue_y3 = gmv_y3 * take_rates[2]

print("\n[C] Revenue Projection from GMV (Take Rate Model)")
proj_df = pd.DataFrame({
    'Year': ['Year 1', 'Year 2', 'Year 3'],
    'GMV_USD_M': [round(gmv_y1, 1), round(gmv_y2, 1), round(gmv_y3, 1)],
    'Take_Rate_%': ['9.0%', '10.0%', '12.0%'],
    'Net_Revenue_USD_M': [round(revenue_y1, 1), round(revenue_y2, 1), round(revenue_y3, 1)]
})
print(proj_df.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# SECTION D: BREAK-EVEN AND PAYBACK ANALYSIS
# ─────────────────────────────────────────────────────────────────────────────
# Launch investment: $80-100M (Phase 1 capex + marketing + tech + ops)
# Based on: Amazon's India entry at $5B (extreme) vs. niche marketplace entries
# eBay's Germany/UK C2C initiatives cost ~$50M each; India is a bigger market
# Conservative estimate: $90M Year 1 investment

investment_y1 = 90.0   # $M
investment_y2 = 55.0   # $M (sustaining, seller incentives, Tier-2 expansion)
investment_y3 = 35.0   # $M (optimization phase)

opex_ratio = 0.65   # Typical marketplace: 65% of revenue goes to opex in early years
net_margin_y1 = revenue_y1 * (1 - opex_ratio) - investment_y1
net_margin_y2 = revenue_y2 * (1 - opex_ratio) - investment_y2
net_margin_y3 = revenue_y3 * (1 - opex_ratio) - investment_y3

cumulative_p_l = [net_margin_y1,
                  net_margin_y1 + net_margin_y2,
                  net_margin_y1 + net_margin_y2 + net_margin_y3]

print("\n[D] Break-Even Analysis")
be_df = pd.DataFrame({
    'Year': ['Year 1', 'Year 2', 'Year 3'],
    'Revenue_M': [round(revenue_y1, 1), round(revenue_y2, 1), round(revenue_y3, 1)],
    'Investment_M': [investment_y1, investment_y2, investment_y3],
    'Net_PL_M': [round(x, 1) for x in [net_margin_y1, net_margin_y2, net_margin_y3]],
    'Cumulative_PL_M': [round(x, 1) for x in cumulative_p_l]
})
print(be_df.to_string(index=False))

# ─────────────────────────────────────────────────────────────────────────────
# VISUALISATION
# ─────────────────────────────────────────────────────────────────────────────

fig = plt.figure(figsize=(18, 14))
fig.patch.set_facecolor('#0F1117')
gs = GridSpec(3, 3, figure=fig, hspace=0.45, wspace=0.38)

DARK_BG = '#0F1117'
CARD_BG = '#1A1D27'
ACCENT1 = '#E53238'   # eBay Red
ACCENT2 = '#F5AF02'   # eBay Yellow
ACCENT3 = '#86B817'   # eBay Green
ACCENT4 = '#3665F3'   # eBay Blue
TEXT_PRI = '#FFFFFF'
TEXT_SEC = '#9EA3B0'
GRID_COL = '#2A2D3A'

def styled_ax(ax, title=''):
    ax.set_facecolor(CARD_BG)
    for spine in ax.spines.values():
        spine.set_color(GRID_BG := '#2A2D3A')
    ax.tick_params(colors=TEXT_SEC, labelsize=8)
    ax.xaxis.label.set_color(TEXT_SEC)
    ax.yaxis.label.set_color(TEXT_SEC)
    ax.grid(color=GRID_COL, linewidth=0.4, linestyle='--', alpha=0.6)
    if title:
        ax.set_title(title, color=TEXT_PRI, fontsize=10, fontweight='bold', pad=10)

# ── Plot 1: India E-Commerce GMV Growth ─────────────────────────────────────
ax1 = fig.add_subplot(gs[0, :2])
styled_ax(ax1, "India E-Commerce Total GMV Growth 2022–2030 ($B)")
ax1.fill_between(baseline_df['Year'], baseline_df['Total_Ecomm_GMV_B_USD'],
                 alpha=0.2, color=ACCENT4)
ax1.plot(baseline_df['Year'], baseline_df['Total_Ecomm_GMV_B_USD'],
         color=ACCENT4, linewidth=2.5, marker='o', markersize=6)
for _, row in baseline_df.iterrows():
    ax1.annotate(f"${row['Total_Ecomm_GMV_B_USD']}B",
                 (row['Year'], row['Total_Ecomm_GMV_B_USD']),
                 textcoords="offset points", xytext=(0, 10),
                 fontsize=8, color=TEXT_PRI, ha='center')
ax1.set_ylabel("GMV ($B USD)", color=TEXT_SEC, fontsize=9)
ax1.set_xlim(2021.5, 2030.5)

# ── Plot 2: Online Shoppers Growth ─────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 2])
styled_ax(ax2, "Online Shoppers (M)")
ax2.bar(baseline_df['Year'], baseline_df['Online_Shoppers_M'],
        color=[ACCENT3 if y >= 2026 else ACCENT4 for y in baseline_df['Year']],
        alpha=0.85, width=0.7)
ax2.set_ylabel("Shoppers (M)", color=TEXT_SEC, fontsize=9)
ax2.tick_params(axis='x', rotation=45)

# ── Plot 3: TAM/SAM/SOM waterfall per vertical ──────────────────────────────
ax3 = fig.add_subplot(gs[1, :])
styled_ax(ax3, "TAM → SAM → SOM by Vertical ($B and $M) — eBay India Three Priority Categories")

verticals = ['Collectibles &\nAuth. Goods', 'Recommerce\n& C2C', 'MSME Global\nExports']
x = np.arange(len(verticals))
width = 0.22

tam_vals = [collectibles_tam_2025, total_recommerce_tam, msme_current_exports_b]
sam_vals = [collectibles_sam, recommerce_sam, msme_sam]
som_y1_vals = [collectibles_som_y1, recommerce_som_y1, msme_som_y1]
som_y3_vals = [collectibles_som_y3, recommerce_som_y3, msme_som_y3]

bars_tam = ax3.bar(x - 1.5*width, tam_vals, width, label='TAM ($B)', color=ACCENT4, alpha=0.7)
bars_sam = ax3.bar(x - 0.5*width, sam_vals, width, label='SAM ($B)', color=ACCENT2, alpha=0.85)
bars_y1  = ax3.bar(x + 0.5*width, som_y1_vals, width, label='SOM Year 1 ($B)', color=ACCENT3, alpha=0.85)
bars_y3  = ax3.bar(x + 1.5*width, som_y3_vals, width, label='SOM Year 3 ($B)', color=ACCENT1, alpha=0.85)

ax3.set_xticks(x)
ax3.set_xticklabels(verticals, color=TEXT_PRI, fontsize=10)
ax3.set_ylabel("Value ($B USD)", color=TEXT_SEC, fontsize=9)
ax3.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI, fontsize=8, loc='upper right')

for bars in [bars_tam, bars_sam, bars_y1, bars_y3]:
    for bar in bars:
        h = bar.get_height()
        label = f"${h:.1f}B" if h >= 1 else f"${h*1000:.0f}M"
        ax3.text(bar.get_x() + bar.get_width()/2, h + 0.2,
                 label, ha='center', va='bottom', fontsize=7.5, color=TEXT_PRI)

# ── Plot 4: Revenue & P&L over 3 years ─────────────────────────────────────
ax4 = fig.add_subplot(gs[2, :2])
styled_ax(ax4, "eBay India Revenue Projection & Cumulative P&L ($M)")

yr_labels = ['Year 1', 'Year 2', 'Year 3']
revenues = [revenue_y1, revenue_y2, revenue_y3]
investments = [investment_y1, investment_y2, investment_y3]
cumpl = cumulative_p_l

ax4_twin = ax4.twinx()
ax4_twin.set_facecolor(CARD_BG)

x_pos = np.arange(3)
ax4.bar(x_pos - 0.15, revenues, 0.3, color=ACCENT3, alpha=0.85, label='Net Revenue ($M)')
ax4.bar(x_pos + 0.15, investments, 0.3, color=ACCENT1, alpha=0.75, label='Investment ($M)')

ax4_twin.plot(x_pos, cumpl, color=ACCENT2, linewidth=2.5,
              marker='D', markersize=8, label='Cumulative P&L ($M)')
for i, v in enumerate(cumpl):
    ax4_twin.annotate(f"${v:.0f}M", (x_pos[i], v),
                      textcoords="offset points",
                      xytext=(8, 4), fontsize=8.5, color=ACCENT2, fontweight='bold')

ax4_twin.axhline(0, color=TEXT_SEC, linewidth=1, linestyle='--', alpha=0.5)
ax4_twin.tick_params(colors=TEXT_SEC, labelsize=8)
ax4_twin.spines['right'].set_color(GRID_COL)
ax4_twin.set_ylabel("Cumulative P&L ($M)", color=ACCENT2, fontsize=9)

ax4.set_xticks(x_pos)
ax4.set_xticklabels(yr_labels, color=TEXT_PRI, fontsize=10)
ax4.set_ylabel("$M USD", color=TEXT_SEC, fontsize=9)
ax4.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI,
           fontsize=8, loc='upper left')
ax4_twin.legend(facecolor=CARD_BG, edgecolor=GRID_COL, labelcolor=TEXT_PRI,
                fontsize=8, loc='upper right')

# ── Plot 5: Market Penetration Funnel ───────────────────────────────────────
ax5 = fig.add_subplot(gs[2, 2])
styled_ax(ax5, "eBay India — Year 1 Funnel")

funnel_stages = ['India Online\nShoppers', 'eBay\nAware', 'eBay\nVisited', 'First\nPurchase', 'Repeat\nBuyer']
# Year 1 assumptions:
# Awareness: 15% of 295M shoppers from campaign
# Visit: 40% of aware users (strong creative, QR codes, word of mouth)
# Purchase: 8% conversion (higher than avg due to trust-first design)
# Repeat: 35% of purchasers (Germany model benchmark)
funnel_vals = [295, 44.25, 17.7, 1.42, 0.50]  # in millions
funnel_colors = [ACCENT4, ACCENT3, ACCENT3, ACCENT2, ACCENT1]

for i, (stage, val, col) in enumerate(zip(funnel_stages, funnel_vals, funnel_colors)):
    bar = ax5.barh(i, val, color=col, alpha=0.85, height=0.6)
    ax5.text(val + 0.5, i, f"{val:.1f}M", va='center', fontsize=8, color=TEXT_PRI)

ax5.set_yticks(range(len(funnel_stages)))
ax5.set_yticklabels(funnel_stages, color=TEXT_PRI, fontsize=8.5)
ax5.set_xlabel("Users (Millions)", color=TEXT_SEC, fontsize=9)
ax5.invert_yaxis()

# ── Title ──────────────────────────────────────────────────────────────────
fig.text(0.5, 0.97,
         "eBay India Relaunch — Module 1: Market Sizing & TAM/SAM/SOM Analysis",
         ha='center', va='top', fontsize=14, color=TEXT_PRI, fontweight='bold')
fig.text(0.5, 0.945,
         "Sources: Statista India E-Commerce Dossier 2025 | PCMI Asia-Pacific Data Library | Bain & Co How India Shops 2025 | DGFT | Grand View Research | Market Research Future",
         ha='center', va='top', fontsize=7.5, color=TEXT_SEC)

fig.set_facecolor(DARK_BG)
plt.savefig(f"{OUTPUT_DIR}/module1_market_sizing.png", dpi=150, bbox_inches='tight',
            facecolor=DARK_BG, edgecolor='none')
plt.close()
print(f"\n[✓] Chart saved: module1_market_sizing.png")
print("\n" + "=" * 70)
print("MODULE 1 COMPLETE")
print(f"  Total Year 1 GMV Target:     ${total_y1:.0f}M")
print(f"  Total Year 3 GMV Target:     ${total_y3:.0f}M")
print(f"  Year 1 Net Revenue:          ${revenue_y1:.1f}M")
print(f"  Year 3 Net Revenue:          ${revenue_y3:.1f}M")
print(f"  Break-Even (Cumulative):     Approximately mid-Year 3")
print("=" * 70)
