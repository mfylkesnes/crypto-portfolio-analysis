#!/usr/bin/env python3
"""
Debug Drawdown Calculations
"""

import pandas as pd
import numpy as np
import quantstats as qs

# Load and filter data
data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                  index_col=0, parse_dates=True)

# Filter data to start from January 2nd, 2025
start_date = pd.Timestamp('2025-01-02')
data_filtered = data[data.index >= start_date].copy()

print("=== DEBUGGING DRAWDOWN CALCULATIONS ===")
print(f"Data range: {data_filtered.index[0]} to {data_filtered.index[-1]}")
print(f"Total observations: {len(data_filtered)}")

# Focus on HYPE as an example
hype_prices = data_filtered['HYPE'].dropna()
print(f"\n=== HYPE PRICE ANALYSIS ===")
print(f"Start price (Jan 2): ${hype_prices.iloc[0]:.2f}")
print(f"Current price: ${hype_prices.iloc[-1]:.2f}")
print(f"Max price: ${hype_prices.max():.2f}")
print(f"Min price: ${hype_prices.min():.2f}")

# Calculate returns
hype_returns = hype_prices.pct_change().dropna()
print(f"Total return: {((hype_prices.iloc[-1] / hype_prices.iloc[0]) - 1):.2%}")

# Calculate drawdown using quantstats
drawdown_series = qs.stats.to_drawdown_series(hype_returns)
print(f"\n=== DRAWDOWN ANALYSIS ===")
print(f"Current drawdown: {drawdown_series.iloc[-1]:.2%}")
print(f"Max drawdown: {drawdown_series.min():.2%}")

# Calculate underwater time (percentage below peaks)
underwater_days = (drawdown_series < -0.01).sum()  # More than 1% down from peak
total_days = len(drawdown_series)
underwater_pct = (underwater_days / total_days) * 100

print(f"Days underwater (>1% from peak): {underwater_days}/{total_days} ({underwater_pct:.1f}%)")

# Let's look at recent performance (last 30 days)
recent_data = hype_prices.tail(30)
recent_returns = recent_data.pct_change().dropna()
recent_drawdown = qs.stats.to_drawdown_series(recent_returns)

print(f"\n=== RECENT PERFORMANCE (Last 30 days) ===")
print(f"Recent start: ${recent_data.iloc[0]:.2f}")
print(f"Recent current: ${recent_data.iloc[-1]:.2f}")
print(f"Recent max: ${recent_data.max():.2f}")
print(f"Recent return: {((recent_data.iloc[-1] / recent_data.iloc[0]) - 1):.2%}")
print(f"Recent max drawdown: {recent_drawdown.min():.2%}")
print(f"Recent current drawdown: {recent_drawdown.iloc[-1]:.2%}")

# Show the last few prices to understand current state
print(f"\n=== LAST 10 HYPE PRICES ===")
for i in range(-10, 0):
    date = hype_prices.index[i]
    price = hype_prices.iloc[i]
    print(f"{date.strftime('%Y-%m-%d')}: ${price:.2f}")

# Check if the issue is in how we calculate peaks
print(f"\n=== MANUAL DRAWDOWN CALCULATION ===")
# Calculate running maximum (peaks)
running_max = hype_prices.expanding().max()
manual_drawdown = (hype_prices / running_max) - 1

print(f"Manual current drawdown: {manual_drawdown.iloc[-1]:.2%}")
print(f"Manual max drawdown: {manual_drawdown.min():.2%}")

# Show when HYPE was at recent peaks
print(f"\n=== RECENT PEAK ANALYSIS ===")
recent_max = hype_prices.iloc[-30:].max()  # Max in last 30 days
all_time_max = hype_prices.max()
print(f"All-time max: ${all_time_max:.2f}")
print(f"Recent peak (last 30 days): ${recent_max:.2f}")
print(f"Current vs all-time peak: {((hype_prices.iloc[-1] / all_time_max) - 1):.2%}")
print(f"Current vs recent peak: {((hype_prices.iloc[-1] / recent_max) - 1):.2%}")

# Find the peak date
max_date = hype_prices.idxmax()
print(f"All-time peak date: {max_date.strftime('%Y-%m-%d')} (${hype_prices[max_date]:.2f})")

# Analyze the "underwater" percentage issue
print(f"\n=== UNDERWATER TIME ANALYSIS ===")
print("The high underwater percentage means HYPE spent most time below its all-time peak.")
print("But this doesn't mean it was always declining - it had many recoveries!")
