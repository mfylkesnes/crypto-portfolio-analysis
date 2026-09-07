#!/usr/bin/env python3
"""
Advanced Risk Assessment Charts
Comprehensive risk analysis beyond drawdowns and underwater charts
"""

import pandas as pd
import numpy as np
import quantstats as qs
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def load_data():
    """Load and filter cryptocurrency price data from Jan 2, 2025"""
    try:
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                          index_col=0, parse_dates=True)
        
        # Filter data to start from January 2nd, 2025
        start_date = pd.Timestamp('2025-01-02')
        data_filtered = data[data.index >= start_date]
        
        print(f"✓ Loaded data for {len(data_filtered.columns)} cryptocurrencies")
        print(f"  Date range: {data_filtered.index[0]} to {data_filtered.index[-1]}")
        print(f"  Total observations: {len(data_filtered)}")
        
        return data_filtered
    except FileNotFoundError:
        print("✗ Error: crypto_prices.csv not found")
        return None

def prepare_returns_data(price_data):
    """Prepare returns data for analysis"""
    # Calculate returns
    returns = price_data.pct_change().dropna()
    
    # Create equal-weight portfolio
    weights = np.array([0.125] * len(returns.columns))
    portfolio_returns = returns.dot(weights)
    
    return returns, portfolio_returns

def create_volatility_charts(returns, portfolio_returns):
    """Create volatility-based risk charts"""
    
    print("\n📊 Creating Volatility Risk Charts...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Volatility Risk Analysis', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Rolling Volatility (30-day)
    window = 30
    rolling_vol_portfolio = portfolio_returns.rolling(window).std() * np.sqrt(252) * 100
    
    ax1.plot(rolling_vol_portfolio.index, rolling_vol_portfolio, 
             color='#2E86AB', linewidth=2, label='Portfolio')
    
    # Add individual asset volatilities
    colors = ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    for i, symbol in enumerate(returns.columns):
        rolling_vol = returns[symbol].rolling(window).std() * np.sqrt(252) * 100
        ax1.plot(rolling_vol.index, rolling_vol, alpha=0.3, color=colors[i % len(colors)])
    
    ax1.set_title('Rolling 30-Day Volatility (Annualized %)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Volatility (%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Volatility Distribution Comparison
    portfolio_vol = portfolio_returns.std() * np.sqrt(252) * 100
    individual_vols = [returns[symbol].std() * np.sqrt(252) * 100 for symbol in returns.columns]
    
    assets = ['Portfolio'] + list(returns.columns)
    volatilities = [portfolio_vol] + individual_vols
    colors_vol = ['#2E86AB'] + colors
    
    bars = ax2.bar(assets, volatilities, color=colors_vol, alpha=0.8)
    ax2.set_title('Annualized Volatility Comparison', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Volatility (%)')
    ax2.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, value in zip(bars, volatilities):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{value:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Risk-Return Scatter Plot
    annual_returns = []
    annual_vols = []
    
    # Portfolio metrics
    portfolio_annual_return = portfolio_returns.mean() * 252 * 100
    annual_returns.append(portfolio_annual_return)
    annual_vols.append(portfolio_vol)
    
    # Individual asset metrics
    for symbol in returns.columns:
        annual_return = returns[symbol].mean() * 252 * 100
        annual_vol = returns[symbol].std() * np.sqrt(252) * 100
        annual_returns.append(annual_return)
        annual_vols.append(annual_vol)
    
    scatter = ax3.scatter(annual_vols, annual_returns, s=200, c=colors_vol, alpha=0.7, edgecolors='white', linewidth=2)
    
    # Add labels
    for i, (vol, ret, asset) in enumerate(zip(annual_vols, annual_returns, assets)):
        ax3.annotate(asset, (vol, ret), xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')
    
    ax3.set_xlabel('Volatility (%)')
    ax3.set_ylabel('Annual Return (%)')
    ax3.set_title('Risk-Return Profile', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # Add efficiency frontier concept line
    ax3.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Break-even')
    ax3.legend()
    
    # 4. Sharpe Ratio Comparison
    risk_free_rate = 0.05  # 5% risk-free rate
    sharpe_ratios = []
    
    # Portfolio Sharpe
    portfolio_sharpe = (portfolio_annual_return - risk_free_rate * 100) / portfolio_vol
    sharpe_ratios.append(portfolio_sharpe)
    
    # Individual Sharpe ratios
    for i, symbol in enumerate(returns.columns):
        annual_return = returns[symbol].mean() * 252 * 100
        annual_vol = returns[symbol].std() * np.sqrt(252) * 100
        sharpe = (annual_return - risk_free_rate * 100) / annual_vol if annual_vol > 0 else 0
        sharpe_ratios.append(sharpe)
    
    bars = ax4.bar(assets, sharpe_ratios, color=colors_vol, alpha=0.8)
    ax4.set_title('Sharpe Ratio Comparison (Higher is Better)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Sharpe Ratio')
    ax4.tick_params(axis='x', rotation=45)
    ax4.axhline(y=0, color='red', linestyle='-', alpha=0.5)
    
    # Add value labels
    for bar, value in zip(bars, sharpe_ratios):
        height = bar.get_height()
        y_pos = height + 0.02 if height >= 0 else height - 0.05
        ax4.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{value:.2f}', ha='center', va='bottom' if height >= 0 else 'top', 
                fontsize=10, fontweight='bold')
    
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/volatility_risk_charts.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return volatilities, sharpe_ratios

def create_distribution_charts(returns, portfolio_returns):
    """Create return distribution and tail risk charts"""
    
    print("\n📊 Creating Distribution & Tail Risk Charts...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Return Distribution & Tail Risk Analysis', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Return Distribution Histograms
    portfolio_returns_pct = portfolio_returns * 100
    
    ax1.hist(portfolio_returns_pct, bins=50, alpha=0.7, color='#2E86AB', 
             label='Portfolio', density=True, edgecolor='white')
    
    # Add normal distribution overlay
    mu, sigma = portfolio_returns_pct.mean(), portfolio_returns_pct.std()
    x = np.linspace(portfolio_returns_pct.min(), portfolio_returns_pct.max(), 100)
    normal_dist = stats.norm.pdf(x, mu, sigma)
    ax1.plot(x, normal_dist, 'r--', linewidth=2, label=f'Normal (μ={mu:.1f}%, σ={sigma:.1f}%)')
    
    ax1.set_title('Portfolio Daily Return Distribution', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Daily Return (%)')
    ax1.set_ylabel('Density')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Add percentile lines
    percentiles = [1, 5, 95, 99]
    for p in percentiles:
        value = np.percentile(portfolio_returns_pct, p)
        ax1.axvline(value, color='orange', linestyle=':', alpha=0.7)
        ax1.text(value, ax1.get_ylim()[1] * 0.9, f'{p}th', rotation=90, ha='center', fontsize=8)
    
    # 2. Box Plot Comparison
    box_data = [portfolio_returns_pct] + [returns[symbol] * 100 for symbol in returns.columns]
    box_labels = ['Portfolio'] + list(returns.columns)
    
    bp = ax2.boxplot(box_data, labels=box_labels, patch_artist=True)
    colors_box = ['#2E86AB'] + ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    for patch, color in zip(bp['boxes'], colors_box):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    ax2.set_title('Return Distribution Box Plot', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Daily Return (%)')
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3, axis='y')
    ax2.axhline(y=0, color='red', linestyle='-', alpha=0.3)
    
    # 3. Value at Risk (VaR) Analysis
    var_levels = [0.95, 0.99]  # 95% and 99% confidence levels
    portfolio_var = {}
    individual_vars = {symbol: {} for symbol in returns.columns}
    
    for level in var_levels:
        # Portfolio VaR
        portfolio_var[level] = np.percentile(portfolio_returns_pct, (1 - level) * 100)
        
        # Individual VaRs
        for symbol in returns.columns:
            individual_vars[symbol][level] = np.percentile(returns[symbol] * 100, (1 - level) * 100)
    
    # Plot VaR comparison
    var_95_values = [portfolio_var[0.95]] + [individual_vars[symbol][0.95] for symbol in returns.columns]
    var_99_values = [portfolio_var[0.99]] + [individual_vars[symbol][0.99] for symbol in returns.columns]
    
    x_pos = np.arange(len(box_labels))
    width = 0.35
    
    bars1 = ax3.bar(x_pos - width/2, np.abs(var_95_values), width, label='95% VaR', alpha=0.8, color='orange')
    bars2 = ax3.bar(x_pos + width/2, np.abs(var_99_values), width, label='99% VaR', alpha=0.8, color='red')
    
    ax3.set_title('Value at Risk (VaR) Comparison', fontsize=12, fontweight='bold')
    ax3.set_ylabel('VaR (% Daily Loss)')
    ax3.set_xticks(x_pos)
    ax3.set_xticklabels(box_labels, rotation=45)
    ax3.legend()
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                    f'{height:.1f}%', ha='center', va='bottom', fontsize=8)
    
    # 4. Skewness and Kurtosis Analysis
    skewness_values = [stats.skew(portfolio_returns_pct)] + [stats.skew(returns[symbol] * 100) for symbol in returns.columns]
    kurtosis_values = [stats.kurtosis(portfolio_returns_pct)] + [stats.kurtosis(returns[symbol] * 100) for symbol in returns.columns]
    
    scatter = ax4.scatter(skewness_values, kurtosis_values, s=200, c=colors_box, alpha=0.7, edgecolors='white', linewidth=2)
    
    # Add labels
    for i, (skew, kurt, asset) in enumerate(zip(skewness_values, kurtosis_values, box_labels)):
        ax4.annotate(asset, (skew, kurt), xytext=(5, 5), textcoords='offset points', fontsize=9, fontweight='bold')
    
    ax4.set_xlabel('Skewness')
    ax4.set_ylabel('Kurtosis')
    ax4.set_title('Distribution Shape Analysis', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=0, color='red', linestyle='--', alpha=0.5, label='Normal Kurtosis')
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.5, label='Normal Skewness')
    ax4.legend()
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/distribution_risk_charts.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return var_95_values, var_99_values, skewness_values, kurtosis_values

def create_correlation_charts(returns, portfolio_returns):
    """Create correlation and diversification charts"""
    
    print("\n📊 Creating Correlation & Diversification Charts...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Correlation & Diversification Analysis', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Correlation Heatmap
    correlation_matrix = returns.corr()
    
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='RdBu_r', center=0,
                square=True, ax=ax1, cbar_kws={"shrink": .8})
    ax1.set_title('Asset Correlation Matrix', fontsize=12, fontweight='bold')
    
    # 2. Rolling Correlation (Portfolio vs Individual Assets)
    window = 60  # 60-day rolling correlation
    colors = ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    for i, symbol in enumerate(returns.columns):
        rolling_corr = portfolio_returns.rolling(window).corr(returns[symbol])
        ax2.plot(rolling_corr.index, rolling_corr, label=symbol, alpha=0.7, color=colors[i % len(colors)])
    
    ax2.set_title('Rolling 60-Day Correlation with Portfolio', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Correlation')
    ax2.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # 3. Diversification Ratio
    # Portfolio volatility vs weighted average of individual volatilities
    individual_vols = [returns[symbol].std() * np.sqrt(252) for symbol in returns.columns]
    weighted_avg_vol = np.mean(individual_vols)  # Equal weight
    portfolio_vol = portfolio_returns.std() * np.sqrt(252)
    diversification_ratio = weighted_avg_vol / portfolio_vol
    
    # Create bar chart showing diversification benefit
    vol_data = {
        'Weighted Avg Individual Vol': weighted_avg_vol * 100,
        'Actual Portfolio Vol': portfolio_vol * 100,
        'Diversification Benefit': (weighted_avg_vol - portfolio_vol) * 100
    }
    
    bars = ax3.bar(vol_data.keys(), vol_data.values(), 
                   color=['#E74C3C', '#2E86AB', '#27AE60'], alpha=0.8)
    ax3.set_title(f'Diversification Benefit (Ratio: {diversification_ratio:.2f})', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Volatility (%)')
    ax3.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, (label, value) in zip(bars, vol_data.items()):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.5,
                f'{value:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Risk Concentration Analysis (Alternative to PCA)
    try:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        
        # Standardize returns
        scaler = StandardScaler()
        returns_scaled = scaler.fit_transform(returns.fillna(0))
        
        # Apply PCA
        pca = PCA()
        pca_result = pca.fit(returns_scaled)
        
        # Plot explained variance
        explained_var_ratio = pca_result.explained_variance_ratio_
        cumulative_var_ratio = np.cumsum(explained_var_ratio)
        
        x_pca = range(1, len(explained_var_ratio) + 1)
        ax4.bar(x_pca, explained_var_ratio * 100, alpha=0.7, color='#3498DB', label='Individual')
        ax4.plot(x_pca, cumulative_var_ratio * 100, 'ro-', color='#E74C3C', label='Cumulative')
        
        ax4.set_title('Principal Component Analysis - Variance Explained', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Principal Component')
        ax4.set_ylabel('Variance Explained (%)')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Add percentage labels
        for i, (individual, cumulative) in enumerate(zip(explained_var_ratio, cumulative_var_ratio)):
            ax4.text(i + 1, individual * 100 + 1, f'{individual*100:.1f}%', 
                    ha='center', va='bottom', fontsize=8)
                    
    except ImportError:
        # Alternative: Average correlation analysis
        avg_correlations = []
        for symbol in returns.columns:
            corr_with_others = correlation_matrix[symbol].drop(symbol).mean()
            avg_correlations.append(corr_with_others)
        
        portfolio_avg_corr = np.mean(avg_correlations)
        
        bars = ax4.bar(returns.columns, avg_correlations, alpha=0.8, 
                       color=['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51'])
        ax4.axhline(y=portfolio_avg_corr, color='red', linestyle='--', 
                   label=f'Portfolio Avg: {portfolio_avg_corr:.2f}')
        
        ax4.set_title('Average Correlation with Other Assets', fontsize=12, fontweight='bold')
        ax4.set_xlabel('Asset')
        ax4.set_ylabel('Average Correlation')
        ax4.tick_params(axis='x', rotation=45)
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        # Add value labels
        for bar, value in zip(bars, avg_correlations):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{value:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/correlation_diversification_charts.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return correlation_matrix, diversification_ratio

def create_stress_test_charts(returns, portfolio_returns, price_data):
    """Create stress testing and scenario analysis charts"""
    
    print("\n📊 Creating Stress Test & Scenario Analysis Charts...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Stress Testing & Scenario Analysis', fontsize=18, fontweight='bold', y=0.98)
    
    # 1. Extreme Negative Days Analysis
    portfolio_returns_pct = portfolio_returns * 100
    extreme_threshold = np.percentile(portfolio_returns_pct, 5)  # Bottom 5%
    
    extreme_days = portfolio_returns_pct[portfolio_returns_pct <= extreme_threshold]
    regular_days = portfolio_returns_pct[portfolio_returns_pct > extreme_threshold]
    
    ax1.hist(regular_days, bins=30, alpha=0.7, color='#3498DB', label='Regular Days', density=True)
    ax1.hist(extreme_days, bins=10, alpha=0.9, color='#E74C3C', label=f'Extreme Days (<{extreme_threshold:.1f}%)', density=True)
    
    ax1.set_title('Extreme vs Regular Trading Days', fontsize=12, fontweight='bold')
    ax1.set_xlabel('Daily Return (%)')
    ax1.set_ylabel('Density')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Consecutive Loss Days
    consecutive_losses = []
    current_streak = 0
    
    for ret in portfolio_returns:
        if ret < 0:
            current_streak += 1
        else:
            if current_streak > 0:
                consecutive_losses.append(current_streak)
            current_streak = 0
    
    if current_streak > 0:
        consecutive_losses.append(current_streak)
    
    if consecutive_losses:
        ax2.hist(consecutive_losses, bins=range(1, max(consecutive_losses) + 2), alpha=0.7, color='#E74C3C', edgecolor='white')
        ax2.set_title('Distribution of Consecutive Loss Days', fontsize=12, fontweight='bold')
        ax2.set_xlabel('Consecutive Loss Days')
        ax2.set_ylabel('Frequency')
        ax2.grid(True, alpha=0.3)
        
        max_consecutive = max(consecutive_losses)
        avg_consecutive = np.mean(consecutive_losses)
        ax2.axvline(max_consecutive, color='red', linestyle='--', label=f'Max: {max_consecutive} days')
        ax2.axvline(avg_consecutive, color='orange', linestyle='--', label=f'Avg: {avg_consecutive:.1f} days')
        ax2.legend()
    
    # 3. Recovery Time Analysis
    # Calculate time to recover from drawdowns
    portfolio_cumulative = (1 + portfolio_returns).cumprod()
    running_max = portfolio_cumulative.expanding().max()
    drawdown_series = (portfolio_cumulative / running_max) - 1
    
    recovery_times = []
    in_drawdown = False
    drawdown_start = None
    
    for date, dd in drawdown_series.items():
        if dd < -0.05 and not in_drawdown:  # Start of significant drawdown (>5%)
            in_drawdown = True
            drawdown_start = date
        elif dd >= -0.01 and in_drawdown:  # Recovery (within 1% of peak)
            recovery_time = (date - drawdown_start).days
            recovery_times.append(recovery_time)
            in_drawdown = False
    
    if recovery_times:
        ax3.hist(recovery_times, bins=20, alpha=0.7, color='#27AE60', edgecolor='white')
        ax3.set_title('Recovery Time from Significant Drawdowns (>5%)', fontsize=12, fontweight='bold')
        ax3.set_xlabel('Recovery Time (Days)')
        ax3.set_ylabel('Frequency')
        ax3.grid(True, alpha=0.3)
        
        avg_recovery = np.mean(recovery_times)
        max_recovery = max(recovery_times)
        ax3.axvline(avg_recovery, color='orange', linestyle='--', label=f'Avg: {avg_recovery:.0f} days')
        ax3.axvline(max_recovery, color='red', linestyle='--', label=f'Max: {max_recovery} days')
        ax3.legend()
    
    # 4. Monte Carlo Simulation for Stress Testing
    # Simulate portfolio performance under stress scenarios
    np.random.seed(42)
    
    # Current portfolio statistics
    daily_return = portfolio_returns.mean()
    daily_vol = portfolio_returns.std()
    
    # Stress scenarios
    scenarios = {
        'Normal': (daily_return, daily_vol),
        'High Volatility': (daily_return, daily_vol * 1.5),
        'Bear Market': (daily_return - 2 * daily_vol, daily_vol),
        'Extreme Stress': (daily_return - 3 * daily_vol, daily_vol * 2)
    }
    
    simulation_days = 30  # 30-day simulation
    num_simulations = 1000
    
    scenario_results = {}
    colors_scenario = ['#3498DB', '#F39C12', '#E74C3C', '#8E44AD']
    
    for i, (scenario, (mean_ret, vol)) in enumerate(scenarios.items()):
        # Run Monte Carlo simulation
        random_returns = np.random.normal(mean_ret, vol, (num_simulations, simulation_days))
        cumulative_returns = np.cumprod(1 + random_returns, axis=1) - 1
        final_returns = cumulative_returns[:, -1] * 100  # Convert to percentage
        
        scenario_results[scenario] = final_returns
        
        # Plot distribution
        ax4.hist(final_returns, bins=50, alpha=0.6, color=colors_scenario[i], 
                label=f'{scenario} (μ={np.mean(final_returns):.1f}%)', density=True)
    
    ax4.set_title('30-Day Monte Carlo Stress Test Results', fontsize=12, fontweight='bold')
    ax4.set_xlabel('30-Day Return (%)')
    ax4.set_ylabel('Density')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.axvline(0, color='black', linestyle='-', alpha=0.5)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/stress_test_charts.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return extreme_days, consecutive_losses, recovery_times, scenario_results

def create_risk_summary_report(volatilities, sharpe_ratios, var_95_values, var_99_values, 
                              skewness_values, kurtosis_values, diversification_ratio):
    """Create comprehensive risk summary report"""
    
    print("\n📋 Creating Comprehensive Risk Summary Report...")
    
    # Asset names
    assets = ['Portfolio', 'ETH', 'SOL', 'HYPE', 'BNB', 'AVAX', 'TRON', 'APTOS', 'SUI']
    
    # Create comprehensive risk dataframe
    risk_data = {
        'Asset': assets,
        'Volatility (%)': [f'{vol:.1f}' for vol in volatilities],
        'Sharpe Ratio': [f'{sharpe:.2f}' for sharpe in sharpe_ratios],
        '95% VaR (%)': [f'{abs(var):.1f}' for var in var_95_values],
        '99% VaR (%)': [f'{abs(var):.1f}' for var in var_99_values],
        'Skewness': [f'{skew:.2f}' for skew in skewness_values],
        'Kurtosis': [f'{kurt:.2f}' for kurt in kurtosis_values]
    }
    
    risk_df = pd.DataFrame(risk_data)
    risk_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/comprehensive_risk_summary.csv', index=False)
    
    print("\n" + "="*120)
    print("COMPREHENSIVE RISK ANALYSIS SUMMARY")
    print("="*120)
    print(risk_df.to_string(index=False))
    
    print(f"\n🎯 KEY RISK INSIGHTS:")
    print("-" * 80)
    print(f"✅ Portfolio Volatility: {volatilities[0]:.1f}% (vs {np.mean(volatilities[1:]):.1f}% average individual)")
    print(f"✅ Portfolio Sharpe Ratio: {sharpe_ratios[0]:.2f} (vs {np.mean(sharpe_ratios[1:]):.2f} average individual)")
    print(f"✅ Portfolio 95% VaR: {abs(var_95_values[0]):.1f}% (vs {np.mean([abs(v) for v in var_95_values[1:]]):.1f}% average individual)")
    print(f"✅ Diversification Ratio: {diversification_ratio:.2f} (higher = better diversification)")
    
    return risk_df

def main():
    """Main function for comprehensive risk analysis"""
    
    print("🚀 COMPREHENSIVE RISK ANALYSIS: Beyond Drawdowns")
    print("="*80)
    
    # Load data
    price_data = load_data()
    if price_data is None:
        return
    
    # Prepare returns
    returns, portfolio_returns = prepare_returns_data(price_data)
    
    # Create different risk chart types
    volatilities, sharpe_ratios = create_volatility_charts(returns, portfolio_returns)
    var_95_values, var_99_values, skewness_values, kurtosis_values = create_distribution_charts(returns, portfolio_returns)
    correlation_matrix, diversification_ratio = create_correlation_charts(returns, portfolio_returns)
    extreme_days, consecutive_losses, recovery_times, scenario_results = create_stress_test_charts(returns, portfolio_returns, price_data)
    
    # Create summary report
    risk_df = create_risk_summary_report(volatilities, sharpe_ratios, var_95_values, var_99_values,
                                        skewness_values, kurtosis_values, diversification_ratio)
    
    print("\n" + "="*80)
    print("🎉 COMPREHENSIVE RISK ANALYSIS COMPLETE")
    print("="*80)
    print("📋 Generated Files:")
    print("  📊 volatility_risk_charts.png (volatility & Sharpe ratio analysis)")
    print("  📈 distribution_risk_charts.png (distributions, VaR, skewness/kurtosis)")
    print("  🔗 correlation_diversification_charts.png (correlations & diversification)")
    print("  💥 stress_test_charts.png (stress testing & Monte Carlo)")
    print("  📄 comprehensive_risk_summary.csv (all risk metrics)")

if __name__ == "__main__":
    main()