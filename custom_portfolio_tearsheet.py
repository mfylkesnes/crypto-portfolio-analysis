#!/usr/bin/env python3
"""
Custom Portfolio Analysis - Equal Weight vs Custom Weighted Portfolio
Compares equal weight portfolio against user-defined custom weighted portfolio using quantstats
"""

import pandas as pd
import numpy as np
import quantstats as qs
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set style for better plots
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

# Define custom portfolio weights
CUSTOM_WEIGHTS = {
    'BTC': 0.20,     # 20%
    'ETH': 0.20,     # 20%
    'SOL': 0.20,     # 20%
    'BNB': 0.20,     # 20%
    'TRON': 0.093,   # 9.3%
    'HYPE': 0.045,   # 4.5%
    'AVAX': 0.035,   # 3.5%
    'SUI': 0.028     # 2.8%
}

def load_data():
    """
    Load cryptocurrency price data from CSV file (including BTC data)
    
    Returns:
        pd.DataFrame: Price data with datetime index
    """
    try:
        # First try to load the file with BTC data
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices_with_btc.csv', 
                          index_col=0, parse_dates=True)
        print(f"Loaded data for {len(data.columns)} cryptocurrencies (including BTC)")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        print(f"Total observations: {len(data)}")
        
        # Check available columns
        print("Available cryptocurrencies:")
        for col in data.columns:
            print(f"  - {col}")
        
        return data
    except FileNotFoundError:
        print("Error: crypto_prices_with_btc.csv not found.")
        return None


def calculate_returns(price_data):
    """
    Calculate daily returns for all cryptocurrencies
    
    Args:
        price_data (pd.DataFrame): Price data
    
    Returns:
        pd.DataFrame: Daily returns
    """
    returns = price_data.pct_change().dropna()
    print(f"Calculated returns for {len(returns)} trading days")
    return returns

def create_equal_weight_portfolio(returns_data):
    """
    Create equal-weight portfolio returns
    
    Args:
        returns_data (pd.DataFrame): Daily returns for each cryptocurrency
    
    Returns:
        pd.Series: Daily returns of the equal-weight portfolio
    """
    # Equal weight: 1/n for each cryptocurrency
    num_assets = len(returns_data.columns)
    weights = np.array([1/num_assets] * num_assets)
    
    # Calculate portfolio returns as weighted average of individual returns
    portfolio_returns = returns_data.dot(weights)
    
    print(f"Created equal-weight portfolio with {num_assets} assets")
    print("Equal-weight portfolio allocation:")
    for i, symbol in enumerate(returns_data.columns):
        print(f"  {symbol}: {weights[i]:.2%}")
    
    return portfolio_returns

def create_custom_weight_portfolio(returns_data, custom_weights):
    """
    Create custom-weighted portfolio returns
    
    Args:
        returns_data (pd.DataFrame): Daily returns for each cryptocurrency
        custom_weights (dict): Custom weight allocation
    
    Returns:
        pd.Series: Daily returns of the custom-weighted portfolio
    """
    # Filter for available assets and normalize weights
    available_weights = {}
    total_weight = 0
    
    for asset, weight in custom_weights.items():
        if asset in returns_data.columns:
            available_weights[asset] = weight
            total_weight += weight
        else:
            print(f"Warning: {asset} not found in data, excluding from portfolio")
    
    # Normalize weights to sum to 1
    if total_weight != 1.0:
        print(f"Normalizing weights from {total_weight:.3f} to 1.000")
        for asset in available_weights:
            available_weights[asset] = available_weights[asset] / total_weight
    
    # Create weights array aligned with returns_data columns
    weights = np.zeros(len(returns_data.columns))
    for i, symbol in enumerate(returns_data.columns):
        if symbol in available_weights:
            weights[i] = available_weights[symbol]
    
    # Calculate portfolio returns
    portfolio_returns = returns_data.dot(weights)
    
    print(f"Created custom-weighted portfolio")
    print("Custom portfolio allocation:")
    for symbol, weight in available_weights.items():
        print(f"  {symbol}: {weight:.1%}")
    
    return portfolio_returns, available_weights

def generate_comparative_analysis(equal_weight_returns, custom_returns, returns_data, custom_weights_dict):
    """
    Generate comprehensive comparative analysis
    
    Args:
        equal_weight_returns (pd.Series): Equal weight portfolio returns
        custom_returns (pd.Series): Custom weight portfolio returns
        returns_data (pd.DataFrame): Individual asset returns
        custom_weights_dict (dict): Custom portfolio weights
    """
    print("\\n" + "="*80)
    print("PORTFOLIO COMPARATIVE ANALYSIS")
    print("="*80)
    
    # Calculate key metrics for both portfolios
    portfolios = {
        'Equal Weight': equal_weight_returns,
        'Custom Weight': custom_returns
    }
    
    results = {}
    
    for name, returns in portfolios.items():
        cumulative_returns = (1 + returns).cumprod()
        total_return = cumulative_returns.iloc[-1] - 1
        annualized_return = qs.stats.cagr(returns)
        volatility = qs.stats.volatility(returns)
        sharpe_ratio = qs.stats.sharpe(returns)
        sortino_ratio = qs.stats.sortino(returns)
        max_drawdown = qs.stats.max_drawdown(returns)
        calmar_ratio = qs.stats.calmar(returns)
        
        # Risk metrics
        var_95 = qs.stats.var(returns)
        cvar_95 = qs.stats.cvar(returns)
        win_rate = qs.stats.win_rate(returns)
        
        results[name] = {
            'Total Return': total_return,
            'Annualized Return': annualized_return,
            'Volatility': volatility,
            'Sharpe Ratio': sharpe_ratio,
            'Sortino Ratio': sortino_ratio,
            'Maximum Drawdown': max_drawdown,
            'Calmar Ratio': calmar_ratio,
            'VaR (95%)': var_95,
            'CVaR (95%)': cvar_95,
            'Win Rate': win_rate,
            'Best Day': returns.max(),
            'Worst Day': returns.min(),
        }
    
    # Create comparison DataFrame
    comparison_df = pd.DataFrame(results).T
    
    # Print results
    print(f"{'Metric':<20} {'Equal Weight':<15} {'Custom Weight':<15} {'Difference':<15}")
    print("-" * 70)
    
    for metric in comparison_df.columns:
        eq_val = comparison_df.loc['Equal Weight', metric]
        custom_val = comparison_df.loc['Custom Weight', metric]
        diff = custom_val - eq_val
        
        # Format based on metric type
        if 'Return' in metric or 'Drawdown' in metric or 'VaR' in metric or 'CVaR' in metric:
            print(f"{metric:<20} {eq_val:.2%}          {custom_val:.2%}          {diff:+.2%}")
        elif 'Rate' in metric:
            print(f"{metric:<20} {eq_val:.2%}          {custom_val:.2%}          {diff:+.2%}")
        elif 'Day' in metric:
            print(f"{metric:<20} {eq_val:.2%}          {custom_val:.2%}          {diff:+.2%}")
        else:
            print(f"{metric:<20} {eq_val:.2f}            {custom_val:.2f}            {diff:+.2f}")
    
    return comparison_df

def create_comprehensive_visualization(equal_weight_returns, custom_returns, returns_data, custom_weights_dict):
    """
    Create comprehensive visualizations comparing both portfolios
    """
    # Create figure with subplots
    fig = plt.figure(figsize=(24, 32))
    
    # Calculate cumulative returns
    eq_cumulative = (1 + equal_weight_returns).cumprod()
    custom_cumulative = (1 + custom_returns).cumprod()
    
    # 1. Cumulative Returns Comparison
    ax1 = plt.subplot(5, 2, 1)
    eq_cumulative.plot(ax=ax1, linewidth=3, label='Equal Weight Portfolio', color='blue', alpha=0.8)
    custom_cumulative.plot(ax=ax1, linewidth=3, label='Custom Weight Portfolio', color='red', alpha=0.8)
    
    # Add individual assets for context
    for symbol in returns_data.columns[:4]:  # Show top 4 for clarity
        individual_cumulative = (1 + returns_data[symbol]).cumprod()
        individual_cumulative.plot(ax=ax1, alpha=0.4, linestyle='--', label=symbol)
    
    ax1.set_title('Cumulative Returns: Equal Weight vs Custom Weight Portfolio', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cumulative Return')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Portfolio Drawdowns Comparison
    ax2 = plt.subplot(5, 2, 2)
    eq_drawdowns = qs.stats.to_drawdown_series(equal_weight_returns)
    custom_drawdowns = qs.stats.to_drawdown_series(custom_returns)
    
    eq_drawdowns.plot(ax=ax2, color='blue', alpha=0.7, label='Equal Weight')
    custom_drawdowns.plot(ax=ax2, color='red', alpha=0.7, label='Custom Weight')
    
    ax2.fill_between(eq_drawdowns.index, eq_drawdowns, 0, alpha=0.3, color='blue')
    ax2.fill_between(custom_drawdowns.index, custom_drawdowns, 0, alpha=0.3, color='red')
    
    ax2.set_title('Portfolio Drawdowns Comparison', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Drawdown')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Rolling Sharpe Ratio Comparison
    ax3 = plt.subplot(5, 2, 3)
    window = 60
    eq_rolling_sharpe = equal_weight_returns.rolling(window).mean() / equal_weight_returns.rolling(window).std() * np.sqrt(252)
    custom_rolling_sharpe = custom_returns.rolling(window).mean() / custom_returns.rolling(window).std() * np.sqrt(252)
    
    eq_rolling_sharpe.plot(ax=ax3, color='blue', alpha=0.8, label='Equal Weight')
    custom_rolling_sharpe.plot(ax=ax3, color='red', alpha=0.8, label='Custom Weight')
    
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax3.set_title('60-Day Rolling Sharpe Ratio', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Sharpe Ratio')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Return Distribution Comparison
    ax4 = plt.subplot(5, 2, 4)
    equal_weight_returns.hist(bins=50, ax=ax4, alpha=0.5, color='blue', label='Equal Weight', density=True)
    custom_returns.hist(bins=50, ax=ax4, alpha=0.5, color='red', label='Custom Weight', density=True)
    
    ax4.axvline(equal_weight_returns.mean(), color='blue', linestyle='--', alpha=0.8)
    ax4.axvline(custom_returns.mean(), color='red', linestyle='--', alpha=0.8)
    
    ax4.set_title('Portfolio Returns Distribution', fontsize=14, fontweight='bold')
    ax4.set_xlabel('Daily Return')
    ax4.set_ylabel('Density')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Risk-Return Scatter Plot
    ax5 = plt.subplot(5, 2, 5)
    
    # Calculate risk-return for individual assets
    individual_metrics = []
    for symbol in returns_data.columns:
        ret = qs.stats.cagr(returns_data[symbol])
        vol = qs.stats.volatility(returns_data[symbol])
        individual_metrics.append((symbol, ret, vol))
    
    # Plot individual assets
    for symbol, ret, vol in individual_metrics:
        color = 'green' if symbol in custom_weights_dict else 'gray'
        size = custom_weights_dict.get(symbol, 0.125) * 1000 if symbol in custom_weights_dict else 100
        ax5.scatter(vol, ret, s=size, alpha=0.7, label=symbol, color=color)
    
    # Plot portfolios
    eq_ret = qs.stats.cagr(equal_weight_returns)
    eq_vol = qs.stats.volatility(equal_weight_returns)
    custom_ret = qs.stats.cagr(custom_returns)
    custom_vol = qs.stats.volatility(custom_returns)
    
    ax5.scatter(eq_vol, eq_ret, s=300, color='blue', marker='*', 
               label='Equal Weight Portfolio', edgecolor='white', linewidth=2)
    ax5.scatter(custom_vol, custom_ret, s=300, color='red', marker='*', 
               label='Custom Weight Portfolio', edgecolor='white', linewidth=2)
    
    ax5.set_xlabel('Annualized Volatility')
    ax5.set_ylabel('Annualized Return')
    ax5.set_title('Risk-Return Profile (Bubble Size = Weight)', fontsize=14, fontweight='bold')
    ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    ax5.grid(True, alpha=0.3)
    
    # 6. Portfolio Weights Visualization
    ax6 = plt.subplot(5, 2, 6)
    
    # Equal weights
    eq_weights = pd.Series({col: 1/len(returns_data.columns) for col in returns_data.columns})
    
    # Custom weights (only for assets in the data)
    custom_weights_series = pd.Series({k: v for k, v in custom_weights_dict.items() 
                                     if k in returns_data.columns})
    
    # Align both series
    all_assets = list(set(eq_weights.index) | set(custom_weights_series.index))
    eq_weights = eq_weights.reindex(all_assets, fill_value=0)
    custom_weights_series = custom_weights_series.reindex(all_assets, fill_value=0)
    
    x = np.arange(len(all_assets))
    width = 0.35
    
    ax6.bar(x - width/2, eq_weights.values, width, label='Equal Weight', alpha=0.7, color='blue')
    ax6.bar(x + width/2, custom_weights_series.values, width, label='Custom Weight', alpha=0.7, color='red')
    
    ax6.set_xlabel('Assets')
    ax6.set_ylabel('Weight')
    ax6.set_title('Portfolio Allocation Comparison', fontsize=14, fontweight='bold')
    ax6.set_xticks(x)
    ax6.set_xticklabels(all_assets, rotation=45)
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Correlation Heatmap
    ax7 = plt.subplot(5, 2, 7)
    correlation_matrix = returns_data.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0, 
                square=True, ax=ax7, fmt='.2f', cbar_kws={'shrink': 0.8})
    ax7.set_title('Asset Correlation Matrix', fontsize=14, fontweight='bold')
    
    # 8. Rolling Volatility Comparison
    ax8 = plt.subplot(5, 2, 8)
    eq_rolling_vol = equal_weight_returns.rolling(30).std() * np.sqrt(252)
    custom_rolling_vol = custom_returns.rolling(30).std() * np.sqrt(252)
    
    eq_rolling_vol.plot(ax=ax8, color='blue', alpha=0.8, label='Equal Weight')
    custom_rolling_vol.plot(ax=ax8, color='red', alpha=0.8, label='Custom Weight')
    
    ax8.set_title('30-Day Rolling Volatility (Annualized)', fontsize=14, fontweight='bold')
    ax8.set_ylabel('Volatility')
    ax8.legend()
    ax8.grid(True, alpha=0.3)
    
    # 9. Monthly Returns Comparison
    ax9 = plt.subplot(5, 2, 9)
    eq_monthly = equal_weight_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    custom_monthly = custom_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    
    months = range(len(eq_monthly))
    width = 0.35
    
    ax9.bar([m - width/2 for m in months], eq_monthly.values, width, 
           label='Equal Weight', alpha=0.7, color='blue')
    ax9.bar([m + width/2 for m in months], custom_monthly.values, width, 
           label='Custom Weight', alpha=0.7, color='red')
    
    ax9.set_xlabel('Month')
    ax9.set_ylabel('Monthly Return')
    ax9.set_title('Monthly Returns Comparison', fontsize=14, fontweight='bold')
    ax9.set_xticks(months[::2])  # Show every 2nd month
    ax9.set_xticklabels([eq_monthly.index[i].strftime('%Y-%m') for i in range(0, len(eq_monthly), 2)], rotation=45)
    ax9.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    
    # 10. Performance Metrics Radar Chart
    ax10 = plt.subplot(5, 2, 10, projection='polar')
    
    # Normalize metrics for radar chart (0-1 scale)
    metrics = ['Total Return', 'Sharpe Ratio', 'Sortino Ratio', 'Calmar Ratio', 'Win Rate']
    
    eq_values = []
    custom_values = []
    
    # Calculate normalized values
    eq_total_ret = ((1 + equal_weight_returns).cumprod().iloc[-1] - 1)
    custom_total_ret = ((1 + custom_returns).cumprod().iloc[-1] - 1)
    max_ret = max(eq_total_ret, custom_total_ret)
    
    eq_sharpe = qs.stats.sharpe(equal_weight_returns)
    custom_sharpe = qs.stats.sharpe(custom_returns)
    max_sharpe = max(eq_sharpe, custom_sharpe) if max(eq_sharpe, custom_sharpe) > 0 else 1
    
    eq_sortino = qs.stats.sortino(equal_weight_returns)
    custom_sortino = qs.stats.sortino(custom_returns)
    max_sortino = max(eq_sortino, custom_sortino) if max(eq_sortino, custom_sortino) > 0 else 1
    
    eq_calmar = qs.stats.calmar(equal_weight_returns)
    custom_calmar = qs.stats.calmar(custom_returns)
    max_calmar = max(eq_calmar, custom_calmar) if max(eq_calmar, custom_calmar) > 0 else 1
    
    eq_win = qs.stats.win_rate(equal_weight_returns)
    custom_win = qs.stats.win_rate(custom_returns)
    
    eq_values = [eq_total_ret/max_ret, eq_sharpe/max_sharpe, eq_sortino/max_sortino, 
                eq_calmar/max_calmar, eq_win]
    custom_values = [custom_total_ret/max_ret, custom_sharpe/max_sharpe, custom_sortino/max_sortino, 
                    custom_calmar/max_calmar, custom_win]
    
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    eq_values += eq_values[:1]
    custom_values += custom_values[:1]
    
    ax10.plot(angles, eq_values, 'o-', linewidth=2, label='Equal Weight', color='blue')
    ax10.fill(angles, eq_values, alpha=0.25, color='blue')
    
    ax10.plot(angles, custom_values, 'o-', linewidth=2, label='Custom Weight', color='red')
    ax10.fill(angles, custom_values, alpha=0.25, color='red')
    
    ax10.set_xticks(angles[:-1])
    ax10.set_xticklabels(metrics)
    ax10.set_title('Performance Metrics Comparison\\n(Normalized)', fontsize=14, fontweight='bold')
    ax10.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    ax10.grid(True)
    
    plt.tight_layout(pad=3.0)
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/portfolio_comparison_tearsheet.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print(f"Comprehensive visualization saved to portfolio_comparison_tearsheet.png")

def generate_quantstats_tearsheets(equal_weight_returns, custom_returns):
    """
    Generate quantstats tearsheets for both portfolios
    """
    print("\\nGenerating quantstats tearsheets...")
    
    # Equal weight tearsheet
    qs.reports.html(equal_weight_returns, 
                   output='/Users/mfy/crypto-portfolio-analysis/data/equal_weight_tearsheet.html',
                   title='Equal Weight Crypto Portfolio Analysis')
    
    # Custom weight tearsheet
    qs.reports.html(custom_returns, 
                   output='/Users/mfy/crypto-portfolio-analysis/data/custom_weight_tearsheet.html',
                   title='Custom Weight Crypto Portfolio Analysis')
    
    # Comparative tearsheet
    qs.reports.html(custom_returns, benchmark=equal_weight_returns,
                   output='/Users/mfy/crypto-portfolio-analysis/data/custom_vs_equal_weight_tearsheet.html',
                   title='Custom Weight vs Equal Weight Portfolio Comparison',
                   benchmark_title='Equal Weight Portfolio')
    
    print("Generated tearsheet files:")
    print("  - equal_weight_tearsheet.html")
    print("  - custom_weight_tearsheet.html") 
    print("  - custom_vs_equal_weight_tearsheet.html")

def save_results(comparison_df, custom_weights_dict):
    """
    Save analysis results to CSV files
    """
    # Save comparison metrics
    comparison_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/portfolio_comparison_metrics.csv')
    
    # Save custom portfolio weights
    weights_df = pd.DataFrame.from_dict(custom_weights_dict, orient='index', columns=['Weight'])
    weights_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/custom_portfolio_weights.csv')
    
    print("\\nSaved result files:")
    print("  - portfolio_comparison_metrics.csv")
    print("  - custom_portfolio_weights.csv")

def main():
    """
    Main analysis function
    """
    print("Starting Custom Portfolio Analysis...")
    print("=" * 80)
    print("Comparing Equal Weight vs Custom Weighted Portfolio")
    print("=" * 80)
    
    print("\\nCustom Portfolio Allocation:")
    for asset, weight in CUSTOM_WEIGHTS.items():
        print(f"  {asset}: {weight:.1%}")
    
    # Load data
    price_data = load_data()
    if price_data is None:
        return
    
    # Calculate returns
    returns_data = calculate_returns(price_data)
    
    # Create equal weight portfolio
    equal_weight_returns = create_equal_weight_portfolio(returns_data)
    
    # Create custom weight portfolio
    custom_returns, custom_weights_dict = create_custom_weight_portfolio(returns_data, CUSTOM_WEIGHTS)
    
    # Generate comparative analysis
    comparison_df = generate_comparative_analysis(equal_weight_returns, custom_returns, 
                                                returns_data, custom_weights_dict)
    
    # Create comprehensive visualizations
    create_comprehensive_visualization(equal_weight_returns, custom_returns, 
                                     returns_data, custom_weights_dict)
    
    # Generate quantstats tearsheets
    generate_quantstats_tearsheets(equal_weight_returns, custom_returns)
    
    # Save results
    save_results(comparison_df, custom_weights_dict)
    
    print("\\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("Generated files:")
    print("  - portfolio_comparison_tearsheet.png (comprehensive visualization)")
    print("  - equal_weight_tearsheet.html (equal weight portfolio report)")
    print("  - custom_weight_tearsheet.html (custom weight portfolio report)")
    print("  - custom_vs_equal_weight_tearsheet.html (comparative report)")
    print("  - portfolio_comparison_metrics.csv (summary metrics)")
    print("  - custom_portfolio_weights.csv (portfolio weights)")
    
    print("\\n" + "="*80)
    print("PORTFOLIO SUMMARY")
    print("="*80)
    
    # Final summary
    eq_total_ret = ((1 + equal_weight_returns).cumprod().iloc[-1] - 1)
    custom_total_ret = ((1 + custom_returns).cumprod().iloc[-1] - 1)
    eq_sharpe = qs.stats.sharpe(equal_weight_returns)
    custom_sharpe = qs.stats.sharpe(custom_returns)
    eq_max_dd = qs.stats.max_drawdown(equal_weight_returns)
    custom_max_dd = qs.stats.max_drawdown(custom_returns)
    
    print(f"Equal Weight Portfolio:")
    print(f"  Total Return: {eq_total_ret:.2%}")
    print(f"  Sharpe Ratio: {eq_sharpe:.2f}")
    print(f"  Max Drawdown: {eq_max_dd:.2%}")
    
    print(f"\\nCustom Weight Portfolio:")
    print(f"  Total Return: {custom_total_ret:.2%}")
    print(f"  Sharpe Ratio: {custom_sharpe:.2f}")
    print(f"  Max Drawdown: {custom_max_dd:.2%}")
    
    print(f"\\nPerformance Difference:")
    print(f"  Total Return: {custom_total_ret - eq_total_ret:+.2%}")
    print(f"  Sharpe Ratio: {custom_sharpe - eq_sharpe:+.2f}")
    print(f"  Max Drawdown: {custom_max_dd - eq_max_dd:+.2%}")
    
    winner = "Custom Weight" if custom_total_ret > eq_total_ret else "Equal Weight"
    print(f"\\n🏆 Better performing portfolio: {winner}")

if __name__ == "__main__":
    main()