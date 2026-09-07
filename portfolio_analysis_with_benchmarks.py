#!/usr/bin/env python3
"""
Enhanced Crypto Portfolio Analysis with CMC20 and CMC100 Benchmarks
Performs comprehensive analysis including benchmark comparison and relative performance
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

def load_data():
    """
    Load cryptocurrency price data from CSV file
    
    Returns:
        pd.DataFrame: Price data with datetime index
    """
    try:
        # Load main portfolio data
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                          index_col=0, parse_dates=True)
        print(f"Loaded data for {len(data.columns)} cryptocurrencies")
        print(f"Date range: {data.index[0]} to {data.index[-1]}")
        print(f"Total observations: {len(data)}")
        return data
    except FileNotFoundError:
        print("Error: crypto_prices.csv not found. Please run fetch_data.py first.")
        return None

def load_benchmark_data():
    """
    Load CMC20 and CMC100 benchmark data
    
    Returns:
        tuple: (cmc20_data, cmc100_data) as DataFrames
    """
    cmc20_data = None
    cmc100_data = None
    
    try:
        cmc20_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc20_historical.csv')
        cmc20_data['date'] = pd.to_datetime(cmc20_data['date'])
        cmc20_data.set_index('date', inplace=True)
        print(f"Loaded CMC20 benchmark data: {len(cmc20_data)} data points")
    except FileNotFoundError:
        print("Warning: CMC20 benchmark data not found. Please run fetch_benchmark_data.py first.")
    
    try:
        cmc100_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc100_historical.csv')
        cmc100_data['date'] = pd.to_datetime(cmc100_data['date'])
        cmc100_data.set_index('date', inplace=True)
        print(f"Loaded CMC100 benchmark data: {len(cmc100_data)} data points")
    except FileNotFoundError:
        print("Warning: CMC100 benchmark data not found. Please run fetch_benchmark_data.py first.")
    
    return cmc20_data, cmc100_data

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
    weights = np.array([0.125] * len(returns_data.columns))
    portfolio_returns = returns_data.dot(weights)
    
    print(f"Created equal-weight portfolio with {len(returns_data.columns)} assets")
    return portfolio_returns

def calculate_benchmark_returns(benchmark_data):
    """
    Calculate benchmark returns from price data
    
    Args:
        benchmark_data (pd.DataFrame): Benchmark price data
        
    Returns:
        pd.Series: Benchmark daily returns
    """
    if benchmark_data is None:
        return None
    
    returns = benchmark_data['index_value'].pct_change().dropna()
    return returns

def analyze_performance_with_benchmarks(portfolio_returns, cmc20_returns, cmc100_returns):
    """
    Analyze portfolio performance against benchmarks
    
    Args:
        portfolio_returns (pd.Series): Portfolio returns
        cmc20_returns (pd.Series): CMC20 benchmark returns
        cmc100_returns (pd.Series): CMC100 benchmark returns
        
    Returns:
        dict: Comprehensive performance analysis
    """
    print("\n" + "="*80)
    print("PORTFOLIO VS BENCHMARK PERFORMANCE ANALYSIS")
    print("="*80)
    
    # Align data to common time period
    common_index = portfolio_returns.index
    if cmc20_returns is not None:
        common_index = common_index.intersection(cmc20_returns.index)
    if cmc100_returns is not None:
        common_index = common_index.intersection(cmc100_returns.index)
    
    # Filter all series to common period
    portfolio_aligned = portfolio_returns.loc[common_index]
    cmc20_aligned = cmc20_returns.loc[common_index] if cmc20_returns is not None else None
    cmc100_aligned = cmc100_returns.loc[common_index] if cmc100_returns is not None else None
    
    print(f"Analysis period: {common_index[0]} to {common_index[-1]} ({len(common_index)} days)")
    
    # Portfolio metrics
    portfolio_metrics = calculate_performance_metrics(portfolio_aligned, "Portfolio")
    
    # Benchmark metrics
    benchmark_metrics = {}
    if cmc20_aligned is not None:
        benchmark_metrics['CMC20'] = calculate_performance_metrics(cmc20_aligned, "CMC20")
        
        # Calculate relative performance (alpha and beta)
        portfolio_metrics['Alpha vs CMC20'] = calculate_alpha(portfolio_aligned, cmc20_aligned)
        portfolio_metrics['Beta vs CMC20'] = calculate_beta(portfolio_aligned, cmc20_aligned)
        portfolio_metrics['Information Ratio vs CMC20'] = calculate_information_ratio(portfolio_aligned, cmc20_aligned)
    
    if cmc100_aligned is not None:
        benchmark_metrics['CMC100'] = calculate_performance_metrics(cmc100_aligned, "CMC100")
        
        # Calculate relative performance
        portfolio_metrics['Alpha vs CMC100'] = calculate_alpha(portfolio_aligned, cmc100_aligned)
        portfolio_metrics['Beta vs CMC100'] = calculate_beta(portfolio_aligned, cmc100_aligned)
        portfolio_metrics['Information Ratio vs CMC100'] = calculate_information_ratio(portfolio_aligned, cmc100_aligned)
    
    # Print comprehensive comparison
    print_performance_comparison(portfolio_metrics, benchmark_metrics)
    
    return {
        'portfolio': portfolio_metrics,
        'benchmarks': benchmark_metrics,
        'aligned_data': {
            'portfolio': portfolio_aligned,
            'cmc20': cmc20_aligned,
            'cmc100': cmc100_aligned
        }
    }

def calculate_performance_metrics(returns, name):
    """Calculate comprehensive performance metrics for a return series"""
    if returns is None or len(returns) == 0:
        return None
        
    cumulative_returns = (1 + returns).cumprod()
    
    metrics = {
        'Name': name,
        'Total Return': cumulative_returns.iloc[-1] - 1,
        'Annualized Return': qs.stats.cagr(returns),
        'Volatility (Annualized)': qs.stats.volatility(returns),
        'Sharpe Ratio': qs.stats.sharpe(returns),
        'Sortino Ratio': qs.stats.sortino(returns),
        'Maximum Drawdown': qs.stats.max_drawdown(returns),
        'Calmar Ratio': qs.stats.calmar(returns),
        'VaR (95%)': qs.stats.var(returns),
        'CVaR (95%)': qs.stats.cvar(returns),
        'Win Rate': qs.stats.win_rate(returns),
        'Best Day': returns.max(),
        'Worst Day': returns.min(),
    }
    
    return metrics

def calculate_alpha(portfolio_returns, benchmark_returns):
    """Calculate alpha (excess return) relative to benchmark"""
    if portfolio_returns is None or benchmark_returns is None:
        return None
    
    portfolio_annual = qs.stats.cagr(portfolio_returns)
    benchmark_annual = qs.stats.cagr(benchmark_returns)
    
    return portfolio_annual - benchmark_annual

def calculate_beta(portfolio_returns, benchmark_returns):
    """Calculate beta (sensitivity) relative to benchmark"""
    if portfolio_returns is None or benchmark_returns is None:
        return None
    
    covariance = np.cov(portfolio_returns, benchmark_returns)[0][1]
    benchmark_variance = np.var(benchmark_returns)
    
    if benchmark_variance == 0:
        return None
        
    return covariance / benchmark_variance

def calculate_information_ratio(portfolio_returns, benchmark_returns):
    """Calculate information ratio (tracking error adjusted excess return)"""
    if portfolio_returns is None or benchmark_returns is None:
        return None
        
    excess_returns = portfolio_returns - benchmark_returns
    tracking_error = excess_returns.std() * np.sqrt(252)
    
    if tracking_error == 0:
        return None
        
    excess_annual = excess_returns.mean() * 252
    return excess_annual / tracking_error

def print_performance_comparison(portfolio_metrics, benchmark_metrics):
    """Print formatted performance comparison table"""
    print("\nPERFORMACE COMPARISON:")
    print("-" * 80)
    
    # Create comparison dataframe
    comparison_data = []
    
    # Portfolio row
    comparison_data.append({
        'Strategy': portfolio_metrics['Name'],
        'Total Return': f"{portfolio_metrics['Total Return']:.2%}",
        'Annual Return': f"{portfolio_metrics['Annualized Return']:.2%}",
        'Volatility': f"{portfolio_metrics['Volatility (Annualized)']:.2%}",
        'Sharpe Ratio': f"{portfolio_metrics['Sharpe Ratio']:.2f}",
        'Max Drawdown': f"{portfolio_metrics['Maximum Drawdown']:.2%}",
    })
    
    # Benchmark rows
    for name, metrics in benchmark_metrics.items():
        if metrics is not None:
            comparison_data.append({
                'Strategy': metrics['Name'],
                'Total Return': f"{metrics['Total Return']:.2%}",
                'Annual Return': f"{metrics['Annualized Return']:.2%}",
                'Volatility': f"{metrics['Volatility (Annualized)']:.2%}",
                'Sharpe Ratio': f"{metrics['Sharpe Ratio']:.2f}",
                'Max Drawdown': f"{metrics['Maximum Drawdown']:.2%}",
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    print(comparison_df.to_string(index=False))
    
    # Print relative metrics
    print("\nRELATIVE PERFORMANCE METRICS:")
    print("-" * 50)
    
    if 'Alpha vs CMC20' in portfolio_metrics and portfolio_metrics['Alpha vs CMC20'] is not None:
        print(f"Alpha vs CMC20:        {portfolio_metrics['Alpha vs CMC20']:.2%}")
        print(f"Beta vs CMC20:         {portfolio_metrics['Beta vs CMC20']:.2f}")
        print(f"Information Ratio vs CMC20: {portfolio_metrics['Information Ratio vs CMC20']:.2f}")
    
    if 'Alpha vs CMC100' in portfolio_metrics and portfolio_metrics['Alpha vs CMC100'] is not None:
        print(f"Alpha vs CMC100:       {portfolio_metrics['Alpha vs CMC100']:.2%}")
        print(f"Beta vs CMC100:        {portfolio_metrics['Beta vs CMC100']:.2f}")
        print(f"Information Ratio vs CMC100: {portfolio_metrics['Information Ratio vs CMC100']:.2f}")

def create_benchmark_visualizations(analysis_results):
    """
    Create comprehensive visualizations including benchmark comparisons
    """
    aligned_data = analysis_results['aligned_data']
    portfolio_returns = aligned_data['portfolio']
    cmc20_returns = aligned_data['cmc20']
    cmc100_returns = aligned_data['cmc100']
    
    # Create figure with enhanced subplots
    fig = plt.figure(figsize=(24, 20))
    
    # 1. Cumulative Returns Comparison with Benchmarks
    ax1 = plt.subplot(3, 3, 1)
    
    # Calculate cumulative returns
    portfolio_cumulative = (1 + portfolio_returns).cumprod()
    
    # Plot portfolio
    portfolio_cumulative.plot(ax=ax1, linewidth=4, label='Equal Weight Portfolio', color='black')
    
    # Plot benchmarks
    if cmc20_returns is not None:
        cmc20_cumulative = (1 + cmc20_returns).cumprod()
        cmc20_cumulative.plot(ax=ax1, linewidth=3, label='CMC20 Benchmark', color='blue', alpha=0.8)
    
    if cmc100_returns is not None:
        cmc100_cumulative = (1 + cmc100_returns).cumprod()
        cmc100_cumulative.plot(ax=ax1, linewidth=3, label='CMC100 Benchmark', color='green', alpha=0.8)
    
    ax1.set_title('Cumulative Returns: Portfolio vs Benchmarks', fontsize=16, fontweight='bold')
    ax1.set_ylabel('Cumulative Return')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Rolling Alpha (30-day)
    ax2 = plt.subplot(3, 3, 2)
    
    if cmc20_returns is not None:
        rolling_alpha_20 = calculate_rolling_alpha(portfolio_returns, cmc20_returns, window=30)
        rolling_alpha_20.plot(ax=ax2, label='Alpha vs CMC20', color='blue', alpha=0.7)
    
    if cmc100_returns is not None:
        rolling_alpha_100 = calculate_rolling_alpha(portfolio_returns, cmc100_returns, window=30)
        rolling_alpha_100.plot(ax=ax2, label='Alpha vs CMC100', color='green', alpha=0.7)
    
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax2.set_title('30-Day Rolling Alpha vs Benchmarks', fontsize=16, fontweight='bold')
    ax2.set_ylabel('Annualized Alpha')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Rolling Beta (30-day)
    ax3 = plt.subplot(3, 3, 3)
    
    if cmc20_returns is not None:
        rolling_beta_20 = calculate_rolling_beta(portfolio_returns, cmc20_returns, window=30)
        rolling_beta_20.plot(ax=ax3, label='Beta vs CMC20', color='blue', alpha=0.7)
    
    if cmc100_returns is not None:
        rolling_beta_100 = calculate_rolling_beta(portfolio_returns, cmc100_returns, window=30)
        rolling_beta_100.plot(ax=ax3, label='Beta vs CMC100', color='green', alpha=0.7)
    
    ax3.axhline(y=1, color='red', linestyle='--', alpha=0.5, label='Market Beta = 1.0')
    ax3.set_title('30-Day Rolling Beta vs Benchmarks', fontsize=16, fontweight='bold')
    ax3.set_ylabel('Beta')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # 4. Excess Returns Distribution
    ax4 = plt.subplot(3, 3, 4)
    
    if cmc20_returns is not None:
        excess_returns_20 = portfolio_returns - cmc20_returns
        excess_returns_20.hist(bins=30, ax=ax4, alpha=0.6, label='vs CMC20', color='blue')
    
    if cmc100_returns is not None:
        excess_returns_100 = portfolio_returns - cmc100_returns
        excess_returns_100.hist(bins=30, ax=ax4, alpha=0.6, label='vs CMC100', color='green')
    
    ax4.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax4.set_title('Excess Returns Distribution', fontsize=16, fontweight='bold')
    ax4.set_xlabel('Daily Excess Return')
    ax4.set_ylabel('Frequency')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 5. Drawdown Comparison
    ax5 = plt.subplot(3, 3, 5)
    
    portfolio_drawdowns = qs.stats.to_drawdown_series(portfolio_returns)
    portfolio_drawdowns.plot(ax=ax5, color='black', alpha=0.8, linewidth=2, label='Portfolio')
    
    if cmc20_returns is not None:
        cmc20_drawdowns = qs.stats.to_drawdown_series(cmc20_returns)
        cmc20_drawdowns.plot(ax=ax5, color='blue', alpha=0.6, label='CMC20')
    
    if cmc100_returns is not None:
        cmc100_drawdowns = qs.stats.to_drawdown_series(cmc100_returns)
        cmc100_drawdowns.plot(ax=ax5, color='green', alpha=0.6, label='CMC100')
    
    ax5.fill_between(portfolio_drawdowns.index, portfolio_drawdowns, 0, alpha=0.3, color='red')
    ax5.set_title('Drawdown Comparison', fontsize=16, fontweight='bold')
    ax5.set_ylabel('Drawdown')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Risk-Return Scatter with Benchmarks
    ax6 = plt.subplot(3, 3, 6)
    
    # Portfolio
    port_return = qs.stats.cagr(portfolio_returns)
    port_vol = qs.stats.volatility(portfolio_returns)
    ax6.scatter(port_vol, port_return, s=300, color='black', marker='*', 
               label='Portfolio', edgecolor='white', linewidth=2, zorder=5)
    
    # Benchmarks
    if cmc20_returns is not None:
        cmc20_return = qs.stats.cagr(cmc20_returns)
        cmc20_vol = qs.stats.volatility(cmc20_returns)
        ax6.scatter(cmc20_vol, cmc20_return, s=200, color='blue', alpha=0.7, label='CMC20')
    
    if cmc100_returns is not None:
        cmc100_return = qs.stats.cagr(cmc100_returns)
        cmc100_vol = qs.stats.volatility(cmc100_returns)
        ax6.scatter(cmc100_vol, cmc100_return, s=200, color='green', alpha=0.7, label='CMC100')
    
    ax6.set_xlabel('Annualized Volatility')
    ax6.set_ylabel('Annualized Return')
    ax6.set_title('Risk-Return Profile with Benchmarks', fontsize=16, fontweight='bold')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Rolling Sharpe Ratio Comparison
    ax7 = plt.subplot(3, 3, 7)
    
    window = 30
    portfolio_rolling_sharpe = calculate_rolling_sharpe(portfolio_returns, window)
    portfolio_rolling_sharpe.plot(ax=ax7, color='black', linewidth=2, label='Portfolio')
    
    if cmc20_returns is not None:
        cmc20_rolling_sharpe = calculate_rolling_sharpe(cmc20_returns, window)
        cmc20_rolling_sharpe.plot(ax=ax7, color='blue', alpha=0.7, label='CMC20')
    
    if cmc100_returns is not None:
        cmc100_rolling_sharpe = calculate_rolling_sharpe(cmc100_returns, window)
        cmc100_rolling_sharpe.plot(ax=ax7, color='green', alpha=0.7, label='CMC100')
    
    ax7.axhline(y=0, color='red', linestyle='-', alpha=0.3)
    ax7.set_title('30-Day Rolling Sharpe Ratio', fontsize=16, fontweight='bold')
    ax7.set_ylabel('Sharpe Ratio')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. Monthly Performance Comparison (if enough data)
    ax8 = plt.subplot(3, 3, 8)
    
    try:
        monthly_portfolio = portfolio_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_data = {'Portfolio': monthly_portfolio}
        
        if cmc20_returns is not None:
            monthly_cmc20 = cmc20_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
            monthly_data['CMC20'] = monthly_cmc20
        
        if cmc100_returns is not None:
            monthly_cmc100 = cmc100_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
            monthly_data['CMC100'] = monthly_cmc100
        
        monthly_df = pd.DataFrame(monthly_data)
        monthly_df.plot(kind='bar', ax=ax8, alpha=0.8)
        ax8.set_title('Monthly Returns Comparison', fontsize=16, fontweight='bold')
        ax8.set_ylabel('Monthly Return')
        ax8.tick_params(axis='x', rotation=45)
        ax8.grid(True, alpha=0.3)
        
    except:
        ax8.text(0.5, 0.5, 'Monthly Returns Comparison\\n(Not enough data)', 
                horizontalalignment='center', verticalalignment='center', transform=ax8.transAxes)
        ax8.set_title('Monthly Returns Comparison', fontsize=16, fontweight='bold')
    
    # 9. Performance Attribution
    ax9 = plt.subplot(3, 3, 9)
    
    # Calculate and display key metrics as text
    metrics_text = []
    metrics_text.append(f"Portfolio Total Return: {analysis_results['portfolio']['Total Return']:.2%}")
    
    if 'CMC20' in analysis_results['benchmarks'] and analysis_results['benchmarks']['CMC20'] is not None:
        cmc20_ret = analysis_results['benchmarks']['CMC20']['Total Return']
        alpha_20 = analysis_results['portfolio']['Alpha vs CMC20']
        metrics_text.append(f"CMC20 Total Return: {cmc20_ret:.2%}")
        metrics_text.append(f"Alpha vs CMC20: {alpha_20:.2%}")
        
        outperformance_20 = analysis_results['portfolio']['Total Return'] - cmc20_ret
        metrics_text.append(f"Outperformance vs CMC20: {outperformance_20:.2%}")
    
    if 'CMC100' in analysis_results['benchmarks'] and analysis_results['benchmarks']['CMC100'] is not None:
        cmc100_ret = analysis_results['benchmarks']['CMC100']['Total Return']
        alpha_100 = analysis_results['portfolio']['Alpha vs CMC100']
        metrics_text.append(f"")
        metrics_text.append(f"CMC100 Total Return: {cmc100_ret:.2%}")
        metrics_text.append(f"Alpha vs CMC100: {alpha_100:.2%}")
        
        outperformance_100 = analysis_results['portfolio']['Total Return'] - cmc100_ret
        metrics_text.append(f"Outperformance vs CMC100: {outperformance_100:.2%}")
    
    ax9.text(0.05, 0.95, '\\n'.join(metrics_text), transform=ax9.transAxes, 
             fontsize=12, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.7))
    ax9.set_title('Performance Summary', fontsize=16, fontweight='bold')
    ax9.axis('off')
    
    plt.tight_layout(pad=3.0)
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/portfolio_analysis_with_benchmarks.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print("Enhanced visualization with benchmarks saved to: portfolio_analysis_with_benchmarks.png")

def calculate_rolling_alpha(portfolio_returns, benchmark_returns, window=30):
    """Calculate rolling alpha"""
    def alpha_func(port_window, bench_window):
        port_annual = (1 + port_window.mean()) ** 252 - 1
        bench_annual = (1 + bench_window.mean()) ** 252 - 1
        return port_annual - bench_annual
    
    rolling_alpha = pd.Series(index=portfolio_returns.index, dtype=float)
    
    for i in range(window-1, len(portfolio_returns)):
        port_window = portfolio_returns.iloc[i-window+1:i+1]
        bench_window = benchmark_returns.iloc[i-window+1:i+1]
        rolling_alpha.iloc[i] = alpha_func(port_window, bench_window)
    
    return rolling_alpha

def calculate_rolling_beta(portfolio_returns, benchmark_returns, window=30):
    """Calculate rolling beta"""
    rolling_beta = pd.Series(index=portfolio_returns.index, dtype=float)
    
    for i in range(window-1, len(portfolio_returns)):
        port_window = portfolio_returns.iloc[i-window+1:i+1]
        bench_window = benchmark_returns.iloc[i-window+1:i+1]
        
        covariance = np.cov(port_window, bench_window)[0][1]
        benchmark_variance = np.var(bench_window)
        
        if benchmark_variance != 0:
            rolling_beta.iloc[i] = covariance / benchmark_variance
        else:
            rolling_beta.iloc[i] = np.nan
    
    return rolling_beta

def calculate_rolling_sharpe(returns, window=30):
    """Calculate rolling Sharpe ratio"""
    rolling_mean = returns.rolling(window).mean() * 252
    rolling_std = returns.rolling(window).std() * np.sqrt(252)
    return rolling_mean / rolling_std

def save_benchmark_analysis_results(analysis_results):
    """Save comprehensive benchmark analysis results to CSV"""
    
    # Portfolio vs Benchmarks comparison table
    comparison_data = []
    
    # Portfolio metrics
    port = analysis_results['portfolio']
    comparison_data.append({
        'Strategy': 'Equal Weight Portfolio',
        'Total_Return': port['Total Return'],
        'Annualized_Return': port['Annualized Return'],
        'Volatility': port['Volatility (Annualized)'],
        'Sharpe_Ratio': port['Sharpe Ratio'],
        'Sortino_Ratio': port['Sortino Ratio'],
        'Max_Drawdown': port['Maximum Drawdown'],
        'Calmar_Ratio': port['Calmar Ratio'],
        'Win_Rate': port['Win Rate']
    })
    
    # Benchmark metrics
    for name, metrics in analysis_results['benchmarks'].items():
        if metrics is not None:
            comparison_data.append({
                'Strategy': metrics['Name'],
                'Total_Return': metrics['Total Return'],
                'Annualized_Return': metrics['Annualized Return'],
                'Volatility': metrics['Volatility (Annualized)'],
                'Sharpe_Ratio': metrics['Sharpe Ratio'],
                'Sortino_Ratio': metrics['Sortino Ratio'],
                'Max_Drawdown': metrics['Maximum Drawdown'],
                'Calmar_Ratio': metrics['Calmar Ratio'],
                'Win_Rate': metrics['Win Rate']
            })
    
    comparison_df = pd.DataFrame(comparison_data)
    comparison_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/benchmark_comparison.csv', index=False)
    
    # Relative performance metrics
    relative_metrics = {}
    for key, value in port.items():
        if 'Alpha' in key or 'Beta' in key or 'Information' in key:
            relative_metrics[key] = value
    
    if relative_metrics:
        relative_df = pd.DataFrame.from_dict(relative_metrics, orient='index', columns=['Value'])
        relative_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/relative_performance_metrics.csv')
    
    print("Benchmark analysis results saved:")
    print("  - benchmark_comparison.csv (performance comparison table)")
    print("  - relative_performance_metrics.csv (alpha, beta, information ratios)")

def generate_benchmark_html_report(portfolio_returns, cmc20_returns, cmc100_returns):
    """
    Generate HTML report comparing portfolio to benchmarks
    """
    print("\\nGenerating comprehensive HTML report with benchmarks...")
    
    # Create a benchmark (use CMC20 if available, otherwise CMC100)
    benchmark = None
    benchmark_name = "No Benchmark"
    
    if cmc20_returns is not None:
        benchmark = cmc20_returns
        benchmark_name = "CMC20"
    elif cmc100_returns is not None:
        benchmark = cmc100_returns
        benchmark_name = "CMC100"
    
    if benchmark is not None:
        # Align data
        common_index = portfolio_returns.index.intersection(benchmark.index)
        portfolio_aligned = portfolio_returns.loc[common_index]
        benchmark_aligned = benchmark.loc[common_index]
        
        # Generate HTML report with benchmark
        qs.reports.html(portfolio_aligned, 
                       benchmark=benchmark_aligned,
                       output='/Users/mfy/crypto-portfolio-analysis/data/portfolio_benchmark_report.html',
                       title=f'Crypto Portfolio vs {benchmark_name} Benchmark Analysis')
        
        print(f"HTML report with {benchmark_name} benchmark generated: portfolio_benchmark_report.html")
    else:
        # Generate HTML report without benchmark
        qs.reports.html(portfolio_returns, 
                       output='/Users/mfy/crypto-portfolio-analysis/data/portfolio_standalone_report.html',
                       title='Crypto Portfolio Analysis (Standalone)')
        
        print("HTML report (standalone) generated: portfolio_standalone_report.html")

def main():
    """
    Enhanced main analysis function with benchmark comparison
    """
    print("Starting Enhanced Cryptocurrency Portfolio Analysis with Benchmarks...")
    print("=" * 80)
    
    # Load data
    price_data = load_data()
    if price_data is None:
        return
    
    # Load benchmark data
    cmc20_data, cmc100_data = load_benchmark_data()
    
    # Calculate returns
    returns_data = calculate_returns(price_data)
    portfolio_returns = create_equal_weight_portfolio(returns_data)
    
    # Calculate benchmark returns
    cmc20_returns = calculate_benchmark_returns(cmc20_data)
    cmc100_returns = calculate_benchmark_returns(cmc100_data)
    
    # Perform comprehensive analysis with benchmarks
    analysis_results = analyze_performance_with_benchmarks(
        portfolio_returns, cmc20_returns, cmc100_returns
    )
    
    # Create enhanced visualizations
    create_benchmark_visualizations(analysis_results)
    
    # Save results
    save_benchmark_analysis_results(analysis_results)
    
    # Generate HTML reports
    generate_benchmark_html_report(portfolio_returns, cmc20_returns, cmc100_returns)
    
    print(f"\\n" + "="*80)
    print("ENHANCED ANALYSIS COMPLETE")
    print("="*80)
    print("Generated files:")
    print("  - portfolio_analysis_with_benchmarks.png (enhanced visualizations)")
    print("  - portfolio_benchmark_report.html (HTML report with benchmark)")
    print("  - benchmark_comparison.csv (performance comparison)")
    print("  - relative_performance_metrics.csv (alpha, beta, information ratios)")

if __name__ == "__main__":
    main()