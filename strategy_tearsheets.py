#!/usr/bin/env python3
"""
Comprehensive Strategy Tearsheets
Creates professional tearsheets for the portfolio strategy with multiple benchmarks
Date Range: Jan 2, 2025 - Sep 21, 2025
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

def load_and_prepare_data():
    """Load and prepare data for tearsheet analysis"""
    try:
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                          index_col=0, parse_dates=True)
        
        # Filter data to start from January 2nd, 2025
        start_date = pd.Timestamp('2025-01-02')
        data_filtered = data[data.index >= start_date].copy()
        
        print(f"✓ Loaded data for {len(data_filtered.columns)} cryptocurrencies")
        print(f"  Date range: {data_filtered.index[0]} to {data_filtered.index[-1]}")
        print(f"  Total observations: {len(data_filtered)}")
        
        # Calculate returns
        returns = data_filtered.pct_change().dropna()
        
        # Create equal-weight portfolio
        weights = np.array([0.125] * len(returns.columns))
        portfolio_returns = returns.dot(weights)
        
        # Get benchmark returns
        eth_returns = returns['ETH']
        sol_returns = returns['SOL']
        
        return portfolio_returns, eth_returns, sol_returns, returns, data_filtered
        
    except FileNotFoundError:
        print("✗ Error: crypto_prices.csv not found")
        return None, None, None, None, None

def create_portfolio_standalone_tearsheet(portfolio_returns):
    """Create comprehensive tearsheet for portfolio alone"""
    
    print("\n📊 Creating Portfolio Standalone Tearsheet...")
    
    # Create comprehensive tearsheet
    fig = plt.figure(figsize=(20, 24))
    
    # Main title
    fig.suptitle('Crypto Portfolio Strategy Tearsheet\nJan 2, 2025 - Sep 21, 2025', 
                fontsize=20, fontweight='bold', y=0.98)
    
    # Define grid layout
    gs = fig.add_gridspec(6, 4, height_ratios=[2, 1, 1, 1, 1, 1.5], hspace=0.3, wspace=0.3)
    
    # 1. Cumulative Returns (Large chart at top)
    ax1 = fig.add_subplot(gs[0, :])
    cumulative_returns = (1 + portfolio_returns).cumprod()
    
    ax1.plot(cumulative_returns.index, cumulative_returns, color='#2E86AB', linewidth=3, label='Portfolio')
    ax1.fill_between(cumulative_returns.index, cumulative_returns, 1, alpha=0.3, color='#2E86AB')
    
    ax1.set_title('Cumulative Returns', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cumulative Return')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Add annotations
    total_return = (cumulative_returns.iloc[-1] - 1) * 100
    ax1.text(0.02, 0.95, f'Total Return: {total_return:.1f}%', transform=ax1.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.8),
             fontsize=12, fontweight='bold')
    
    # 2. Rolling Sharpe Ratio (30-day)
    ax2 = fig.add_subplot(gs[1, 0])
    # Calculate manual rolling Sharpe ratio
    rolling_returns = portfolio_returns.rolling(30).mean() * 252
    rolling_vol = portfolio_returns.rolling(30).std() * np.sqrt(252)
    rolling_sharpe = (rolling_returns - 0.05) / rolling_vol  # 5% risk-free rate
    ax2.plot(rolling_sharpe.index, rolling_sharpe, color='#F18F01', linewidth=2)
    ax2.set_title('Rolling 30D Sharpe', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # 3. Rolling Volatility (30-day)
    ax3 = fig.add_subplot(gs[1, 1])
    rolling_vol = portfolio_returns.rolling(30).std() * np.sqrt(252) * 100
    ax3.plot(rolling_vol.index, rolling_vol, color='#C73E1D', linewidth=2)
    ax3.set_title('Rolling 30D Volatility (%)', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    
    # 4. Drawdown
    ax4 = fig.add_subplot(gs[1, 2])
    drawdown_series = qs.stats.to_drawdown_series(portfolio_returns)
    ax4.fill_between(drawdown_series.index, drawdown_series, 0, color='red', alpha=0.6)
    ax4.plot(drawdown_series.index, drawdown_series, color='darkred', linewidth=1)
    ax4.set_title('Drawdowns', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    # 5. Monthly Returns Heatmap
    ax5 = fig.add_subplot(gs[1, 3])
    monthly_returns = portfolio_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
    monthly_returns_pct = monthly_returns * 100
    
    # Create monthly heatmap data
    monthly_data = []
    for date, ret in monthly_returns_pct.items():
        monthly_data.append({
            'Year': date.year,
            'Month': date.strftime('%b'),
            'Return': ret
        })
    
    monthly_df = pd.DataFrame(monthly_data)
    if len(monthly_df) > 0:
        monthly_pivot = monthly_df.pivot(index='Month', columns='Year', values='Return')
        sns.heatmap(monthly_pivot, annot=True, fmt='.1f', cmap='RdYlGn', center=0, ax=ax5, cbar=False)
        ax5.set_title('Monthly Returns (%)', fontsize=12, fontweight='bold')
    
    # 6. Return Distribution
    ax6 = fig.add_subplot(gs[2, 0])
    portfolio_returns_pct = portfolio_returns * 100
    ax6.hist(portfolio_returns_pct, bins=50, alpha=0.7, color='#2E86AB', density=True, edgecolor='white')
    ax6.set_title('Daily Return Distribution', fontsize=12, fontweight='bold')
    ax6.set_xlabel('Daily Return (%)')
    ax6.grid(True, alpha=0.3)
    
    # 7. Top 10 Best/Worst Days
    ax7 = fig.add_subplot(gs[2, 1])
    best_days = portfolio_returns_pct.nlargest(5)
    worst_days = portfolio_returns_pct.nsmallest(5)
    
    y_pos_best = np.arange(len(best_days))
    y_pos_worst = np.arange(len(worst_days)) - len(worst_days) - 1
    
    ax7.barh(y_pos_best, best_days.values, color='green', alpha=0.7)
    ax7.barh(y_pos_worst, worst_days.values, color='red', alpha=0.7)
    ax7.set_title('Best/Worst Days', fontsize=12, fontweight='bold')
    ax7.set_xlabel('Daily Return (%)')
    ax7.axvline(x=0, color='black', linewidth=1)
    
    # 8. Risk Metrics Table
    ax8 = fig.add_subplot(gs[2, 2:])
    ax8.axis('off')
    
    # Calculate comprehensive metrics
    annual_return = portfolio_returns.mean() * 252 * 100
    annual_vol = portfolio_returns.std() * np.sqrt(252) * 100
    sharpe_ratio = (annual_return - 5) / annual_vol  # Assuming 5% risk-free rate
    max_drawdown = abs(qs.stats.max_drawdown(portfolio_returns)) * 100
    calmar_ratio = annual_return / max_drawdown if max_drawdown > 0 else 0
    # Calculate Sortino ratio manually
    downside_returns = portfolio_returns[portfolio_returns < 0]
    downside_std = downside_returns.std() * np.sqrt(252)
    sortino_ratio = (annual_return - 5) / (downside_std * 100) if downside_std > 0 else 0
    
    # VaR calculations
    var_95 = np.percentile(portfolio_returns_pct, 5)
    var_99 = np.percentile(portfolio_returns_pct, 1)
    
    # Win rate
    win_rate = (portfolio_returns > 0).mean() * 100
    
    # Create metrics table
    metrics_data = [
        ['Total Return', f'{total_return:.2f}%'],
        ['Annual Return', f'{annual_return:.2f}%'],
        ['Annual Volatility', f'{annual_vol:.2f}%'],
        ['Sharpe Ratio', f'{sharpe_ratio:.2f}'],
        ['Sortino Ratio', f'{sortino_ratio:.2f}'],
        ['Calmar Ratio', f'{calmar_ratio:.2f}'],
        ['Max Drawdown', f'{max_drawdown:.2f}%'],
        ['95% VaR', f'{abs(var_95):.2f}%'],
        ['99% VaR', f'{abs(var_99):.2f}%'],
        ['Win Rate', f'{win_rate:.1f}%']
    ]
    
    table = ax8.table(cellText=metrics_data, colLabels=['Metric', 'Value'],
                     cellLoc='center', loc='center', colWidths=[0.5, 0.5])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1, 2)
    ax8.set_title('Performance Metrics', fontsize=12, fontweight='bold', pad=20)
    
    # 9. Rolling Returns (Different periods)
    ax9 = fig.add_subplot(gs[3, :2])
    rolling_30d = portfolio_returns.rolling(30).apply(lambda x: (1 + x).prod() - 1) * 100
    rolling_90d = portfolio_returns.rolling(90).apply(lambda x: (1 + x).prod() - 1) * 100
    
    ax9.plot(rolling_30d.index, rolling_30d, label='30D Rolling', alpha=0.8)
    ax9.plot(rolling_90d.index, rolling_90d, label='90D Rolling', alpha=0.8)
    ax9.set_title('Rolling Period Returns', fontsize=12, fontweight='bold')
    ax9.set_ylabel('Return (%)')
    ax9.legend()
    ax9.grid(True, alpha=0.3)
    ax9.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    
    # 10. Underwater Plot
    ax10 = fig.add_subplot(gs[3, 2:])
    underwater = qs.stats.to_drawdown_series(portfolio_returns)
    ax10.fill_between(underwater.index, underwater * 100, 0, color='red', alpha=0.6)
    ax10.plot(underwater.index, underwater * 100, color='darkred', linewidth=1)
    ax10.set_title('Underwater Plot (Drawdowns)', fontsize=12, fontweight='bold')
    ax10.set_ylabel('Drawdown (%)')
    ax10.grid(True, alpha=0.3)
    
    # 11. Portfolio Composition (Bottom section)
    ax11 = fig.add_subplot(gs[4:, :2])
    
    # Asset allocation pie chart
    asset_names = ['ETH', 'SOL', 'HYPE', 'BNB', 'AVAX', 'TRON', 'APTOS', 'SUI']
    asset_weights = [0.125] * 8  # Equal weight
    colors = ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    wedges, texts, autotexts = ax11.pie(asset_weights, labels=asset_names, colors=colors, 
                                       autopct='%1.1f%%', startangle=90)
    ax11.set_title('Portfolio Composition', fontsize=14, fontweight='bold')
    
    # 12. Key Statistics Summary
    ax12 = fig.add_subplot(gs[4:, 2:])
    ax12.axis('off')
    
    # Additional statistics
    from scipy import stats
    skewness = stats.skew(portfolio_returns.dropna())
    kurtosis = stats.kurtosis(portfolio_returns.dropna())
    
    # Consecutive wins/losses
    consecutive_wins = []
    consecutive_losses = []
    current_win_streak = 0
    current_loss_streak = 0
    
    for ret in portfolio_returns:
        if ret > 0:
            current_win_streak += 1
            if current_loss_streak > 0:
                consecutive_losses.append(current_loss_streak)
                current_loss_streak = 0
        elif ret < 0:
            current_loss_streak += 1
            if current_win_streak > 0:
                consecutive_wins.append(current_win_streak)
                current_win_streak = 0
    
    max_win_streak = max(consecutive_wins) if consecutive_wins else 0
    max_loss_streak = max(consecutive_losses) if consecutive_losses else 0
    
    # Summary text
    summary_text = f"""
STRATEGY SUMMARY
{'='*40}

Period: Jan 2, 2025 - Sep 21, 2025
Strategy: Equal-Weight Crypto Portfolio
Assets: 8 major cryptocurrencies

PERFORMANCE HIGHLIGHTS:
• Total Return: {total_return:.2f}%
• Annualized Return: {annual_return:.2f}%
• Risk-Adjusted Return (Sharpe): {sharpe_ratio:.2f}

RISK METRICS:
• Maximum Drawdown: {max_drawdown:.2f}%
• Volatility: {annual_vol:.2f}%
• 95% Value at Risk: {abs(var_95):.2f}%

DISTRIBUTION:
• Skewness: {skewness:.2f}
• Kurtosis: {kurtosis:.2f}
• Win Rate: {win_rate:.1f}%

STREAKS:
• Max Consecutive Wins: {max_win_streak} days
• Max Consecutive Losses: {max_loss_streak} days
    """
    
    ax12.text(0.05, 0.95, summary_text, transform=ax12.transAxes, fontsize=11, 
              verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/portfolio_tearsheet_standalone.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return metrics_data

def create_benchmark_tearsheet(portfolio_returns, benchmark_returns, benchmark_name):
    """Create tearsheet comparing portfolio vs benchmark"""
    
    print(f"\n📊 Creating Portfolio vs {benchmark_name} Tearsheet...")
    
    fig = plt.figure(figsize=(20, 24))
    
    # Main title
    fig.suptitle(f'Portfolio vs {benchmark_name} Comparative Analysis\nJan 2, 2025 - Sep 21, 2025', 
                fontsize=20, fontweight='bold', y=0.98)
    
    # Define grid layout
    gs = fig.add_gridspec(6, 4, height_ratios=[2, 1, 1, 1, 1, 1.5], hspace=0.3, wspace=0.3)
    
    # 1. Cumulative Returns Comparison (Large chart at top)
    ax1 = fig.add_subplot(gs[0, :])
    
    portfolio_cumulative = (1 + portfolio_returns).cumprod()
    benchmark_cumulative = (1 + benchmark_returns).cumprod()
    
    ax1.plot(portfolio_cumulative.index, portfolio_cumulative, color='#2E86AB', 
             linewidth=3, label='Portfolio')
    ax1.plot(benchmark_cumulative.index, benchmark_cumulative, color='#E74C3C', 
             linewidth=3, label=f'{benchmark_name} Benchmark')
    
    ax1.fill_between(portfolio_cumulative.index, portfolio_cumulative, 1, alpha=0.2, color='#2E86AB')
    ax1.fill_between(benchmark_cumulative.index, benchmark_cumulative, 1, alpha=0.2, color='#E74C3C')
    
    ax1.set_title('Cumulative Returns Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cumulative Return')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Add performance annotations
    portfolio_total = (portfolio_cumulative.iloc[-1] - 1) * 100
    benchmark_total = (benchmark_cumulative.iloc[-1] - 1) * 100
    outperformance = portfolio_total - benchmark_total
    
    ax1.text(0.02, 0.95, f'Portfolio: {portfolio_total:.1f}%', transform=ax1.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8),
             fontsize=11, fontweight='bold')
    ax1.text(0.02, 0.88, f'{benchmark_name}: {benchmark_total:.1f}%', transform=ax1.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightcoral', alpha=0.8),
             fontsize=11, fontweight='bold')
    ax1.text(0.02, 0.81, f'Alpha: {outperformance:.1f}%', transform=ax1.transAxes,
             bbox=dict(boxstyle='round', facecolor='lightgreen' if outperformance > 0 else 'lightyellow', alpha=0.8),
             fontsize=11, fontweight='bold')
    
    # 2. Rolling Beta (60-day)
    ax2 = fig.add_subplot(gs[1, 0])
    rolling_beta = portfolio_returns.rolling(60).cov(benchmark_returns) / benchmark_returns.rolling(60).var()
    ax2.plot(rolling_beta.index, rolling_beta, color='#9B59B6', linewidth=2)
    ax2.set_title(f'Rolling 60D Beta vs {benchmark_name}', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=1, color='red', linestyle='--', alpha=0.5)
    
    # 3. Rolling Correlation
    ax3 = fig.add_subplot(gs[1, 1])
    rolling_corr = portfolio_returns.rolling(60).corr(benchmark_returns)
    ax3.plot(rolling_corr.index, rolling_corr, color='#E67E22', linewidth=2)
    ax3.set_title(f'Rolling 60D Correlation', fontsize=12, fontweight='bold')
    ax3.grid(True, alpha=0.3)
    ax3.set_ylim(-1, 1)
    
    # 4. Relative Performance
    ax4 = fig.add_subplot(gs[1, 2])
    relative_performance = portfolio_cumulative / benchmark_cumulative
    ax4.plot(relative_performance.index, relative_performance, color='#27AE60', linewidth=2)
    ax4.set_title('Relative Performance', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=1, color='red', linestyle='--', alpha=0.5)
    
    # 5. Tracking Error
    ax5 = fig.add_subplot(gs[1, 3])
    tracking_error = (portfolio_returns - benchmark_returns).rolling(30).std() * np.sqrt(252) * 100
    ax5.plot(tracking_error.index, tracking_error, color='#8E44AD', linewidth=2)
    ax5.set_title('Rolling 30D Tracking Error (%)', fontsize=12, fontweight='bold')
    ax5.grid(True, alpha=0.3)
    
    # 6. Return Scatter Plot
    ax6 = fig.add_subplot(gs[2, 0])
    portfolio_pct = portfolio_returns * 100
    benchmark_pct = benchmark_returns * 100
    ax6.scatter(benchmark_pct, portfolio_pct, alpha=0.6, color='#3498DB')
    
    # Add regression line
    z = np.polyfit(benchmark_pct.dropna(), portfolio_pct.dropna(), 1)
    p = np.poly1d(z)
    ax6.plot(benchmark_pct.sort_values(), p(benchmark_pct.sort_values()), "r--", alpha=0.8, linewidth=2)
    
    ax6.set_xlabel(f'{benchmark_name} Daily Return (%)')
    ax6.set_ylabel('Portfolio Daily Return (%)')
    ax6.set_title('Return Scatter Plot', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    
    # 7. Excess Returns Distribution
    ax7 = fig.add_subplot(gs[2, 1])
    excess_returns = (portfolio_returns - benchmark_returns) * 100
    ax7.hist(excess_returns, bins=50, alpha=0.7, color='#F39C12', density=True, edgecolor='white')
    ax7.set_title('Excess Returns Distribution', fontsize=12, fontweight='bold')
    ax7.set_xlabel('Excess Return (%)')
    ax7.axvline(x=0, color='red', linestyle='--', alpha=0.7)
    ax7.grid(True, alpha=0.3)
    
    # 8. Comparative Metrics Table
    ax8 = fig.add_subplot(gs[2, 2:])
    ax8.axis('off')
    
    # Calculate metrics for both
    portfolio_metrics = {
        'annual_return': portfolio_returns.mean() * 252 * 100,
        'volatility': portfolio_returns.std() * np.sqrt(252) * 100,
        'sharpe': (portfolio_returns.mean() * 252 - 0.05) / (portfolio_returns.std() * np.sqrt(252)),
        'max_dd': abs(qs.stats.max_drawdown(portfolio_returns)) * 100,
        'var_95': abs(np.percentile(portfolio_pct, 5)),
        'win_rate': (portfolio_returns > 0).mean() * 100
    }
    
    benchmark_metrics = {
        'annual_return': benchmark_returns.mean() * 252 * 100,
        'volatility': benchmark_returns.std() * np.sqrt(252) * 100,
        'sharpe': (benchmark_returns.mean() * 252 - 0.05) / (benchmark_returns.std() * np.sqrt(252)),
        'max_dd': abs(qs.stats.max_drawdown(benchmark_returns)) * 100,
        'var_95': abs(np.percentile(benchmark_pct, 5)),
        'win_rate': (benchmark_returns > 0).mean() * 100
    }
    
    # Create comparative table
    comparison_data = [
        ['Metric', 'Portfolio', benchmark_name, 'Difference'],
        ['Annual Return (%)', f'{portfolio_metrics["annual_return"]:.2f}', 
         f'{benchmark_metrics["annual_return"]:.2f}', 
         f'{portfolio_metrics["annual_return"] - benchmark_metrics["annual_return"]:.2f}'],
        ['Volatility (%)', f'{portfolio_metrics["volatility"]:.2f}', 
         f'{benchmark_metrics["volatility"]:.2f}', 
         f'{portfolio_metrics["volatility"] - benchmark_metrics["volatility"]:.2f}'],
        ['Sharpe Ratio', f'{portfolio_metrics["sharpe"]:.2f}', 
         f'{benchmark_metrics["sharpe"]:.2f}', 
         f'{portfolio_metrics["sharpe"] - benchmark_metrics["sharpe"]:.2f}'],
        ['Max Drawdown (%)', f'{portfolio_metrics["max_dd"]:.2f}', 
         f'{benchmark_metrics["max_dd"]:.2f}', 
         f'{portfolio_metrics["max_dd"] - benchmark_metrics["max_dd"]:.2f}'],
        ['95% VaR (%)', f'{portfolio_metrics["var_95"]:.2f}', 
         f'{benchmark_metrics["var_95"]:.2f}', 
         f'{portfolio_metrics["var_95"] - benchmark_metrics["var_95"]:.2f}'],
        ['Win Rate (%)', f'{portfolio_metrics["win_rate"]:.1f}', 
         f'{benchmark_metrics["win_rate"]:.1f}', 
         f'{portfolio_metrics["win_rate"] - benchmark_metrics["win_rate"]:.1f}']
    ]
    
    table = ax8.table(cellText=comparison_data[1:], colLabels=comparison_data[0],
                     cellLoc='center', loc='center', colWidths=[0.3, 0.2, 0.2, 0.2])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 1.8)
    ax8.set_title('Performance Comparison', fontsize=12, fontweight='bold', pad=20)
    
    # 9. Rolling Alpha (Jensen's Alpha)
    ax9 = fig.add_subplot(gs[3, :2])
    risk_free_rate = 0.05 / 252  # Daily risk-free rate
    rolling_alpha = portfolio_returns.rolling(60).mean() - (risk_free_rate + rolling_beta * (benchmark_returns.rolling(60).mean() - risk_free_rate))
    rolling_alpha_annualized = rolling_alpha * 252 * 100
    
    ax9.plot(rolling_alpha_annualized.index, rolling_alpha_annualized, color='#16A085', linewidth=2)
    ax9.set_title('Rolling 60D Alpha (Annualized %)', fontsize=12, fontweight='bold')
    ax9.set_ylabel('Alpha (%)')
    ax9.grid(True, alpha=0.3)
    ax9.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # 10. Information Ratio
    ax10 = fig.add_subplot(gs[3, 2:])
    information_ratio = excess_returns.rolling(30).mean() / excess_returns.rolling(30).std() * np.sqrt(252)
    ax10.plot(information_ratio.index, information_ratio, color='#D35400', linewidth=2)
    ax10.set_title('Rolling 30D Information Ratio', fontsize=12, fontweight='bold')
    ax10.grid(True, alpha=0.3)
    ax10.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    
    # 11. Summary Statistics
    ax11 = fig.add_subplot(gs[4:, :])
    ax11.axis('off')
    
    # Calculate additional comparative metrics
    beta = portfolio_returns.cov(benchmark_returns) / benchmark_returns.var()
    alpha = (portfolio_metrics['annual_return'] / 100) - (0.05 + beta * (benchmark_metrics['annual_return'] / 100 - 0.05))
    correlation = portfolio_returns.corr(benchmark_returns)
    tracking_error_annual = (portfolio_returns - benchmark_returns).std() * np.sqrt(252) * 100
    information_ratio_total = (portfolio_metrics['annual_return'] - benchmark_metrics['annual_return']) / tracking_error_annual
    
    # Up/Down capture ratios
    up_market = benchmark_returns > 0
    down_market = benchmark_returns < 0
    
    up_capture = portfolio_returns[up_market].mean() / benchmark_returns[up_market].mean() if benchmark_returns[up_market].mean() != 0 else 0
    down_capture = portfolio_returns[down_market].mean() / benchmark_returns[down_market].mean() if benchmark_returns[down_market].mean() != 0 else 0
    
    summary_text = f"""
COMPARATIVE ANALYSIS SUMMARY
{'='*60}

RELATIVE PERFORMANCE:
• Portfolio Total Return: {portfolio_total:.2f}%
• {benchmark_name} Total Return: {benchmark_total:.2f}%
• Outperformance (Alpha): {outperformance:.2f}%

RISK-ADJUSTED METRICS:
• Beta: {beta:.2f}
• Alpha (Annual): {alpha*100:.2f}%
• Correlation: {correlation:.2f}
• Tracking Error: {tracking_error_annual:.2f}%
• Information Ratio: {information_ratio_total:.2f}

CAPTURE RATIOS:
• Upside Capture: {up_capture*100:.1f}%
• Downside Capture: {down_capture*100:.1f}%

RISK COMPARISON:
• Portfolio Volatility: {portfolio_metrics['volatility']:.2f}%
• {benchmark_name} Volatility: {benchmark_metrics['volatility']:.2f}%
• Relative Risk: {(portfolio_metrics['volatility'] / benchmark_metrics['volatility']):.2f}x

INTERPRETATION:
• Beta {('> 1: More volatile than ' + benchmark_name) if beta > 1 else ('< 1: Less volatile than ' + benchmark_name)}
• Alpha {'> 0: Outperforming risk-adjusted' if alpha > 0 else '< 0: Underperforming risk-adjusted'}
• Information Ratio {'> 0.5: Good active management' if information_ratio_total > 0.5 else '< 0.5: Modest active value'}
    """
    
    ax11.text(0.05, 0.95, summary_text, transform=ax11.transAxes, fontsize=12, 
              verticalalignment='top', fontfamily='monospace')
    
    plt.tight_layout()
    filename = f'/Users/mfy/crypto-portfolio-analysis/data/portfolio_vs_{benchmark_name.lower()}_tearsheet.png'
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.show()
    
    return comparison_data, {
        'alpha': alpha,
        'beta': beta,
        'tracking_error': tracking_error_annual,
        'information_ratio': information_ratio_total,
        'correlation': correlation
    }

def main():
    """Main function to create all tearsheets"""
    
    print("🚀 CREATING COMPREHENSIVE STRATEGY TEARSHEETS")
    print("="*80)
    
    # Load data
    portfolio_returns, eth_returns, sol_returns, returns, price_data = load_and_prepare_data()
    
    if portfolio_returns is None:
        return
    
    # Create standalone portfolio tearsheet
    portfolio_metrics = create_portfolio_standalone_tearsheet(portfolio_returns)
    
    # Create ETH benchmark tearsheet
    eth_comparison, eth_metrics = create_benchmark_tearsheet(portfolio_returns, eth_returns, 'ETH')
    
    # Create SOL benchmark tearsheet  
    sol_comparison, sol_metrics = create_benchmark_tearsheet(portfolio_returns, sol_returns, 'SOL')
    
    # Create summary comparison CSV
    summary_data = {
        'Metric': ['Alpha vs ETH (%)', 'Beta vs ETH', 'Tracking Error vs ETH (%)', 
                   'Information Ratio vs ETH', 'Alpha vs SOL (%)', 'Beta vs SOL', 
                   'Tracking Error vs SOL (%)', 'Information Ratio vs SOL'],
        'Value': [
            f'{eth_metrics["alpha"]*100:.2f}',
            f'{eth_metrics["beta"]:.2f}',
            f'{eth_metrics["tracking_error"]:.2f}',
            f'{eth_metrics["information_ratio"]:.2f}',
            f'{sol_metrics["alpha"]*100:.2f}',
            f'{sol_metrics["beta"]:.2f}',
            f'{sol_metrics["tracking_error"]:.2f}',
            f'{sol_metrics["information_ratio"]:.2f}'
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/tearsheet_summary_comparison.csv', index=False)
    
    print("\n" + "="*80)
    print("🎉 ALL TEARSHEETS GENERATED SUCCESSFULLY")
    print("="*80)
    print("📋 Generated Files:")
    print("  📊 portfolio_tearsheet_standalone.png (standalone portfolio analysis)")
    print("  📈 portfolio_vs_eth_tearsheet.png (portfolio vs ETH benchmark)")
    print("  📉 portfolio_vs_sol_tearsheet.png (portfolio vs SOL benchmark)")
    print("  📄 tearsheet_summary_comparison.csv (summary metrics)")
    
    print(f"\n🎯 SUMMARY INSIGHTS:")
    print("-" * 60)
    print(f"Portfolio performed with:")
    print(f"• Alpha vs ETH: {eth_metrics['alpha']*100:.2f}% (annual)")
    print(f"• Alpha vs SOL: {sol_metrics['alpha']*100:.2f}% (annual)")
    print(f"• Better benchmark: {'ETH' if eth_metrics['alpha'] > sol_metrics['alpha'] else 'SOL'}")

if __name__ == "__main__":
    main()