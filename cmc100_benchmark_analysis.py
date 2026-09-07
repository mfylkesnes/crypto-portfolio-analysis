#!/usr/bin/env python3
"""
CMC100 Benchmark Analysis
Standalone comprehensive analysis using CMC100 as the primary benchmark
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
    """Load portfolio and CMC100 benchmark data"""
    portfolio_data = None
    cmc100_data = None
    
    try:
        portfolio_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                                   index_col=0, parse_dates=True)
        print(f"✓ Loaded portfolio data: {len(portfolio_data.columns)} cryptocurrencies")
        print(f"  Portfolio date range: {portfolio_data.index[0]} to {portfolio_data.index[-1]}")
        print(f"  Total observations: {len(portfolio_data)}")
    except FileNotFoundError:
        print("✗ Error: crypto_prices.csv not found")
        return None, None
    
    try:
        cmc100_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc100_historical.csv')
        cmc100_data['date'] = pd.to_datetime(cmc100_data['date'])
        cmc100_data.set_index('date', inplace=True)
        print(f"✓ Loaded CMC100 benchmark data: {len(cmc100_data)} data points")
        print(f"  CMC100 date range: {cmc100_data.index[0]} to {cmc100_data.index[-1]}")
    except FileNotFoundError:
        print("✗ Warning: CMC100 benchmark data not found")
        
    return portfolio_data, cmc100_data

def create_portfolio_returns(price_data):
    """Create equal-weight portfolio returns"""
    returns = price_data.pct_change().dropna()
    weights = np.array([0.125] * len(returns.columns))
    portfolio_returns = returns.dot(weights)
    
    print(f"✓ Created equal-weight portfolio with {len(returns.columns)} assets")
    return portfolio_returns, returns

def create_cmc100_returns(cmc100_data):
    """Create CMC100 benchmark returns"""
    if cmc100_data is None:
        return None
    
    returns = cmc100_data['index_value'].pct_change().dropna()
    print(f"✓ Created CMC100 benchmark returns: {len(returns)} observations")
    return returns

def comprehensive_performance_analysis(portfolio_returns, cmc100_returns, individual_returns, price_data):
    """
    Comprehensive performance analysis with CMC100 as primary benchmark
    """
    print("\n" + "="*80)
    print("📊 COMPREHENSIVE PORTFOLIO ANALYSIS vs CMC100 BENCHMARK")
    print("="*80)
    
    # Portfolio Analysis
    print("\n🏆 PORTFOLIO PERFORMANCE:")
    print("-" * 50)
    
    portfolio_cumulative = (1 + portfolio_returns).cumprod()
    portfolio_total_return = portfolio_cumulative.iloc[-1] - 1
    portfolio_annual = qs.stats.cagr(portfolio_returns)
    portfolio_volatility = qs.stats.volatility(portfolio_returns)
    portfolio_sharpe = qs.stats.sharpe(portfolio_returns)
    portfolio_sortino = qs.stats.sortino(portfolio_returns)
    portfolio_max_dd = qs.stats.max_drawdown(portfolio_returns)
    portfolio_calmar = qs.stats.calmar(portfolio_returns)
    portfolio_win_rate = qs.stats.win_rate(portfolio_returns)
    
    print(f"Total Return:           {portfolio_total_return:.2%}")
    print(f"Annualized Return:      {portfolio_annual:.2%}")
    print(f"Volatility (Ann.):      {portfolio_volatility:.2%}")
    print(f"Sharpe Ratio:           {portfolio_sharpe:.2f}")
    print(f"Sortino Ratio:          {portfolio_sortino:.2f}")
    print(f"Maximum Drawdown:       {portfolio_max_dd:.2%}")
    print(f"Calmar Ratio:           {portfolio_calmar:.2f}")
    print(f"Win Rate:               {portfolio_win_rate:.2%}")
    
    # CMC100 Benchmark Analysis (if available)
    cmc100_metrics = None
    if cmc100_returns is not None and len(cmc100_returns) > 0:
        print("\n📈 CMC100 BENCHMARK PERFORMANCE:")
        print("-" * 50)
        
        cmc100_cumulative = (1 + cmc100_returns).cumprod()
        cmc100_total_return = cmc100_cumulative.iloc[-1] - 1
        cmc100_annual = qs.stats.cagr(cmc100_returns)
        cmc100_volatility = qs.stats.volatility(cmc100_returns)
        cmc100_sharpe = qs.stats.sharpe(cmc100_returns)
        cmc100_sortino = qs.stats.sortino(cmc100_returns)
        cmc100_max_dd = qs.stats.max_drawdown(cmc100_returns)
        cmc100_calmar = qs.stats.calmar(cmc100_returns)
        cmc100_win_rate = qs.stats.win_rate(cmc100_returns)
        
        print(f"Total Return:           {cmc100_total_return:.2%}")
        print(f"Annualized Return:      {cmc100_annual:.2%}")
        print(f"Volatility (Ann.):      {cmc100_volatility:.2%}")
        print(f"Sharpe Ratio:           {cmc100_sharpe:.2f}")
        print(f"Sortino Ratio:          {cmc100_sortino:.2f}")
        print(f"Maximum Drawdown:       {cmc100_max_dd:.2%}")
        print(f"Calmar Ratio:           {cmc100_calmar:.2f}")
        print(f"Win Rate:               {cmc100_win_rate:.2%}")
        
        cmc100_metrics = {
            'total_return': cmc100_total_return,
            'annual_return': cmc100_annual,
            'volatility': cmc100_volatility,
            'sharpe': cmc100_sharpe,
            'max_drawdown': cmc100_max_dd
        }
        
        # Relative Performance Analysis
        print("\n🎯 RELATIVE PERFORMANCE vs CMC100:")
        print("-" * 50)
        
        # Align data for comparison
        common_dates = portfolio_returns.index.intersection(cmc100_returns.index)
        if len(common_dates) > 10:  # Need sufficient data
            port_aligned = portfolio_returns.loc[common_dates]
            bench_aligned = cmc100_returns.loc[common_dates]
            
            alpha = calculate_alpha(port_aligned, bench_aligned)
            beta = calculate_beta(port_aligned, bench_aligned)
            info_ratio = calculate_information_ratio(port_aligned, bench_aligned)
            correlation = np.corrcoef(port_aligned, bench_aligned)[0][1]
            
            outperformance = portfolio_annual - cmc100_annual
            
            print(f"Alpha (excess return):   {alpha:.2%}")
            print(f"Beta (market sensitivity): {beta:.2f}")
            print(f"Information Ratio:       {info_ratio:.2f}")
            print(f"Correlation:             {correlation:.2f}")
            print(f"Outperformance:          {outperformance:.2%}")
            
            if outperformance > 0:
                print("✓ Portfolio OUTPERFORMED CMC100 benchmark")
            else:
                print("✗ Portfolio UNDERPERFORMED CMC100 benchmark")
                
        else:
            print("⚠️  Insufficient overlapping data for relative analysis")
    else:
        print("\n⚠️  CMC100 benchmark data not available for comparison")
    
    # Individual Asset Performance
    print("\n🔍 INDIVIDUAL ASSET PERFORMANCE:")
    print("-" * 80)
    
    individual_performance = []
    for symbol in individual_returns.columns:
        returns = individual_returns[symbol]
        
        total_return = (price_data[symbol].iloc[-1] / price_data[symbol].iloc[0]) - 1
        annual_return = qs.stats.cagr(returns)
        volatility = qs.stats.volatility(returns)
        sharpe = qs.stats.sharpe(returns)
        max_dd = qs.stats.max_drawdown(returns)
        
        individual_performance.append({
            'Symbol': symbol,
            'Total Return': total_return,
            'Annual Return': annual_return,
            'Volatility': volatility,
            'Sharpe Ratio': sharpe,
            'Max Drawdown': max_dd,
            'Latest Price': price_data[symbol].iloc[-1]
        })
    
    performance_df = pd.DataFrame(individual_performance)
    performance_df = performance_df.sort_values('Total Return', ascending=False)
    
    print(performance_df.to_string(index=False, 
                                  float_format=lambda x: f'{x:.2%}' if abs(x) < 10 else f'{x:.2f}'))
    
    return {
        'portfolio': {
            'total_return': portfolio_total_return,
            'annual_return': portfolio_annual,
            'volatility': portfolio_volatility,
            'sharpe': portfolio_sharpe,
            'max_drawdown': portfolio_max_dd
        },
        'cmc100': cmc100_metrics,
        'individual': performance_df,
        'analysis_period': f"{portfolio_returns.index[0].strftime('%Y-%m-%d')} to {portfolio_returns.index[-1].strftime('%Y-%m-%d')}"
    }

def calculate_alpha(portfolio_returns, benchmark_returns):
    """Calculate alpha"""
    portfolio_annual = qs.stats.cagr(portfolio_returns)
    benchmark_annual = qs.stats.cagr(benchmark_returns)
    return portfolio_annual - benchmark_annual

def calculate_beta(portfolio_returns, benchmark_returns):
    """Calculate beta"""
    covariance = np.cov(portfolio_returns, benchmark_returns)[0][1]
    benchmark_variance = np.var(benchmark_returns)
    return covariance / benchmark_variance if benchmark_variance != 0 else 0

def calculate_information_ratio(portfolio_returns, benchmark_returns):
    """Calculate information ratio"""
    excess_returns = portfolio_returns - benchmark_returns
    tracking_error = excess_returns.std() * np.sqrt(252)
    excess_annual = excess_returns.mean() * 252
    return excess_annual / tracking_error if tracking_error != 0 else 0

def create_comprehensive_visualizations(portfolio_returns, cmc100_returns, individual_returns, performance_metrics):
    """Create comprehensive visualizations"""
    
    print("\n📊 Creating comprehensive visualizations...")
    
    # Create figure with subplots
    fig = plt.figure(figsize=(20, 16))
    
    # 1. Cumulative Returns Comparison
    ax1 = plt.subplot(3, 3, 1)
    portfolio_cumulative = (1 + portfolio_returns).cumprod()
    portfolio_cumulative.plot(ax=ax1, linewidth=3, label='Equal Weight Portfolio', color='black')
    
    # Individual assets (top 4 performers)
    top_performers = performance_metrics['individual'].head(4)['Symbol'].tolist()
    for symbol in top_performers:
        individual_cumulative = (1 + individual_returns[symbol]).cumprod()
        individual_cumulative.plot(ax=ax1, alpha=0.6, label=symbol)
    
    # CMC100 if available
    if cmc100_returns is not None and len(cmc100_returns) > 0:
        # Align to portfolio timeline for visualization
        common_dates = portfolio_returns.index.intersection(cmc100_returns.index)
        if len(common_dates) > 5:
            cmc100_cumulative = (1 + cmc100_returns.loc[common_dates]).cumprod()
            cmc100_cumulative.plot(ax=ax1, linewidth=2, label='CMC100 Benchmark', 
                                 color='red', linestyle='--', alpha=0.8)
    
    ax1.set_title('Cumulative Returns: Portfolio vs Top Assets & CMC100', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Cumulative Return')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # 2. Risk-Return Scatter Plot
    ax2 = plt.subplot(3, 3, 2)
    
    # Plot individual assets
    for _, row in performance_metrics['individual'].iterrows():
        ax2.scatter(row['Volatility'], row['Annual Return'], 
                   s=100, alpha=0.7, label=row['Symbol'])
    
    # Plot portfolio
    ax2.scatter(performance_metrics['portfolio']['volatility'], 
               performance_metrics['portfolio']['annual_return'], 
               s=300, color='black', marker='*', label='Portfolio', 
               edgecolor='white', linewidth=2, zorder=5)
    
    # Plot CMC100 if available
    if performance_metrics['cmc100'] is not None:
        ax2.scatter(performance_metrics['cmc100']['volatility'], 
                   performance_metrics['cmc100']['annual_return'], 
                   s=200, color='red', marker='s', label='CMC100', alpha=0.8)
    
    ax2.set_xlabel('Annualized Volatility')
    ax2.set_ylabel('Annualized Return')
    ax2.set_title('Risk-Return Profile', fontsize=14, fontweight='bold')
    ax2.legend(loc='upper left', fontsize=8)
    ax2.grid(True, alpha=0.3)
    
    # 3. Portfolio Drawdowns
    ax3 = plt.subplot(3, 3, 3)
    drawdowns = qs.stats.to_drawdown_series(portfolio_returns)
    drawdowns.plot(ax=ax3, color='red', alpha=0.8)
    ax3.fill_between(drawdowns.index, drawdowns, 0, alpha=0.3, color='red')
    ax3.set_title('Portfolio Drawdowns', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Drawdown')
    ax3.grid(True, alpha=0.3)
    
    # 4. Monthly Returns Heatmap
    ax4 = plt.subplot(3, 3, 4)
    try:
        monthly_returns = portfolio_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_returns_pct = monthly_returns * 100  # Convert to percentage
        
        # Create year-month matrix
        monthly_table = monthly_returns.groupby([monthly_returns.index.year, monthly_returns.index.month]).first().unstack()
        
        # Only show heatmap if we have enough data
        if len(monthly_table) > 0:
            sns.heatmap(monthly_table, annot=True, fmt='.1f', cmap='RdYlGn', center=0, ax=ax4,
                       cbar_kws={'label': 'Monthly Return (%)'})
            ax4.set_title('Monthly Returns Heatmap (%)', fontsize=14, fontweight='bold')
            ax4.set_xlabel('Month')
            ax4.set_ylabel('Year')
        else:
            ax4.text(0.5, 0.5, 'Monthly Returns Heatmap\\n(Insufficient data)', 
                    ha='center', va='center', transform=ax4.transAxes)
    except:
        ax4.text(0.5, 0.5, 'Monthly Returns Heatmap\\n(Error creating heatmap)', 
                ha='center', va='center', transform=ax4.transAxes)
    
    ax4.set_title('Monthly Returns Heatmap', fontsize=14, fontweight='bold')
    
    # 5. Rolling Sharpe Ratio
    ax5 = plt.subplot(3, 3, 5)
    rolling_sharpe = portfolio_returns.rolling(30).mean() / portfolio_returns.rolling(30).std() * np.sqrt(252)
    rolling_sharpe.plot(ax=ax5, color='blue', alpha=0.8)
    ax5.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax5.axhline(y=1, color='green', linestyle='--', alpha=0.5, label='Good Sharpe (1.0)')
    ax5.set_title('30-Day Rolling Sharpe Ratio', fontsize=14, fontweight='bold')
    ax5.set_ylabel('Sharpe Ratio')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # 6. Asset Performance Bar Chart
    ax6 = plt.subplot(3, 3, 6)
    top_assets = performance_metrics['individual'].head(8)
    colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_assets)))
    bars = ax6.bar(top_assets['Symbol'], top_assets['Total Return'], color=colors, alpha=0.8)
    ax6.set_title('Individual Asset Total Returns', fontsize=14, fontweight='bold')
    ax6.set_ylabel('Total Return')
    ax6.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, top_assets['Total Return']):
        height = bar.get_height()
        ax6.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontsize=9)
    
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. Return Distribution
    ax7 = plt.subplot(3, 3, 7)
    portfolio_returns.hist(bins=40, ax=ax7, alpha=0.7, edgecolor='black', color='skyblue')
    ax7.axvline(portfolio_returns.mean(), color='red', linestyle='--', 
               label=f'Mean: {portfolio_returns.mean():.2%}')
    ax7.axvline(portfolio_returns.median(), color='green', linestyle='--', 
               label=f'Median: {portfolio_returns.median():.2%}')
    ax7.set_title('Portfolio Daily Returns Distribution', fontsize=14, fontweight='bold')
    ax7.set_xlabel('Daily Return')
    ax7.set_ylabel('Frequency')
    ax7.legend()
    ax7.grid(True, alpha=0.3)
    
    # 8. Correlation Heatmap
    ax8 = plt.subplot(3, 3, 8)
    correlation_matrix = individual_returns.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0, 
                square=True, ax=ax8, fmt='.2f', cbar_kws={'shrink': 0.8})
    ax8.set_title('Asset Correlation Matrix', fontsize=14, fontweight='bold')
    
    # 9. Key Metrics Summary
    ax9 = plt.subplot(3, 3, 9)
    
    # Create summary text
    summary_text = []
    summary_text.append("📊 PORTFOLIO SUMMARY")
    summary_text.append("=" * 25)
    summary_text.append(f"Analysis Period: {performance_metrics['analysis_period']}")
    summary_text.append("")
    summary_text.append(f"Total Return:    {performance_metrics['portfolio']['total_return']:.1%}")
    summary_text.append(f"Annual Return:   {performance_metrics['portfolio']['annual_return']:.1%}")
    summary_text.append(f"Sharpe Ratio:    {performance_metrics['portfolio']['sharpe']:.2f}")
    summary_text.append(f"Max Drawdown:    {performance_metrics['portfolio']['max_drawdown']:.1%}")
    summary_text.append("")
    
    if performance_metrics['cmc100'] is not None:
        cmc100_outperf = performance_metrics['portfolio']['annual_return'] - performance_metrics['cmc100']['annual_return']
        summary_text.append("🎯 vs CMC100:")
        summary_text.append(f"Outperformance:  {cmc100_outperf:.1%}")
        if cmc100_outperf > 0:
            summary_text.append("Status: ✓ OUTPERFORMING")
        else:
            summary_text.append("Status: ✗ UNDERPERFORMING")
    else:
        summary_text.append("🎯 CMC100 comparison:")
        summary_text.append("No benchmark data available")
    
    ax9.text(0.05, 0.95, '\\n'.join(summary_text), transform=ax9.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0", alpha=0.8))
    ax9.set_title('Performance Summary', fontsize=14, fontweight='bold')
    ax9.axis('off')
    
    plt.tight_layout(pad=3.0)
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/cmc100_comprehensive_analysis.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Comprehensive visualization saved: cmc100_comprehensive_analysis.png")

def save_comprehensive_results(performance_metrics):
    """Save all analysis results to CSV files"""
    
    print("\n💾 Saving comprehensive analysis results...")
    
    # 1. Portfolio vs CMC100 summary
    summary_data = {
        'Metric': [
            'Total Return', 'Annualized Return', 'Volatility', 
            'Sharpe Ratio', 'Maximum Drawdown'
        ],
        'Portfolio': [
            f"{performance_metrics['portfolio']['total_return']:.2%}",
            f"{performance_metrics['portfolio']['annual_return']:.2%}",
            f"{performance_metrics['portfolio']['volatility']:.2%}",
            f"{performance_metrics['portfolio']['sharpe']:.2f}",
            f"{performance_metrics['portfolio']['max_drawdown']:.2%}"
        ]
    }
    
    if performance_metrics['cmc100'] is not None:
        summary_data['CMC100'] = [
            f"{performance_metrics['cmc100']['total_return']:.2%}",
            f"{performance_metrics['cmc100']['annual_return']:.2%}",
            f"{performance_metrics['cmc100']['volatility']:.2%}",
            f"{performance_metrics['cmc100']['sharpe']:.2f}",
            f"{performance_metrics['cmc100']['max_drawdown']:.2%}"
        ]
        
        # Calculate differences
        summary_data['Difference'] = [
            f"{performance_metrics['portfolio']['total_return'] - performance_metrics['cmc100']['total_return']:.2%}",
            f"{performance_metrics['portfolio']['annual_return'] - performance_metrics['cmc100']['annual_return']:.2%}",
            f"{performance_metrics['portfolio']['volatility'] - performance_metrics['cmc100']['volatility']:.2%}",
            f"{performance_metrics['portfolio']['sharpe'] - performance_metrics['cmc100']['sharpe']:.2f}",
            f"{performance_metrics['portfolio']['max_drawdown'] - performance_metrics['cmc100']['max_drawdown']:.2%}"
        ]
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc100_performance_summary.csv', index=False)
    
    # 2. Individual asset performance (already in DataFrame format)
    performance_metrics['individual'].to_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc100_individual_assets.csv', index=False)
    
    print("✓ Saved files:")
    print("  - cmc100_performance_summary.csv (Portfolio vs CMC100 comparison)")
    print("  - cmc100_individual_assets.csv (Individual asset performance)")

def generate_cmc100_html_report(portfolio_returns, cmc100_returns):
    """Generate comprehensive HTML report using CMC100 as benchmark"""
    
    print("\n📄 Generating comprehensive HTML report...")
    
    if cmc100_returns is not None and len(cmc100_returns) > 5:
        # Align data to common period
        common_dates = portfolio_returns.index.intersection(cmc100_returns.index)
        
        if len(common_dates) > 10:
            portfolio_aligned = portfolio_returns.loc[common_dates]
            cmc100_aligned = cmc100_returns.loc[common_dates]
            
            # Generate report with CMC100 benchmark
            qs.reports.html(portfolio_aligned, 
                           benchmark=cmc100_aligned,
                           output='/Users/mfy/crypto-portfolio-analysis/data/cmc100_benchmark_report.html',
                           title='Crypto Portfolio Analysis vs CMC100 Benchmark')
            
            print("✓ HTML report with CMC100 benchmark: cmc100_benchmark_report.html")
        else:
            print("⚠️  Insufficient overlapping data for benchmark HTML report")
    else:
        # Generate standalone portfolio report
        qs.reports.html(portfolio_returns,
                       output='/Users/mfy/crypto-portfolio-analysis/data/cmc100_portfolio_standalone.html',
                       title='Crypto Portfolio Analysis (Standalone)')
        
        print("✓ Standalone HTML report: cmc100_portfolio_standalone.html")

def main():
    """Main analysis function focusing on CMC100 benchmark"""
    
    print("🚀 STARTING CMC100 BENCHMARK ANALYSIS")
    print("="*80)
    
    # Load data
    portfolio_data, cmc100_data = load_data()
    if portfolio_data is None:
        return
    
    # Create returns
    portfolio_returns, individual_returns = create_portfolio_returns(portfolio_data)
    cmc100_returns = create_cmc100_returns(cmc100_data)
    
    # Comprehensive performance analysis
    performance_metrics = comprehensive_performance_analysis(
        portfolio_returns, cmc100_returns, individual_returns, portfolio_data
    )
    
    # Create visualizations
    create_comprehensive_visualizations(
        portfolio_returns, cmc100_returns, individual_returns, performance_metrics
    )
    
    # Save results
    save_comprehensive_results(performance_metrics)
    
    # Generate HTML report
    generate_cmc100_html_report(portfolio_returns, cmc100_returns)
    
    print("\n" + "="*80)
    print("🎉 CMC100 BENCHMARK ANALYSIS COMPLETE")
    print("="*80)
    print("📋 Generated Files:")
    print("  📊 cmc100_comprehensive_analysis.png (Enhanced visualizations)")
    print("  📄 cmc100_benchmark_report.html (Interactive HTML report)")  
    print("  📈 cmc100_performance_summary.csv (Performance comparison)")
    print("  🎯 cmc100_individual_assets.csv (Individual asset analysis)")
    
    # Final summary
    print("\n🏆 FINAL RESULTS SUMMARY:")
    print(f"Portfolio Total Return: {performance_metrics['portfolio']['total_return']:.1%}")
    print(f"Portfolio Sharpe Ratio: {performance_metrics['portfolio']['sharpe']:.2f}")
    
    if performance_metrics['cmc100'] is not None:
        outperformance = performance_metrics['portfolio']['annual_return'] - performance_metrics['cmc100']['annual_return']
        print(f"Outperformance vs CMC100: {outperformance:.1%}")
        print("✓ Analysis includes CMC100 benchmark comparison" if outperformance > 0 else "⚠️  Portfolio underperformed CMC100")
    else:
        print("ℹ️  CMC100 benchmark data limited - analysis focused on portfolio performance")

if __name__ == "__main__":
    main()