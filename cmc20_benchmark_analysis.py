#!/usr/bin/env python3
"""
CMC20 Benchmark Analysis
Comprehensive analysis using CMC20 as the primary benchmark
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
    """Load portfolio and CMC20 benchmark data"""
    portfolio_data = None
    cmc20_data = None
    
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
        cmc20_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc20_historical.csv')
        cmc20_data['date'] = pd.to_datetime(cmc20_data['date'])
        cmc20_data.set_index('date', inplace=True)
        print(f"✓ Loaded CMC20 benchmark data: {len(cmc20_data)} data points")
        print(f"  CMC20 date range: {cmc20_data.index[0]} to {cmc20_data.index[-1]}")
    except FileNotFoundError:
        print("✗ Warning: CMC20 benchmark data not found")
        
    return portfolio_data, cmc20_data

def create_portfolio_returns(price_data):
    """Create equal-weight portfolio returns"""
    returns = price_data.pct_change().dropna()
    weights = np.array([0.125] * len(returns.columns))
    portfolio_returns = returns.dot(weights)
    
    print(f"✓ Created equal-weight portfolio with {len(returns.columns)} assets")
    return portfolio_returns, returns

def create_cmc20_returns(cmc20_data):
    """Create CMC20 benchmark returns"""
    if cmc20_data is None:
        return None
    
    returns = cmc20_data['index_value'].pct_change().dropna()
    print(f"✓ Created CMC20 benchmark returns: {len(returns)} observations")
    return returns

def comprehensive_performance_analysis(portfolio_returns, cmc20_returns, individual_returns, price_data):
    """
    Comprehensive performance analysis with CMC20 as primary benchmark
    """
    print("\n" + "="*80)
    print("📊 COMPREHENSIVE PORTFOLIO ANALYSIS vs CMC20 BENCHMARK")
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
    
    # CMC20 Benchmark Analysis (if available)
    cmc20_metrics = None
    if cmc20_returns is not None and len(cmc20_returns) > 0:
        print("\n📈 CMC20 BENCHMARK PERFORMANCE:")
        print("-" * 50)
        
        try:
            cmc20_cumulative = (1 + cmc20_returns).cumprod()
            cmc20_total_return = cmc20_cumulative.iloc[-1] - 1
            cmc20_annual = qs.stats.cagr(cmc20_returns)
            cmc20_volatility = qs.stats.volatility(cmc20_returns)
            cmc20_sharpe = qs.stats.sharpe(cmc20_returns)
            cmc20_sortino = qs.stats.sortino(cmc20_returns)
            cmc20_max_dd = qs.stats.max_drawdown(cmc20_returns)
            cmc20_calmar = qs.stats.calmar(cmc20_returns)
            cmc20_win_rate = qs.stats.win_rate(cmc20_returns)
            
            print(f"Total Return:           {cmc20_total_return:.2%}")
            print(f"Annualized Return:      {cmc20_annual:.2%}")
            print(f"Volatility (Ann.):      {cmc20_volatility:.2%}")
            print(f"Sharpe Ratio:           {cmc20_sharpe:.2f}")
            print(f"Sortino Ratio:          {cmc20_sortino:.2f}")
            print(f"Maximum Drawdown:       {cmc20_max_dd:.2%}")
            print(f"Calmar Ratio:           {cmc20_calmar:.2f}")
            print(f"Win Rate:               {cmc20_win_rate:.2%}")
            
            cmc20_metrics = {
                'total_return': cmc20_total_return,
                'annual_return': cmc20_annual,
                'volatility': cmc20_volatility,
                'sharpe': cmc20_sharpe,
                'max_drawdown': cmc20_max_dd
            }
            
            # Check if we can do meaningful comparison
            if len(cmc20_returns) >= 4:
                print("\n🎯 RELATIVE PERFORMANCE vs CMC20:")
                print("-" * 50)
                print(f"Portfolio Annualized Return: {portfolio_annual:.2%}")
                print(f"CMC20 Annualized Return:     {cmc20_annual:.2%}")
                
                outperformance = portfolio_annual - cmc20_annual
                print(f"Outperformance:              {outperformance:.2%}")
                
                if outperformance > 0:
                    print("✓ Portfolio OUTPERFORMED CMC20 benchmark")
                else:
                    print("✗ Portfolio UNDERPERFORMED CMC20 benchmark")
                    
                # Risk-adjusted comparison
                print(f"\nRisk-Adjusted Metrics:")
                print(f"Portfolio Sharpe:            {portfolio_sharpe:.2f}")
                print(f"CMC20 Sharpe:                {cmc20_sharpe:.2f}")
                
                if portfolio_sharpe > cmc20_sharpe:
                    print("✓ Portfolio has BETTER risk-adjusted returns")
                else:
                    print("✗ Portfolio has WORSE risk-adjusted returns")
            else:
                print("\n⚠️  Limited CMC20 data - detailed comparison not available")
                
        except Exception as e:
            print(f"⚠️  Error calculating CMC20 metrics: {e}")
            cmc20_metrics = None
    else:
        print("\n⚠️  CMC20 benchmark data not available for comparison")
    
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
        'cmc20': cmc20_metrics,
        'individual': performance_df,
        'analysis_period': f"{portfolio_returns.index[0].strftime('%Y-%m-%d')} to {portfolio_returns.index[-1].strftime('%Y-%m-%d')}"
    }

def create_comprehensive_visualizations(portfolio_returns, cmc20_returns, individual_returns, performance_metrics):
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
    colors = ['red', 'blue', 'green', 'orange']
    for i, symbol in enumerate(top_performers):
        individual_cumulative = (1 + individual_returns[symbol]).cumprod()
        individual_cumulative.plot(ax=ax1, alpha=0.7, label=symbol, color=colors[i % len(colors)])
    
    ax1.set_title('Cumulative Returns: Portfolio vs Top Assets', fontsize=14, fontweight='bold')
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
    
    # Plot CMC20 if available
    if performance_metrics['cmc20'] is not None:
        ax2.scatter(performance_metrics['cmc20']['volatility'], 
                   performance_metrics['cmc20']['annual_return'], 
                   s=200, color='red', marker='s', label='CMC20', alpha=0.8)
    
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
    
    # 4. Asset Performance Bar Chart
    ax4 = plt.subplot(3, 3, 4)
    top_assets = performance_metrics['individual'].head(8)
    colors_bar = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(top_assets)))
    bars = ax4.bar(top_assets['Symbol'], top_assets['Total Return'], color=colors_bar, alpha=0.8)
    ax4.set_title('Individual Asset Total Returns', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Total Return')
    ax4.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, top_assets['Total Return']):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontsize=9)
    
    ax4.grid(True, alpha=0.3, axis='y')
    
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
    
    # 6. Return Distribution
    ax6 = plt.subplot(3, 3, 6)
    portfolio_returns.hist(bins=40, ax=ax6, alpha=0.7, edgecolor='black', color='skyblue')
    ax6.axvline(portfolio_returns.mean(), color='red', linestyle='--', 
               label=f'Mean: {portfolio_returns.mean():.2%}')
    ax6.axvline(portfolio_returns.median(), color='green', linestyle='--', 
               label=f'Median: {portfolio_returns.median():.2%}')
    ax6.set_title('Portfolio Daily Returns Distribution', fontsize=14, fontweight='bold')
    ax6.set_xlabel('Daily Return')
    ax6.set_ylabel('Frequency')
    ax6.legend()
    ax6.grid(True, alpha=0.3)
    
    # 7. Correlation Heatmap
    ax7 = plt.subplot(3, 3, 7)
    correlation_matrix = individual_returns.corr()
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool), k=1)
    sns.heatmap(correlation_matrix, mask=mask, annot=True, cmap='coolwarm', center=0, 
                square=True, ax=ax7, fmt='.2f', cbar_kws={'shrink': 0.8})
    ax7.set_title('Asset Correlation Matrix', fontsize=14, fontweight='bold')
    
    # 8. Monthly Returns (if available)
    ax8 = plt.subplot(3, 3, 8)
    try:
        monthly_returns = portfolio_returns.resample('M').apply(lambda x: (1 + x).prod() - 1)
        monthly_returns.plot(kind='bar', ax=ax8, color='steelblue', alpha=0.8)
        ax8.set_title('Monthly Portfolio Returns', fontsize=14, fontweight='bold')
        ax8.set_ylabel('Monthly Return')
        ax8.tick_params(axis='x', rotation=45)
        ax8.grid(True, alpha=0.3, axis='y')
    except:
        ax8.text(0.5, 0.5, 'Monthly Returns\\n(Insufficient data)', 
                ha='center', va='center', transform=ax8.transAxes)
        ax8.set_title('Monthly Returns', fontsize=14, fontweight='bold')
    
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
    
    if performance_metrics['cmc20'] is not None:
        cmc20_outperf = performance_metrics['portfolio']['annual_return'] - performance_metrics['cmc20']['annual_return']
        summary_text.append("🎯 vs CMC20:")
        summary_text.append(f"Outperformance:  {cmc20_outperf:.1%}")
        if cmc20_outperf > 0:
            summary_text.append("Status: ✓ OUTPERFORMING")
        else:
            summary_text.append("Status: ✗ UNDERPERFORMING")
    else:
        summary_text.append("🎯 CMC20 comparison:")
        summary_text.append("Limited benchmark data")
    
    ax9.text(0.05, 0.95, '\\n'.join(summary_text), transform=ax9.transAxes,
             fontsize=10, verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.5", facecolor="#f0f0f0", alpha=0.8))
    ax9.set_title('Performance Summary', fontsize=14, fontweight='bold')
    ax9.axis('off')
    
    plt.tight_layout(pad=3.0)
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/cmc20_comprehensive_analysis.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Comprehensive visualization saved: cmc20_comprehensive_analysis.png")

def save_comprehensive_results(performance_metrics):
    """Save all analysis results to CSV files"""
    
    print("\n💾 Saving comprehensive analysis results...")
    
    # 1. Portfolio vs CMC20 summary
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
    
    if performance_metrics['cmc20'] is not None:
        summary_data['CMC20'] = [
            f"{performance_metrics['cmc20']['total_return']:.2%}",
            f"{performance_metrics['cmc20']['annual_return']:.2%}",
            f"{performance_metrics['cmc20']['volatility']:.2%}",
            f"{performance_metrics['cmc20']['sharpe']:.2f}",
            f"{performance_metrics['cmc20']['max_drawdown']:.2%}"
        ]
        
        # Calculate differences
        summary_data['Difference'] = [
            f"{performance_metrics['portfolio']['total_return'] - performance_metrics['cmc20']['total_return']:.2%}",
            f"{performance_metrics['portfolio']['annual_return'] - performance_metrics['cmc20']['annual_return']:.2%}",
            f"{performance_metrics['portfolio']['volatility'] - performance_metrics['cmc20']['volatility']:.2%}",
            f"{performance_metrics['portfolio']['sharpe'] - performance_metrics['cmc20']['sharpe']:.2f}",
            f"{performance_metrics['portfolio']['max_drawdown'] - performance_metrics['cmc20']['max_drawdown']:.2%}"
        ]
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc20_performance_summary.csv', index=False)
    
    # 2. Individual asset performance (already in DataFrame format)
    performance_metrics['individual'].to_csv('/Users/mfy/crypto-portfolio-analysis/data/cmc20_individual_assets.csv', index=False)
    
    print("✓ Saved files:")
    print("  - cmc20_performance_summary.csv (Portfolio vs CMC20 comparison)")
    print("  - cmc20_individual_assets.csv (Individual asset performance)")

def generate_cmc20_html_report(portfolio_returns):
    """Generate comprehensive HTML report for CMC20 analysis"""
    
    print("\n📄 Generating comprehensive HTML report...")
    
    # Generate standalone portfolio report focused on CMC20 analysis
    qs.reports.html(portfolio_returns,
                   output='/Users/mfy/crypto-portfolio-analysis/data/cmc20_portfolio_report.html',
                   title='Crypto Portfolio Analysis - CMC20 Benchmark Context')
    
    print("✓ HTML report generated: cmc20_portfolio_report.html")

def main():
    """Main analysis function focusing on CMC20 benchmark"""
    
    print("🚀 STARTING CMC20 BENCHMARK ANALYSIS")
    print("="*80)
    
    # Load data
    portfolio_data, cmc20_data = load_data()
    if portfolio_data is None:
        return
    
    # Create returns
    portfolio_returns, individual_returns = create_portfolio_returns(portfolio_data)
    cmc20_returns = create_cmc20_returns(cmc20_data)
    
    # Comprehensive performance analysis
    performance_metrics = comprehensive_performance_analysis(
        portfolio_returns, cmc20_returns, individual_returns, portfolio_data
    )
    
    # Create visualizations
    create_comprehensive_visualizations(
        portfolio_returns, cmc20_returns, individual_returns, performance_metrics
    )
    
    # Save results
    save_comprehensive_results(performance_metrics)
    
    # Generate HTML report
    generate_cmc20_html_report(portfolio_returns)
    
    print("\n" + "="*80)
    print("🎉 CMC20 BENCHMARK ANALYSIS COMPLETE")
    print("="*80)
    print("📋 Generated Files:")
    print("  📊 cmc20_comprehensive_analysis.png (Enhanced visualizations)")
    print("  📄 cmc20_portfolio_report.html (Interactive HTML report)")  
    print("  📈 cmc20_performance_summary.csv (Performance comparison)")
    print("  🎯 cmc20_individual_assets.csv (Individual asset analysis)")
    
    # Final summary
    print("\n🏆 FINAL RESULTS SUMMARY:")
    print(f"Portfolio Total Return: {performance_metrics['portfolio']['total_return']:.1%}")
    print(f"Portfolio Sharpe Ratio: {performance_metrics['portfolio']['sharpe']:.2f}")
    
    if performance_metrics['cmc20'] is not None:
        outperformance = performance_metrics['portfolio']['annual_return'] - performance_metrics['cmc20']['annual_return']
        print(f"Outperformance vs CMC20: {outperformance:.1%}")
        status = "Analysis includes CMC20 benchmark comparison" if len(cmc20_returns) >= 4 else "Limited CMC20 benchmark data available"
        print(f"ℹ️  {status}")
    else:
        print("ℹ️  CMC20 benchmark data not available - analysis focused on portfolio performance")

if __name__ == "__main__":
    main()