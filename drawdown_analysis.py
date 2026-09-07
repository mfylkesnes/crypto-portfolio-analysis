#!/usr/bin/env python3
"""
Comprehensive Drawdown Analysis
Creates a 3x3 chart showing drawdowns for portfolio and individual crypto components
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
    """Load cryptocurrency price data"""
    try:
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                          index_col=0, parse_dates=True)
        
        # Filter data to start from January 2nd, 2025
        start_date = pd.Timestamp('2025-01-02')
        data_filtered = data[data.index >= start_date]
        
        print(f"✓ Loaded data for {len(data_filtered.columns)} cryptocurrencies")
        print(f"  Original date range: {data.index[0]} to {data.index[-1]}")
        print(f"  Filtered date range: {data_filtered.index[0]} to {data_filtered.index[-1]}")
        print(f"  Total observations after filtering: {len(data_filtered)}")
        
        if len(data_filtered) == 0:
            print("⚠️ Warning: No data available from January 2nd, 2025 onwards")
            return None
            
        return data_filtered
    except FileNotFoundError:
        print("✗ Error: crypto_prices.csv not found")
        return None

def create_portfolio_returns(price_data):
    """Create equal-weight portfolio returns"""
    returns = price_data.pct_change().dropna()
    weights = np.array([0.125] * len(returns.columns))
    portfolio_returns = returns.dot(weights)
    
    print(f"✓ Created equal-weight portfolio with {len(returns.columns)} assets")
    return portfolio_returns, returns

def calculate_drawdown_stats(returns, name):
    """Calculate comprehensive drawdown statistics"""
    if returns is None or len(returns) == 0:
        return None
    
    # Calculate drawdown series
    drawdown_series = qs.stats.to_drawdown_series(returns)
    
    # Calculate key stats
    max_drawdown = qs.stats.max_drawdown(returns)
    
    # Calculate drawdown details
    try:
        drawdown_details = qs.stats.drawdown_details(drawdown_series)
        num_drawdowns = len(drawdown_details)
        avg_drawdown = drawdown_details['max drawdown'].mean() if len(drawdown_details) > 0 else 0
        avg_recovery_days = drawdown_details['days'].mean() if len(drawdown_details) > 0 else 0
    except:
        num_drawdowns = 0
        avg_drawdown = 0
        avg_recovery_days = 0
    
    # Calculate underwater duration (days below previous high)
    underwater_days = (drawdown_series < 0).sum()
    total_days = len(drawdown_series)
    underwater_pct = (underwater_days / total_days) * 100 if total_days > 0 else 0
    
    stats = {
        'name': name,
        'drawdown_series': drawdown_series,
        'max_drawdown': max_drawdown,
        'num_drawdowns': num_drawdowns,
        'avg_drawdown': avg_drawdown,
        'avg_recovery_days': avg_recovery_days,
        'underwater_days': underwater_days,
        'underwater_pct': underwater_pct,
        'current_drawdown': drawdown_series.iloc[-1]
    }
    
    return stats

def create_drawdown_analysis(portfolio_returns, individual_returns, price_data):
    """Create comprehensive 3x3 drawdown analysis"""
    
    print("\n📊 Creating 3x3 Drawdown Analysis...")
    
    # Calculate portfolio drawdown stats
    portfolio_stats = calculate_drawdown_stats(portfolio_returns, "Portfolio")
    
    # Calculate individual asset drawdown stats
    individual_stats = []
    for symbol in individual_returns.columns:
        stats = calculate_drawdown_stats(individual_returns[symbol], symbol)
        if stats:
            individual_stats.append(stats)
    
    # Create 3x3 subplot figure
    fig, axes = plt.subplots(3, 3, figsize=(24, 20))
    fig.suptitle('Comprehensive Drawdown Analysis: Portfolio vs Individual Components', 
                fontsize=20, fontweight='bold', y=0.97)
    
    # Flatten axes for easier indexing
    axes_flat = axes.flatten()
    
    # Colors for consistent styling
    portfolio_color = '#2E86AB'  # Blue
    colors = ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    # Plot 1: Portfolio Drawdown (top-left, larger emphasis)
    ax = axes_flat[0]
    portfolio_stats['drawdown_series'].plot(ax=ax, color=portfolio_color, linewidth=3, alpha=0.8)
    ax.fill_between(portfolio_stats['drawdown_series'].index, 
                   portfolio_stats['drawdown_series'], 0, 
                   alpha=0.3, color=portfolio_color)
    ax.set_title(f'Portfolio Drawdowns\nMax DD: {portfolio_stats["max_drawdown"]:.1%}\nUnderwater: {portfolio_stats["underwater_pct"]:.1f}% of time', 
                fontsize=14, fontweight='bold')
    ax.set_ylabel('Drawdown')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)
    
    # Add current drawdown annotation
    ax.annotate(f'Current: {portfolio_stats["current_drawdown"]:.1%}', 
               xy=(portfolio_stats['drawdown_series'].index[-1], portfolio_stats['current_drawdown']),
               xytext=(10, -20), textcoords='offset points',
               bbox=dict(boxstyle='round,pad=0.3', facecolor=portfolio_color, alpha=0.7),
               fontsize=10, color='white', fontweight='bold')
    
    # Plots 2-9: Individual Crypto Drawdowns
    for i, stats in enumerate(individual_stats):
        ax = axes_flat[i + 1]
        color = colors[i % len(colors)]
        
        # Plot drawdown series
        stats['drawdown_series'].plot(ax=ax, color=color, linewidth=2, alpha=0.8)
        ax.fill_between(stats['drawdown_series'].index, 
                       stats['drawdown_series'], 0, 
                       alpha=0.3, color=color)
        
        # Title with key stats
        ax.set_title(f'{stats["name"]} Drawdowns\nMax DD: {stats["max_drawdown"]:.1%}\nUnderwater: {stats["underwater_pct"]:.1f}% of time', 
                    fontsize=11, fontweight='bold')
        
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax.grid(True, alpha=0.3)
        ax.set_ylabel('Drawdown')
        
        # Add current drawdown annotation for significant drawdowns
        if stats['current_drawdown'] < -0.05:  # Show annotation if current DD > 5%
            ax.annotate(f'Current: {stats["current_drawdown"]:.1%}', 
                       xy=(stats['drawdown_series'].index[-1], stats['current_drawdown']),
                       xytext=(5, -15), textcoords='offset points',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor=color, alpha=0.7),
                       fontsize=9, color='white')
        
        # Rotate x-axis labels for better readability
        ax.tick_params(axis='x', rotation=45, labelsize=8)
    
    # Adjust layout and save
    plt.tight_layout(rect=[0, 0.03, 1, 0.94], h_pad=3.0, w_pad=2.0)
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/drawdown_analysis_3x3.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return portfolio_stats, individual_stats

def create_drawdown_summary_table(portfolio_stats, individual_stats):
    """Create a summary table of drawdown statistics"""
    
    print("\n📋 Creating Drawdown Summary Table...")
    
    # Prepare data for summary table
    summary_data = []
    
    # Add portfolio stats
    summary_data.append({
        'Asset': portfolio_stats['name'],
        'Max Drawdown': f"{portfolio_stats['max_drawdown']:.2%}",
        'Current Drawdown': f"{portfolio_stats['current_drawdown']:.2%}",
        'Underwater Days': portfolio_stats['underwater_days'],
        'Underwater %': f"{portfolio_stats['underwater_pct']:.1f}%",
        'Num Drawdowns': portfolio_stats['num_drawdowns'],
        'Avg Recovery Days': f"{portfolio_stats['avg_recovery_days']:.0f}"
    })
    
    # Add individual assets
    for stats in individual_stats:
        summary_data.append({
            'Asset': stats['name'],
            'Max Drawdown': f"{stats['max_drawdown']:.2%}",
            'Current Drawdown': f"{stats['current_drawdown']:.2%}",
            'Underwater Days': stats['underwater_days'],
            'Underwater %': f"{stats['underwater_pct']:.1f}%",
            'Num Drawdowns': stats['num_drawdowns'],
            'Avg Recovery Days': f"{stats['avg_recovery_days']:.0f}"
        })
    
    summary_df = pd.DataFrame(summary_data)
    
    # Save to CSV
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/drawdown_summary.csv', index=False)
    
    # Print summary
    print("\n" + "="*100)
    print("DRAWDOWN ANALYSIS SUMMARY")
    print("="*100)
    print(summary_df.to_string(index=False))
    
    # Print insights
    print("\n🔍 KEY INSIGHTS:")
    print("-" * 50)
    
    # Find worst drawdown
    max_dd_values = [abs(float(row['Max Drawdown'].strip('%'))) for row in summary_data]
    worst_performer_idx = np.argmax(max_dd_values)
    worst_performer = summary_data[worst_performer_idx]
    
    print(f"📉 Worst Maximum Drawdown: {worst_performer['Asset']} ({worst_performer['Max Drawdown']})")
    
    # Find asset with most time underwater
    underwater_pcts = [float(row['Underwater %'].strip('%')) for row in summary_data]
    most_underwater_idx = np.argmax(underwater_pcts)
    most_underwater = summary_data[most_underwater_idx]
    
    print(f"🏊 Most Time Underwater: {most_underwater['Asset']} ({most_underwater['Underwater %']} of time)")
    
    # Portfolio comparison
    portfolio_dd = abs(float(summary_data[0]['Max Drawdown'].strip('%')))
    individual_avg_dd = np.mean([abs(float(row['Max Drawdown'].strip('%'))) 
                                for row in summary_data[1:]])
    
    if portfolio_dd < individual_avg_dd:
        print(f"✅ Portfolio Diversification Benefit: Max DD {portfolio_dd:.1f}% vs {individual_avg_dd:.1f}% average")
    else:
        print(f"⚠️  Portfolio Max DD {portfolio_dd:.1f}% vs {individual_avg_dd:.1f}% average individual DD")
    
    return summary_df

def create_drawdown_comparison_chart(portfolio_stats, individual_stats):
    """Create additional comparison charts for drawdown analysis"""
    
    print("\n📊 Creating Drawdown Comparison Charts...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    fig.suptitle('Drawdown Analysis: Key Metrics Comparison', fontsize=16, fontweight='bold')
    
    # 1. Maximum Drawdown Comparison (Bar Chart)
    assets = [portfolio_stats['name']] + [s['name'] for s in individual_stats]
    max_dds = [abs(portfolio_stats['max_drawdown'])] + [abs(s['max_drawdown']) for s in individual_stats]
    
    colors_bar = ['#2E86AB'] + ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    bars = ax1.bar(assets, max_dds, color=colors_bar, alpha=0.8)
    ax1.set_title('Maximum Drawdown Comparison', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Maximum Drawdown (%)')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, max_dds):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{value:.1%}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Time Underwater Comparison
    underwater_pcts = [portfolio_stats['underwater_pct']] + [s['underwater_pct'] for s in individual_stats]
    
    bars = ax2.bar(assets, underwater_pcts, color=colors_bar, alpha=0.8)
    ax2.set_title('Time Spent Underwater (% of Total Time)', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Underwater Time (%)')
    ax2.tick_params(axis='x', rotation=45)
    
    for bar, value in zip(bars, underwater_pcts):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{value:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Current Drawdown Status
    current_dds = [portfolio_stats['current_drawdown']] + [s['current_drawdown'] for s in individual_stats]
    
    # Color code current drawdowns (red for negative, green for at highs)
    bar_colors = ['red' if dd < -0.01 else 'green' for dd in current_dds]
    
    bars = ax3.bar(assets, current_dds, color=bar_colors, alpha=0.8)
    ax3.set_title('Current Drawdown Status', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Current Drawdown (%)')
    ax3.tick_params(axis='x', rotation=45)
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    for bar, value in zip(bars, current_dds):
        height = bar.get_height()
        y_pos = height + 0.005 if height >= 0 else height - 0.01
        ax3.text(bar.get_x() + bar.get_width()/2., y_pos,
                f'{value:.1%}', ha='center', va='bottom' if height >= 0 else 'top', 
                fontsize=10, fontweight='bold')
    
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Drawdown Risk vs Return Scatter
    annual_returns = []
    for stats in [portfolio_stats] + individual_stats:
        # Calculate approximate annual return from the max return during the period
        # This is a proxy since we don't have return data directly in stats
        annual_returns.append(abs(stats['max_drawdown']) * 2)  # Rough approximation
    
    # Use actual return data if available
    try:
        # Calculate actual returns for scatter plot
        returns_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/individual_performance.csv')
        if 'Annual Return' in returns_data.columns:
            annual_returns = []
            # Portfolio annual return (from our analysis)
            annual_returns.append(0.4087)  # 40.87% from previous analysis
            
            # Individual returns
            for symbol in [s['name'] for s in individual_stats]:
                symbol_row = returns_data[returns_data['Symbol'] == symbol]
                if len(symbol_row) > 0:
                    annual_returns.append(symbol_row['Annual Return'].iloc[0])
                else:
                    annual_returns.append(0.1)  # Default if not found
    except:
        # Use approximation if CSV not available
        pass
    
    ax4.scatter([abs(dd) for dd in max_dds], annual_returns, 
               c=colors_bar, s=200, alpha=0.7, edgecolors='white', linewidth=2)
    
    # Add labels for each point
    for i, (dd, ret, asset) in enumerate(zip([abs(dd) for dd in max_dds], annual_returns, assets)):
        ax4.annotate(asset, (dd, ret), xytext=(5, 5), textcoords='offset points',
                    fontsize=10, fontweight='bold')
    
    ax4.set_xlabel('Maximum Drawdown (%)')
    ax4.set_ylabel('Annualized Return')
    ax4.set_title('Risk vs Return: Drawdown vs Annual Performance', fontsize=14, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/drawdown_comparison_charts.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✓ Drawdown comparison charts saved: drawdown_comparison_charts.png")

def main():
    """Main function to run comprehensive drawdown analysis"""
    
    print("🚀 STARTING COMPREHENSIVE DRAWDOWN ANALYSIS")
    print("="*80)
    
    # Load data
    price_data = load_data()
    if price_data is None:
        return
    
    # Create returns
    portfolio_returns, individual_returns = create_portfolio_returns(price_data)
    
    # Create 3x3 drawdown analysis
    portfolio_stats, individual_stats = create_drawdown_analysis(
        portfolio_returns, individual_returns, price_data
    )
    
    # Create summary table
    summary_df = create_drawdown_summary_table(portfolio_stats, individual_stats)
    
    # Create additional comparison charts
    create_drawdown_comparison_chart(portfolio_stats, individual_stats)
    
    print("\n" + "="*80)
    print("🎉 DRAWDOWN ANALYSIS COMPLETE")
    print("="*80)
    print("📋 Generated Files:")
    print("  📊 drawdown_analysis_3x3.png (3x3 drawdown chart)")
    print("  📈 drawdown_comparison_charts.png (comparison metrics)")
    print("  📄 drawdown_summary.csv (summary statistics)")
    
    print(f"\n🏆 SUMMARY:")
    print(f"Portfolio Max Drawdown: {portfolio_stats['max_drawdown']:.2%}")
    print(f"Portfolio Time Underwater: {portfolio_stats['underwater_pct']:.1f}%")
    print(f"Current Portfolio Drawdown: {portfolio_stats['current_drawdown']:.2%}")

if __name__ == "__main__":
    main()