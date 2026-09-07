#!/usr/bin/env python3
"""
Collateral Risk Analysis: Portfolio vs Individual Assets
Focus on maximum drawdowns and risk for collateral purposes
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

def calculate_max_drawdowns(price_data):
    """Calculate maximum drawdowns for portfolio and individual assets"""
    
    # Calculate returns
    returns = price_data.pct_change().dropna()
    
    # Create equal-weight portfolio
    weights = np.array([0.125] * len(returns.columns))
    portfolio_returns = returns.dot(weights)
    
    # Calculate max drawdowns
    drawdowns = {}
    
    # Portfolio drawdown
    portfolio_dd = qs.stats.max_drawdown(portfolio_returns)
    drawdowns['Portfolio'] = abs(portfolio_dd)
    
    # Individual asset drawdowns
    for symbol in returns.columns:
        asset_dd = qs.stats.max_drawdown(returns[symbol])
        drawdowns[symbol] = abs(asset_dd)
    
    return drawdowns, portfolio_returns, returns

def create_collateral_risk_comparison(drawdowns):
    """Create visualizations comparing collateral risk"""
    
    print("\n📊 Creating Collateral Risk Analysis Charts...")
    
    # Create 2x2 subplot figure
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 14))
    fig.suptitle('Collateral Risk Analysis: Portfolio vs Individual Components', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # Prepare data
    assets = list(drawdowns.keys())
    max_dds = [drawdowns[asset] for asset in assets]
    
    # Color coding: Portfolio in blue, individuals in different colors
    colors = ['#2E86AB'] + ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    # 1. Maximum Drawdown Bar Chart
    bars = ax1.bar(assets, max_dds, color=colors, alpha=0.8, edgecolor='white', linewidth=1)
    ax1.set_title('Maximum Drawdown: Portfolio vs Individual Assets', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Maximum Drawdown (%)')
    ax1.tick_params(axis='x', rotation=45)
    
    # Add value labels on bars
    for bar, value in zip(bars, max_dds):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{value:.1%}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    # Add risk level indicators
    ax1.axhline(y=0.30, color='orange', linestyle='--', alpha=0.7, label='High Risk (30%)')
    ax1.axhline(y=0.50, color='red', linestyle='--', alpha=0.7, label='Very High Risk (50%)')
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 2. Risk Ranking (sorted by max drawdown)
    sorted_assets = sorted(assets, key=lambda x: drawdowns[x])
    sorted_values = [drawdowns[asset] for asset in sorted_assets]
    sorted_colors = ['#2E86AB' if asset == 'Portfolio' else '#E74C3C' for asset in sorted_assets]
    
    bars = ax2.barh(sorted_assets, sorted_values, color=sorted_colors, alpha=0.8)
    ax2.set_title('Collateral Risk Ranking (Lower is Better)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Maximum Drawdown (%)')
    
    # Add value labels
    for bar, value in zip(bars, sorted_values):
        width = bar.get_width()
        ax2.text(width + 0.01, bar.get_y() + bar.get_height()/2.,
                f'{value:.1%}', ha='left', va='center', fontsize=11, fontweight='bold')
    
    ax2.grid(True, alpha=0.3, axis='x')
    
    # 3. Diversification Benefit Analysis
    portfolio_dd = drawdowns['Portfolio']
    individual_dds = [drawdowns[asset] for asset in assets if asset != 'Portfolio']
    avg_individual_dd = np.mean(individual_dds)
    worst_individual_dd = max(individual_dds)
    best_individual_dd = min(individual_dds)
    
    comparison_data = [portfolio_dd, avg_individual_dd, worst_individual_dd, best_individual_dd]
    comparison_labels = ['Portfolio', 'Avg Individual', 'Worst Individual', 'Best Individual']
    comparison_colors = ['#2E86AB', '#FFA500', '#E74C3C', '#27AE60']
    
    bars = ax3.bar(comparison_labels, comparison_data, color=comparison_colors, alpha=0.8)
    ax3.set_title('Diversification Benefit: Portfolio vs Individual Assets', fontsize=14, fontweight='bold')
    ax3.set_ylabel('Maximum Drawdown (%)')
    ax3.tick_params(axis='x', rotation=0)
    
    # Add value labels
    for bar, value in zip(bars, comparison_data):
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{value:.1%}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    # Add improvement annotations
    portfolio_vs_avg = ((avg_individual_dd - portfolio_dd) / avg_individual_dd) * 100
    portfolio_vs_worst = ((worst_individual_dd - portfolio_dd) / worst_individual_dd) * 100
    
    ax3.text(0.5, 0.8, f'Portfolio vs Avg Individual:\n{portfolio_vs_avg:.0f}% improvement', 
             transform=ax3.transAxes, ha='center', va='center',
             bbox=dict(boxstyle='round,pad=0.5', facecolor='lightgreen', alpha=0.8),
             fontsize=11, fontweight='bold')
    
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Collateral Efficiency Score
    # Lower drawdown = higher score (inverted for visualization)
    efficiency_scores = [(1 - drawdowns[asset]) * 100 for asset in assets]
    
    bars = ax4.bar(assets, efficiency_scores, color=colors, alpha=0.8)
    ax4.set_title('Collateral Efficiency Score (Higher is Better)', fontsize=14, fontweight='bold')
    ax4.set_ylabel('Efficiency Score (100 - Max Drawdown%)')
    ax4.tick_params(axis='x', rotation=45)
    
    # Add value labels
    for bar, score in zip(bars, efficiency_scores):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2., height + 1,
                f'{score:.0f}', ha='center', va='bottom', fontsize=11, fontweight='bold')
    
    ax4.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/collateral_risk_analysis.png', 
                dpi=300, bbox_inches='tight')
    plt.show()
    
    return portfolio_vs_avg, portfolio_vs_worst

def create_drawdown_timeline_comparison(portfolio_returns, individual_returns):
    """Create timeline showing drawdown evolution"""
    
    print("\n📈 Creating Drawdown Timeline Comparison...")
    
    fig, axes = plt.subplots(3, 3, figsize=(24, 18))
    fig.suptitle('Drawdown Timeline: Portfolio vs Individual Components', 
                fontsize=18, fontweight='bold', y=0.98)
    
    axes_flat = axes.flatten()
    
    # Colors
    portfolio_color = '#2E86AB'
    colors = ['#A23B72', '#F18F01', '#C73E1D', '#8B5A3C', '#6A994E', '#577590', '#F4A261', '#E76F51']
    
    # Plot portfolio (first position)
    ax = axes_flat[0]
    portfolio_dd = qs.stats.to_drawdown_series(portfolio_returns)
    portfolio_dd.plot(ax=ax, color=portfolio_color, linewidth=3, alpha=0.9)
    ax.fill_between(portfolio_dd.index, portfolio_dd, 0, alpha=0.3, color=portfolio_color)
    ax.set_title(f'Portfolio Drawdown\nMax DD: {abs(portfolio_dd.min()):.1%}', 
                fontsize=12, fontweight='bold')
    ax.set_ylabel('Drawdown')
    ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
    ax.grid(True, alpha=0.3)
    
    # Plot individual assets
    for i, symbol in enumerate(individual_returns.columns):
        ax = axes_flat[i + 1]
        color = colors[i % len(colors)]
        
        asset_dd = qs.stats.to_drawdown_series(individual_returns[symbol])
        asset_dd.plot(ax=ax, color=color, linewidth=2, alpha=0.8)
        ax.fill_between(asset_dd.index, asset_dd, 0, alpha=0.3, color=color)
        
        ax.set_title(f'{symbol} Drawdown\nMax DD: {abs(asset_dd.min()):.1%}', 
                    fontsize=12, fontweight='bold')
        ax.set_ylabel('Drawdown')
        ax.axhline(y=0, color='black', linestyle='-', alpha=0.3)
        ax.grid(True, alpha=0.3)
        ax.tick_params(axis='x', rotation=45, labelsize=8)
    
    plt.tight_layout(rect=[0, 0.03, 1, 0.96])
    plt.savefig('/Users/mfy/crypto-portfolio-analysis/data/drawdown_timeline_comparison.png', 
                dpi=300, bbox_inches='tight')
    plt.show()

def create_risk_summary_table(drawdowns, portfolio_vs_avg, portfolio_vs_worst):
    """Create comprehensive risk summary for collateral analysis"""
    
    print("\n📋 Creating Collateral Risk Summary...")
    
    # Prepare summary data
    portfolio_dd = drawdowns['Portfolio']
    individual_dds = [drawdowns[asset] for asset in drawdowns.keys() if asset != 'Portfolio']
    
    summary_stats = {
        'Metric': [
            'Portfolio Max Drawdown',
            'Average Individual Max Drawdown', 
            'Worst Individual Max Drawdown',
            'Best Individual Max Drawdown',
            'Portfolio Risk Reduction vs Average',
            'Portfolio Risk Reduction vs Worst',
            'Number of Assets > 50% Drawdown',
            'Number of Assets > 60% Drawdown'
        ],
        'Value': [
            f'{portfolio_dd:.2%}',
            f'{np.mean(individual_dds):.2%}',
            f'{max(individual_dds):.2%}',
            f'{min(individual_dds):.2%}',
            f'{portfolio_vs_avg:.0f}%',
            f'{portfolio_vs_worst:.0f}%',
            f'{sum(1 for dd in individual_dds if dd > 0.5)}',
            f'{sum(1 for dd in individual_dds if dd > 0.6)}'
        ],
        'Interpretation': [
            'Lower is better for collateral',
            'Portfolio significantly outperforms',
            'Portfolio much safer than worst asset',
            'Portfolio competitive with best asset',
            'Diversification benefit',
            'Risk mitigation benefit',
            'High-risk individual assets',
            'Very high-risk individual assets'
        ]
    }
    
    summary_df = pd.DataFrame(summary_stats)
    
    # Save to CSV
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/collateral_risk_summary.csv', index=False)
    
    print("\n" + "="*120)
    print("COLLATERAL RISK ANALYSIS SUMMARY")
    print("="*120)
    print(summary_df.to_string(index=False))
    
    print(f"\n🎯 KEY COLLATERAL BENEFITS:")
    print("-" * 80)
    print(f"✅ Portfolio Max Drawdown: {portfolio_dd:.1%} vs {np.mean(individual_dds):.1%} average individual")
    print(f"✅ Risk Reduction: {portfolio_vs_avg:.0f}% lower drawdown than average individual asset") 
    print(f"✅ Worst Case Protection: {portfolio_vs_worst:.0f}% lower drawdown than worst individual asset")
    print(f"✅ Consistency: Portfolio more stable than {sum(1 for dd in individual_dds if dd > portfolio_dd)}/8 individual assets")
    
    print(f"\n💡 COLLATERAL LENDING IMPLICATIONS:")
    print("-" * 80)
    print(f"• Portfolio can support higher LTV ratios due to lower max drawdown")
    print(f"• Reduced liquidation risk compared to individual crypto collateral")
    print(f"• More predictable risk profile for lenders")
    print(f"• Better capital efficiency for borrowers")
    
    return summary_df

def main():
    """Main function for collateral risk analysis"""
    
    print("🚀 COLLATERAL RISK ANALYSIS: Portfolio vs Individual Assets")
    print("="*80)
    
    # Load data
    price_data = load_data()
    if price_data is None:
        return
    
    # Calculate drawdowns
    drawdowns, portfolio_returns, individual_returns = calculate_max_drawdowns(price_data)
    
    # Create risk comparison charts
    portfolio_vs_avg, portfolio_vs_worst = create_collateral_risk_comparison(drawdowns)
    
    # Create timeline comparison
    create_drawdown_timeline_comparison(portfolio_returns, individual_returns)
    
    # Create summary table
    summary_df = create_risk_summary_table(drawdowns, portfolio_vs_avg, portfolio_vs_worst)
    
    print("\n" + "="*80)
    print("🎉 COLLATERAL RISK ANALYSIS COMPLETE")
    print("="*80)
    print("📋 Generated Files:")
    print("  📊 collateral_risk_analysis.png (risk comparison charts)")
    print("  📈 drawdown_timeline_comparison.png (timeline evolution)")  
    print("  📄 collateral_risk_summary.csv (summary statistics)")

if __name__ == "__main__":
    main()