#!/usr/bin/env python3
"""
NX8 Portfolio Comparison: APTOS vs Bitcoin
Direct comparison of NX8 portfolio with APTOS vs NX8 portfolio with Bitcoin replacing APTOS
Period: January 2 - September 20, 2025
"""

import pandas as pd
import numpy as np
import quantstats as qs
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load crypto prices with Bitcoin data"""
    try:
        # Load the updated dataset with Bitcoin
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices_with_btc.csv', 
                          index_col=0, parse_dates=True)
        
        # Filter data to analysis period
        start_date = pd.Timestamp('2025-01-02')
        end_date = pd.Timestamp('2025-09-20')
        data_filtered = data[(data.index >= start_date) & (data.index <= end_date)].copy()
        
        print(f"✓ Loaded data for {len(data_filtered.columns)} cryptocurrencies including Bitcoin")
        print(f"  Date range: {data_filtered.index[0]} to {data_filtered.index[-1]}")
        print(f"  Total observations: {len(data_filtered)}")
        
        # Calculate returns
        returns = data_filtered.pct_change().dropna()
        
        return returns, data_filtered
        
    except FileNotFoundError:
        print("✗ Error: crypto_prices_with_btc.csv not found. Please run Bitcoin analysis first.")
        return None, None

def create_nx8_portfolios(returns):
    """Create both NX8 portfolio versions"""
    
    print("\n🏗️ Creating NX8 Portfolio Variations...")
    
    # Original NX8 Portfolio (with APTOS) - 8 assets equal weight
    nx8_aptos_assets = [col for col in returns.columns if col != 'BTC']  # All except Bitcoin
    nx8_aptos_weights = np.array([1/len(nx8_aptos_assets)] * len(nx8_aptos_assets))
    nx8_aptos_returns = returns[nx8_aptos_assets].dot(nx8_aptos_weights)
    nx8_aptos_returns.name = "NX8 Portfolio (with APTOS)"
    
    # New NX8 Portfolio (with Bitcoin replacing APTOS) - 8 assets equal weight
    nx8_btc_assets = [col for col in returns.columns if col != 'APTOS']  # All except APTOS
    nx8_btc_weights = np.array([1/len(nx8_btc_assets)] * len(nx8_btc_assets))
    nx8_btc_returns = returns[nx8_btc_assets].dot(nx8_btc_weights)
    nx8_btc_returns.name = "NX8 Portfolio (with Bitcoin)"
    
    print(f"  ✅ Original NX8: {len(nx8_aptos_assets)} assets (with APTOS)")
    print(f"     Assets: {', '.join(nx8_aptos_assets)}")
    print(f"  ✅ New NX8: {len(nx8_btc_assets)} assets (Bitcoin replacing APTOS)")
    print(f"     Assets: {', '.join(nx8_btc_assets)}")
    
    return nx8_aptos_returns, nx8_btc_returns, nx8_aptos_assets, nx8_btc_assets

def create_comparison_tearsheet(nx8_aptos_returns, nx8_btc_returns):
    """Create quantstats tearsheet comparing NX8 APTOS vs NX8 Bitcoin"""
    
    print("\n📊 Creating NX8 (APTOS) vs NX8 (Bitcoin) Comparison Tearsheet...")
    
    try:
        qs.reports.html(
            nx8_aptos_returns,
            benchmark=nx8_btc_returns,
            output='/Users/mfy/crypto-portfolio-analysis/data/NX8_APTOS_vs_NX8_Bitcoin_tearsheet.html',
            title='NX8 Portfolio: APTOS vs Bitcoin Replacement - Jan 2 - Sep 20, 2025',
            download_filename='NX8_APTOS_vs_NX8_Bitcoin_tearsheet.html'
        )
        print("  ✓ Generated: NX8_APTOS_vs_NX8_Bitcoin_tearsheet.html")
        return True
    except Exception as e:
        print(f"  ✗ Error generating comparison tearsheet: {e}")
        return False

def customize_html_header():
    """Customize the HTML file header"""
    
    print("\n🎨 Customizing HTML header...")
    
    file_path = '/Users/mfy/crypto-portfolio-analysis/data/NX8_APTOS_vs_NX8_Bitcoin_tearsheet.html'
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Replace generic titles
        content = content.replace('<title>Tearsheet</title>', '<title>NX8 Portfolio: APTOS vs Bitcoin Comparison</title>')
        content = content.replace('<title>Strategy Tearsheet</title>', '<title>NX8 Portfolio: APTOS vs Bitcoin Comparison</title>')
        
        # Update main headers
        if 'NX8 Portfolio: APTOS vs Bitcoin' not in content:
            content = content.replace('<h1>Strategy Tearsheet</h1>', '<h1>NX8 Portfolio: APTOS vs Bitcoin Comparison</h1>')
            content = content.replace('<h1>Tearsheet</h1>', '<h1>NX8 Portfolio: APTOS vs Bitcoin Comparison</h1>')
        
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)
            
        print("  ✓ Customized HTML header")
        
    except Exception as e:
        print(f"  ✗ Error customizing HTML file: {e}")

def generate_comprehensive_analysis(nx8_aptos_returns, nx8_btc_returns, returns):
    """Generate detailed comparison analysis"""
    
    print("\n📈 Generating Comprehensive Analysis...")
    
    # Performance metrics for both NX8 versions
    aptos_total_return = (nx8_aptos_returns + 1).cumprod().iloc[-1] - 1
    btc_total_return = (nx8_btc_returns + 1).cumprod().iloc[-1] - 1
    
    aptos_annual_return = nx8_aptos_returns.mean() * 252
    btc_annual_return = nx8_btc_returns.mean() * 252
    
    aptos_volatility = nx8_aptos_returns.std() * np.sqrt(252)
    btc_volatility = nx8_btc_returns.std() * np.sqrt(252)
    
    aptos_sharpe = (aptos_annual_return - 0.05) / aptos_volatility
    btc_sharpe = (btc_annual_return - 0.05) / btc_volatility
    
    aptos_max_dd = qs.stats.max_drawdown(nx8_aptos_returns)
    btc_max_dd = qs.stats.max_drawdown(nx8_btc_returns)
    
    aptos_calmar = aptos_annual_return / abs(aptos_max_dd) if aptos_max_dd != 0 else 0
    btc_calmar = btc_annual_return / abs(btc_max_dd) if btc_max_dd != 0 else 0
    
    # Relative metrics
    beta = nx8_aptos_returns.cov(nx8_btc_returns) / nx8_btc_returns.var()
    alpha = aptos_annual_return - (0.05 + beta * (btc_annual_return - 0.05))
    correlation = nx8_aptos_returns.corr(nx8_btc_returns)
    tracking_error = (nx8_aptos_returns - nx8_btc_returns).std() * np.sqrt(252)
    information_ratio = (aptos_annual_return - btc_annual_return) / tracking_error if tracking_error > 0 else 0
    
    # Individual asset performance
    bitcoin_individual = returns['BTC']
    bitcoin_total_return = (bitcoin_individual + 1).cumprod().iloc[-1] - 1
    bitcoin_max_dd = qs.stats.max_drawdown(bitcoin_individual)
    bitcoin_volatility = bitcoin_individual.std() * np.sqrt(252)
    bitcoin_annual_return = bitcoin_individual.mean() * 252
    bitcoin_sharpe = (bitcoin_annual_return - 0.05) / bitcoin_volatility
    
    aptos_individual = returns['APTOS']
    aptos_individual_total_return = (aptos_individual + 1).cumprod().iloc[-1] - 1
    aptos_individual_max_dd = qs.stats.max_drawdown(aptos_individual)
    aptos_individual_volatility = aptos_individual.std() * np.sqrt(252)
    aptos_individual_annual_return = aptos_individual.mean() * 252
    aptos_individual_sharpe = (aptos_individual_annual_return - 0.05) / aptos_individual_volatility
    
    # Create comprehensive summary
    summary_data = {
        'Metric': [
            'Total Return (%)',
            'Annualized Return (%)',
            'Annualized Volatility (%)',
            'Sharpe Ratio',
            'Maximum Drawdown (%)',
            'Calmar Ratio',
            'Win Rate (%)'
        ],
        'NX8 with APTOS': [
            f'{aptos_total_return*100:.2f}',
            f'{aptos_annual_return*100:.2f}',
            f'{aptos_volatility*100:.2f}',
            f'{aptos_sharpe:.2f}',
            f'{abs(aptos_max_dd)*100:.2f}',
            f'{aptos_calmar:.2f}',
            f'{(nx8_aptos_returns > 0).mean()*100:.1f}'
        ],
        'NX8 with Bitcoin': [
            f'{btc_total_return*100:.2f}',
            f'{btc_annual_return*100:.2f}',
            f'{btc_volatility*100:.2f}',
            f'{btc_sharpe:.2f}',
            f'{abs(btc_max_dd)*100:.2f}',
            f'{btc_calmar:.2f}',
            f'{(nx8_btc_returns > 0).mean()*100:.1f}'
        ],
        'Difference (APTOS - Bitcoin)': [
            f'{(aptos_total_return - btc_total_return)*100:.2f}',
            f'{(aptos_annual_return - btc_annual_return)*100:.2f}',
            f'{(aptos_volatility - btc_volatility)*100:.2f}',
            f'{aptos_sharpe - btc_sharpe:.2f}',
            f'{(abs(aptos_max_dd) - abs(btc_max_dd))*100:.2f}',
            f'{aptos_calmar - btc_calmar:.2f}',
            f'{((nx8_aptos_returns > 0).mean() - (nx8_btc_returns > 0).mean())*100:.1f}'
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/NX8_APTOS_vs_Bitcoin_comparison.csv', index=False)
    
    print("\n" + "="*110)
    print("NX8 PORTFOLIO COMPARISON: APTOS vs BITCOIN")
    print("="*110)
    print(summary_df.to_string(index=False))
    
    # Performance differential analysis
    performance_diff = (btc_total_return - aptos_total_return) * 100
    winner = "NX8 with Bitcoin" if performance_diff > 0 else "NX8 with APTOS"
    
    print(f"\n🏆 PERFORMANCE WINNER: {winner}")
    print("-" * 80)
    if performance_diff > 0:
        print(f"  Bitcoin version outperforms by {performance_diff:.2f}% total return")
    else:
        print(f"  APTOS version outperforms by {abs(performance_diff):.2f}% total return")
    
    print(f"\n📊 INDIVIDUAL ASSET COMPARISON:")
    print("-" * 80)
    print(f"Bitcoin Individual Performance:")
    print(f"  • Total Return: {bitcoin_total_return*100:.2f}%")
    print(f"  • Annual Return: {bitcoin_annual_return*100:.2f}%")
    print(f"  • Volatility: {bitcoin_volatility*100:.2f}%")
    print(f"  • Sharpe Ratio: {bitcoin_sharpe:.2f}")
    print(f"  • Max Drawdown: {abs(bitcoin_max_dd)*100:.2f}%")
    print(f"  • Portfolio Weight: 12.50%")
    
    print(f"\nAPTOS Individual Performance:")
    print(f"  • Total Return: {aptos_individual_total_return*100:.2f}%")
    print(f"  • Annual Return: {aptos_individual_annual_return*100:.2f}%")
    print(f"  • Volatility: {aptos_individual_volatility*100:.2f}%")
    print(f"  • Sharpe Ratio: {aptos_individual_sharpe:.2f}")
    print(f"  • Max Drawdown: {abs(aptos_individual_max_dd)*100:.2f}%")
    print(f"  • Portfolio Weight: 12.50%")
    
    print(f"\n🔍 RELATIVE PERFORMANCE METRICS (APTOS vs Bitcoin NX8):")
    print("-" * 80)
    print(f"  • Alpha (Annual): {alpha*100:.2f}%")
    print(f"  • Beta: {beta:.2f}")
    print(f"  • Correlation: {correlation:.3f}")
    print(f"  • Tracking Error: {tracking_error*100:.2f}%")
    print(f"  • Information Ratio: {information_ratio:.2f}")
    
    # Asset contribution analysis
    asset_impact = (bitcoin_total_return - aptos_individual_total_return) * (1/8) * 100  # 12.5% weight impact
    
    print(f"\n💡 STRATEGIC INSIGHTS:")
    print("-" * 80)
    individual_diff = bitcoin_total_return - aptos_individual_total_return
    print(f"  📈 Individual Asset Performance Gap: {individual_diff*100:+.2f}%")
    print(f"  🎯 Portfolio Impact (12.5% weight): {asset_impact:+.2f}% contribution")
    print(f"  📊 Actual Portfolio Difference: {performance_diff:+.2f}%")
    
    risk_comparison = "lower" if abs(btc_max_dd) < abs(aptos_max_dd) else "higher"
    print(f"  🛡️ Risk Profile: Bitcoin NX8 has {risk_comparison} max drawdown")
    
    sharpe_comparison = "better" if btc_sharpe > aptos_sharpe else "worse"
    print(f"  📊 Risk-Adjusted Performance: Bitcoin NX8 is {sharpe_comparison}")
    
    print(f"\n🎯 REPLACEMENT EFFECTIVENESS:")
    print("-" * 80)
    theoretical_impact = individual_diff * (1/8) * 100
    actual_impact = performance_diff
    diversification_effect = actual_impact - theoretical_impact
    
    print(f"  • Theoretical Impact (isolated): {theoretical_impact:+.2f}%")
    print(f"  • Actual Portfolio Impact: {actual_impact:+.2f}%")
    print(f"  • Diversification Effect: {diversification_effect:+.2f}%")
    
    return summary_df, {
        'performance_diff': performance_diff,
        'winner': winner,
        'bitcoin_performance': bitcoin_total_return * 100,
        'aptos_performance': aptos_individual_total_return * 100,
        'asset_impact': asset_impact,
        'diversification_effect': diversification_effect
    }

def main():
    """Main execution function"""
    
    print("🚀 NX8 PORTFOLIO COMPARISON: APTOS vs BITCOIN")
    print("="*80)
    print("Analyzing the direct impact of replacing APTOS with Bitcoin in NX8 Portfolio")
    print("="*80)
    
    # Step 1: Load data
    returns, data_filtered = load_and_prepare_data()
    if returns is None:
        print("❌ Failed to load data. Exiting.")
        return
    
    # Step 2: Create both NX8 portfolio versions
    nx8_aptos_returns, nx8_btc_returns, aptos_assets, btc_assets = create_nx8_portfolios(returns)
    
    # Step 3: Generate tearsheet comparison
    success = create_comparison_tearsheet(nx8_aptos_returns, nx8_btc_returns)
    
    if success:
        # Customize HTML
        customize_html_header()
        
        # Generate comprehensive analysis
        summary_df, metrics = generate_comprehensive_analysis(nx8_aptos_returns, nx8_btc_returns, returns)
        
        print("\n" + "="*80)
        print("🎉 NX8 APTOS vs BITCOIN COMPARISON COMPLETE")
        print("="*80)
        print("📋 Generated Files:")
        print("  🌐 NX8_APTOS_vs_NX8_Bitcoin_tearsheet.html (interactive comparison)")
        print("  📄 NX8_APTOS_vs_Bitcoin_comparison.csv (detailed metrics)")
        
        print(f"\n🏆 FINAL VERDICT:")
        print(f"  Winner: {metrics['winner']}")
        print(f"  Performance Gap: {abs(metrics['performance_diff']):.2f}%")
        print(f"  Bitcoin Individual Performance: {metrics['bitcoin_performance']:.2f}%")
        print(f"  APTOS Individual Performance: {metrics['aptos_performance']:.2f}%")
        print(f"  Portfolio Impact from Swap: {metrics['asset_impact']:+.2f}%")
        
        print(f"\n💡 STRATEGIC RECOMMENDATION:")
        if metrics['performance_diff'] > 5:  # Significant outperformance
            print("  🚀 STRONG RECOMMENDATION: Replace APTOS with Bitcoin")
            print("  📈 Bitcoin significantly improves NX8 portfolio performance")
        elif metrics['performance_diff'] > 1:  # Moderate outperformance
            print("  ✅ RECOMMENDATION: Consider replacing APTOS with Bitcoin")
            print("  📊 Bitcoin provides moderate improvement to NX8 portfolio")
        elif metrics['performance_diff'] > -1:  # Roughly equal
            print("  ⚖️  NEUTRAL: Both strategies perform similarly")
            print("  🤔 Choice depends on personal preference for Bitcoin vs APTOS exposure")
        else:  # APTOS wins
            print("  📊 RECOMMENDATION: Keep APTOS in NX8 portfolio")
            print("  💡 APTOS provides better performance than Bitcoin replacement")
            
        print(f"\n🔍 DIVERSIFICATION INSIGHT:")
        if abs(metrics['diversification_effect']) > 1:
            effect_direction = "positive" if metrics['diversification_effect'] > 0 else "negative"
            print(f"  📊 Portfolio diversification has {effect_direction} impact: {metrics['diversification_effect']:+.2f}%")
        else:
            print(f"  📊 Portfolio diversification effect is minimal: {metrics['diversification_effect']:+.2f}%")
        
    else:
        print("❌ Failed to complete analysis")

if __name__ == "__main__":
    main()