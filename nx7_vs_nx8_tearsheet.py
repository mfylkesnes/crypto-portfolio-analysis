#!/usr/bin/env python3
"""
NX7 vs NX8 Portfolio Comparison Tearsheet
Compare NX7 Portfolio (ex-APTOS) vs NX8 Portfolio (original) as benchmark
Period: January 2 - September 20, 2025
"""

import pandas as pd
import numpy as np
import quantstats as qs
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and prepare data for NX7 vs NX8 comparison"""
    try:
        data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                          index_col=0, parse_dates=True)
        
        # Filter data to start from January 2nd, 2025 and exclude last day (Sep 21) due to data issue
        start_date = pd.Timestamp('2025-01-02')
        end_date = pd.Timestamp('2025-09-20')  # Exclude Sep 21, 2025
        data_filtered = data[(data.index >= start_date) & (data.index <= end_date)].copy()
        
        print(f"✓ Loaded data for {len(data_filtered.columns)} cryptocurrencies")
        print(f"  Date range: {data_filtered.index[0]} to {data_filtered.index[-1]}")
        print(f"  Total observations: {len(data_filtered)}")
        
        # Calculate returns
        returns = data_filtered.pct_change().dropna()
        
        # Create NX8 Portfolio (original - all 8 assets)
        nx8_weights = np.array([0.125] * len(returns.columns))
        nx8_returns = returns.dot(nx8_weights)
        nx8_returns.name = "NX8 Portfolio (Original)"
        
        # Create NX7 Portfolio (exclude APTOS)
        portfolio_assets = [col for col in returns.columns if col != 'APTOS']
        returns_portfolio = returns[portfolio_assets]
        
        nx7_weights = np.array([1/len(portfolio_assets)] * len(portfolio_assets))  # Equal weight for 7 assets
        nx7_returns = returns_portfolio.dot(nx7_weights)
        nx7_returns.name = "NX7 Portfolio (ex-APTOS)"
        
        return nx7_returns, nx8_returns, returns
        
    except FileNotFoundError:
        print("✗ Error: crypto_prices.csv not found")
        return None, None, None

def create_nx7_vs_nx8_tearsheet(nx7_returns, nx8_returns):
    """Create quantstats HTML tearsheet comparing NX7 vs NX8"""
    
    print("\n📊 Creating NX7 vs NX8 Comparison Tearsheet...")
    
    try:
        qs.reports.html(
            nx7_returns,
            benchmark=nx8_returns,
            output='/Users/mfy/crypto-portfolio-analysis/data/NX7_vs_NX8_Portfolio_tearsheet.html',
            title='NX7 Portfolio (ex-APTOS) vs NX8 Portfolio (Original) - Jan 2 - Sep 20, 2025',
            download_filename='NX7_vs_NX8_Portfolio_tearsheet.html'
        )
        print("  ✓ Generated: NX7_vs_NX8_Portfolio_tearsheet.html")
        return True
    except Exception as e:
        print(f"  ✗ Error generating NX7 vs NX8 tearsheet: {e}")
        return False

def customize_html_header():
    """Customize the HTML file header"""
    
    print("\n🎨 Customizing HTML header...")
    
    file_path = '/Users/mfy/crypto-portfolio-analysis/data/NX7_vs_NX8_Portfolio_tearsheet.html'
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Replace any generic titles with proper branding
        content = content.replace('<title>Tearsheet</title>', '<title>NX7 vs NX8 Portfolio Comparison</title>')
        content = content.replace('<title>Strategy Tearsheet</title>', '<title>NX7 vs NX8 Portfolio Comparison</title>')
        
        # Ensure proper headers
        if 'NX7 vs NX8' not in content:
            content = content.replace('<h1>Strategy Tearsheet</h1>', '<h1>NX7 vs NX8 Portfolio Comparison</h1>')
            content = content.replace('<h1>Tearsheet</h1>', '<h1>NX7 vs NX8 Portfolio Comparison</h1>')
        
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)
            
        print("  ✓ Customized: NX7_vs_NX8_Portfolio_tearsheet.html")
        
    except Exception as e:
        print(f"  ✗ Error customizing HTML file: {e}")

def generate_comparison_summary(nx7_returns, nx8_returns, returns):
    """Generate detailed comparison summary"""
    
    print("\n📊 Generating Detailed Comparison Summary...")
    
    # Calculate key metrics for both portfolios
    nx7_total_return = (nx7_returns + 1).cumprod().iloc[-1] - 1
    nx8_total_return = (nx8_returns + 1).cumprod().iloc[-1] - 1
    
    nx7_annual_return = nx7_returns.mean() * 252
    nx8_annual_return = nx8_returns.mean() * 252
    
    nx7_volatility = nx7_returns.std() * np.sqrt(252)
    nx8_volatility = nx8_returns.std() * np.sqrt(252)
    
    nx7_sharpe = (nx7_annual_return - 0.05) / nx7_volatility
    nx8_sharpe = (nx8_annual_return - 0.05) / nx8_volatility
    
    nx7_max_dd = qs.stats.max_drawdown(nx7_returns)
    nx8_max_dd = qs.stats.max_drawdown(nx8_returns)
    
    nx7_calmar = (nx7_annual_return) / abs(nx7_max_dd) if nx7_max_dd != 0 else 0
    nx8_calmar = (nx8_annual_return) / abs(nx8_max_dd) if nx8_max_dd != 0 else 0
    
    # Calculate relative metrics
    beta = nx7_returns.cov(nx8_returns) / nx8_returns.var()
    alpha = nx7_annual_return - (0.05 + beta * (nx8_annual_return - 0.05))
    correlation = nx7_returns.corr(nx8_returns)
    tracking_error = (nx7_returns - nx8_returns).std() * np.sqrt(252)
    information_ratio = (nx7_annual_return - nx8_annual_return) / tracking_error if tracking_error > 0 else 0
    
    # Up/Down capture ratios
    up_market = nx8_returns > 0
    down_market = nx8_returns < 0
    
    up_capture = nx7_returns[up_market].mean() / nx8_returns[up_market].mean() if nx8_returns[up_market].mean() != 0 else 0
    down_capture = nx7_returns[down_market].mean() / nx8_returns[down_market].mean() if nx8_returns[down_market].mean() != 0 else 0
    
    # APTOS individual performance for context
    aptos_returns = returns['APTOS']
    aptos_total_return = (aptos_returns + 1).cumprod().iloc[-1] - 1
    aptos_max_dd = qs.stats.max_drawdown(aptos_returns)
    aptos_volatility = aptos_returns.std() * np.sqrt(252)
    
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
        'NX7 Portfolio (ex-APTOS)': [
            f'{nx7_total_return*100:.2f}',
            f'{nx7_annual_return*100:.2f}',
            f'{nx7_volatility*100:.2f}',
            f'{nx7_sharpe:.2f}',
            f'{abs(nx7_max_dd)*100:.2f}',
            f'{nx7_calmar:.2f}',
            f'{(nx7_returns > 0).mean()*100:.1f}'
        ],
        'NX8 Portfolio (Original)': [
            f'{nx8_total_return*100:.2f}',
            f'{nx8_annual_return*100:.2f}',
            f'{nx8_volatility*100:.2f}',
            f'{nx8_sharpe:.2f}',
            f'{abs(nx8_max_dd)*100:.2f}',
            f'{nx8_calmar:.2f}',
            f'{(nx8_returns > 0).mean()*100:.1f}'
        ],
        'Difference (NX7 - NX8)': [
            f'{(nx7_total_return - nx8_total_return)*100:.2f}',
            f'{(nx7_annual_return - nx8_annual_return)*100:.2f}',
            f'{(nx7_volatility - nx8_volatility)*100:.2f}',
            f'{nx7_sharpe - nx8_sharpe:.2f}',
            f'{(abs(nx7_max_dd) - abs(nx8_max_dd))*100:.2f}',
            f'{nx7_calmar - nx8_calmar:.2f}',
            f'{((nx7_returns > 0).mean() - (nx8_returns > 0).mean())*100:.1f}'
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/NX7_vs_NX8_comparison_summary.csv', index=False)
    
    print("\n" + "="*100)
    print("NX7 vs NX8 PORTFOLIO COMPARISON SUMMARY")
    print("="*100)
    print(summary_df.to_string(index=False))
    
    # Detailed analysis
    print(f"\n🎯 IMPACT ANALYSIS - REMOVING APTOS:")
    print("-" * 70)
    print(f"Performance Improvement:")
    print(f"  • Total Return Boost: {(nx7_total_return - nx8_total_return)*100:+.2f}%")
    print(f"  • Sharpe Ratio Improvement: {nx7_sharpe - nx8_sharpe:+.3f}")
    print(f"  • Max Drawdown Reduction: {(abs(nx8_max_dd) - abs(nx7_max_dd))*100:.2f}%")
    print(f"  • Calmar Ratio Improvement: {nx7_calmar - nx8_calmar:+.2f}")
    
    print(f"\n🔍 RELATIVE PERFORMANCE METRICS:")
    print("-" * 70)
    print(f"  • Beta vs NX8: {beta:.2f}")
    print(f"  • Alpha (Annual): {alpha*100:.2f}%")
    print(f"  • Correlation: {correlation:.3f}")
    print(f"  • Tracking Error: {tracking_error*100:.2f}%")
    print(f"  • Information Ratio: {information_ratio:.2f}")
    print(f"  • Upside Capture: {up_capture*100:.1f}%")
    print(f"  • Downside Capture: {down_capture*100:.1f}%")
    
    print(f"\n📉 APTOS CONTEXT (What Was Removed):")
    print("-" * 70)
    print(f"  • APTOS Total Return: {aptos_total_return*100:.2f}%")
    print(f"  • APTOS Max Drawdown: {abs(aptos_max_dd)*100:.2f}%")
    print(f"  • APTOS Volatility: {aptos_volatility*100:.2f}%")
    print(f"  • APTOS Weight in NX8: 12.50%")
    
    print(f"\n💡 KEY INSIGHTS:")
    print("-" * 70)
    improvement_pct = ((nx7_total_return / nx8_total_return) - 1) * 100
    print(f"  ✅ Performance Improvement: {improvement_pct:.1f}% better returns")
    print(f"  ✅ Risk-Adjusted Performance: {((nx7_sharpe / nx8_sharpe) - 1)*100:.1f}% better Sharpe ratio")
    print(f"  ✅ Drawdown Control: {((abs(nx8_max_dd) / abs(nx7_max_dd)) - 1)*100:.1f}% better max drawdown")
    print(f"  ✅ Information Ratio: {information_ratio:.2f} ({'Excellent' if information_ratio > 0.5 else 'Good' if information_ratio > 0 else 'Negative'})")
    
    return summary_df, {
        'alpha': alpha,
        'beta': beta,
        'information_ratio': information_ratio,
        'tracking_error': tracking_error,
        'improvement_pct': improvement_pct
    }

def main():
    """Main function to create NX7 vs NX8 comparison"""
    
    print("🚀 CREATING NX7 vs NX8 PORTFOLIO COMPARISON TEARSHEET")
    print("="*80)
    
    # Load data
    nx7_returns, nx8_returns, returns = load_and_prepare_data()
    
    if nx7_returns is None:
        return
    
    # Create comparison tearsheet
    success = create_nx7_vs_nx8_tearsheet(nx7_returns, nx8_returns)
    
    if success:
        # Customize HTML header
        customize_html_header()
        
        # Generate detailed comparison
        summary_df, metrics = generate_comparison_summary(nx7_returns, nx8_returns, returns)
        
        print("\n" + "="*80)
        print("🎉 NX7 vs NX8 COMPARISON TEARSHEET GENERATED SUCCESSFULLY")
        print("="*80)
        print("📋 Generated Files:")
        print("  🌐 NX7_vs_NX8_Portfolio_tearsheet.html (interactive comparison)")
        print("  📄 NX7_vs_NX8_comparison_summary.csv (detailed metrics)")
        
        print(f"\n🏆 BOTTOM LINE:")
        print(f"  Removing APTOS improved portfolio performance by {metrics['improvement_pct']:.1f}%")
        print(f"  Information Ratio: {metrics['information_ratio']:.2f} (measures value-add)")
        print(f"  Alpha Generation: {metrics['alpha']*100:.2f}% annually")
        
        print(f"\n💡 USAGE:")
        print("  Open NX7_vs_NX8_Portfolio_tearsheet.html in your browser")
        print("  Shows detailed comparison with charts, metrics, and analysis")
        print("  Period: January 2, 2025 - September 20, 2025")
        
    else:
        print("❌ Failed to generate comparison tearsheet")

if __name__ == "__main__":
    main()