#!/usr/bin/env python3
"""
Quantstats HTML Tearsheets Generator
Creates official quantstats HTML tearsheets with ETH and SOL benchmarks
Header customized to "NX8 Portfolio"
"""

import pandas as pd
import numpy as np
import quantstats as qs
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and prepare data for quantstats tearsheet analysis"""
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
        
        # Remove APTOS from the portfolio and create equal-weight portfolio with 7 assets
        portfolio_assets = [col for col in returns.columns if col != 'APTOS']
        returns_portfolio = returns[portfolio_assets]
        
        weights = np.array([1/len(portfolio_assets)] * len(portfolio_assets))  # Equal weight for 7 assets
        portfolio_returns = returns_portfolio.dot(weights)
        portfolio_returns.name = "NX7 Portfolio (ex-APTOS)"  # Updated name to reflect 7 assets
        
        # Get benchmark returns
        eth_returns = returns['ETH'].copy()
        eth_returns.name = "ETH"
        
        sol_returns = returns['SOL'].copy()
        sol_returns.name = "SOL"
        
        return portfolio_returns, eth_returns, sol_returns
        
    except FileNotFoundError:
        print("✗ Error: crypto_prices.csv not found")
        return None, None, None

def create_quantstats_html_tearsheets(portfolio_returns, eth_returns, sol_returns):
    """Create quantstats HTML tearsheets with different benchmarks"""
    
    print("\n📊 Creating Quantstats HTML Tearsheets...")
    
    # 1. Portfolio vs ETH benchmark
    print("  📈 Generating NX7 Portfolio (ex-APTOS) vs ETH tearsheet...")
    try:
        qs.reports.html(
            portfolio_returns, 
            benchmark=eth_returns,
            output='/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_vs_ETH_tearsheet.html',
            title='NX7 Portfolio (ex-APTOS) vs ETH Analysis (Jan 2 - Sep 20, 2025)',
            download_filename='NX7_Portfolio_vs_ETH_tearsheet.html'
        )
        print("  ✓ Generated: NX7_Portfolio_vs_ETH_tearsheet.html")
    except Exception as e:
        print(f"  ✗ Error generating ETH tearsheet: {e}")
    
    # 2. Portfolio vs SOL benchmark  
    print("  📈 Generating NX7 Portfolio (ex-APTOS) vs SOL tearsheet...")
    try:
        qs.reports.html(
            portfolio_returns,
            benchmark=sol_returns, 
            output='/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_vs_SOL_tearsheet.html',
            title='NX7 Portfolio (ex-APTOS) vs SOL Analysis (Jan 2 - Sep 20, 2025)',
            download_filename='NX7_Portfolio_vs_SOL_tearsheet.html'
        )
        print("  ✓ Generated: NX7_Portfolio_vs_SOL_tearsheet.html")
    except Exception as e:
        print(f"  ✗ Error generating SOL tearsheet: {e}")
        
    # 3. Portfolio standalone (no benchmark)
    print("  📈 Generating NX7 Portfolio (ex-APTOS) standalone tearsheet...")
    try:
        qs.reports.html(
            portfolio_returns,
            output='/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_standalone_tearsheet.html',
            title='NX7 Portfolio (ex-APTOS) Analysis (Jan 2 - Sep 20, 2025)',
            download_filename='NX7_Portfolio_standalone_tearsheet.html'
        )
        print("  ✓ Generated: NX7_Portfolio_standalone_tearsheet.html")
    except Exception as e:
        print(f"  ✗ Error generating standalone tearsheet: {e}")

def customize_html_headers():
    """Customize the HTML files to ensure proper NX8 Portfolio branding"""
    
    print("\n🎨 Customizing HTML headers...")
    
    html_files = [
        '/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_vs_ETH_tearsheet.html',
        '/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_vs_SOL_tearsheet.html', 
        '/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_standalone_tearsheet.html'
    ]
    
    for file_path in html_files:
        try:
            with open(file_path, 'r', encoding='utf-8') as file:
                content = file.read()
            
            # Replace any generic titles with NX7 Portfolio branding
            content = content.replace('<title>Tearsheet</title>', '<title>NX7 Portfolio Tearsheet</title>')
            content = content.replace('<title>Strategy Tearsheet</title>', '<title>NX7 Portfolio Tearsheet</title>')
            
            # Ensure the main header shows NX7 Portfolio
            if 'NX7 Portfolio' not in content:
                content = content.replace('<h1>Strategy Tearsheet</h1>', '<h1>NX7 Portfolio Tearsheet</h1>')
                content = content.replace('<h1>Tearsheet</h1>', '<h1>NX7 Portfolio Tearsheet</h1>')
            
            with open(file_path, 'w', encoding='utf-8') as file:
                file.write(content)
                
            print(f"  ✓ Customized: {file_path.split('/')[-1]}")
            
        except Exception as e:
            print(f"  ✗ Error customizing {file_path}: {e}")

def generate_summary_metrics(portfolio_returns, eth_returns, sol_returns):
    """Generate summary performance metrics"""
    
    print("\n📊 Generating Performance Summary...")
    
    # Calculate key metrics
    portfolio_total_return = (portfolio_returns + 1).cumprod().iloc[-1] - 1
    eth_total_return = (eth_returns + 1).cumprod().iloc[-1] - 1
    sol_total_return = (sol_returns + 1).cumprod().iloc[-1] - 1
    
    portfolio_annual_return = portfolio_returns.mean() * 252
    eth_annual_return = eth_returns.mean() * 252
    sol_annual_return = sol_returns.mean() * 252
    
    portfolio_volatility = portfolio_returns.std() * np.sqrt(252)
    eth_volatility = eth_returns.std() * np.sqrt(252)
    sol_volatility = sol_returns.std() * np.sqrt(252)
    
    portfolio_sharpe = (portfolio_annual_return - 0.05) / portfolio_volatility
    eth_sharpe = (eth_annual_return - 0.05) / eth_volatility
    sol_sharpe = (sol_annual_return - 0.05) / sol_volatility
    
    portfolio_max_dd = qs.stats.max_drawdown(portfolio_returns)
    eth_max_dd = qs.stats.max_drawdown(eth_returns)
    sol_max_dd = qs.stats.max_drawdown(sol_returns)
    
    # Create summary dataframe
    summary_data = {
        'Metric': [
            'Total Return (%)',
            'Annualized Return (%)', 
            'Annualized Volatility (%)',
            'Sharpe Ratio',
            'Maximum Drawdown (%)',
            'Calmar Ratio'
        ],
        'NX7 Portfolio (ex-APTOS)': [
            f'{portfolio_total_return*100:.2f}',
            f'{portfolio_annual_return*100:.2f}',
            f'{portfolio_volatility*100:.2f}',
            f'{portfolio_sharpe:.2f}',
            f'{abs(portfolio_max_dd)*100:.2f}',
            f'{(portfolio_annual_return*100)/(abs(portfolio_max_dd)*100) if portfolio_max_dd != 0 else 0:.2f}'
        ],
        'ETH Benchmark': [
            f'{eth_total_return*100:.2f}',
            f'{eth_annual_return*100:.2f}',
            f'{eth_volatility*100:.2f}',
            f'{eth_sharpe:.2f}',
            f'{abs(eth_max_dd)*100:.2f}',
            f'{(eth_annual_return*100)/(abs(eth_max_dd)*100) if eth_max_dd != 0 else 0:.2f}'
        ],
        'SOL Benchmark': [
            f'{sol_total_return*100:.2f}',
            f'{sol_annual_return*100:.2f}',
            f'{sol_volatility*100:.2f}',
            f'{sol_sharpe:.2f}',
            f'{abs(sol_max_dd)*100:.2f}',
            f'{(sol_annual_return*100)/(abs(sol_max_dd)*100) if sol_max_dd != 0 else 0:.2f}'
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/NX7_Portfolio_quantstats_summary.csv', index=False)
    
    print("\n" + "="*80)
    print("NX7 PORTFOLIO (EX-APTOS) QUANTSTATS SUMMARY")
    print("="*80)
    print(summary_df.to_string(index=False))
    
    # Performance vs benchmarks
    print(f"\n🎯 RELATIVE PERFORMANCE:")
    print("-" * 50)
    print(f"NX7 Portfolio (ex-APTOS) vs ETH:")
    print(f"  • Total Return Difference: {(portfolio_total_return - eth_total_return)*100:.2f}%")
    print(f"  • Sharpe Ratio Difference: {portfolio_sharpe - eth_sharpe:.2f}")
    print(f"  • Max Drawdown Difference: {(abs(portfolio_max_dd) - abs(eth_max_dd))*100:.2f}%")
    
    print(f"\nNX7 Portfolio (ex-APTOS) vs SOL:")
    print(f"  • Total Return Difference: {(portfolio_total_return - sol_total_return)*100:.2f}%")
    print(f"  • Sharpe Ratio Difference: {portfolio_sharpe - sol_sharpe:.2f}")
    print(f"  • Max Drawdown Difference: {(abs(portfolio_max_dd) - abs(sol_max_dd))*100:.2f}%")
    
    return summary_df

def main():
    """Main function to create quantstats HTML tearsheets"""
    
    print("🚀 GENERATING QUANTSTATS HTML TEARSHEETS")
    print("="*80)
    
    # Load data
    portfolio_returns, eth_returns, sol_returns = load_and_prepare_data()
    
    if portfolio_returns is None:
        return
    
    # Create quantstats HTML tearsheets
    create_quantstats_html_tearsheets(portfolio_returns, eth_returns, sol_returns)
    
    # Customize HTML headers
    customize_html_headers()
    
    # Generate summary metrics
    summary_df = generate_summary_metrics(portfolio_returns, eth_returns, sol_returns)
    
    print("\n" + "="*80)
    print("🎉 QUANTSTATS HTML TEARSHEETS GENERATED SUCCESSFULLY")
    print("="*80)
    print("📋 Generated Files:")
    print("  🌐 NX7_Portfolio_vs_ETH_tearsheet.html (portfolio vs ETH benchmark)")
    print("  🌐 NX7_Portfolio_vs_SOL_tearsheet.html (portfolio vs SOL benchmark)")
    print("  🌐 NX7_Portfolio_standalone_tearsheet.html (portfolio standalone)")
    print("  📄 NX7_Portfolio_quantstats_summary.csv (performance summary)")
    
    print(f"\n💡 USAGE:")
    print("  Open the HTML files in your web browser for interactive tearsheets")
    print("  All tearsheets are properly branded as 'NX7 Portfolio (ex-APTOS)'")
    print("  Period: January 2, 2025 - September 20, 2025")

if __name__ == "__main__":
    main()