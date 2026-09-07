#!/usr/bin/env python3
"""
Bitcoin Portfolio Analysis
1. Download Bitcoin data from CoinGecko
2. Create NX8 portfolio with Bitcoin replacing APTOS
3. Compare NX7 (ex-APTOS) vs NX8 (with Bitcoin) portfolios
Period: January 2 - September 20, 2025
"""

import pandas as pd
import numpy as np
import requests
import time
import os
from datetime import datetime, timedelta
import quantstats as qs
import warnings
warnings.filterwarnings('ignore')

def download_bitcoin_data():
    """Download Bitcoin price data from CoinGecko API"""
    
    print("\n📊 Downloading Bitcoin data from CoinGecko...")
    
    # Check for API key
    api_key = os.getenv('COINGECKO_API_KEY')
    headers = {}
    if api_key:
        headers['x-cg-demo-api-key'] = api_key
        print("  🔑 Using CoinGecko API key")
    else:
        print("  ⚠️  No API key found, using free tier (may have limitations)")
    
    # Use the standard market_chart endpoint with days parameter
    # Get approximately 365 days of data (covers Jan 1, 2025 to current)
    url = "https://api.coingecko.com/api/v3/coins/bitcoin/market_chart"
    params = {
        'vs_currency': 'usd',
        'days': '365',  # Get last 365 days
        'interval': 'daily'
    }
    
    try:
        print("  📈 Fetching Bitcoin price data (last 365 days)...")
        response = requests.get(url, params=params, headers=headers)
        response.raise_for_status()
        
        data = response.json()
        
        # Extract price data
        prices = data['prices']
        
        # Convert to DataFrame
        btc_df = pd.DataFrame(prices, columns=['timestamp', 'price'])
        btc_df['datetime'] = pd.to_datetime(btc_df['timestamp'], unit='ms')
        btc_df = btc_df.set_index('datetime')
        btc_df = btc_df[['price']]
        btc_df.columns = ['BTC']
        
        # Resample to daily data and forward fill
        btc_df = btc_df.resample('D').last().fillna(method='ffill')
        
        print(f"  ✓ Downloaded Bitcoin data: {len(btc_df)} observations")
        print(f"  📅 Date range: {btc_df.index[0].strftime('%Y-%m-%d')} to {btc_df.index[-1].strftime('%Y-%m-%d')}")
        print(f"  💰 Price range: ${btc_df['BTC'].min():,.2f} - ${btc_df['BTC'].max():,.2f}")
        
        return btc_df
        
    except Exception as e:
        print(f"  ✗ Error downloading Bitcoin data: {e}")
        return None

def merge_btc_with_existing_data(btc_df):
    """Merge Bitcoin data with existing crypto data"""
    
    print("\n🔗 Merging Bitcoin data with existing crypto data...")
    
    try:
        # Load existing crypto data
        existing_data = pd.read_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices.csv', 
                                   index_col=0, parse_dates=True)
        
        print(f"  ✓ Loaded existing data: {len(existing_data.columns)} assets")
        
        # Merge Bitcoin data
        combined_data = existing_data.copy()
        
        # Align Bitcoin data with existing data index
        btc_aligned = btc_df.reindex(existing_data.index, method='nearest')
        btc_aligned = btc_aligned.fillna(method='ffill').fillna(method='bfill')
        
        # Add Bitcoin to the dataset
        combined_data['BTC'] = btc_aligned['BTC']
        
        # Save the updated dataset
        combined_data.to_csv('/Users/mfy/crypto-portfolio-analysis/data/crypto_prices_with_btc.csv')
        
        print(f"  ✓ Combined data saved: {len(combined_data.columns)} assets including Bitcoin")
        print(f"  📅 Date range: {combined_data.index[0]} to {combined_data.index[-1]}")
        
        return combined_data
        
    except Exception as e:
        print(f"  ✗ Error merging Bitcoin data: {e}")
        return None

def create_portfolios_with_btc(combined_data):
    """Create NX7 (ex-APTOS) and NX8 (with Bitcoin replacing APTOS) portfolios"""
    
    print("\n🏗️ Creating Portfolio Strategies...")
    
    # Filter data to analysis period
    start_date = pd.Timestamp('2025-01-02')
    end_date = pd.Timestamp('2025-09-20')
    data_filtered = combined_data[(combined_data.index >= start_date) & (combined_data.index <= end_date)].copy()
    
    print(f"  📊 Filtered to analysis period: {len(data_filtered)} observations")
    
    # Calculate returns
    returns = data_filtered.pct_change().dropna()
    
    # Strategy 1: NX7 Portfolio (ex-APTOS) - 7 assets equal weight
    nx7_assets = [col for col in returns.columns if col not in ['APTOS', 'BTC']]
    nx7_returns_data = returns[nx7_assets]
    nx7_weights = np.array([1/len(nx7_assets)] * len(nx7_assets))
    nx7_returns = nx7_returns_data.dot(nx7_weights)
    nx7_returns.name = "NX7 Portfolio (ex-APTOS)"
    
    # Strategy 2: NX8 Portfolio (with Bitcoin replacing APTOS) - 8 assets equal weight
    nx8_btc_assets = [col for col in returns.columns if col != 'APTOS']  # Include BTC, exclude APTOS
    nx8_btc_returns_data = returns[nx8_btc_assets]
    nx8_btc_weights = np.array([1/len(nx8_btc_assets)] * len(nx8_btc_assets))
    nx8_btc_returns = nx8_btc_returns_data.dot(nx8_btc_weights)
    nx8_btc_returns.name = "NX8 Portfolio (with Bitcoin)"
    
    print(f"  ✅ NX7 Portfolio: {len(nx7_assets)} assets (ex-APTOS)")
    print(f"     Assets: {', '.join(nx7_assets)}")
    print(f"  ✅ NX8 Portfolio: {len(nx8_btc_assets)} assets (Bitcoin replacing APTOS)")
    print(f"     Assets: {', '.join(nx8_btc_assets)}")
    
    return nx7_returns, nx8_btc_returns, returns

def create_comparison_tearsheet(nx7_returns, nx8_btc_returns):
    """Create quantstats tearsheet comparing NX7 vs NX8 (with Bitcoin)"""
    
    print("\n📊 Creating NX7 vs NX8 (with Bitcoin) Comparison Tearsheet...")
    
    try:
        qs.reports.html(
            nx7_returns,
            benchmark=nx8_btc_returns,
            output='/Users/mfy/crypto-portfolio-analysis/data/NX7_vs_NX8_Bitcoin_tearsheet.html',
            title='NX7 (ex-APTOS) vs NX8 (with Bitcoin) Portfolio Comparison - Jan 2 - Sep 20, 2025',
            download_filename='NX7_vs_NX8_Bitcoin_tearsheet.html'
        )
        print("  ✓ Generated: NX7_vs_NX8_Bitcoin_tearsheet.html")
        return True
    except Exception as e:
        print(f"  ✗ Error generating comparison tearsheet: {e}")
        return False

def customize_html_header():
    """Customize the HTML file header"""
    
    print("\n🎨 Customizing HTML header...")
    
    file_path = '/Users/mfy/crypto-portfolio-analysis/data/NX7_vs_NX8_Bitcoin_tearsheet.html'
    
    try:
        with open(file_path, 'r', encoding='utf-8') as file:
            content = file.read()
        
        # Replace generic titles
        content = content.replace('<title>Tearsheet</title>', '<title>NX7 vs NX8 (Bitcoin) Portfolio Comparison</title>')
        content = content.replace('<title>Strategy Tearsheet</title>', '<title>NX7 vs NX8 (Bitcoin) Portfolio Comparison</title>')
        
        # Update main headers
        if 'NX7 vs NX8 (Bitcoin)' not in content:
            content = content.replace('<h1>Strategy Tearsheet</h1>', '<h1>NX7 vs NX8 (Bitcoin) Portfolio Comparison</h1>')
            content = content.replace('<h1>Tearsheet</h1>', '<h1>NX7 vs NX8 (Bitcoin) Portfolio Comparison</h1>')
        
        with open(file_path, 'w', encoding='utf-8') as file:
            file.write(content)
            
        print("  ✓ Customized HTML header")
        
    except Exception as e:
        print(f"  ✗ Error customizing HTML file: {e}")

def generate_detailed_analysis(nx7_returns, nx8_btc_returns, returns):
    """Generate comprehensive comparison analysis"""
    
    print("\n📈 Generating Detailed Analysis...")
    
    # Performance metrics for both portfolios
    nx7_total_return = (nx7_returns + 1).cumprod().iloc[-1] - 1
    nx8_btc_total_return = (nx8_btc_returns + 1).cumprod().iloc[-1] - 1
    
    nx7_annual_return = nx7_returns.mean() * 252
    nx8_btc_annual_return = nx8_btc_returns.mean() * 252
    
    nx7_volatility = nx7_returns.std() * np.sqrt(252)
    nx8_btc_volatility = nx8_btc_returns.std() * np.sqrt(252)
    
    nx7_sharpe = (nx7_annual_return - 0.05) / nx7_volatility
    nx8_btc_sharpe = (nx8_btc_annual_return - 0.05) / nx8_btc_volatility
    
    nx7_max_dd = qs.stats.max_drawdown(nx7_returns)
    nx8_btc_max_dd = qs.stats.max_drawdown(nx8_btc_returns)
    
    nx7_calmar = nx7_annual_return / abs(nx7_max_dd) if nx7_max_dd != 0 else 0
    nx8_btc_calmar = nx8_btc_annual_return / abs(nx8_btc_max_dd) if nx8_btc_max_dd != 0 else 0
    
    # Relative metrics
    beta = nx7_returns.cov(nx8_btc_returns) / nx8_btc_returns.var()
    alpha = nx7_annual_return - (0.05 + beta * (nx8_btc_annual_return - 0.05))
    correlation = nx7_returns.corr(nx8_btc_returns)
    tracking_error = (nx7_returns - nx8_btc_returns).std() * np.sqrt(252)
    information_ratio = (nx7_annual_return - nx8_btc_annual_return) / tracking_error if tracking_error > 0 else 0
    
    # Bitcoin individual performance
    btc_returns = returns['BTC']
    btc_total_return = (btc_returns + 1).cumprod().iloc[-1] - 1
    btc_max_dd = qs.stats.max_drawdown(btc_returns)
    btc_volatility = btc_returns.std() * np.sqrt(252)
    btc_annual_return = btc_returns.mean() * 252
    btc_sharpe = (btc_annual_return - 0.05) / btc_volatility
    
    # APTOS for comparison (what was originally in NX8)
    aptos_returns = returns['APTOS']
    aptos_total_return = (aptos_returns + 1).cumprod().iloc[-1] - 1
    aptos_max_dd = qs.stats.max_drawdown(aptos_returns)
    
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
        'NX8 Portfolio (with Bitcoin)': [
            f'{nx8_btc_total_return*100:.2f}',
            f'{nx8_btc_annual_return*100:.2f}',
            f'{nx8_btc_volatility*100:.2f}',
            f'{nx8_btc_sharpe:.2f}',
            f'{abs(nx8_btc_max_dd)*100:.2f}',
            f'{nx8_btc_calmar:.2f}',
            f'{(nx8_btc_returns > 0).mean()*100:.1f}'
        ],
        'Difference (NX7 - NX8_BTC)': [
            f'{(nx7_total_return - nx8_btc_total_return)*100:.2f}',
            f'{(nx7_annual_return - nx8_btc_annual_return)*100:.2f}',
            f'{(nx7_volatility - nx8_btc_volatility)*100:.2f}',
            f'{nx7_sharpe - nx8_btc_sharpe:.2f}',
            f'{(abs(nx7_max_dd) - abs(nx8_btc_max_dd))*100:.2f}',
            f'{nx7_calmar - nx8_btc_calmar:.2f}',
            f'{((nx7_returns > 0).mean() - (nx8_btc_returns > 0).mean())*100:.1f}'
        ]
    }
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('/Users/mfy/crypto-portfolio-analysis/data/NX7_vs_NX8_Bitcoin_comparison.csv', index=False)
    
    print("\n" + "="*110)
    print("NX7 (ex-APTOS) vs NX8 (with BITCOIN) PORTFOLIO COMPARISON")
    print("="*110)
    print(summary_df.to_string(index=False))
    
    # Performance differential analysis
    performance_diff = (nx7_total_return - nx8_btc_total_return) * 100
    winner = "NX7 (ex-APTOS)" if performance_diff > 0 else "NX8 (with Bitcoin)"
    
    print(f"\n🏆 PERFORMANCE WINNER: {winner}")
    print("-" * 80)
    if performance_diff > 0:
        print(f"  NX7 outperforms by {performance_diff:.2f}% total return")
    else:
        print(f"  NX8 (Bitcoin) outperforms by {abs(performance_diff):.2f}% total return")
    
    print(f"\n📊 INDIVIDUAL ASSET COMPARISON:")
    print("-" * 80)
    print(f"Bitcoin (BTC) Performance:")
    print(f"  • Total Return: {btc_total_return*100:.2f}%")
    print(f"  • Annual Return: {btc_annual_return*100:.2f}%")
    print(f"  • Volatility: {btc_volatility*100:.2f}%")
    print(f"  • Sharpe Ratio: {btc_sharpe:.2f}")
    print(f"  • Max Drawdown: {abs(btc_max_dd)*100:.2f}%")
    print(f"  • Weight in NX8: 12.50%")
    
    print(f"\nAPTOS (Replaced Asset) Performance:")
    print(f"  • Total Return: {aptos_total_return*100:.2f}%")
    print(f"  • Max Drawdown: {abs(aptos_max_dd)*100:.2f}%")
    print(f"  • Previous Weight in NX8: 12.50%")
    
    print(f"\n🔍 RELATIVE PERFORMANCE METRICS (NX7 vs NX8_BTC):")
    print("-" * 80)
    print(f"  • Alpha (Annual): {alpha*100:.2f}%")
    print(f"  • Beta: {beta:.2f}")
    print(f"  • Correlation: {correlation:.3f}")
    print(f"  • Tracking Error: {tracking_error*100:.2f}%")
    print(f"  • Information Ratio: {information_ratio:.2f}")
    
    print(f"\n💡 STRATEGIC INSIGHTS:")
    print("-" * 80)
    btc_vs_aptos_improvement = btc_total_return - aptos_total_return
    print(f"  ✅ Bitcoin vs APTOS: {btc_vs_aptos_improvement*100:+.2f}% performance difference")
    print(f"  📈 Portfolio Impact: {'Positive' if nx8_btc_total_return > nx7_total_return else 'Negative'} for adding Bitcoin")
    
    sharpe_comparison = "better" if nx8_btc_sharpe > nx7_sharpe else "worse"
    print(f"  📊 Risk-Adjusted Performance: NX8 (Bitcoin) is {sharpe_comparison} than NX7")
    
    dd_comparison = "lower" if abs(nx8_btc_max_dd) < abs(nx7_max_dd) else "higher"
    print(f"  🛡️ Risk Management: NX8 (Bitcoin) has {dd_comparison} max drawdown than NX7")
    
    return summary_df, {
        'performance_diff': performance_diff,
        'winner': winner,
        'alpha': alpha,
        'information_ratio': information_ratio,
        'btc_performance': btc_total_return * 100
    }

def main():
    """Main execution function"""
    
    print("🚀 BITCOIN PORTFOLIO ANALYSIS")
    print("="*80)
    print("1. Download Bitcoin data from CoinGecko")
    print("2. Create NX8 portfolio with Bitcoin replacing APTOS")
    print("3. Compare NX7 (ex-APTOS) vs NX8 (with Bitcoin)")
    print("="*80)
    
    # Step 1: Download Bitcoin data
    btc_data = download_bitcoin_data()
    if btc_data is None:
        print("❌ Failed to download Bitcoin data. Exiting.")
        return
    
    # Step 2: Merge with existing data
    combined_data = merge_btc_with_existing_data(btc_data)
    if combined_data is None:
        print("❌ Failed to merge Bitcoin data. Exiting.")
        return
    
    # Step 3: Create portfolios
    nx7_returns, nx8_btc_returns, returns = create_portfolios_with_btc(combined_data)
    
    # Step 4: Generate tearsheet comparison
    success = create_comparison_tearsheet(nx7_returns, nx8_btc_returns)
    
    if success:
        # Customize HTML
        customize_html_header()
        
        # Generate detailed analysis
        summary_df, metrics = generate_detailed_analysis(nx7_returns, nx8_btc_returns, returns)
        
        print("\n" + "="*80)
        print("🎉 BITCOIN PORTFOLIO ANALYSIS COMPLETE")
        print("="*80)
        print("📋 Generated Files:")
        print("  🌐 NX7_vs_NX8_Bitcoin_tearsheet.html (interactive comparison)")
        print("  📄 NX7_vs_NX8_Bitcoin_comparison.csv (detailed metrics)")
        print("  💾 crypto_prices_with_btc.csv (updated price data)")
        
        print(f"\n🏆 FINAL VERDICT:")
        print(f"  Winner: {metrics['winner']}")
        print(f"  Performance Gap: {abs(metrics['performance_diff']):.2f}%")
        print(f"  Bitcoin Performance: {metrics['btc_performance']:.2f}%")
        print(f"  Information Ratio: {metrics['information_ratio']:.2f}")
        
        print(f"\n💡 RECOMMENDATION:")
        if metrics['performance_diff'] > 0:
            print("  📊 NX7 (ex-APTOS) strategy performs better")
            print("  💡 Consider staying with 7-asset diversified approach")
        else:
            print("  📊 NX8 (with Bitcoin) strategy performs better") 
            print("  💡 Consider adding Bitcoin to replace APTOS")
        
    else:
        print("❌ Failed to complete analysis")

if __name__ == "__main__":
    main()