#!/usr/bin/env python3
"""
CoinMarketCap Benchmark Data Retrieval Script
Creates CMC20 and CMC100 market cap weighted indices from top cryptocurrencies
Fetches historical price data and constructs benchmark indices for comparison
"""

import requests
import pandas as pd
import numpy as np
from datetime import datetime, timezone
import time
import json
import os

# Configuration
CMC_API_KEY = os.environ["CMC_API_KEY"]
BASE_URL = "https://pro-api.coinmarketcap.com"

# API Endpoints
LISTINGS_ENDPOINT = "/v1/cryptocurrency/listings/latest"
HISTORICAL_ENDPOINT = "/v2/cryptocurrency/ohlcv/historical"
QUOTES_ENDPOINT = "/v2/cryptocurrency/quotes/historical"

def get_timestamp_2025():
    """Get Unix timestamp for 2025-01-01 00:00:00 UTC"""
    dt = datetime(2025, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
    return int(dt.timestamp())

def fetch_cmc_index_data(endpoint, index_name):
    """
    Fetch historical index data from CoinMarketCap API
    
    Args:
        endpoint (str): API endpoint path
        index_name (str): Name of the index (for logging)
    
    Returns:
        dict: API response data or None if failed
    """
    url = f"{BASE_URL}{endpoint}"
    
    # Parameters
    params = {
        'time_start': get_timestamp_2025(),
        'interval': 'daily'
    }
    
    headers = {
        'X-CMC_PRO_API_KEY': CMC_API_KEY,
        'Accept': 'application/json',
        'Content-Type': 'application/json'
    }
    
    try:
        print(f"Fetching {index_name} data...")
        print(f"URL: {url}")
        print(f"Parameters: {params}")
        print(f"Start timestamp: {params['time_start']} ({datetime.fromtimestamp(params['time_start'], tz=timezone.utc)})")
        
        response = requests.get(url, headers=headers, params=params)
        
        print(f"Response status: {response.status_code}")
        
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Successfully fetched {index_name} data")
            
            # Check if we have data points
            if 'data' in data and data['data']:
                print(f"📊 Retrieved {len(data['data'])} data points for {index_name}")
                return data
            else:
                print(f"⚠️ No data points found in response for {index_name}")
                return data
        else:
            print(f"❌ Error fetching {index_name}: {response.status_code}")
            print(f"Response: {response.text}")
            return None
            
    except requests.exceptions.RequestException as e:
        print(f"❌ Request error for {index_name}: {e}")
        return None
    except json.JSONDecodeError as e:
        print(f"❌ JSON decode error for {index_name}: {e}")
        return None

def process_index_data(raw_data, index_name):
    """
    Process raw CMC index data into a clean DataFrame
    
    Args:
        raw_data (dict): Raw API response
        index_name (str): Name of the index
    
    Returns:
        pd.DataFrame: Processed data with datetime index
    """
    if not raw_data or 'data' not in raw_data:
        print(f"No data to process for {index_name}")
        return pd.DataFrame()
    
    data_points = raw_data['data']
    
    if not data_points:
        print(f"Empty data array for {index_name}")
        return pd.DataFrame()
    
    # Extract data points
    processed_data = []
    for point in data_points:
        processed_data.append({
            'timestamp': point.get('timestamp'),
            'value': point.get('value'),
            'datetime': pd.to_datetime(point.get('timestamp'))
        })
    
    # Convert to DataFrame
    df = pd.DataFrame(processed_data)
    
    if df.empty:
        print(f"No valid data points for {index_name}")
        return df
    
    # Set datetime as index
    df = df.set_index('datetime')
    df = df.sort_index()
    
    # Rename value column to index name
    df = df.rename(columns={'value': f'{index_name}_value'})
    
    # Drop timestamp column as we have datetime index
    df = df.drop('timestamp', axis=1, errors='ignore')
    
    print(f"📊 Processed {len(df)} data points for {index_name}")
    print(f"Date range: {df.index[0]} to {df.index[-1]}")
    
    return df

def calculate_benchmark_returns(price_data):
    """
    Calculate returns for benchmark indices
    
    Args:
        price_data (pd.DataFrame): Price data with datetime index
    
    Returns:
        pd.DataFrame: DataFrame with returns
    """
    returns_data = price_data.pct_change().dropna()
    
    print(f"Calculated returns for {len(returns_data)} trading periods")
    return returns_data

def save_benchmark_data(cmc20_data, cmc100_data):
    """
    Save benchmark data to CSV files
    
    Args:
        cmc20_data (pd.DataFrame): CMC20 data
        cmc100_data (pd.DataFrame): CMC100 data
    """
    data_dir = "/Users/mfy/crypto-portfolio-analysis/data"
    
    # Save price data
    if not cmc20_data.empty:
        cmc20_path = f"{data_dir}/cmc20_benchmark_prices.csv"
        cmc20_data.to_csv(cmc20_path)
        print(f"💾 CMC20 data saved to {cmc20_path}")
    
    if not cmc100_data.empty:
        cmc100_path = f"{data_dir}/cmc100_benchmark_prices.csv"
        cmc100_data.to_csv(cmc100_path)
        print(f"💾 CMC100 data saved to {cmc100_path}")
    
    # Combine both indices for comparison
    if not cmc20_data.empty and not cmc100_data.empty:
        combined_data = cmc20_data.join(cmc100_data, how='outer')
        combined_path = f"{data_dir}/benchmark_indices_combined.csv"
        combined_data.to_csv(combined_path)
        print(f"💾 Combined benchmark data saved to {combined_path}")
        
        # Calculate and save returns
        benchmark_returns = calculate_benchmark_returns(combined_data)
        returns_path = f"{data_dir}/benchmark_returns.csv"
        benchmark_returns.to_csv(returns_path)
        print(f"💾 Benchmark returns saved to {returns_path}")

def display_benchmark_summary(cmc20_data, cmc100_data):
    """
    Display summary statistics for benchmark data
    
    Args:
        cmc20_data (pd.DataFrame): CMC20 data
        cmc100_data (pd.DataFrame): CMC100 data
    """
    print("\n" + "="*60)
    print("BENCHMARK DATA SUMMARY")
    print("="*60)
    
    for name, data in [("CMC20", cmc20_data), ("CMC100", cmc100_data)]:
        if data.empty:
            print(f"{name}: No data available")
            continue
            
        value_col = f"{name}_value"
        if value_col in data.columns:
            start_value = data[value_col].iloc[0]
            end_value = data[value_col].iloc[-1]
            total_return = (end_value / start_value) - 1
            
            print(f"\n{name} Index:")
            print(f"  Period: {data.index[0]} to {data.index[-1]}")
            print(f"  Trading days: {len(data)}")
            print(f"  Start value: {start_value:,.2f}")
            print(f"  End value: {end_value:,.2f}")
            print(f"  Total return: {total_return:.2%}")
            
            # Calculate volatility if we have enough data
            if len(data) > 1:
                returns = data[value_col].pct_change().dropna()
                if len(returns) > 0:
                    volatility = returns.std() * np.sqrt(252)  # Annualized
                    print(f"  Annualized volatility: {volatility:.2%}")

def main():
    """Main benchmark data fetching function"""
    print("Starting CoinMarketCap Benchmark Data Retrieval...")
    print("=" * 70)
    
    print(f"🕐 Start timestamp: {get_timestamp_2025()} (2025-01-01 00:00:00 UTC)")
    
    # Fetch CMC20 data
    print("\n" + "="*40)
    print("FETCHING CMC20 INDEX DATA")
    print("="*40)
    
    cmc20_raw = fetch_cmc_index_data(CMC20_ENDPOINT, "CMC20")
    time.sleep(1)  # Rate limiting
    
    # Fetch CMC100 data
    print("\n" + "="*40)
    print("FETCHING CMC100 INDEX DATA")
    print("="*40)
    
    cmc100_raw = fetch_cmc_index_data(CMC100_ENDPOINT, "CMC100")
    
    # Process the data
    print("\n" + "="*40)
    print("PROCESSING DATA")
    print("="*40)
    
    cmc20_data = process_index_data(cmc20_raw, "CMC20")
    cmc100_data = process_index_data(cmc100_raw, "CMC100")
    
    # Save data
    print("\n" + "="*40)
    print("SAVING DATA")
    print("="*40)
    
    save_benchmark_data(cmc20_data, cmc100_data)
    
    # Display summary
    display_benchmark_summary(cmc20_data, cmc100_data)
    
    print(f"\n" + "="*70)
    print("BENCHMARK DATA RETRIEVAL COMPLETE")
    print("="*70)
    
    if not cmc20_data.empty or not cmc100_data.empty:
        print("✅ Successfully retrieved benchmark data")
        print("📁 Files saved in data/ directory:")
        if not cmc20_data.empty:
            print("   - cmc20_benchmark_prices.csv")
        if not cmc100_data.empty:
            print("   - cmc100_benchmark_prices.csv")
        if not cmc20_data.empty and not cmc100_data.empty:
            print("   - benchmark_indices_combined.csv")
            print("   - benchmark_returns.csv")
    else:
        print("❌ No benchmark data was successfully retrieved")

if __name__ == "__main__":
    main()