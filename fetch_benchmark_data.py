import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import json
import os

# CoinMarketCap API configuration
CMC_API_KEY = os.environ["CMC_API_KEY"]
CMC_BASE_URL = "https://pro-api.coinmarketcap.com"

def fetch_cmc20_historical(start_date="2025-01-01"):
    """Fetch CMC20 historical index data"""
    # Use specific start date for consistent results
    start_time = datetime.strptime(start_date, "%Y-%m-%d")
    start_timestamp = int(start_time.timestamp())
    
    url = f"{CMC_BASE_URL}/v3/index/cmc20-historical"
    headers = {
        'X-CMC_PRO_API_KEY': CMC_API_KEY,
        'Accept': 'application/json'
    }
    params = {
        'time_start': start_timestamp,
        'interval': 'daily',
        'limit': 300  # Get plenty of historical data
    }
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching CMC20 historical data: {e}")
        return None

def fetch_cmc100_historical(start_date="2025-01-01"):
    """Fetch CMC100 historical index data"""
    # Use specific start date for consistent results
    start_time = datetime.strptime(start_date, "%Y-%m-%d")
    start_timestamp = int(start_time.timestamp())
    
    url = f"{CMC_BASE_URL}/v3/index/cmc100-historical"
    headers = {
        'X-CMC_PRO_API_KEY': CMC_API_KEY,
        'Accept': 'application/json'
    }
    params = {
        'time_start': start_timestamp,
        'interval': 'daily',
        'limit': 300  # Get plenty of historical data
    }
    
    try:
        response = requests.get(url, headers=headers, params=params)
        response.raise_for_status()
        return response.json()
    except requests.exceptions.RequestException as e:
        print(f"Error fetching CMC100 historical data: {e}")
        return None

def process_historical_data(historical_data, index_name):
    """Process historical index data into a clean format"""
    if not historical_data or 'data' not in historical_data:
        return None
    
    processed_data = []
    for entry in historical_data['data']:
        processed_entry = {
            'date': entry['update_time'][:10],  # Extract date part (YYYY-MM-DD)
            'timestamp': entry['update_time'],
            'index_value': entry['value'],
            'index_name': index_name
        }
        
        # Add constituent information for the most recent entry
        if 'constituents' in entry:
            processed_entry['constituents'] = [
                {
                    'id': const['id'],
                    'symbol': const['symbol'],
                    'name': const['name'],
                    'weight': const['weight']
                } for const in entry['constituents']
            ]
        
        processed_data.append(processed_entry)
    
    return processed_data

def save_benchmark_data(cmc20_data, cmc100_data, output_dir="data"):
    """Save benchmark data to JSON and CSV files"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Save CMC20 data
    if cmc20_data:
        # Save as JSON for full data
        cmc20_json_file = os.path.join(output_dir, "cmc20_historical.json")
        with open(cmc20_json_file, 'w') as f:
            json.dump(cmc20_data, f, indent=2)
        print(f"CMC20 historical data saved to {cmc20_json_file}")
        
        # Save as CSV for easy analysis
        cmc20_df = pd.DataFrame([
            {
                'date': entry['date'],
                'index_value': entry['index_value'],
                'index_name': entry['index_name']
            } for entry in cmc20_data
        ])
        cmc20_csv_file = os.path.join(output_dir, "cmc20_historical.csv")
        cmc20_df.to_csv(cmc20_csv_file, index=False)
        print(f"CMC20 historical CSV saved to {cmc20_csv_file}")
    
    # Save CMC100 data
    if cmc100_data:
        # Save as JSON for full data
        cmc100_json_file = os.path.join(output_dir, "cmc100_historical.json")
        with open(cmc100_json_file, 'w') as f:
            json.dump(cmc100_data, f, indent=2)
        print(f"CMC100 historical data saved to {cmc100_json_file}")
        
        # Save as CSV for easy analysis
        cmc100_df = pd.DataFrame([
            {
                'date': entry['date'],
                'index_value': entry['index_value'],
                'index_name': entry['index_name']
            } for entry in cmc100_data
        ])
        cmc100_csv_file = os.path.join(output_dir, "cmc100_historical.csv")
        cmc100_df.to_csv(cmc100_csv_file, index=False)
        print(f"CMC100 historical CSV saved to {cmc100_csv_file}")

def main():
    print("Fetching CMC benchmark historical data...")
    
    # Fetch historical data from January 1, 2025
    print("Fetching CMC20 historical data from 2025-01-01...")
    cmc20_historical = fetch_cmc20_historical("2025-01-01")
    
    print("Fetching CMC100 historical data from 2025-01-01...")
    cmc100_historical = fetch_cmc100_historical("2025-01-01")
    
    # Process the data
    cmc20_data = None
    cmc100_data = None
    
    if cmc20_historical:
        print("Processing CMC20 data...")
        cmc20_data = process_historical_data(cmc20_historical, "CMC20")
    
    if cmc100_historical:
        print("Processing CMC100 data...")
        cmc100_data = process_historical_data(cmc100_historical, "CMC100")
    
    # Save the data
    if cmc20_data or cmc100_data:
        print("Saving benchmark data...")
        save_benchmark_data(cmc20_data, cmc100_data)
    
    # Print summary
    if cmc20_data:
        latest_cmc20 = cmc20_data[0]  # Most recent entry
        print(f"\nCMC20 Latest Index Value: {latest_cmc20['index_value']:.2f} (Date: {latest_cmc20['date']})")
        print(f"CMC20 Data Points Retrieved: {len(cmc20_data)}")
        
        if 'constituents' in latest_cmc20:
            print("Top 5 CMC20 constituents (latest):")
            for i, coin in enumerate(latest_cmc20['constituents'][:5]):
                print(f"  {i+1}. {coin['symbol']} ({coin['name']}): {coin['weight']:.2f}%")
    
    if cmc100_data:
        latest_cmc100 = cmc100_data[0]  # Most recent entry
        print(f"\nCMC100 Latest Index Value: {latest_cmc100['index_value']:.2f} (Date: {latest_cmc100['date']})")
        print(f"CMC100 Data Points Retrieved: {len(cmc100_data)}")
        
        if 'constituents' in latest_cmc100:
            print("Top 5 CMC100 constituents (latest):")
            for i, coin in enumerate(latest_cmc100['constituents'][:5]):
                print(f"  {i+1}. {coin['symbol']} ({coin['name']}): {coin['weight']:.2f}%")
    
    if not cmc20_data and not cmc100_data:
        print("No benchmark data was successfully retrieved.")

if __name__ == "__main__":
    main()