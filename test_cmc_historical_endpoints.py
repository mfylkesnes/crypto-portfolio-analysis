from requests import Session
import json
import pprint
import os

def test_endpoint(endpoint_name, url, parameters):
    """Test a specific CMC endpoint"""
    print(f"\n{'='*60}")
    print(f"TESTING: {endpoint_name}")
    print(f"URL: {url}")
    print(f"PARAMS: {parameters}")
    print('='*60)
    
    api = os.environ["CMC_API_KEY"]
    
    headers = {
        'Accepts': 'application/json',
        'X-CMC_PRO_API_KEY': api
    }
    
    session = Session()
    session.headers.update(headers)
    
    try:
        response = session.get(url, params=parameters)
        
        if response.status_code == 200:
            info = json.loads(response.text)
            if 'data' in info and len(info['data']) > 0:
                print(f"✅ SUCCESS: Got {len(info['data'])} data points")
                if isinstance(info['data'], list):
                    dates = [item.get('update_time', item.get('timestamp', 'No timestamp')) 
                            for item in info['data'][:5]]  # First 5 dates
                    print(f"📅 Sample dates: {dates}")
                elif isinstance(info['data'], dict):
                    print("📊 Got dictionary data structure")
                return info
            else:
                print("⚠️  Empty data array")
                return None
        else:
            print(f"❌ HTTP Error: {response.status_code}")
            try:
                error_info = json.loads(response.text)
                print(f"Error details: {error_info}")
            except:
                print(f"Raw response: {response.text[:200]}")
            return None
            
    except Exception as e:
        print(f"❌ Exception: {e}")
        return None

def main():
    # Test various endpoints that might have historical data
    
    endpoints_to_test = [
        {
            'name': 'V1 Global Metrics Historical',
            'url': 'https://pro-api.coinmarketcap.com/v1/global-metrics/quotes/historical',
            'params': {'time_start': '2024-01-01', 'interval': 'daily', 'count': 100}
        },
        {
            'name': 'V2 Global Metrics Historical', 
            'url': 'https://pro-api.coinmarketcap.com/v2/global-metrics/quotes/historical',
            'params': {'time_start': '2024-01-01', 'interval': 'daily', 'count': 100}
        },
        {
            'name': 'V1 Cryptocurrency Quotes Historical',
            'url': 'https://pro-api.coinmarketcap.com/v1/cryptocurrency/quotes/historical',
            'params': {'symbol': 'BTC', 'time_start': '2024-01-01', 'interval': 'daily', 'count': 100}
        },
        {
            'name': 'V3 Index CMC20 Historical (confirmed working)',
            'url': 'https://pro-api.coinmarketcap.com/v3/index/cmc20-historical',
            'params': {'interval': 'daily', 'limit': 100}
        },
        {
            'name': 'V1 Index Historical (test)',
            'url': 'https://pro-api.coinmarketcap.com/v1/index/historical',
            'params': {'symbol': 'CMC20', 'interval': 'daily', 'count': 100}
        },
        {
            'name': 'V2 Index Historical (test)',
            'url': 'https://pro-api.coinmarketcap.com/v2/index/historical', 
            'params': {'symbol': 'CMC20', 'interval': 'daily', 'count': 100}
        },
        {
            'name': 'V1 Cryptocurrency OHLCV Historical',
            'url': 'https://pro-api.coinmarketcap.com/v1/cryptocurrency/ohlcv/historical',
            'params': {'symbol': 'BTC', 'time_start': '2024-01-01', 'interval': 'daily', 'count': 100}
        }
    ]
    
    working_endpoints = []
    
    for endpoint in endpoints_to_test:
        result = test_endpoint(
            endpoint['name'], 
            endpoint['url'], 
            endpoint['params']
        )
        
        if result:
            working_endpoints.append(endpoint['name'])
    
    print(f"\n{'='*60}")
    print("SUMMARY")
    print('='*60)
    print(f"✅ Working endpoints: {len(working_endpoints)}")
    for name in working_endpoints:
        print(f"  - {name}")
    
    if not working_endpoints:
        print("❌ No working endpoints found with substantial historical data")

if __name__ == "__main__":
    main()