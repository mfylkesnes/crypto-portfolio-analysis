from requests import Session
from requests.exceptions import ConnectionError, Timeout, TooManyRedirects
import json
import os

url = 'https://pro-api.coinmarketcap.com/v3/index/cmc100-historical'

parameters = {
  'interval': 'daily',
  'limit': 500
}

headers = {
  'Accepts': 'application/json',
  'X-CMC_PRO_API_KEY': os.environ["CMC_API_KEY"],
}

session = Session()
session.headers.update(headers)

try:
    response = session.get(url, params=parameters)
    data = json.loads(response.text)
    print(json.dumps(data, indent=2))  # pretty print
except (ConnectionError, Timeout, TooManyRedirects) as e:
    print(e)