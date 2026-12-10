import requests
import os


from dotenv import load_dotenv
from datetime import datetime, timedelta, timezone



BASE_URL = "https://apis.orbi.io/v1/departments"  # production

load_dotenv()
API_KEY = os.getenv('x-api-key')

headers = {
    "x-api-key": API_KEY,
    "accept": "application/json"
}

start = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
from_ms = int(start.timestamp() * 1000)

# List events (the docs describe this as "all events given a date")
response = requests.get(
    f"{BASE_URL}/activities",
    headers=headers,
    params={"from": from_ms, "interval": "day"},
    timeout=10,
)

response.raise_for_status()
 
payload = response.json()
print(payload)
print(type(payload))

for event in payload:
    event_info = f"TITLE: {event['title']}. DESCRIPTION: {event['description']}. LOCATION: {event['location']}"
    print(event_info)
    print(type(event_info))