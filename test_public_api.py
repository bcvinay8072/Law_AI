import requests

# Paste your public Cloudflare URL here:
PUBLIC_URL = "https://spirits-mixture-parliament-establish.trycloudflare.com"

print(f"Connecting to {PUBLIC_URL}...\n")

response = requests.post(
    f"{PUBLIC_URL}/v1/chat/completions",
    json={
        "messages": [
            {"role": "system", "content": "You are a highly intelligent legal assistant. Keep answers brief."},
            {"role": "user", "content": "What is the primary purpose of an NDA?"}
        ],
        "max_tokens": 150,
        "temperature": 0.1
    }
)

if response.status_code == 200:
    print("Assistant:")
    print(response.json()["choices"][0]["message"]["content"])
else:
    print(f"Error {response.status_code}: {response.text}")
