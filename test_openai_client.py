from openai import OpenAI

# Initialize the official OpenAI client, but point it to your cluster!
client = OpenAI(
    base_url="https://spirits-mixture-parliament-establish.trycloudflare.com/v1",
    api_key="sk-not-needed-for-custom-servers"  
)

print("Sending request using the official OpenAI library...\n")

try:
    response = client.chat.completions.create(
        model="Mistral-Small-22B-Instruct",
        messages=[
            {"role": "user", "content": "Can you write an 200 words essay about RAG Systems in Legal Domian"}
        ],
        temperature=0.1
    )

    print("Assistant:")
    print(response.choices[0].message.content)
except Exception as e:
    print(f"Error: {e}")
