import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from flask import Flask, request, jsonify
import sys

app = Flask(__name__)

MODEL_PATH = "/SASTRA-NEW-CLUSTER/users/vcproj/ShavrdGPT/127015_new/models/Mistral-Small-22B-Instruct"

print("Loading Mistral-22B into GPU 3...")
try:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        device_map="auto",
        torch_dtype=torch.bfloat16,
        trust_remote_code=True
    )
    print("Model loaded successfully on port 8005!")
except Exception as e:
    print(f"Error loading model: {e}")
    sys.exit(1)

@app.route("/v1/chat/completions", methods=["POST"])
def chat_completions():
    data = request.json
    messages = data.get("messages", [])
    
    # Format messages for Mistral Instruct
    prompt = ""
    for msg in messages:
        if msg["role"] == "system":
            prompt += f"[INST] System: {msg['content']} "
        elif msg["role"] == "user":
            prompt += f"\n\nUser: {msg['content']} [/INST]"
            
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    
    with torch.no_grad():
        outputs = model.generate(
            **inputs, 
            max_new_tokens=data.get("max_tokens", 512),
            temperature=data.get("temperature", 0.0),
            do_sample=False
        )
        
    generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
    
    return jsonify({
        "id": "chatcmpl-custom",
        "object": "chat.completion",
        "model": "Mistral-Small-22B-Instruct",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": generated_text
            },
            "finish_reason": "stop"
        }]
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8005)
