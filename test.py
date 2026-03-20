# test.py
from openai import OpenAI
import json

client = OpenAI(base_url="http://localhost:8000/v1", api_key="dummy")

tools = [{"name": "live_giveaways_by_type", "description": "Retrieve live giveaways from the GamerPower API based on the specified type.", "parameters": {"type": {"description": "The type of giveaways to retrieve (e.g., game, loot, beta).", "type": "string", "default": "game"}}}]

response = client.chat.completions.create(
    model="/home/david/Documents/python/laboratory/machine-learning/deep-learning/semantic_parsing/text/qwen-parse/output/qwen2.5-7b-xlam-W4A16",  # 모델명 확인 필요
    messages=[
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to the following tools. "
                "When the user asks a question, call the appropriate tool(s) to answer it.\n\n"
                f"# Tools\n\n{json.dumps([{'type': 'function', 'function': t} for t in tools], ensure_ascii=False)}"
            )
        },
        {"role": "user", "content": "Where can I find live giveaways for beta access and games?"},
    ],
    max_tokens=256,
)
print(response.choices[0].message.content)