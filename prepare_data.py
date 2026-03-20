import json
from pathlib import Path


def load_raw(path: str) -> list[dict]:
    with open(path) as f:
        return json.load(f)


def tool_to_qwen_format(tool: dict) -> dict:
    """Convert xlam tool schema to Qwen2.5 function calling format."""
    params = tool.get("parameters", {})
    properties = {}
    required = []

    for name, info in params.items():
        prop = {
            "type": info.get("type", "string"),
            "description": info.get("description", ""),
        }
        if "default" in info:
            prop["default"] = info["default"]
        properties[name] = prop
        if info.get("required", False):
            required.append(name)

    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


def build_system_prompt(tools: list[dict]) -> str:
    qwen_tools = [tool_to_qwen_format(t) for t in tools]
    tools_str = json.dumps(qwen_tools, ensure_ascii=False)
    return (
        "You are a helpful assistant with access to the following tools. "
        "When the user asks a question, call the appropriate tool(s) to answer it.\n\n"
        f"# Tools\n\n{tools_str}"
    )


def build_assistant_response(answers: list[dict]) -> str:
    parts = []
    for answer in answers:
        call = json.dumps(
            {"name": answer["name"], "arguments": answer["arguments"]},
            ensure_ascii=False,
        )
        parts.append(f"<tool_call>\n{call}\n</tool_call>")
    return "\n".join(parts)


def convert(item: dict) -> dict | None:
    try:
        tools = json.loads(item["tools"]) if isinstance(item["tools"], str) else item["tools"]
        answers = json.loads(item["answers"]) if isinstance(item["answers"], str) else item["answers"]
    except (json.JSONDecodeError, KeyError):
        return None

    if not tools or not answers:
        return None

    return {
        "messages": [
            {"role": "system", "content": build_system_prompt(tools)},
            {"role": "user", "content": item["query"]},
            {"role": "assistant", "content": build_assistant_response(answers)},
        ]
    }


def main():
    src = Path("xlam_function_calling_60k.json")
    dst = Path("xlam_prepared.jsonl")

    raw = load_raw(src)
    print(f"Loaded {len(raw)} records")

    converted, skipped = [], 0
    for item in raw:
        result = convert(item)
        if result:
            converted.append(result)
        else:
            skipped += 1

    with open(dst, "w") as f:
        for item in converted:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Saved {len(converted)} records to {dst} (skipped {skipped})")

    # Preview
    print("\n--- Sample ---")
    sample = converted[0]
    for msg in sample["messages"]:
        role = msg["role"].upper()
        content = msg["content"][:300] + "..." if len(msg["content"]) > 300 else msg["content"]
        print(f"[{role}]\n{content}\n")


if __name__ == "__main__":
    main()
