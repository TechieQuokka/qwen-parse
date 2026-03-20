"""
quantize_awq.py — 머지된 모델을 W4A16 4bit로 양자화 (llm-compressor 사용)

결과물: output/qwen2.5-7b-xlam-W4A16/
  - vLLM에서 바로 서빙 가능
"""

import json
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from llmcompressor import oneshot
from llmcompressor.modifiers.quantization import GPTQModifier


# ── Config ────────────────────────────────────────────────────────────────────

MODEL   = "output/qwen2.5-7b-xlam-merged"
SAVE    = "output/qwen2.5-7b-xlam-W4A16"
CALIB_N = 128


# ── 캘리브레이션 데이터 ────────────────────────────────────────────────────────

def load_calib_data(path: str, tokenizer, n: int = 128):
    with open(path) as f:
        data = json.load(f)

    samples = []
    for item in data[:n]:
        tools = item.get("tools", "[]")
        if isinstance(tools, str):
            tools = json.loads(tools)
        tools_str = json.dumps(tools, ensure_ascii=False)

        messages = [
            {
                "role": "system",
                "content": (
                    "You are a helpful assistant with access to the following tools. "
                    "When the user asks a question, call the appropriate tool(s) to answer it.\n\n"
                    f"# Tools\n\n{tools_str}"
                ),
            },
            {"role": "user", "content": item["query"]},
            {"role": "assistant", "content": item["answers"]},
        ]
        text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        samples.append({"text": text})

    return Dataset.from_list(samples)


# ── Main ──────────────────────────────────────────────────────────────────────

print(f"[1/3] 모델 로딩: {MODEL}")
model = AutoModelForCausalLM.from_pretrained(
    MODEL,
    device_map="cpu",          # 모델은 CPU RAM에 올림
    torch_dtype="auto",
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)

print(f"[2/3] 캘리브레이션 데이터 로딩 ({CALIB_N}개)")
calib_dataset = load_calib_data("xlam_function_calling_60k.json", tokenizer, n=CALIB_N)

print("[3/3] W4A16 양자화 중...")
recipe = GPTQModifier(
    targets="Linear",
    scheme="W4A16",
    ignore=["lm_head"],
)

oneshot(
    model=model,
    dataset=calib_dataset,
    recipe=recipe,
    max_seq_length=512,
    num_calibration_samples=CALIB_N,
    output_dir=SAVE,
)

tokenizer.save_pretrained(SAVE)

print(f"\n완료! 양자화 모델 저장됨: {SAVE}")
print("\n다음 단계 — vLLM 서버 실행:")
print(f"  python -m vllm.entrypoints.openai.api_server \\")
print(f"    --model {SAVE} \\")
print(f"    --dtype float16 \\")
print(f"    --gpu-memory-utilization 0.85 \\")
print(f"    --max-model-len 4096 \\")
print(f"    --host 0.0.0.0 \\")
print(f"    --port 8000")