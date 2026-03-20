"""
evaluate.py — Tool-calling validation for fine-tuned Qwen2.5-7B-xLAM
순수 transformers + peft + bitsandbytes 사용 (unsloth 없음)

Usage:
    python evaluate.py                        # LoRA 어댑터만
    python evaluate.py --compare-base         # 베이스 모델과 비교
    python evaluate.py --n 200                # 샘플 수 변경 (기본 100)
    python evaluate.py --data other.json      # 다른 데이터셋
"""

import json
import re
import random
import argparse
from dataclasses import dataclass

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


# ── Config ────────────────────────────────────────────────────────────────────

LORA_DIR   = "output/qwen2.5-7b-xlam"
BASE_MODEL = (
    "/home/david/.cache/huggingface/hub/"
    "models--unsloth--Qwen2.5-7B-Instruct-bnb-4bit/snapshots/"
    "bdd404162d94997f390efbfa660eb3f21cbbc81d"
)
DATA_PATH  = "xlam_function_calling_60k.json"
SEED       = 42


# ── Data helpers ──────────────────────────────────────────────────────────────

def load_samples(path: str, n: int, seed: int) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    random.seed(seed)
    return random.sample(data, min(n, len(data)))


def parse_json_field(value) -> list | dict | None:
    if isinstance(value, (list, dict)):
        return value
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return None


def tool_to_qwen_format(tool: dict) -> dict:
    TYPE_MAP = {
        "str": "string", "int": "integer", "float": "number",
        "bool": "boolean", "list": "array", "dict": "object",
    }
    params = tool.get("parameters", {})
    properties, required = {}, []
    for name, info in params.items():
        raw_type = info.get("type", "string").split(",")[0].strip()
        prop = {
            "type": TYPE_MAP.get(raw_type, "string"),
            "description": info.get("description", ""),
        }
        if "default" in info:
            prop["default"] = info["default"]
        else:
            required.append(name)
        properties[name] = prop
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


def build_messages(item: dict) -> list[dict] | None:
    tools = parse_json_field(item.get("tools"))
    if not tools:
        return None
    qwen_tools = [tool_to_qwen_format(t) for t in tools]
    tools_str = json.dumps(qwen_tools, ensure_ascii=False)
    return [
        {
            "role": "system",
            "content": (
                "You are a helpful assistant with access to the following tools. "
                "When the user asks a question, call the appropriate tool(s) to answer it.\n\n"
                f"# Tools\n\n{tools_str}"
            ),
        },
        {"role": "user", "content": item["query"]},
    ]


# ── Parsing ───────────────────────────────────────────────────────────────────

def extract_tool_calls(text: str) -> list[dict]:
    """<tool_call>...</tool_call> 블록을 모두 파싱해서 반환."""
    pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    calls = []
    for match in pattern.finditer(text):
        try:
            calls.append(json.loads(match.group(1)))
        except json.JSONDecodeError:
            calls.append({"__parse_error__": match.group(1)})
    return calls


# ── Metrics ───────────────────────────────────────────────────────────────────

@dataclass
class SampleResult:
    sample_id: int
    query: str
    expected: list[dict]
    predicted: list[dict]
    raw_output: str
    parse_ok: bool
    name_correct: bool
    args_correct: bool
    exact_match: bool


def compare_calls(expected: list[dict], predicted: list[dict]) -> tuple[bool, bool, bool]:
    """(name_correct, args_correct, exact_match) 반환."""
    if len(expected) != len(predicted):
        return False, False, False

    name_ok = all(
        e.get("name") == p.get("name")
        for e, p in zip(expected, predicted)
    )

    def norm(v):
        return str(v).strip().lower()

    args_ok = True
    for e, p in zip(expected, predicted):
        e_args = e.get("arguments", {})
        p_args = p.get("arguments", {})
        if set(e_args.keys()) != set(p_args.keys()):
            args_ok = False
            break
        for k in e_args:
            if norm(e_args[k]) != norm(p_args.get(k, "")):
                args_ok = False
                break

    return name_ok, args_ok, (name_ok and args_ok)


# ── Model loading ─────────────────────────────────────────────────────────────

def load_base_model(model_path: str):
    """베이스 모델을 4bit로 로드."""
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return model, tokenizer


def load_lora_model(base_path: str, lora_path: str):
    """베이스 모델 위에 LoRA 어댑터를 올려서 로드."""
    model, tokenizer = load_base_model(base_path)
    model = PeftModel.from_pretrained(model, lora_path)
    model.eval()
    return model, tokenizer


# ── Inference ─────────────────────────────────────────────────────────────────

@torch.inference_mode()
def run_inference(model, tokenizer, messages: list[dict]) -> str:
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True)


# ── Evaluation loop ───────────────────────────────────────────────────────────

def evaluate(model, tokenizer, samples: list[dict]) -> list[SampleResult]:
    results = []
    for i, item in enumerate(samples):
        messages = build_messages(item)
        if messages is None:
            continue

        expected_raw = parse_json_field(item.get("answers", "[]")) or []
        raw_output = run_inference(model, tokenizer, messages)
        predicted = extract_tool_calls(raw_output)

        parse_ok = len(predicted) > 0 and all("__parse_error__" not in p for p in predicted)
        name_ok, args_ok, exact = compare_calls(expected_raw, predicted)

        results.append(SampleResult(
            sample_id=item.get("id", i),
            query=item["query"],
            expected=expected_raw,
            predicted=predicted,
            raw_output=raw_output,
            parse_ok=parse_ok,
            name_correct=name_ok,
            args_correct=args_ok,
            exact_match=exact,
        ))

        status = "✓" if exact else ("~" if name_ok else "✗")
        print(f"[{i+1:3}/{len(samples)}] {status}  {item['query'][:60]}")

    return results


# ── Report ────────────────────────────────────────────────────────────────────

def print_report(results: list[SampleResult], label: str = "Model"):
    n = len(results)
    parse_rate = sum(r.parse_ok     for r in results) / n * 100
    name_rate  = sum(r.name_correct for r in results) / n * 100
    args_rate  = sum(r.args_correct for r in results) / n * 100
    exact_rate = sum(r.exact_match  for r in results) / n * 100

    print(f"\n{'='*50}")
    print(f"  {label} — {n}개 샘플 평가 결과")
    print(f"{'='*50}")
    print(f"  파싱 성공률      : {parse_rate:5.1f}%  ({sum(r.parse_ok     for r in results)}/{n})")
    print(f"  Tool name 정확도 : {name_rate:5.1f}%  ({sum(r.name_correct for r in results)}/{n})")
    print(f"  Arguments 정확도 : {args_rate:5.1f}%  ({sum(r.args_correct for r in results)}/{n})")
    print(f"  Exact match      : {exact_rate:5.1f}%  ({sum(r.exact_match  for r in results)}/{n})")
    print(f"{'='*50}\n")

    failures = [r for r in results if not r.exact_match][:5]
    if failures:
        print("── 실패 케이스 샘플 (최대 5개) ──")
        for r in failures:
            print(f"\n[ID {r.sample_id}] {r.query}")
            print(f"  Expected : {json.dumps(r.expected,  ensure_ascii=False)}")
            print(f"  Got      : {json.dumps(r.predicted, ensure_ascii=False)}")


def save_results(results: list[SampleResult], path: str):
    out = [
        {
            "id":           r.sample_id,
            "query":        r.query,
            "expected":     r.expected,
            "predicted":    r.predicted,
            "raw_output":   r.raw_output,
            "parse_ok":     r.parse_ok,
            "name_correct": r.name_correct,
            "args_correct": r.args_correct,
            "exact_match":  r.exact_match,
        }
        for r in results
    ]
    with open(path, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(f"상세 결과 저장됨: {path}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n",            type=int,  default=100,                  help="샘플 수")
    parser.add_argument("--data",         type=str,  default=DATA_PATH)
    parser.add_argument("--compare-base", action="store_true",                     help="베이스 모델과 비교")
    parser.add_argument("--seed",         type=int,  default=SEED)
    parser.add_argument("--output",       type=str,  default="eval_results.json")
    args = parser.parse_args()

    samples = load_samples(args.data, args.n, args.seed)
    print(f"샘플 {len(samples)}개 로드 완료\n")

    # ── LoRA 모델 평가
    print(f"베이스 로딩: {BASE_MODEL}")
    print(f"LoRA 어댑터: {LORA_DIR}\n")
    model, tokenizer = load_lora_model(BASE_MODEL, LORA_DIR)
    lora_results = evaluate(model, tokenizer, samples)
    print_report(lora_results, label="Fine-tuned (LoRA)")
    save_results(lora_results, args.output)

    # ── 베이스 모델 비교 (옵션)
    if args.compare_base:
        print(f"\n베이스 모델만 로딩: {BASE_MODEL}\n")
        del model
        torch.cuda.empty_cache()

        base_model, base_tokenizer = load_base_model(BASE_MODEL)
        base_results = evaluate(base_model, base_tokenizer, samples)
        print_report(base_results, label="Base model")
        save_results(base_results, "eval_results_base.json")

        print("\n── 개선폭 ──")
        metrics = ["parse_ok", "name_correct", "args_correct", "exact_match"]
        labels  = ["파싱",     "Tool name",    "Arguments",    "Exact match"]
        for attr, lbl in zip(metrics, labels):
            lora_score = sum(getattr(r, attr) for r in lora_results) / len(lora_results) * 100
            base_score = sum(getattr(r, attr) for r in base_results) / len(base_results) * 100
            delta = lora_score - base_score
            sign  = "+" if delta >= 0 else ""
            print(f"  {lbl:12}: {base_score:.1f}% → {lora_score:.1f}%  ({sign}{delta:.1f}%p)")


if __name__ == "__main__":
    main()