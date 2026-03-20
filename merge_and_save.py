"""
merge_and_save.py — LoRA 어댑터를 베이스 모델에 머지 후 저장

결과물: output/qwen2.5-7b-xlam-merged/
  - 머지된 float16 모델 (vLLM AWQ 재양자화 또는 직접 서빙 가능)
"""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel


# ── Config ────────────────────────────────────────────────────────────────────

BASE = "/home/david/.cache/huggingface/hub/models--Qwen--Qwen2.5-7B-Instruct"          # float16 베이스 (HF에서 자동 다운로드)
LORA = "output/qwen2.5-7b-xlam"            # 학습된 LoRA 어댑터
SAVE = "output/qwen2.5-7b-xlam-merged"     # 머지 결과 저장 경로


# ── Load ──────────────────────────────────────────────────────────────────────

print(f"[1/4] 베이스 모델 로딩: {BASE}")
print("      (첫 실행 시 ~14GB 다운로드 — 시간 걸릴 수 있어요)\n")

model = AutoModelForCausalLM.from_pretrained(
    BASE,
    torch_dtype=torch.float16,
    device_map="cpu",               # VRAM 부족하므로 CPU에서 머지
    trust_remote_code=True,
)
tokenizer = AutoTokenizer.from_pretrained(BASE, trust_remote_code=True)

# ── Merge ─────────────────────────────────────────────────────────────────────

print(f"[2/4] LoRA 어댑터 로딩: {LORA}")
model = PeftModel.from_pretrained(model, LORA)

print("[3/4] 머지 중... (10~20분 소요)\n")
model = model.merge_and_unload()

# ── Save ──────────────────────────────────────────────────────────────────────

print(f"[4/4] 저장 중: {SAVE}")
model.save_pretrained(SAVE, safe_serialization=True, max_shard_size="2GB")
tokenizer.save_pretrained(SAVE)

print(f"\n완료! 머지된 모델 저장됨: {SAVE}")
print("\n다음 단계 — vLLM 서버 실행:")
print(f"  python -m vllm.entrypoints.openai.api_server \\")
print(f"    --model {SAVE} \\")
print(f"    --dtype float16 \\")
print(f"    --gpu-memory-utilization 0.85 \\")
print(f"    --max-model-len 4096 \\")
print(f"    --host 0.0.0.0 \\")
print(f"    --port 8000")