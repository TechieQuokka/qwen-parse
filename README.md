# Qwen2.5-7B Function Calling Fine-tuning (xLAM)

Qwen2.5-7B-Instruct 모델을 xLAM 데이터셋으로 function calling(tool use)에 특화되도록 파인튜닝한 프로젝트.

---

## 파이프라인 개요

```
xlam_60k.json
    │
    ▼
prepare_data.py      xLAM 원본 → Qwen 채팅 템플릿 형식(JSONL) 변환
    │
    ▼
train.py             LoRA SFT 학습 (Unsloth + 4bit)
    │
    ▼
evaluate.py          평가 (100샘플, tool call 정확도 측정)
    │
    ▼
merge_and_save.py    LoRA 어댑터 → float16 베이스에 머지
    │
    ▼
quantize_awq.py      W4A16 GPTQ 양자화 (llm-compressor)
    │
    ▼
test.py              vLLM OpenAI 호환 서버 동작 확인
```

---

## 학습 설정

| 항목 | 값 |
|------|-----|
| Base model | `unsloth/Qwen2.5-7B-Instruct-bnb-4bit` |
| Dataset | xLAM function calling 60k |
| 학습 샘플 수 | 16,384개 |
| Epochs | 1 |
| LoRA rank (r) | 16 |
| LoRA alpha | 32 |
| Target modules | q/k/v/o\_proj, gate/up/down\_proj |
| Batch size | 1 (gradient accumulation 4 → effective 4) |
| Learning rate | 2e-4 (cosine, warmup 5%) |
| Max sequence length | 512 |
| Precision | bfloat16 |
| Optimizer | AdamW (Unsloth) |
| Total steps | 3,484 |

---

## 학습 결과 (Training Loss)

| Step | Loss |
|------|------|
| 10 | 1.715 |
| 50 | 0.681 |
| 100 | 0.513 |
| 200 | 0.492 |
| 500 | ~0.40 |
| 1000 | ~0.28 |
| 2000 | ~0.19 |
| 3480 | **0.127** |

초기 loss 1.715 → 최종 loss 0.127 (약 **92.6% 감소**)

---

## 평가 결과

`evaluate.py` — 100개 랜덤 샘플 (seed=42) 기준

| 지표 | 점수 |
|------|------|
| 파싱 성공률 | **100.0%** (100/100) |
| Tool name 정확도 | **99.0%** (99/100) |
| Arguments 정확도 | **83.0%** (83/100) |
| **Exact match** | **83.0%** (83/100) |

### 단일 vs 다중 tool call 분석

| 유형 | 샘플 수 | Exact match |
|------|---------|-------------|
| Single tool call | 44 | 88.6% (39/44) |
| Multi tool call | 56 | 78.6% (44/56) |

모든 응답이 `<tool_call>...</tool_call>` 형식으로 올바르게 파싱됨 (파싱 성공률 100%).
다중 tool call에서 arguments 불일치가 주요 실패 원인.

---

## 출력물

| 경로 | 내용 |
|------|------|
| `output/qwen2.5-7b-xlam/` | LoRA 어댑터 |
| `output/qwen2.5-7b-xlam-merged/` | 머지된 float16 모델 |
| `output/qwen2.5-7b-xlam-W4A16/` | W4A16 GPTQ 양자화 모델 (vLLM 서빙용) |
| `eval_results.json` | 100샘플 평가 상세 결과 |

---

## vLLM 서버 실행

```bash
python -m vllm.entrypoints.openai.api_server \
  --model output/qwen2.5-7b-xlam-W4A16 \
  --dtype float16 \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096 \
  --host 0.0.0.0 \
  --port 8000
```

서버 실행 후 동작 확인:

```bash
python test.py
```

---

## Tool call 형식

모델은 다음 형식으로 tool call을 출력합니다:

```
<tool_call>
{"name": "function_name", "arguments": {"param1": "value1", "param2": "value2"}}
</tool_call>
```

다중 호출 시 여러 블록을 순서대로 출력합니다.

---

## 환경

```
unsloth[cu124]
torch
transformers
datasets
trl
peft
bitsandbytes
accelerate
```
