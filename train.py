import unsloth
import torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from unsloth import FastLanguageModel


# ── Config ────────────────────────────────────────────────────────────────────

MODEL_NAME   = "/home/david/.cache/huggingface/hub/models--unsloth--Qwen2.5-7B-Instruct-bnb-4bit/snapshots/bdd404162d94997f390efbfa660eb3f21cbbc81d"
DATA_PATH    = "xlam_prepared.jsonl"
OUTPUT_DIR   = "output/qwen2.5-7b-xlam"
MAX_SEQ_LEN  = 512

LORA_R       = 16
LORA_ALPHA   = 32
LORA_DROPOUT = 0.0

BATCH_SIZE   = 1
GRAD_ACCUM   = 4      # effective batch = 8
EPOCHS       = 1
LR           = 2e-4
WARMUP_RATIO = 0.05

# ── Model & Tokenizer ─────────────────────────────────────────────────────────

model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=MODEL_NAME,
    max_seq_length=MAX_SEQ_LEN,
    dtype=torch.bfloat16,
    load_in_4bit=True,
)

model = FastLanguageModel.get_peft_model(
    model,
    r=LORA_R,
    lora_alpha=LORA_ALPHA,
    lora_dropout=LORA_DROPOUT,
    target_modules=[
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
    bias="none",
    use_gradient_checkpointing="unsloth",
    random_state=42,
)

# ── Dataset ───────────────────────────────────────────────────────────────────

dataset = load_dataset("json", data_files=DATA_PATH, split="train")

def apply_chat_template(examples):
    texts = [
        tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=False,
        )
        for msgs in examples["messages"]
    ]
    return {"text": texts}

dataset = dataset.map(apply_chat_template, batched=True, remove_columns=["messages"])
dataset = dataset.select(range(16384))
print(f"Dataset size: {len(dataset)}")

# ── Trainer ───────────────────────────────────────────────────────────────────

training_args = SFTConfig(
    output_dir=OUTPUT_DIR,
    num_train_epochs=EPOCHS,
    per_device_train_batch_size=BATCH_SIZE,
    gradient_accumulation_steps=GRAD_ACCUM,
    learning_rate=LR,
    warmup_ratio=WARMUP_RATIO,
    lr_scheduler_type="cosine",
    bf16=True,
    logging_steps=10,
    save_strategy="epoch",
    dataset_text_field="text",
    max_seq_length=MAX_SEQ_LEN,
    packing=True,
)

trainer = SFTTrainer(
    model=model,
    tokenizer=tokenizer,
    train_dataset=dataset,
    args=training_args,
)

# ── Train ─────────────────────────────────────────────────────────────────────

print("Starting training...")
trainer.train()

# ── Save ──────────────────────────────────────────────────────────────────────

model.save_pretrained(OUTPUT_DIR)
tokenizer.save_pretrained(OUTPUT_DIR)
print(f"Model saved to {OUTPUT_DIR}")
