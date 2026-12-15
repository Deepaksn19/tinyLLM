"""Train the reduced model FROM RANDOM WEIGHTS on the open dataset.
Usage: python train.py
"""
import torch
from datasets import load_dataset
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments, default_data_collator)
import config as C

# 1. Tokenizer (reused from the open model)
tok = AutoTokenizer.from_pretrained(C.MODEL_NAME)

# 2. Dataset -> tokens -> fixed-length blocks
def prepare(split):
    d = load_dataset(C.DATASET, split=split)
    d = d.map(lambda b: {"ids": [t + [tok.eos_token_id] for t in
                                 tok(b["text"], add_special_tokens=False)["input_ids"]]},
              batched=True, remove_columns=d.column_names)

    def pack(b):
        flat = [t for s in b["ids"] for t in s]
        n = len(flat) // C.CONTEXT_LEN * C.CONTEXT_LEN
        blocks = [flat[i:i + C.CONTEXT_LEN] for i in range(0, n, C.CONTEXT_LEN)]
        return {"input_ids": blocks, "labels": [x[:] for x in blocks]}

    return d.map(pack, batched=True, remove_columns=["ids"])

train_ds = prepare(f"train[:{C.TRAIN_STORIES}]")
val_ds = prepare(f"validation[:{C.VAL_STORIES}]")
print(f"Training on ~{len(train_ds) * C.CONTEXT_LEN / 1e6:.1f}M tokens")

# 3. Model: same architecture family, fewer decoder layers, RANDOM weights
cfg = AutoConfig.from_pretrained(C.MODEL_NAME)
cfg.num_hidden_layers = C.NUM_LAYERS
cfg.hidden_size = C.HIDDEN_SIZE
cfg.intermediate_size = C.INTERMEDIATE_SIZE
cfg.num_attention_heads = C.NUM_HEADS
cfg.num_key_value_heads = C.NUM_KV_HEADS
cfg.head_dim = C.HIDDEN_SIZE // C.NUM_HEADS
cfg.max_position_embeddings = C.CONTEXT_LEN
model = AutoModelForCausalLM.from_config(cfg)
print(f"Model: {C.NUM_LAYERS} layers, {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters (random init)")

# 4. Train
bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
args = TrainingArguments(
    output_dir=C.OUTPUT_DIR + "_ckpt",
    per_device_train_batch_size=C.MICRO_BATCH,
    per_device_eval_batch_size=C.MICRO_BATCH,
    gradient_accumulation_steps=C.GRAD_ACCUM,
    learning_rate=C.LEARNING_RATE,
    lr_scheduler_type="cosine",
    warmup_steps=200 if C.MAX_STEPS == -1 else 5,
    num_train_epochs=C.EPOCHS,
    max_steps=C.MAX_STEPS,
    weight_decay=0.1,
    max_grad_norm=1.0,
    bf16=bf16,
    fp16=torch.cuda.is_available() and not bf16,
    gradient_checkpointing=True,
    eval_strategy="steps", eval_steps=500,
    logging_steps=50,
    save_steps=1000, save_total_limit=2,
    report_to="none",
)
trainer = Trainer(model=model, args=args, train_dataset=train_ds,
                  eval_dataset=val_ds, data_collator=default_data_collator)
trainer.train()

# 5. Save
trainer.save_model(C.OUTPUT_DIR)
tok.save_pretrained(C.OUTPUT_DIR)
print(f"Done. Model saved to ./{C.OUTPUT_DIR}  ->  now run: python chat.py")
