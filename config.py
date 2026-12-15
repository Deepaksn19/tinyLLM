# ---- Open-source MODEL (architecture + tokenizer only; weights are NOT used) ----
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"   # Llama-style, Apache 2.0

# ---- Open-source text DATASET ----
DATASET = "roneneldan/TinyStories"
TRAIN_STORIES = 300_000     # how many stories to train on (lower = faster)
VAL_STORIES = 2_000

# ---- Reduced decoder size (base has 30 layers, hidden 576) ----
NUM_LAYERS = 6
HIDDEN_SIZE = 384
INTERMEDIATE_SIZE = 1024
NUM_HEADS = 6
NUM_KV_HEADS = 2
CONTEXT_LEN = 512

# ---- Training (tuned for an 8 GB GPU) ----
MICRO_BATCH = 16            # lower to 8 or 4 if you get out-of-memory
GRAD_ACCUM = 8              # effective batch = MICRO_BATCH * GRAD_ACCUM
LEARNING_RATE = 6e-4
EPOCHS = 1
MAX_STEPS = -1              # set e.g. 30 for a quick test run

# ---- Output ----
OUTPUT_DIR = "my_model"

# ---- Chat settings ----
MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
