# model
MODEL_NAME = "HuggingFaceTB/SmolLM2-135M"  

# dataset
DATASET = "roneneldan/TinyStories"
TRAIN_STORIES = 300_000     
VAL_STORIES = 2_000

#new configs
NUM_LAYERS = 6
HIDDEN_SIZE = 384
INTERMEDIATE_SIZE = 1024
NUM_HEADS = 6
NUM_KV_HEADS = 2
CONTEXT_LEN = 512

# ---- Training parameters ----
MICRO_BATCH = 16           
GRAD_ACCUM = 8              
LEARNING_RATE = 6e-4
EPOCHS = 1
MAX_STEPS = -1              

# ---- Output ----
OUTPUT_DIR = "my_model"

# ---- Chat settings ----
MAX_NEW_TOKENS = 150
TEMPERATURE = 0.8
