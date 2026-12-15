# Small LLM trained from scratch on TinyStories

A ~28M-parameter Llama-style language model trained from random weights on an open-source dataset,
with fewer decoder layers than its base architecture.

- **Base model (architecture + tokenizer only):** [SmolLM2-135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M)
- **Dataset:** [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories)

## What was changed from the base model

Only the config was changed. No pretrained weights are used, so the model starts with random weights.

| Setting | Base SmolLM2-135M | This project |
|---|---|---|
| Decoder layers | 30 | **6** |
| Hidden size | 576 | 384 |
| Feed-forward size | 1536 | 1024 |
| Attention heads / KV heads | 9 / 3 | 6 / 2 |
| Context length | 8192 | 512 |
| Weights | Pretrained | **Random (trained from scratch)** |
| Parameters | ~135M | ~28.3M |

The model is smaller so it can train on an 8 GB GPU.

## Files

- `config.py`: all settings
- `train.py`: prepares the data, builds the model, trains, and saves it to `my_model/`
- `chat.py`: chat with the trained model in the terminal
- `requirements.txt`: dependencies

## Run

```bash
pip install -r requirements.txt
python train.py
python chat.py
```

For GPU training, install the CUDA build of PyTorch first: https://pytorch.org/get-started/locally/

The model continues text rather than answering questions, so start with a story opening such as
`Once upon a time there was a little girl named`.