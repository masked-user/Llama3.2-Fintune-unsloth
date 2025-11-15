# Fine-tuning Llama 3.2 3B with LoRA (Unsloth)

This notebook fine-tunes **Llama-3.2-3B-Instruct** using **[Unsloth](https://github.com/unslothai/unsloth)** and **LoRA** for efficient, low-memory supervised fine-tuning.

## Model & Framework

- Base model: `unsloth/Llama-3.2-3B-Instruct`
- Library: `unsloth` + `trl` (`SFTTrainer`)
- Quantization: 4-bit loading (`load_in_4bit = True`)
- Max sequence length: `2048`

## Dataset

- Hugging Face dataset: `openai/gsm8k` (config: `main`, split: `train`) ##Benchmark Dataset
- Task: grade-school math word problems with chain-of-thought style reasoning
- Each example is converted to a chat-style conversation using `tokenizer.apply_chat_template(...)`.

## LoRA Configuration

LoRA is applied on top of the base model using Unsloth’s `FastLanguageModel.get_peft_model`:

- **Rank (`r`)**: `16`  Larger r → more expressive update → better performance → uses more memory 
- **Target modules**: `["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]` Updating Attention and MLP Layers.
- **LoRA alpha**: `16` Scaling factor for the low-rank update
- **LoRA dropout**: `0.0` No Regularization
- **Bias**: `"none"`
- **Gradient checkpointing**: `"unsloth"`
- **Random seed**: `2705` 
- **RS-LoRA / LoftQ**: disabled (`use_rslora = False`, `loftq_config = None`). 

## Training Hyperparameters

Training is handled by `trl.SFTTrainer` with `TrainingArguments`:

- `per_device_train_batch_size = 2`
- `gradient_accumulation_steps = 4`  → effective batch size of 8 sequences
- `warmup_steps = 2`
- `max_steps = 30`
- `learning_rate = 2e-4`
- Precision: `fp16 = not is_bfloat16_supported()`, `bf16 = is_bfloat16_supported()`
- Optimizer: `"adamw_8bit"`
- `weight_decay = 0.01`
- LR scheduler: `"linear"`
- `logging_steps = 1`
- `seed = 2705`
- `output_dir = "outputs"`
- `report_to = "none"` (can be switched to WandB, etc.)

## Usage

This notebook is optimized to run top-to-bottom in any GPU-backed environment (e.g., Colab T4/A100).  

It will:

1. Install and import Unsloth and TRL.
2. Load the base Llama 3.2 3B model in 4-bit.
3. Attach a LoRA adapter with rank 16.
4. Load and format the GSM8K dataset.
5. Fine-tune the model with the above hyperparameters.
6. Save the fine-tuned LoRA checkpoint to `outputs/`.
