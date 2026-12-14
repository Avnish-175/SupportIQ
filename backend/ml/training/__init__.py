from dataclasses import dataclass


@dataclass
class TrainingConfig:
    """Training configuration tuned for 8 GB RAM and 4 GB VRAM (RTX 2050)."""

    base_model_name: str = "distilbert-base-uncased"
    max_length: int = 256
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_epochs: int = 3
    use_fp16: bool = True
    use_peft_lora: bool = True
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.05
    device_preference: str = "auto"  # "auto" (CUDA if available, else CPU), "cuda", "cpu"
    output_dir: str = "ml/checkpoints"
