# G-STEER Qwen3-8B LoRA Adapter

This directory contains the final G-STEER LoRA adapter trained from the
SFT+GRPO slot-agent pipeline.

- Base model: `Qwen/Qwen3-8B`
- Adapter type: PEFT LoRA
- LoRA rank: 8
- LoRA alpha: 16
- LoRA dropout: 0.05
- Target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`,
  `up_proj`, `down_proj`

The weight file `adapter_model.safetensors` is tracked with Git LFS. Run
`git lfs pull` after cloning if the file is present only as an LFS pointer.

Example loading pattern:

```python
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-8B"
adapter = "models/gsteer-qwen3-8b-lora-slot-sft-grpo"

tokenizer = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(base, trust_remote_code=True)
model = PeftModel.from_pretrained(model, adapter)
```
