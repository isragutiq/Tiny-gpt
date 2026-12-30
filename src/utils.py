"""Small helpers shared by the scripts: device and precision, optimizer and learning-rate schedule,
checkpoints, CSV logging, JSON validation and friendly error messages."""
import contextlib
import csv
import json
import math
import os
import sys
from pathlib import Path

import torch

from src.model import GPT, ModelConfig


def fix_console() -> None:
    """Show '?' for characters the terminal can't display instead of crashing (old Windows code pages)."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


# ---------------------------------------------------------------------------------------------
# Device and precision
# ---------------------------------------------------------------------------------------------

# AMD GPUs run on PyTorch's ROCm build, which exposes them through the same torch.cuda API as
# NVIDIA GPUs: "cuda" means "the GPU" for both. torch.version.hip is set only in ROCm builds.
ROCM_NO_GPU = {
    "linux": """
note: this is PyTorch's ROCm (AMD) build, but it sees no GPU. Usual fixes on Linux:
  - give yourself access to the GPU, then log out and in again:  sudo usermod -aG render,video $USER
  - check that the AMD GPU driver is loaded: ls -l /dev/kfd should show a device file
  - if it isn't, install AMD's kernel driver (README, "AMD Radeon RX 7600", step 1)""",
    "win32": """
note: this is PyTorch's ROCm (AMD) build, but it sees no GPU. On Windows, install the latest
AMD Software: Adrenalin Edition driver, restart, and check that you installed AMD's PyTorch
packages in this venv (README, "AMD Radeon RX 7600", Windows).""",
}
ROCM_NO_KERNELS = {
    "linux": """
This error usually means the PyTorch ROCm build has no GPU code for this card. The current
build from pytorch.org should include the RX 7600 (gfx1102); an older or different build may not.
Reinstall from README, "AMD Radeon RX 7600", or use the widely used workaround that makes ROCm
treat the RX 7600 as an RX 7900 (gfx1100): run this, then the same command again:
  export HSA_OVERRIDE_GFX_VERSION=11.0.0""",
    "win32": """
This error usually means this PyTorch build has no GPU code for this card. AMD's Windows
packages in README, "AMD Radeon RX 7600" include the RX 7600 (gfx1102): reinstall PyTorch from
there in a fresh venv, and update the Adrenalin driver.""",
}


def _for_platform(texts: dict) -> str:
    return texts["win32" if sys.platform == "win32" else "linux"]


def pick_device(name: str = "auto") -> torch.device:
    """auto = the GPU if PyTorch sees one, otherwise the CPU."""
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda"
        else:
            name = "cpu"
            if torch.version.hip:
                print(_for_platform(ROCM_NO_GPU) + "\nUsing the CPU for now.\n")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("device 'cuda' was requested but PyTorch sees no GPU. See README, section 2 (Install)."
                         + (_for_platform(ROCM_NO_GPU) if torch.version.hip else ""))
    return torch.device(name)


def gpu_arch(device: torch.device) -> str:
    """The GPU's chip as PyTorch builds name it: gfx1102 for an RX 7600, sm_89 for an RTX 4070."""
    props = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        return getattr(props, "gcnArchName", "").split(":")[0]  # gfx1100 when HSA_OVERRIDE_GFX_VERSION=11.0.0
    return f"sm_{props.major}{props.minor}"


def describe_device(device: torch.device) -> str:
    """'cpu', or the GPU with its chip, backend and memory, e.g.
    'AMD Radeon RX 7600 (gfx1102, ROCm 10.2, 8 GB)' or 'NVIDIA GeForce RTX 4070 (sm_89, CUDA 13.2, 12 GB)'."""
    if device.type != "cuda":
        return str(device)
    props = torch.cuda.get_device_properties(device)
    if torch.version.hip:
        backend = "ROCm " + ".".join(torch.version.hip.split(".")[:2])
    else:
        backend = f"CUDA {torch.version.cuda}"
    details = ", ".join(filter(None, [gpu_arch(device), backend, f"{props.total_memory / 2**30:.0f} GB"]))
    return f"{props.name} ({details})"


def gpu_error_hint(err: BaseException) -> str:
    """Advice for the error a ROCm build gives when it has no GPU code for the card, else ''."""
    text = str(err).lower()
    if torch.version.hip and ("invalid device function" in text or "no kernel image" in text):
        return _for_platform(ROCM_NO_KERNELS)
    return ""


def pick_dtype(device: torch.device, name: str = "auto") -> torch.dtype:
    """auto: bf16 on GPUs that support it (RTX 30xx/40xx and Radeon RX 7000 do), otherwise fp16 with
    a GradScaler; fp32 on the CPU."""
    if name == "auto":
        if device.type == "cuda":
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32
    dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if name not in dtypes:
        raise SystemExit(f"train.dtype must be auto, bf16, fp16 or fp32, not '{name}'")
    return dtypes[name]


def autocast(device: torch.device, dtype: torch.dtype):
    """Mixed precision: matrix multiplications run in bf16/fp16; weights and optimizer stay in fp32."""
    if dtype == torch.float32:
        return contextlib.nullcontext()
    return torch.autocast(device_type=device.type, dtype=dtype)


def make_scaler(device: torch.device, dtype: torch.dtype):
    """fp16 needs loss scaling so that small gradients don't round to zero. bf16 and fp32 don't,
    so the scaler is created disabled and all its calls do nothing."""
    return torch.amp.GradScaler(device.type, enabled=(dtype == torch.float16))


def peak_vram(device: torch.device) -> str:
    if device.type != "cuda":
        return "n/a"
    return f"{torch.cuda.max_memory_allocated(device) / 2**20:,.0f} MB"


# ---------------------------------------------------------------------------------------------
# Optimizer and learning-rate schedule
# ---------------------------------------------------------------------------------------------

def make_optimizer(model, lr, weight_decay, betas, device):
    """AdamW. Weight decay only on 2D+ weights (matrices and embeddings), not on biases or LayerNorm."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [
        {"params": [p for p in params if p.dim() >= 2], "weight_decay": weight_decay},
        {"params": [p for p in params if p.dim() < 2], "weight_decay": 0.0},
    ]
    # The fused kernel is a small speed-up on NVIDIA GPUs. ROCm and the CPU use the standard version.
    fused = device.type == "cuda" and not torch.version.hip
    return torch.optim.AdamW(groups, lr=lr, betas=betas, fused=fused)


def lr_at(step, max_lr, min_lr, warmup_steps, max_steps) -> float:
    """The schedule, as a function of the optimizer step: linear warmup to max_lr, then cosine decay
    to min_lr at max_steps, then constant. Being a pure function, it needs no state to resume."""
    if step < warmup_steps:
        return max_lr * (step + 1) / warmup_steps
    if step >= max_steps:
        return min_lr
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * progress)) * (max_lr - min_lr)


def set_lr(optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


# ---------------------------------------------------------------------------------------------
# Checkpoints
# ---------------------------------------------------------------------------------------------

def rng_state() -> dict:
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["cpu"])
    if "cuda" in state and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path, state: dict) -> None:
    """Save to a temporary file, then rename it: an interrupted save never corrupts the old file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path) -> dict:
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"checkpoint not found: {path}")
    # weights_only=True refuses to run code hidden in a file; ours hold only tensors and plain data.
    return torch.load(path, map_location="cpu", weights_only=True)


def model_from_checkpoint(ckpt: dict, device: torch.device, dropout=None) -> GPT:
    """Rebuild the model with the exact settings it was trained with, then load its weights."""
    mcfg = ModelConfig(**ckpt["config"]["model"])
    if dropout is not None:
        mcfg.dropout = dropout
    model = GPT(mcfg)
    model.load_state_dict(ckpt["model"])
    return model.to(device)


def check_tokenizer(ckpt: dict, tok) -> None:
    if ckpt.get("tokenizer_sha") not in (None, tok.sha):
        raise SystemExit("The tokenizer changed after this checkpoint was trained (was 02_train_tokenizer.py "
                         "run again?). Re-run 03_encode.py and train again, or restore the old tokenizer.")


# ---------------------------------------------------------------------------------------------
# Logging and errors
# ---------------------------------------------------------------------------------------------

class CSVLogger:
    """One row per evaluation. Open the file in a spreadsheet to plot the loss curves."""

    def __init__(self, path, fields, resume=False):
        path = Path(path)
        new_file = not (resume and path.exists())
        self.file = open(path, "w" if new_file else "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.file, fieldnames=fields)
        if new_file:
            self.writer.writeheader()

    def log(self, **row) -> None:
        self.writer.writerow(row)
        self.file.flush()


def ppl(loss: float) -> float:
    """Perplexity: exp(loss), roughly how many tokens the model is choosing between at each step."""
    return math.exp(min(loss, 50.0))


def is_oom(err: BaseException) -> bool:
    return isinstance(err, torch.cuda.OutOfMemoryError) or "out of memory" in str(err).lower()


def oom_advice(cfg, sft: bool = False) -> str:
    t, m = cfg.train, cfg.model
    if sft:
        first = f"sft.batch_size={max(1, cfg.sft.batch_size // 2)}"
        script = "scripts/06_finetune.py"
    else:
        first = f"train.micro_batch_size={max(1, t.micro_batch_size // 2)} train.grad_accum_steps={t.grad_accum_steps * 2}"
        script = "scripts/04_pretrain.py"
    return f"""
Out of GPU memory. Change one setting at a time, starting at the top:
  1. Smaller batches. Doubling grad_accum_steps keeps the effective batch, so results don't change:
       {first}
  2. A shorter context (new run, no --resume):   model.block_size={max(64, m.block_size // 2)}
  3. Mixed precision, if you forced fp32 (now train.dtype={t.dtype}):   train.dtype=auto
  4. Close other programs that use the GPU (games, video, other Python sessions) and try again.
  5. A smaller model (new run, no --resume):   model.n_layer={max(1, m.n_layer // 2)}
For example:
  python {script} --config <your config> {first}
"""


NAN_ADVICE = """
The loss became NaN or infinite, so training stopped (last.pt from the previous evaluation is intact).
  1. Lower the learning rate, e.g. train.lr=3e-4, and/or raise train.warmup_steps.
  2. Keep gradient clipping on: train.grad_clip=1.0.
  3. With fp16 (GPUs without bf16), try train.dtype=fp32 to rule out overflow.
Continue from the last good checkpoint with the new value, e.g.:
  python scripts/04_pretrain.py --resume train.lr=3e-4
"""


# ---------------------------------------------------------------------------------------------
# JSON validation for chat.py --json
# ---------------------------------------------------------------------------------------------

def _reject_constant(name):
    raise ValueError(f"{name} is not allowed in JSON")


def _no_duplicate_keys(pairs):
    keys = [k for k, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate key")
    return dict(pairs)


def _flat_problem(obj, max_keys):
    if not isinstance(obj, dict):
        return "not a JSON object"
    if not 1 <= len(obj) <= max_keys:
        return f"expected 1-{max_keys} keys, got {len(obj)}"
    for key, value in obj.items():
        if isinstance(value, bool) or not isinstance(value, (str, int, float)):
            return f"value of '{key}' is not a string or a number"
    return None


def extract_json_object(text: str, max_keys: int = 3):
    """Find the first flat JSON object in text: 1 to max_keys keys, each value a string or a number.
    Returns (obj, None) on success or (None, reason). The candidate is validated with json.loads."""
    decoder = json.JSONDecoder()
    reason = "no '{' in the output"
    pos = text.find("{")
    while pos != -1:
        try:
            _, end = decoder.raw_decode(text, pos)  # where does the object starting here end?
        except json.JSONDecodeError as e:
            reason = f"not valid JSON ({e.msg})"
            pos = text.find("{", pos + 1)
            continue
        try:
            obj = json.loads(text[pos:end], parse_constant=_reject_constant, object_pairs_hook=_no_duplicate_keys)
        except ValueError as e:
            reason = f"not valid JSON ({e})"
        else:
            problem = _flat_problem(obj, max_keys)
            if problem is None:
                return obj, None
            reason = problem
        pos = text.find("{", end)  # skip braces inside the object we just rejected
    return None, reason
