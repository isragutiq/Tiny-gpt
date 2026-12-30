"""Check that PyTorch can train this model on your GPU: NVIDIA (CUDA) or AMD (ROCm).

Run it once after installing PyTorch, with the config you will train with:
  python scripts/check_gpu.py --config configs/rx7600.yaml     (AMD Radeon RX 7600, 8 GB)
  python scripts/check_gpu.py                                  (configs/base.yaml: RTX 4070, 12 GB)
It shows what PyTorch sees, compares GPU results with the CPU, then times a few real training
steps of the configured model on random tokens (no data needed) and estimates how long
pretraining will take. Exit code 0 means the GPU is ready."""
import math
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from src import utils
from src.config import cli
from src.model import GPT


def fail(message: str) -> None:
    print(f"\nFAIL: {message}")
    sys.exit(1)


def show_gpus(device: torch.device) -> None:
    print(f"device: {utils.describe_device(device)}")
    if device.type != "cuda":
        return
    count = torch.cuda.device_count()
    if count > 1:  # e.g. a Ryzen CPU's integrated graphics next to the graphics card
        for i in range(count):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name}, {props.total_memory / 2**30:.0f} GB" + ("   <- used" if i == 0 else ""))
        var = "HIP_VISIBLE_DEVICES" if torch.version.hip else "CUDA_VISIBLE_DEVICES"
        print(f"  Training uses GPU 0. To use another one, set {var}=<number> before every command.")
    if torch.version.hip:
        arch = utils.gpu_arch(device)
        built_for = sorted({a.split(":")[0] for a in torch.cuda.get_arch_list()})
        if built_for:
            print(f"  this card is {arch}; PyTorch itself has GPU code for: {' '.join(built_for)}")
        override = os.environ.get("HSA_OVERRIDE_GFX_VERSION")
        if override:
            print(f"  HSA_OVERRIDE_GFX_VERSION={override} is set, so ROCm treats this card as {arch}")


def check_results(device: torch.device, dtype: torch.dtype, n_head: int, head_dim: int) -> None:
    """The operations training relies on must give the same answers as the CPU. A GPU build that
    doesn't really support the card fails here, with an error or with wrong numbers."""
    torch.manual_seed(0)
    a, b = torch.randn(512, 512), torch.randn(512, 512)
    q, k, v = (torch.randn(2, n_head, 128, head_dim) for _ in range(3))

    def attention_by_hand(q, k, v):  # the definition that scaled_dot_product_attention computes faster
        T = q.size(-2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        att = att.masked_fill(torch.ones(T, T, dtype=torch.bool).triu(1), float("-inf"))
        return att.softmax(dim=-1) @ v

    def on_device(fn, *tensors, low_precision):
        tensors = [x.to(device) for x in tensors]
        with utils.autocast(device, dtype) if low_precision else utils.autocast(device, torch.float32):
            return fn(*tensors).float().cpu()

    name = str(dtype).replace("torch.", "")
    sdpa = lambda q, k, v: F.scaled_dot_product_attention(q, k, v, is_causal=True)
    checks = [("fp32 matrix multiply", lambda: on_device(torch.matmul, a, b, low_precision=False), a @ b, 1e-3)]
    if dtype != torch.float32:  # training runs its matrix multiplications and attention in bf16 or fp16
        checks.append((f"{name} matrix multiply", lambda: on_device(torch.matmul, a, b, low_precision=True), a @ b, 5e-2))
    checks.append((f"{name} causal attention", lambda: on_device(sdpa, q, k, v, low_precision=True),
                   attention_by_hand(q, k, v), 5e-2))
    print("\nGPU results compared with the CPU (relative error):")
    for label, run, expected, tolerance in checks:
        got = run()
        error = float((got - expected).norm() / expected.norm())
        if not math.isfinite(error) or error > tolerance:
            print(f"  {label:<28} {error:.1e}   WRONG (more than {tolerance:.0e})")
            fail("the GPU computes wrong results. This happens when the PyTorch build doesn't match the card, "
                 "for example with HSA_OVERRIDE_GFX_VERSION set to the wrong value. Unset it, or reinstall "
                 "PyTorch as README section 2 describes.")
        print(f"  {label:<28} {error:.1e}   ok")


def time_training(cfg, device: torch.device, dtype: torch.dtype, n_steps: int) -> None:
    t, m = cfg.train, cfg.model
    m.vocab_size = cfg.tokenizer.vocab_size  # the real run uses the tokenizer's size, at most this
    model = GPT(m).to(device)
    train_model = torch.compile(model) if t.compile else model
    optimizer = utils.make_optimizer(model, t.lr, t.weight_decay, (t.beta1, t.beta2), device)
    scaler = utils.make_scaler(device, dtype)
    B, T, accum = t.micro_batch_size, m.block_size, t.grad_accum_steps
    tokens_per_step = B * T * accum
    print(f"\ntraining the configured model on random tokens: {model.num_params():,} parameters, "
          f"{B} x {accum} x {T} = {tokens_per_step:,} tokens per step"
          + (", torch.compile on" if t.compile else ""))

    def one_step() -> float:  # the same optimizer step as scripts/04_pretrain.py
        total = torch.zeros((), device=device)
        for _ in range(accum):
            x = torch.randint(m.vocab_size, (B, T), device=device)
            y = torch.randint(m.vocab_size, (B, T), device=device)
            with utils.autocast(device, dtype):
                _, loss = train_model(x, y)
                loss = loss / accum
            scaler.scale(loss).backward()
            total += loss.detach()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), t.grad_clip if t.grad_clip > 0 else math.inf)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)
        return float(total)  # float() waits for the GPU to finish, so the timing is real

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.time()
    loss = one_step()
    print(f"  step 1: {time.time() - start:.1f} s, includes one-time setup | loss {loss:.3f} "
          f"(random tokens: about ln({m.vocab_size}) = {math.log(m.vocab_size):.2f})")
    start = time.time()
    for _ in range(n_steps):
        loss = one_step()
        if not math.isfinite(loss):
            fail(f"the loss became {loss}. Try train.dtype=fp16 or train.dtype=fp32 to see if it's the precision.")
    seconds = (time.time() - start) / n_steps
    tokens_per_sec = tokens_per_step / seconds
    print(f"  steps 2-{n_steps + 1}: {seconds:.2f} s per step = {tokens_per_sec:,.0f} tokens/s | loss {loss:.3f}")

    if device.type == "cuda":
        total = torch.cuda.get_device_properties(device).total_memory
        reserved = torch.cuda.max_memory_reserved(device)
        print(f"  GPU memory: {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GB peak in use, "
              f"{reserved / 2**30:.1f} GB reserved, of {total / 2**30:.1f} GB")
        if reserved > 0.9 * total:
            print("  That is close to the limit. If training runs out of memory, halve the micro-batch:\n"
                  f"    train.micro_batch_size={max(1, B // 2)} train.grad_accum_steps={accum * 2}")
        elif accum % 2 == 0 and 2 * reserved < 0.75 * total:
            print("  There is room for twice the micro-batch, which may be slightly faster (same results):\n"
                  f"    train.micro_batch_size={B * 2} train.grad_accum_steps={accum // 2}")
    minutes = t.max_steps * seconds / 60
    duration = (f"about {minutes / 60:.1f} hours" if minutes >= 60 else
                f"about {minutes:.0f} minutes" if minutes >= 1 else "under a minute")
    print(f"\nestimate: train.max_steps={t.max_steps:,} steps at this speed take {duration}, "
          "plus a few percent for evaluations. Early stopping often ends sooner.")


def main():
    cfg, args = cli(__doc__, lambda p: p.add_argument(
        "--steps", type=int, default=5, help="training steps to time after the first one (default 5)"))
    utils.fix_console()
    t, m = cfg.train, cfg.model
    build = (f"ROCm {torch.version.hip} (AMD)" if torch.version.hip else
             f"CUDA {torch.version.cuda} (NVIDIA)" if torch.version.cuda else "CPU-only")
    print(f"PyTorch {torch.__version__}, {build} build | Python {sys.version.split()[0]} | {sys.platform}")
    device = utils.pick_device(t.device)
    if device.type == "cpu" and t.device != "cpu":
        if torch.version.hip:  # pick_device has already printed the ROCm advice
            fail("PyTorch sees no GPU (see the note above), so training would run on the CPU.")
        if torch.version.cuda:
            fail("PyTorch sees no GPU, so training would run on the CPU. Check that nvidia-smi shows the GPU "
                 "(README, section 2).")
        fail("this PyTorch has no GPU support. Install the CUDA (NVIDIA) or ROCm (AMD) build: README, section 2.")
    dtype = utils.pick_dtype(device, t.dtype)
    try:
        show_gpus(device)
        print(f"precision: {str(dtype).replace('torch.', '')}")
        check_results(device, dtype, m.n_head, m.d_model // m.n_head)
        time_training(cfg, device, dtype, max(1, args.steps))
    except RuntimeError as e:  # torch.cuda.OutOfMemoryError is a RuntimeError too
        if utils.is_oom(e):
            print(utils.oom_advice(cfg))
            sys.exit(1)
        traceback.print_exc()
        print(utils.gpu_error_hint(e))
        fail("a GPU operation raised the error above.")
    where = "the GPU" if device.type == "cuda" else "the CPU (train.device=cpu)"
    print(f"\nOK: this config trains on {where}. Next: README, section 4.")


if __name__ == "__main__":
    main()
