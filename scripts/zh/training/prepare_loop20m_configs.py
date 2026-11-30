"""Generate Stage-1 base and Stage-2 distilled TOML configs for the 8-arm 20M loop ablation."""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.training.data import file_sha  # noqa: E402
from vimeml.training.model_loop_arch2 import ARCHITECTURE, LoopArch2Config  # noqa: E402

BASE_DATA_DIR = "artifacts/training-data/zh13-12k-fresh-s1-c128"
BASE_DATASET_SHA256 = "03bd8d21cf30b21c160362aa13bddbb47b59ee6657a024df38aa03adc94fec1d"
BASE_SEED = 1591996171

KD_DATA_DIR = "artifacts/training-data/zh-pinyin-v2-12k"
KD_MANIFEST_SHA256 = "c449439ba6af405fb4a907c8fcb9e753d4c8eb73428cfe839e9eac0f05cea472"
TEACHER_PATH = "artifacts/models/tiny-zh200m-12k-pinyin-pt-d1024/final.pt"
TEACHER_SHA256 = "90e48fe4cbaeacf5c58774ded243e57d94c86923a51d191555fbbfc7954150f8"

ARMS: dict[str, LoopArch2Config] = {
    "a0_arch2_l10": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=992,
        n_prelude=10, n_core=0, n_coda=0, n_loops=1, loop_schedule="none",
        step_norm=False, input_injection=False, lora_rank=0, share_loop_kv=False,
    ),
    "a1_deep_l18": LoopArch2Config(
        d_model=320, n_heads=5, n_kv_heads=1, d_ff=672,
        n_prelude=18, n_core=0, n_coda=0, n_loops=1, loop_schedule="none",
        step_norm=False, input_injection=False, lora_rank=0, share_loop_kv=False,
    ),
    "a2_cycle_strict": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=992,
        n_prelude=1, n_core=8, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=0, share_loop_kv=False,
    ),
    "a3_cycle_lora": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=928,
        n_prelude=1, n_core=8, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=16, share_loop_kv=False,
    ),
    "a4_adj_lora": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=928,
        n_prelude=1, n_core=8, n_coda=1, n_loops=2, loop_schedule="adjacent",
        step_norm=True, input_injection=True, lora_rank=16, share_loop_kv=False,
    ),
    "a5_cycle_3x_lora": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=896,
        n_prelude=2, n_core=6, n_coda=2, n_loops=3, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=16, share_loop_kv=False,
    ),
    "a6_isoflops_l6to10": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=960,
        n_prelude=1, n_core=4, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=16, share_loop_kv=False,
    ),
    "a7_cycle_kvshare": LoopArch2Config(
        d_model=384, n_heads=6, n_kv_heads=2, d_ff=928,
        n_prelude=1, n_core=8, n_coda=1, n_loops=2, loop_schedule="cycle",
        step_norm=True, input_injection=True, lora_rank=16, share_loop_kv=True,
    ),
}


def _toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    return repr(value)


def _model_section(cfg: LoopArch2Config) -> list[str]:
    lines = ["[model]"]
    for key, value in asdict(cfg).items():
        lines.append(f"{key} = {_toml_value(value)}")
    return lines


def render_base_toml(arm_name: str, cfg: LoopArch2Config) -> str:
    lines = [
        f"# 20M Arch2 Loop Transformer ablation arm: {arm_name} (Stage 1 base LM, 50% budget)",
        'stage = "zh-v1.3"',
        'arm = "12k-fresh-s1"',
        f'architecture = "{ARCHITECTURE}"',
        f'output_dir = "artifacts/models/loop20m-{arm_name}-base"',
        f'log_dir = "runs/training/loop20m-{arm_name}-base"',
        f'dataset_sha256 = "{BASE_DATASET_SHA256}"',
        "",
        "[initialization]",
        'mode = "random"',
        "",
        "[data_mixture]",
        f'directory = "{BASE_DATA_DIR}"',
        "",
        *_model_section(cfg),
        "",
        "[runtime]",
        "compile_backbone = true",
        "",
        "[training]",
        'device = "cuda"',
        'precision = "bf16"',
        f"seed = {BASE_SEED}",
        "cpu_threads = 4",
        "num_workers = 4",
        "bucket_multiplier = 64",
        "lm_batch = 512",
        "lm_microbatch = 512",
        "budget_fraction = 0.5",
        "smoke_updates = 0",
        "learning_rate = 0.0006",
        "min_learning_rate = 0.00006",
        "warmup_steps = 1000",
        "weight_decay = 0.1",
        "beta1 = 0.9",
        "beta2 = 0.95",
        "grad_clip = 1.0",
        "prefix_crop_probability = 0.30",
        "log_every = 100",
        "eval_every = 5000",
        "checkpoint_every = 5000",
        "validation_batch = 256",
        "",
        "[tracking]",
        "enabled = false",
        "",
    ]
    return "\n".join(lines)


def render_kd_toml(arm_name: str, cfg: LoopArch2Config, base_checkpoint_rel: str, base_sha: str) -> str:
    lines = [
        f"# 20M Arch2 Loop Transformer ablation arm: {arm_name} (Stage 2 KD pinyin continuation)",
        'stage = "zh-pinyin-s1"',
        f'architecture = "{ARCHITECTURE}"',
        f'output_dir = "artifacts/models/loop20m-{arm_name}-kd"',
        f'log_dir = "runs/training/loop20m-{arm_name}-kd"',
        f'arm = "loop20m-{arm_name}-kd"',
        "",
        "[initialization]",
        'mode = "checkpoint"',
        f'checkpoint = "{base_checkpoint_rel}"',
        f'checkpoint_sha256 = "{base_sha}"',
        "",
        "[distillation]",
        f'teacher = "{TEACHER_PATH}"',
        f'teacher_sha256 = "{TEACHER_SHA256}"',
        "alpha = 0.5",
        "temperature = 1.0",
        "",
        "[data]",
        f'directory = "{KD_DATA_DIR}"',
        f'manifest_sha256 = "{KD_MANIFEST_SHA256}"',
        "",
        "[data.mix]",
        "plain = 160",
        "full = 96",
        "mixed = 128",
        "initials = 96",
        "error = 32",
        "",
        *_model_section(cfg),
        "",
        "[runtime]",
        "compile_backbone = true",
        "",
        "[training]",
        'device = "cuda"',
        'precision = "bf16"',
        "seed = 20261116",
        'normalization = "per_kind"',
        "cpu_threads = 4",
        "num_workers = 4",
        "max_steps = 45000",
        "learning_rate = 0.0003",
        "min_learning_rate = 0.00003",
        "warmup_steps = 1500",
        "weight_decay = 0.1",
        "beta1 = 0.9",
        "beta2 = 0.95",
        "grad_clip = 1.0",
        "prefix_crop_probability = 0.30",
        "log_every = 100",
        "eval_every = 3000",
        "checkpoint_every = 1000",
        "keep_every = 15000",
        "validation_batch = 256",
        "validation_plain_examples = 8192",
        "",
        "[tracking]",
        "enabled = false",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-base", action="store_true", help="Write all 8 base-<arm>.toml configs")
    parser.add_argument("--write-kd", help="Write runs/loop20m-kd-configs/kd-<arm>.toml from its base final.pt")
    parser.add_argument("--base-dir", type=Path, default=ROOT / "configs/zh/loop20m")
    parser.add_argument("--kd-dir", type=Path, default=ROOT / "runs/loop20m-kd-configs")
    args = parser.parse_args()

    if not args.write_base and not args.write_kd:
        parser.error("Specify --write-base and/or --write-kd ARM")

    if args.write_base:
        args.base_dir.mkdir(parents=True, exist_ok=True)
        for name, cfg in ARMS.items():
            path = args.base_dir / f"base-{name}.toml"
            path.write_text(render_base_toml(name, cfg), encoding="utf-8")
            print(f"wrote {path}")

    if args.write_kd:
        name = args.write_kd
        if name not in ARMS:
            parser.error(f"Unknown arm {name}")
        ckpt_rel = f"artifacts/models/loop20m-{name}-base/final.pt"
        ckpt_path = ROOT / ckpt_rel
        if not ckpt_path.is_file():
            raise SystemExit(f"Missing base checkpoint: {ckpt_path}")
        sha = file_sha(ckpt_path)
        args.kd_dir.mkdir(parents=True, exist_ok=True)
        path = args.kd_dir / f"kd-{name}.toml"
        path.write_text(render_kd_toml(name, ARMS[name], ckpt_rel, sha), encoding="utf-8")
        print(f"wrote {path} (sha={sha[:12]})")


if __name__ == "__main__":
    main()
