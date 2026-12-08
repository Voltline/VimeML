"""FP32 inference bundle of a trilingual multi-v1 desktop checkpoint (vimeml-multi-v1-200m / -1b).

  python -X utf8 scripts/multi/deployment/export_multi_desktop_bundle.py \
      artifacts/models/multi-1b-32k/final.pt \
      artifacts/tokenizers/multi-v1/multi-unigram-32768/tokenizer.model \
      artifacts/releases/vimeml-multi-v1-1b/inference --release vimeml-multi-v1-1b

`model.pt` keeps the checkpoint header that `vimeml.deployment.multi_v1.load_multi` reads
(format, architecture, model_config, tokenizer_identity, step, epoch) and FP32 weights,
without optimizer, scheduler, or RNG state. The bundle is verified by reloading it and
checking max_abs_diff == 0.0 across a 3-row trilingual (zh / ja / en) batch.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from vimeml.deployment.multi_v1 import (  # noqa: E402
    BOS_ID,
    FORMAT as MULTI_FORMAT,
    PAD_ID,
    configure_fp32,
    ja_prompt_ids,
    load_multi,
    zh_prompt_ids,
)
from vimeml.training.data import file_sha  # noqa: E402
from vimeml.training.zh_desktop import desktop_family  # noqa: E402

FORMAT = "vimeml_inference_bundle_multi_desktop_v1"
KEEP = ("format", "architecture", "model_config", "tokenizer_identity", "step", "epoch")


def export(checkpoint, tokenizer, output, release, device="cpu"):
    """Export an FP32 multi-v1 inference bundle and verify zero logits drift."""
    checkpoint, tokenizer, output = Path(checkpoint), Path(tokenizer), Path(output)
    if output.exists():
        raise SystemExit(f"{output} exists already")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if saved.get("format") != MULTI_FORMAT or desktop_family(saved) is None:
        raise SystemExit("not a multi-v1 desktop checkpoint")
    identity = saved["tokenizer_identity"]
    tok_sha = identity.get("tokenizer_model_sha256") or identity.get("tokenizer_sha256")
    if file_sha(tokenizer) != tok_sha:
        raise SystemExit("tokenizer differs from the checkpoint's tokenizer identity")
    source_sha = file_sha(checkpoint)
    arm = (saved.get("config") or {}).get("arm") or (saved.get("config") or {}).get("name")
    bundle = {k: saved[k] for k in KEEP if k in saved}
    bundle["model"] = {k: v.detach().cpu().float().contiguous() for k, v in saved["model"].items()}
    bundle["config"] = {"arm": arm, "name": arm}
    bundle.update(release_name=release, source_checkpoint_sha256=source_sha, deployment_only=True)

    output.mkdir(parents=True)
    torch.save(bundle, output / "model.pt")
    shutil.copyfile(tokenizer, output / "tokenizer.model")

    configure_fp32(device)
    src, sp, _ = load_multi(checkpoint, tokenizer, device=device)
    out, _, _ = load_multi(output / "model.pt", output / "tokenizer.model", device=device)
    rows = [
        zh_prompt_ids(sp, "women", "今天中午我们一起去吃饭吧"),
        ja_prompt_ids(sp, "きょうはいいてんきですね", "おはようございます。"),
        [BOS_ID, *sp.encode("Please review this PR before tomorrow.")],
    ]
    width = max(len(seq) for seq in rows)
    ids = torch.full((len(rows), width), PAD_ID, dtype=torch.long, device=device)
    mask = torch.zeros((len(rows), width), dtype=torch.bool)
    for row_idx, seq in enumerate(rows):
        ids[row_idx, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
        mask[row_idx, : len(seq)] = True

    with torch.inference_mode(), torch.autocast(torch.device(device).type, enabled=False):
        a = src.float()(ids)
        b = out.float()(ids)
        a = (a[0] if isinstance(a, tuple) else a).float().cpu()
        b = (b[0] if isinstance(b, tuple) else b).float().cpu()
    diff = float((a[mask] - b[mask]).abs().max().item())
    if diff != 0.0:
        raise SystemExit(f"bundle logits differ from the source checkpoint: {diff}")

    manifest = {
        "format": FORMAT,
        "status": "complete",
        "release_name": release,
        "architecture": saved["architecture"],
        "checkpoint_format": saved["format"],
        "arm": arm,
        "precision": "fp32",
        "checkpoint_sha256": source_sha,
        "checkpoint_step": saved["step"],
        "parameter_count": sum(p.numel() for p in out.parameters()),
        "model_config": saved["model_config"],
        "tokenizer_identity": saved["tokenizer_identity"],
        "logits_check": {
            "max_abs_diff": diff,
            "rows": len(rows),
            "positions": int(mask.sum().item()),
        },
        "files": {
            name: {"bytes": (output / name).stat().st_size, "sha256": file_sha(output / name)}
            for name in ("model.pt", "tokenizer.model")
        },
        "loader": "vimeml.deployment.multi_v1.load_multi(model.pt, tokenizer.model)",
        "policy": "FP32 inference weights only; no optimizer, scheduler or RNG state.",
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkpoint")
    parser.add_argument("tokenizer")
    parser.add_argument("output")
    parser.add_argument("--release", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    manifest = export(args.checkpoint, args.tokenizer, args.output, args.release, device=args.device)
    print(
        json.dumps(
            {
                k: manifest[k]
                for k in (
                    "release_name",
                    "arm",
                    "checkpoint_sha256",
                    "checkpoint_step",
                    "parameter_count",
                    "logits_check",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
