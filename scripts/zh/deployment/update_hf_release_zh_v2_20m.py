"""Update `Voltline/vimeml-zh-v2` (`20m/` and `source/`) for `inc-kl-r2` + consensus sliding.

Preserves `200m/`, `800m/`, `readings/`, `LICENSE`, and `LICENSE-EXCEPTION` from the live
repository snapshot (or `--base-dir`), replaces `20m/inference/` and the two Mac-built INT8
Core ML `.mlpackage` folders (`ios18-int8-block32` and `ios18-int8-block32-kvbatch-v4`),
snapshots clean `source/` via `git archive HEAD`, writes `README.md`, `NOTICE.md`, `infer.py`,
`verify_release.py`, `20m/evaluation/summary.json`, `RELEASE.json`, and `SHA256SUMS.txt`,
and verifies every checksum before optionally uploading with `HF_TOKEN`.

Usage on Mac (where the two Core ML `.mlpackage` folders live):
  HF_TOKEN=... python -X utf8 scripts/zh/deployment/update_hf_release_zh_v2_20m.py \
    --stateless-coreml artifacts/deployment/tiny-zh-v2-20m-inc-kl-r2-int8-b32-v1 \
    --kvbatch4-coreml outputs/deployment/zh-v2-20m-inc-kl-r2-kvbatch-v4/fp32kv/int8-merged \
    --out-dir artifacts/releases/hf-vimeml-zh-v2-inc-kl-r2 \
    --upload
"""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[3]
REPO_ID = "Voltline/vimeml-zh-v2"
SOURCE_REPO = "https://github.com/Voltline/VimeML"
EXPECTED_CKPT_SHA256 = "9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54"
EXPECTED_BUNDLE_MANIFEST_SHA256 = "e820574a5a290687d476cb38532aa3bd0b20e957f47772f23e0b205fc19eb287"
EXPECTED_TOKENIZER_SHA256 = "68bd37c45bcb018b32b2eef5b241561ab5b6dc1b77c1c3aadcc1b41c4bf47e5a"
PREVIOUS_20M = {
    "arm": "rs-p05",
    "checkpoint_sha256": "31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc",
    "repository_revision": "f8c55208",
}
SOURCE_ENTRIES = (
    "LICENSE",
    "LICENSE-EXCEPTION",
    "NOTICE.md",
    "README.md",
    "configs",
    "pyproject.toml",
    "requirements",
    "requirements.txt",
    "scripts",
    "src",
)
PRESERVED_ROOT_FILES = ("LICENSE", "LICENSE-EXCEPTION")
PRESERVED_TREES = ("200m", "800m", "readings")
COREML_REQUIRED_FILES = (
    "Manifest.json",
    "Data/com.apple.CoreML/model.mlmodel",
    "Data/com.apple.CoreML/weights/weight.bin",
)
KVBATCH4_FUNCTIONS = {"logits", "scored", "score", "prefix"}

GITATTRIBUTES_TEXT = '*.7z filter=lfs diff=lfs merge=lfs -text\n*.arrow filter=lfs diff=lfs merge=lfs -text\n*.bin filter=lfs diff=lfs merge=lfs -text\n*.bz2 filter=lfs diff=lfs merge=lfs -text\n*.ckpt filter=lfs diff=lfs merge=lfs -text\n*.ftz filter=lfs diff=lfs merge=lfs -text\n*.gz filter=lfs diff=lfs merge=lfs -text\n*.h5 filter=lfs diff=lfs merge=lfs -text\n*.joblib filter=lfs diff=lfs merge=lfs -text\n*.lfs.* filter=lfs diff=lfs merge=lfs -text\n*.mlmodel filter=lfs diff=lfs merge=lfs -text\n*.model filter=lfs diff=lfs merge=lfs -text\n*.msgpack filter=lfs diff=lfs merge=lfs -text\n*.npy filter=lfs diff=lfs merge=lfs -text\n*.npz filter=lfs diff=lfs merge=lfs -text\n*.onnx filter=lfs diff=lfs merge=lfs -text\n*.ot filter=lfs diff=lfs merge=lfs -text\n*.parquet filter=lfs diff=lfs merge=lfs -text\n*.pb filter=lfs diff=lfs merge=lfs -text\n*.pickle filter=lfs diff=lfs merge=lfs -text\n*.pkl filter=lfs diff=lfs merge=lfs -text\n*.pt filter=lfs diff=lfs merge=lfs -text\n*.pth filter=lfs diff=lfs merge=lfs -text\n*.rar filter=lfs diff=lfs merge=lfs -text\n*.safetensors filter=lfs diff=lfs merge=lfs -text\nsaved_model/**/* filter=lfs diff=lfs merge=lfs -text\n*.tar.* filter=lfs diff=lfs merge=lfs -text\n*.tar filter=lfs diff=lfs merge=lfs -text\n*.tflite filter=lfs diff=lfs merge=lfs -text\n*.tgz filter=lfs diff=lfs merge=lfs -text\n*.wasm filter=lfs diff=lfs merge=lfs -text\n*.xz filter=lfs diff=lfs merge=lfs -text\n*.zip filter=lfs diff=lfs merge=lfs -text\n*.zst filter=lfs diff=lfs merge=lfs -text\n*tfevents* filter=lfs diff=lfs merge=lfs -text\nreadings/vime_pinyin.dict.yaml filter=lfs diff=lfs merge=lfs -text\n'

VERIFY_RELEASE_PY = '"""Verify the release inventory; optionally check file SHA256 digests."""\n\nimport argparse\nimport hashlib\nimport json\nfrom pathlib import Path, PurePosixPath\n\n\ndef sha(path):\n    with Path(path).open("rb") as stream:\n        return hashlib.file_digest(stream, "sha256").hexdigest()\n\n\ndef safe_path(root, name):\n    relative = PurePosixPath(name)\n    if (not name or "\\\\" in name or relative.is_absolute()\n            or any(part in {".", ".."} for part in name.split("/"))):\n        raise ValueError(f"Invalid release path: {name}")\n    result = root.joinpath(*relative.parts)\n    if not result.resolve().is_relative_to(root.resolve()) or result.is_symlink():\n        raise ValueError(f"Unsafe release path: {name}")\n    return result\n\n\ndef verify(directory, hashes=False):\n    root = Path(directory).resolve()\n    manifest = json.loads((root / "RELEASE.json").read_text(encoding="utf-8"))\n    if manifest.get("format") != "vimeml_hf_release_v1" or manifest.get("license") != "gpl-3.0-or-later":\n        raise ValueError("Unsupported release format or license.")\n    sums = {}\n    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():\n        digest, name = line.split("  ", 1)\n        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest) or name in sums:\n            raise ValueError("Invalid checksum entry.")\n        sums[name] = digest\n    if set(sums) != set(manifest["files"]) | {"RELEASE.json"}:\n        raise ValueError("Checksum inventory differs from RELEASE.json.")\n    for name, digest in sums.items():\n        path = safe_path(root, name)\n        if not path.is_file():\n            raise ValueError(f"Missing release file: {name}")\n        if name != "RELEASE.json":\n            entry = manifest["files"][name]\n            if entry["bytes"] != path.stat().st_size or entry["sha256"] != digest:\n                raise ValueError(f"Release inventory mismatch: {name}")\n        if hashes and sha(path) != digest:\n            raise ValueError(f"Release checksum mismatch: {name}")\n    expected = set(sums) | {"SHA256SUMS.txt"}\n    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()\n              and ".cache" not in p.relative_to(root).parts\n              and "__pycache__" not in p.relative_to(root).parts\n              and p.suffix != ".pyc" and p.relative_to(root).as_posix() != ".gitattributes"}\n    if actual != expected:\n        raise ValueError("Unexpected release file inventory.")\n    return manifest, sorted(expected)\n\n\ndef main():\n    parser = argparse.ArgumentParser(description=__doc__)\n    parser.add_argument("--release", type=Path, default=Path(__file__).resolve().parent)\n    parser.add_argument("--hashes", action="store_true", help="Also read and hash every payload file.")\n    args = parser.parse_args()\n    manifest, files = verify(args.release, hashes=args.hashes)\n    print(f"Verified {len(files)} files: {manifest[\'repo_id\']} / source {manifest[\'source_commit\']}")\n\n\nif __name__ == "__main__":\n    main()\n'

INFER_PY = '"""FP32 pinyin-to-sentence generation, incremental consensus sliding, reranking and prediction.\n\n  python infer.py --keys woxiangchifan --context 今天中午\n  python infer.py --keys woxiangchifan --context 今天中午 --incremental --policy inc_kl_r2_cons_s7\n  python infer.py --model 200m --device cuda --keys nihaoshijie\n  python infer.py --model 800m --device cuda --keys nihaoshijie\n  python infer.py --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭\n  python infer.py --context 我们明天一起去\n"""\n\nimport argparse\nimport json\nimport sys\nfrom pathlib import Path\n\nROOT = Path(__file__).resolve().parent\nMODELS = {"20m": "20m/inference", "200m": "200m/inference", "800m": "800m/inference"}\nBEAM, TOPK, LAMBDA = 16, 10, 1.6\n\n\ndef main():\n    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)\n    parser.add_argument("--model", choices=sorted(MODELS), default="20m")\n    parser.add_argument("--context", default="", help="Text left of the cursor (the client keeps the last 64 characters).")\n    parser.add_argument("--keys", help="Raw pinyin keys: full pinyin, initials, or a mix, without separators.")\n    parser.add_argument("--incremental", action="store_true",\n                        help="Run streaming keystroke-by-keystroke consensus sliding decoding (20m).")\n    parser.add_argument("--policy", default="inc_kl_r2_cons_s7",\n                        choices=["inc_kl_r2_cons_s7", "inc_kl_r2_cons_s6", "rsp05_cons_s7", "rsp05_cons_s6"],\n                        help="Incremental decoding policy for --incremental.")\n    parser.add_argument("--readings", type=Path, default=ROOT / "readings/vime_pinyin.dict.yaml",\n                        help="Rime-format .dict.yaml with per-character readings (default: the included dictionary).")\n    parser.add_argument("--candidate", action="append", help="Candidate string; repeat to rerank.")\n    parser.add_argument("--previous", action="append", default=[],\n                        help="Earlier turn of the conversation, oldest first (prediction only).")\n    parser.add_argument("--threads", type=int, default=4)\n    parser.add_argument("--device", default="cpu", help="cpu or cuda (the desktop models are much faster on a GPU).")\n    args = parser.parse_args()\n    if args.threads < 1:\n        parser.error("threads must be positive.")\n    if args.incremental and (not args.keys or args.model != "20m"):\n        parser.error("--incremental requires --model 20m and --keys.")\n    sys.path.insert(0, str(ROOT / "source/src"))\n    import torch\n    from vimeml.benchmarks import pinyin_gen_zh, predict_zh\n    from vimeml.benchmarks.zh13_lm_scores import load, score_item\n    from vimeml.deployment import zh_inc_search, zh_search\n    from vimeml.deployment.zh_torch_backend import ModelBatchBackend\n    from vimeml.deployment.zh_v1 import BundleLMZh\n    from vimeml.posttraining.zh_readings import ReadingTable\n\n    torch.set_num_threads(args.threads)\n    device, path = args.device, ROOT / MODELS[args.model]\n    if args.model == "20m":\n        bundle = BundleLMZh(path)\n        model, sp, special = bundle.model.float().eval().to(device), bundle.processor, bundle.special\n    else:\n        model, sp, _ = load(path / "model.pt", path / "tokenizer.model", device)\n        model = model.float().eval()\n        special = {name: getattr(sp, f"{name}_id")() for name in ("pad", "unk", "bos", "eos")}\n    if args.keys and args.incremental:\n        table = ReadingTable(str(args.readings))\n        index = zh_search.Index(sp, table)\n        char_map, _, valid_syls, valid_inits = zh_inc_search.build_char_spellings_map(table)\n        pol = zh_inc_search.named_policy(args.policy)\n        cont_id = zh_inc_search.resolve_cont_id(sp) if pol.end_mode == "cont_or_eos" else None\n        dec = zh_inc_search.TrajectoryDecoder(\n            ModelBatchBackend(model, device), sp, index, pol, args.context,\n            char_map, valid_syls, valid_inits, cont_id=cont_id,\n        )\n        steps = []\n        for t in range(1, len(args.keys) + 1):\n            pred, stats = dec.step(args.keys[:t])\n            steps.append({"keys": args.keys[:t], "prediction": pred, "committed_chars": stats["committed_chars"]})\n        result = {"keys": args.keys, "context": args.context, "policy": args.policy, "cont_id": cont_id, "steps": steps}\n    elif args.keys:\n        index = zh_search.Index(sp, ReadingTable(str(args.readings)))\n        ranked, _ = zh_search.search(ModelBatchBackend(model, device), sp, index, args.keys, args.context,\n                                     "task", BEAM, TOPK)\n        texts = [t for t, _, _ in ranked]\n        lm = pinyin_gen_zh.prior_scores(model, sp, args.context, texts, device) if texts else []\n        rows = [{"text": t, "gen_score": s, "lm_score": lm[i], "final_score": s + LAMBDA * lm[i]}\n                for i, (t, s, _) in enumerate(ranked)]\n        rows.sort(key=lambda r: -r["final_score"])\n        result = {"keys": args.keys, "context": args.context, "candidates": rows}\n    elif args.candidate:\n        result = score_item(model, sp, args.context, args.candidate, device)\n        result["ranked_candidates"] = [\n            {"candidate": c, "log_probability_sum": s}\n            for s, c in sorted(zip(result["scores"], args.candidate), key=lambda x: -x[0])\n        ]\n    else:\n        lm = predict_zh.VimeLM(model, sp, device, special)\n        predictions = predict_zh.predict(lm, args.previous, args.context)\n        result = {"context": args.context, "previous_turns": args.previous,\n                  "predictions": [{"text": t, "log_probability_sum": s} for t, s in predictions]}\n    print(json.dumps(result, ensure_ascii=False, indent=2))\n\n\nif __name__ == "__main__":\n    main()\n'

NOTICE_MD = "# Licensing and attribution\n\nThe vimeml-zh-v2 weights, tokenizer, Core ML packages and the included VimeML code are licensed under the GNU General Public License version 3 or (at your option) any later version. `LICENSE-EXCEPTION` adds a permission for conveyance through application distribution services such as the App Store. The License text is in `LICENSE`.\n\n## Training data attribution\n\nApplications that bundle a model from this repository must show the model license and the following attribution. Each corpus has its own terms, independent of the model license. This repository contains no training text.\n\n### Pretraining and pinyin training (all models; the 20M also through distillation from the 200M)\n\n| Source | Terms | Link |\n| --- | --- | --- |\n| FineWeb2 `cmn_Hani` (Hugging Face; derived from Common Crawl) | ODC-By 1.0, also subject to the Common Crawl Terms of Use | https://huggingface.co/datasets/HuggingFaceFW/fineweb-2 |\n| LCCC-base (thu-coai; Yida Wang, Pei Ke, Yinhe Zheng, Kaili Huang, Yong Jiang, Xiaoyan Zhu, Minlie Huang, *A Large-Scale Chinese Short-Text Conversation Dataset*, NLPCC 2020) | MIT (repository license and dataset card). The repository README also states that the dataset and pretrained dialogue models are provided for research purposes. | https://github.com/thu-coai/CDial-GPT |\n\n### Colloquial post-training (`20m`)\n\n| Source | Terms as published by the source | Link |\n| --- | --- | --- |\n| Douban Conversation Corpus (Yu Wu, Wei Wu, Chen Xing, Ming Zhou, Zhoujun Li, *Sequential Matching Network: A New Architecture for Multi-turn Response Selection in Retrieval-based Chatbots*, ACL 2017) | No license stated; the authors ask users to cite the paper | https://github.com/MarkWuNLP/MultiTurnResponseSelection |\n| MMChat (Yinhe Zheng, Guanyi Chen, Xin Liu, Jian Sun, *MMChat: Multi-Modal Chat Dataset on Social Media*, LREC 2022), the authors' LCCC-filtered dialogues | Collected from Weibo; the dataset card asks users to follow Weibo's policy and to restrict use of the dataset to non-commercial purposes | https://github.com/silverriver/MMChat |\n| Baidu Tieba Sun Xiaochuan Comments Dataset (Ziyu Zheng and zyw, 2025) | Dataset card body: CC BY-NC 4.0 (its metadata header says CC BY 4.0) | https://huggingface.co/datasets/Orphanage/Baidu_Tieba_SunXiaochuan |\n\nThe colloquial paragraphs from FineWeb2 and the dialogue turns above passed rule cleaning and an LLM quality screen before training. The later new-word reuse step (`rs-p05`) and incremental stability step (`inc-kl-r2`) of the `20m` train on the same text and add no source. The models contain no copy of these datasets, and this repository distributes none of their text.\n\n## Evaluation-only sources\n\nCrossWOZ (Apache-2.0), RiSAWOZ (MIT), KdConv (Apache-2.0) and CPED (Apache-2.0 repository license) were used for evaluation only. They do not enter the weights; this repository distributes aggregate metrics, not their text.\n\n## Third-party software\n\nSentencePiece and other runtime dependencies are installed separately and keep their upstream licenses. `source/` is the unchanged snapshot of the recorded source commit.\n"

README_MD = "---\nlanguage:\n- zh\nlicense: gpl-3.0\npipeline_tag: text-generation\ntags:\n- pytorch\n- coreml\n- chinese\n- pinyin\n- input-method\n- causal-lm\n- pinyin-to-sentence\n- contextual-reranking\n- incremental-decoding\n- tiny-gpt\n---\n\n# VimeML Chinese v2\n\nVimeML Chinese v2 is a family of Simplified Chinese decoder-only models for pinyin input methods. One model does three jobs:\n\n- **pinyin-to-sentence generation**: keys go in (full pinyin, initials or a mix) and whole sentences come out, conditioned on the text before the cursor;\n- **reranking** of an input method's candidates (librime with rime-ice in the Vime client);\n- **phrase prediction** after the cursor.\n\nv2 follows [vimeml-tiny-zh-v1](https://huggingface.co/Voltline/vimeml-tiny-zh-v1), which only reranks and predicts. This repository holds every v2 model in its own directory.\n\n| Directory | Model | Target | Parameters | Status |\n| --- | --- | --- | ---: | --- |\n| `20m/` | `vimeml-zh-v2-20m` | iPhone (Core ML INT8) | 20,036,736 | Released 2026-11-23, updated 2026-12-08 (`rs-p05`), updated 2026-12-22 (`inc-kl-r2`) |\n| `200m/` | `vimeml-zh-v2-200m` | Desktop (PyTorch) | 193,625,088 | Released 2026-11-23 |\n| `800m/` | `vimeml-zh-v2-800m` | Desktop (PyTorch) | 776,524,928 | Released 2026-11-24 |\n\nAll three share the 12,288-piece tokenizer of v1 and the same prompt format and decoding. This is a custom PyTorch model, not a Transformers `AutoModel` integration or an instruction or chat model. Tokenization, the reading dictionary, beam search and rescoring run outside the network. The code for all of them is in `source/`; there is no `trust_remote_code`.\n\n## Files\n\n| Path | Contents |\n| --- | --- |\n| `20m/inference/` | FP32 state_dict (`weights.pt`), `config.json`, `tokenizer.model` and the provenance `manifest.json`; no optimizer state |\n| `20m/coreml/ios18-int8-block32-kvbatch-v4/` | Batched KV-cache Core ML multifunction `.mlpackage` (functions `logits`, `scored`, `score` and `prefix` over one weight copy) and its manifest. This is the package the Vime client loads, for beam search, incremental sliding decoding and sentence scoring. |\n| `20m/coreml/ios18-int8-block32/` | Stateless Core ML `.mlpackage` (full-window logits) and manifest; the INT8 source of the KV package and the alignment reference |\n| `200m/inference/` | FP32 `model.pt` (weights plus the header the loader reads; no optimizer state), `tokenizer.model` and the provenance `manifest.json` |\n| `200m/evaluation/summary.json` | Aggregate test and latency results of the 200M |\n| `800m/inference/` | FP32 `model.pt` (weights plus loader header; no optimizer state), `tokenizer.model` and the provenance `manifest.json` |\n| `800m/evaluation/summary.json` | Aggregate test results of the 800M |\n| `readings/vime_pinyin.dict.yaml` | Pinyin reading dictionary (Rime format) for generation, shared by all v2 models; the one used for every result below |\n| `20m/evaluation/summary.json` | Aggregate test, blind, alignment and latency results; no benchmark text |\n| `source/` | Frozen VimeML Python source, scripts, configurations and requirements at the commit in `RELEASE.json` |\n| `infer.py` | FP32 generation (full or `--incremental` consensus sliding), reranking and prediction with the bundled source (`--model 20m`, `200m` or `800m`) |\n| `verify_release.py` | Checks the inventory (`--hashes` also hashes every file) |\n| `RELEASE.json`, `SHA256SUMS.txt` | Inventory with byte counts and SHA256 |\n| `LICENSE`, `LICENSE-EXCEPTION`, `NOTICE.md` | GPL-3.0-or-later, the App Store exception, and data attribution |\n\n## vimeml-zh-v2-20m\n\n### Model\n\n| Item | Value |\n| --- | --- |\n| Architecture | Decoder-only transformer, d_model 384, 9 layers, 6 heads, SwiGLU 960, RMSNorm, learned positions, tied embeddings, context 128 tokens |\n| Tokenizer | SentencePiece unigram, 12,288 pieces, SHA256 `68bd37c4…7e5a`; pad 0, unk 1, bos 2, eos 3; task ids CTX 4, READ 5, OUT 6; incremental `<CONT>` byte piece `0x1D` (`CONT_ID = 37`) |\n| Checkpoint | `inc-kl-r2` (`r2-kl-w15-lr12`, step 4,000), SHA256 `9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54` (`20m/inference` holds its FP32 weights) |\n| Bundle manifest | SHA256 `e820574a5a290687d476cb38532aa3bd0b20e957f47772f23e0b205fc19eb287`; both Core ML manifests point to it |\n| Previous versions | `rs-p05` (released 2026-12-08, SHA256 `31f52f2b…8cbc`, revision `f8c55208`); `colloq-c40` (released 2026-11-23, SHA256 `0ec5ffb1…1027`, revision `e5296ee8`) |\n\n### Training\n\nEach stage starts from the final checkpoint of the one before.\n\n1. **vimeml-tiny-zh-v1**: language-model pretraining on FineWeb2 `cmn_Hani` and LCCC, 844,730 updates.\n2. **Pinyin tasks** (`s1-task`, then `r2-cont`, 60,000 updates): full pinyin, mixed abbreviation, all initials, and keyboard errors alongside plain LM windows.\n3. **Distillation** (`kd-cont`, 30,000 updates): token-level distillation from the 200M teacher with the same 12K tokenizer.\n4. **Colloquial post-training** (`colloq-c40`, 30,000 updates, same teacher): 208/512 windows from screened colloquial FineWeb2 paragraphs, Douban, MMChat and Tieba turns.\n5. **New-word reuse** (`rs-p05`, 10,000 updates, same teacher): 26/512 windows train context reuse of newly introduced PER/LOC/ORG names (loss only after the first occurrence).\n6. **Incremental stability** (`inc-kl-r2`, `r2-kl-w15-lr12`, 4,000 updates): full-replay post-training from `rs-p05` with KL stabilization and the single-byte `<CONT>` (`ID = 37`) partial-prefix continuation marker so per-keystroke streaming generation changes less while keeping full-decode, new-word reuse and Standard reranking level.\n\n### How generation works\n\nThe prompt is `[BOS, CTX] + context + [READ] + keys + [OUT]`, with up to 64 characters of left context.\n\n- **Full generation (`beam = 16`, `topk = 10`, `lambda = 1.6`)**: constrained beam search per key position finishes with `log P(EOS)` and self-rescores the top 10 with `gen_score + 1.6 * lm_score`.\n- **Incremental consensus sliding (`inc_kl_r2_cons_s7`, default in Vime)**: zero-oracle minimum-unit syllable cutting (`max_active_syls = 7`, `min_lookahead_syls = 3`, `commit_margin = 0.8`, `allow_forced_commit = false`), warm-beam pruning (`warm_tail_syls = 3`, `warm_keep = 5`, `free_keep = 2`), hysteresis (`hysteresis_eta = 0.6`), `end_mode = cont_or_eos` (`cont_id = 37`, `cont_bias = -0.6`), and an O(1) commit-boundary snapshot stack for backspace rollback.\n\n### Test & blind results (2026-12-22 confirmation)\n\nSecond opening of the `r2` test splits (against deployed `rs-p05`) plus `ime-standard-zh-v1-r1` `blind` (1,445 full-pinyin items, 0 fallbacks), run once under a preregistered plan (`summary.json` SHA256 `8b8cd2da…3e50`). Sentence-clustered sign-flip tests (20,000 permutations, two-sided, α 0.05) and exact two-sided McNemar on Standard:\n\n| Condition | Sample | Baseline | **`inc-kl-r2`** | Diff (`net` / `+/−`) | `p` |\n| --- | --- | ---: | ---: | --- | ---: |\n| **H1**: `colloq-r2` test online `cons_s7` `Flip ≥1c` | 797 clusters / 4,710 inputs / 70,843 transitions | 19,113 (`26.98%`) | **17,938 (`25.32%`)** | **−1,175 (`−1.66` pt)** | `5.00e-05` |\n| Guard 1: `colloq-r2` test online `cons_s7` Top-1 | 797 / 4,710 | 1,846 (`39.19%`) | **1,881 (`39.94%`)** | `+35` (`+0.74` pt, `+110/−75`) | `0.0504` |\n| Guard 2: `colloq-r2` test full-decode Top-1 | 797 / 4,710 | `42.36%` | **`42.42%`** | `+0.06` pt (`+75/−72`) | `0.892` |\n| Guard 3: `public-r2` test full-decode Top-1 | 564 / 3,372 | `54.36%` | `54.30%` | `−0.06` pt (`+49/−51`) | `0.934` |\n| Guard 4a: `newword` test `B` vs `rs-p05` | 156 / 934 | `31.16%` | `30.73%` | `−0.43` pt (`+14/−18`) | `0.652` |\n| Guard 4b: `newword` test `B` vs `colloq-c40` | 156 / 934 | `24.73%` | **`30.73%`** | `+6.00` pt (`+67/−11`) | `5.00e-05` |\n| Guard 5: `newword` test `o` vs `rs-p05` | 157 / 934 | `26.12%` | `26.12%` | `0.00` pt (`+13/−13`) | `1.00` |\n| Guard 6a: `Standard blind` full vs `zh-v1` | 1,445 | 1,355 (`93.77%`) | **1,367 (`94.60%`)** | `+12` (`+24/−12`) | `0.0652` |\n| Guard 6b: `Standard blind` full vs `rs-p05` | 1,445 | 1,363 (`94.33%`) | **1,367 (`94.60%`)** | `+4` (`+5/−1`) | `0.219` |\n\nDescriptive replications on `colloq-r2` test: `cons_s6` cuts `Flip ≥1c` from `18,854` (`26.61%`) to `17,699` (`24.98%`, `−1,155`, `−1.63` pt, `p = 5.00e-05`), and second seed `inc-kl-r2-s2` (`cons_s7`) cuts `Flip ≥1c` to `17,911` (`25.28%`, `−1,202`, `−1.70` pt, `p = 5.00e-05`). Standard `blind` abbreviated rerank (964 items): `zh-v1` `337`, `rs-p05` `336`, `inc-kl-r2` `333`, `inc-kl-r2-s2` `336` (all `p ≥ 0.375`). Full historical `rs-p05` and `colloq-c40` confirmation metrics are preserved in `20m/evaluation/summary.json`.\n\n### Deployment (Mac Core ML & iPhone 13 Pro)\n\nCore ML packages target iOS 18, compute on CPU in FP32, and store weights as symmetric INT8 per-block-32 (`23,271,109` B `int8-merged`, KV cache in FP32).\n\n| Check (Mac, coremltools 9.0) | Result |\n| --- | --- |\n| Stateless FP32 vs PyTorch (5 checks) | `max_abs = 5.01e-05` (gate `3e-4`), 0 rows outside |\n| KV v4 source / 4 functions vs PyTorch | `4.67e-05` / `5.82e-05`, 0 rows outside |\n| INT8 search vs FP32 fixture (125 cases) | shown Top-1 **`123/125`** (gate `123`), `max_common_score_diff = 0.1729`, `p50 = 87.0 ms` |\n| Swift `ChineseConsensusSlidingDecoderTests` | `1,990/2,036` (`97.74%`, gate `≥95%`) per-keystroke Top-1 match; backspace `10/10` |\n| `int8-merged` package | `23,271,109` bytes |\n\n**iPhone 13 Pro real-device measurements** (`240` items: `120` full + `120` initials, `zh.pauseDelayMs = 0`):\n\n- `>150 ms` list mutation rate: `rs-p05` baseline `14.6%` (`25.0%` initials) → **`0.0%`** (`0.0%` full and initials) with consensus sliding (`+0/−0` drop under 150 ms hard freeze).\n- Practical 150 ms Top-1: baseline `49.2%` (`77.5%` full / `20.8%` initials) → **`51.2%`** (`80.0%` full / `22.5%` initials) with `inc-kl-r2` + `cons_s7_cb06` (`cons_s6_cb06` with 150 ms freeze: `50.4%`, `77.5%` / `23.3%`).\n- End-to-end keystroke latency (`p50 / p90 / p95`): `cons_s6` `64.6 / 95.2 / 105.1 ms`, `cons_s7` `67.1 / 103.1 / 113.8 ms` (vs baseline `74.9 / 164.0 / 197.9 ms`). Long `13+` syllable `p95`: `288.5 ms` → `106.2 ms` (`cons_s6`) / `110.7 ms` (`cons_s7`).\n- First-screen Rime rerank (`cons_s7`): `p50 / p95` `11.3 / 26.0 ms` (`99.66% ≤ 60 ms`).\n- Continuous 200 s run: `p50` drift `+0.5 ms`, `p95` drift `+0.8 ms`, single-model `phys_footprint` peak `41.52 MiB`.\n\n### Use\n\n```bash\npip install -r source/requirements.txt\npython verify_release.py --hashes\npython infer.py --keys woxiangchifan --context 今天中午\npython infer.py --keys woxiangchifan --context 今天中午 --incremental --policy inc_kl_r2_cons_s7\npython infer.py --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭\npython infer.py --context 我们明天一起去\n```\n\n### Limitations\n\n- Context is limited to 64 characters of the same field. A new word helps only while it stays inside that context.\n- All-initials input remains hard.\n- The model has no safety tuning; downstream apps should filter displayed output.\n\n## vimeml-zh-v2-200m\n\nThe desktop model. It has the same three jobs, prompt format, beam search and self-rescoring as the 20M, at ten times the size, and runs in PyTorch.\n\n### Model\n\n| Item | Value |\n| --- | --- |\n| Architecture | Decoder-only transformer, d_model 1024, 15 layers, 16 heads, SwiGLU 2560, RMSNorm, learned positions, tied embeddings, context 128 tokens; 193,625,088 parameters |\n| Tokenizer | The 20M's: SentencePiece unigram, 12,288 pieces, SHA256 `68bd37c4…7e5a`; task ids CTX 4, READ 5, OUT 6 |\n| Checkpoint | `zh200m-12k-pinyin-pt` step 844,730, SHA256 `90e48fe4cbaeacf5c58774ded243e57d94c86923a51d191555fbbfc7954150f8`; `200m/inference/model.pt` holds its FP32 weights, and its logits equal the checkpoint's exactly |\n\n### Training\n\nTrained from random weights for 844,730 updates on the vimeml-tiny-zh-v1 corpus (FineWeb2 `cmn_Hani` and LCCC). Pinyin-to-sentence examples (full pinyin, mixed abbreviation, all initials and keyboard errors) were mixed into pretraining from the start, so one model learns language modeling and pinyin generation together. It is the teacher that the 20M was distilled from. It has no colloquial post-training.\n\n### Test results\n\nOpened once under a preregistered plan, on the same `ime-pinyin-zh-v1-r1` test split as the 20M (576 sentences, 3,436 inputs). Self-rescored Top-1:\n\n| Input kind | Inputs | Shipped v1 path | `kd-cont` | v2-20m (`colloq-c40`) | **v2-200m** | v2-200m Top-10 coverage |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n| All | 3,436 | 31.0 | 49.1 | 51.4 | **54.7** | 69.2 |\n| Full pinyin | 576 | 81.6 | 82.6 | 84.4 | **86.5** | 95.8 |\n| Mixed abbreviation | 2,284 | 23.7 | 47.4 | 49.8 | **53.3** | 69.0 |\n| All initials | 576 | 9.2 | 22.2 | 24.7 | **28.5** | 42.9 |\n\n- The preregistered hypothesis was against `kd-cont`: +5.6 points, +343/−150, sentence-clustered sign-flip p 5e-5.\n- Against v2-20m as released on 2026-11-23 (`colloq-c40`), paired input by input: +3.3 points (+280/−165, p 0.0002). This comparison is descriptive.\n- **`ime-standard-zh-v1-r1` blind, full-pinyin rerank of Rime candidates**: Top-1 95.2% (1,376 / 1,445) against v1's 93.8%. That is net +21 (+32/−11), exact McNemar p 0.002.\n\n### Latency\n\nPyTorch on a Windows laptop GPU, CUDA graphs in FP16. Search plus rescoring per input, p50/p95:\n\n| Input kind | p50 / p95 |\n| --- | --- |\n| All | 83 / 205 ms |\n| Full pinyin | 100 / 264 ms |\n| Mixed abbreviation | 84 / 194 ms |\n| All initials | 61 / 113 ms |\n\nFP16 and FP32 give the same top 1 on 579 of 580 inputs. On a CPU with 8 threads the same pipeline takes 795 / 1,900 ms, so the 200M is meant for a GPU. There is no Core ML package; the desktop models are not built for phones.\n\n### Use\n\n```bash\npython infer.py --model 200m --device cuda --keys woxiangchifan --context 今天中午\npython infer.py --model 200m --device cuda --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭\n```\n\n`infer.py` runs in FP32. The latency above uses the FP16 CUDA-graph backend in `source/src/vimeml/deployment/zh_torch_graph.py`.\n\n## vimeml-zh-v2-800m\n\nThe larger desktop model. Same three jobs, prompt format, beam search and self-rescoring as the 20M and 200M, with a newer transformer block and four times the 200M's size. It runs in PyTorch.\n\n### Model\n\n| Item | Value |\n| --- | --- |\n| Architecture | Decoder-only transformer, d_model 1792, 23 layers, grouped-query attention with 28 query heads and 7 key/value heads of 64, RMSNorm on queries and keys, rotary positions (RoPE, theta 10000), SwiGLU 4608, RMSNorm pre-norm, no bias, tied embeddings, context 512 tokens; 776,524,928 parameters |\n| Tokenizer | The 20M's: SentencePiece unigram, 12,288 pieces, SHA256 `68bd37c4…7e5a`; task ids CTX 4, READ 5, OUT 6 |\n| Checkpoint | `zh800m-arch2-k4` step 299,741, SHA256 `8af7dab5e134964678de99ac44aa671282683aaac82c0f83100dd10b44f2d58b`; `800m/inference/model.pt` holds its FP32 weights, and its logits equal the checkpoint's exactly |\n\n### Training\n\nTrained from random weights in one pass of 299,741 updates of 8,192 windows: 94.3 billion supervised tokens. The web text is FineWeb2 `cmn_Hani`, about 126.5 billion characters: the whole cleaned export that vimeml-tiny-zh-v1 drew from, plus 60 more shards. LCCC makes up 2% of supervised tokens. Pinyin-to-sentence examples (full pinyin, mixed abbreviation, all initials and keyboard errors) are mixed into pretraining, as for the 200M. Several paragraph windows are packed into each row of 2,048 tokens, with a causal mask inside each window. An earlier 784M version with the 200M's block (learned positions, full multi-head attention) trained on the same data in the same order. The new block matched it on development (rescored Top-1 65.9 against 65.3) and replaced it. There is no colloquial post-training.\n\n### Test results\n\nOpened once under a preregistered plan, on the same `ime-pinyin-zh-v1-r1` test split (576 sentences, 3,436 inputs). Self-rescored Top-1:\n\n| Input kind | Inputs | Shipped v1 path | v2-20m (`colloq-c40`) | v2-200m | **v2-800m** | v2-800m Top-10 coverage |\n| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n| All | 3,436 | 31.0 | 51.4 | 54.7 | **63.3** | 80.6 |\n| Full pinyin | 576 | 81.6 | 84.4 | 86.5 | **88.7** | 99.1 |\n| Mixed abbreviation | 2,284 | 23.7 | 49.8 | 53.3 | **63.3** | 82.3 |\n| All initials | 576 | 9.2 | 24.7 | 28.5 | **38.0** | 55.0 |\n\n- The preregistered hypothesis was against v2-200m: +8.6 points, +429/−134, sentence-clustered sign-flip p 5e-5.\n- Against v2-20m as released on 2026-11-23 (`colloq-c40`), paired input by input: +11.9 points (+537/−127, p 5e-5). This comparison is descriptive.\n- Most of the gain is on abbreviated input. Full pinyin is 2.3 points above the 200M, mixed abbreviation and all initials about 10 points each.\n- **`ime-standard-zh-v1-r1` blind, full-pinyin rerank of Rime candidates**: Top-1 95.3% (1,377 / 1,445) against v1's 93.8%. That is net +22 (+35/−13), exact McNemar p 0.002. The 200M scores 95.2%.\n\n### Running it\n\nThe FP32 weights are 3.1 GB. Desktop latency has not been measured for the 800M. The test run used a laptop GPU with 8 GB of memory in FP32 without CUDA graphs: 4,000 s for 3,436 inputs, about 1.2 s per input. That run was evaluation code, not a latency setup. The 800M is meant for a GPU; there is no Core ML package.\n\n```bash\npython infer.py --model 800m --device cuda --keys woxiangchifan --context 今天中午\npython infer.py --model 800m --device cuda --context 我们明天一起去 --candidate 吃饭 --candidate 迟饭\n```\n\n## License\n\nGPL-3.0-or-later, with an additional permission for app-store distribution (`LICENSE-EXCEPTION`). Applications that bundle a model must show the license and the data attribution in `NOTICE.md`.\n"

BAKED_EVAL_SUMMARY_JSON = '{"format": "vimeml_public_evaluation_zh_v2", "model": "vimeml-zh-v2-20m", "arm": "inc-kl-r2", "checkpoint_sha256": "9d7433408dd0356d18ab7e3fbbe860f6c86ae4811b9c41acd63476dec164ba54", "released_utc_date": "2026-12-22", "replaces": {"arm": "rs-p05", "checkpoint_sha256": "31f52f2b88f0884a29ae848fffe263253e4e4101d73e5801f67f186ff09e8cbc", "released": "2026-12-08", "repository_revision": "f8c55208"}, "lineage": ["vimeml-tiny-zh-v1 (844,730 updates)", "s1-task", "r2-cont (60,000)", "kd-cont (30,000, 200M teacher)", "colloq-c40 (30,000, 200M teacher, colloquial 208/512)", "rs-p05 (10,000, 200M teacher, new-word reuse 26/512)", "inc-kl-r2 (4,000, full-replay KL + CONT_ID=37 incremental stability)"], "decoding": {"mode": "task", "beam_per_key_position": 16, "topk": 10, "rescoring_lambda": 1.6, "context_characters": 64, "incremental_policy": "inc_kl_r2_cons_s7", "cont_id": 37, "cont_bias": -0.6, "max_active_syls": 7, "min_lookahead_syls": 3, "commit_margin": 0.8, "allow_forced_commit": false, "warm_beam": true, "warm_tail_syls": 3, "warm_keep": 5, "free_keep": 2, "hysteresis_eta": 0.6}, "metric": "Keystroke flips (Flip >=1c) and Top-1 exact match after self-rescoring", "r2_test_and_blind_confirmation": {"use": "second opening of r2 test splits + Standard blind, 2026-12-22, preregistered; sentence-clustered sign-flip (20,000 permutations, two-sided, alpha 0.05) and exact two-sided McNemar", "decision": {"h1_online_flips_reduced": true, "g1_colloq_r2_online_top1_no_drop": true, "g2_colloq_r2_full_no_drop": true, "g3_public_r2_full_no_drop": true, "g4_newword_b_no_drop_vs_rs_p05": true, "g4_newword_b_above_c40": true, "g5_newword_o_no_drop_vs_rs_p05": true, "g6_standard_blind_no_drop_vs_v1": true, "g6_standard_blind_no_drop_vs_rs_p05": true, "passed": true}, "summary_sha256": "8b8cd2da403ea7db895bf9b51b25c3adfefd0eda6125d1db9203f73ad8353e50", "descriptive_sha256": "a90094c48b8ccbb52c8e8b2f140205036cb8961b653b9249ff47f5f0d9ee7286", "preflight": {"golden_incremental": {"cont_id": 37, "trajectories_checked": 72, "trajectory_step_mismatches": 0, "backspace_checked": 10, "backspace_failed": 0, "passed": true}, "newword_development": {"inputs": 2590, "flips": 0, "top1_moved": 0.0, "passed": true}, "colloq_development": {"inputs": 4509, "flips": 0, "top1_moved": 0.0, "passed": true}, "passed": true}, "h1_online_cons_s7_flips": {"inputs": 4710, "clusters": 797, "transitions": 70843, "baseline_flips": 19113, "candidate_flips": 17938, "net_flips": -1175, "baseline_flip_rate": 26.9794, "candidate_flip_rate": 25.3208, "diff_points": -1.6586, "improved_clusters": 400, "worsened_clusters": 224, "p": 4.999750012499375e-05}, "guards": {"g1_colloq_r2_online_top1_vs_rs_p05": {"inputs": 4710, "clusters": 797, "baseline_hits": 1846, "candidate_hits": 1881, "baseline_top1": 39.1932, "candidate_top1": 39.9363, "diff": 0.7431, "gained": 110, "lost": 75, "net": 35, "p": 0.050447477626118696}, "g2_colloq_r2_full_vs_rs_p05": {"inputs": 4710, "diff": 0.06369426751592357, "gained": 75, "lost": 72, "p": 0.8917054147292636, "clusters": 797, "baseline_top1": 42.35668789808917, "candidate_top1": 42.4203821656051}, "g3_public_r2_full_vs_rs_p05": {"inputs": 3372, "diff": -0.05931198102016608, "gained": 49, "lost": 51, "p": 0.9338533073346332, "clusters": 564, "baseline_top1": 54.35943060498221, "candidate_top1": 54.30011862396204}, "g4_newword_b_vs_rs_p05": {"inputs": 934, "clusters": 156, "diff": -0.4282655246252677, "gained": 14, "lost": 18, "p": 0.6522173891305435, "baseline_rate": 31.156316916488223, "candidate_rate": 30.728051391862955}, "g4_newword_b_vs_c40": {"inputs": 934, "clusters": 156, "diff": 5.995717344753747, "gained": 67, "lost": 11, "p": 4.999750012499375e-05, "baseline_rate": 24.73233404710921, "candidate_rate": 30.728051391862955}, "g5_newword_o_vs_rs_p05": {"inputs": 934, "clusters": 157, "diff": 0.0, "gained": 13, "lost": 13, "p": 1.0, "baseline_rate": 26.124197002141326, "candidate_rate": 26.124197002141326}, "g6_standard_blind_full_vs_v1": {"gain": 24, "loss": 12, "net": 12, "exact_mcnemar_p": 0.06524533522315323, "clusters": 1445, "discordant_clusters": 36, "cluster_sign_flip_p": 0.06704664766761662, "cluster_bootstrap_95": [0, 24], "design_effect": 1.0}, "g6_standard_blind_full_vs_rs_p05": {"gain": 5, "loss": 1, "net": 4, "exact_mcnemar_p": 0.21875, "clusters": 1445, "discordant_clusters": 6, "cluster_sign_flip_p": 0.21875, "cluster_bootstrap_95": [0, 9], "design_effect": 1.0}}, "online_colloq_r2_test_cons_s7": {"rs-p05": {"all": {"n": 4710, "hits": 1846, "final_top1": 39.19, "transitions": 70843, "flips_c1": 19113, "flip_c1_pct": 26.98, "flips_c2": 9877, "flip_c2_pct": 13.94, "aba_pct": 79.94, "mean_rows_key": 68.19}, "full": {"n": 797, "hits": 600, "final_top1": 75.28, "transitions": 17870, "flips_c1": 3013, "flip_c1_pct": 16.86, "flips_c2": 908, "flip_c2_pct": 5.08, "aba_pct": 86.95, "mean_rows_key": 85.8}, "mixed": {"n": 3116, "hits": 1122, "final_top1": 36.01, "transitions": 47067, "flips_c1": 13670, "flip_c1_pct": 29.04, "flips_c2": 7397, "flip_c2_pct": 15.72, "aba_pct": 81.45, "mean_rows_key": 68.84}, "initials": {"n": 797, "hits": 124, "final_top1": 15.56, "transitions": 5906, "flips_c1": 2430, "flip_c1_pct": 41.14, "flips_c2": 1572, "flip_c2_pct": 26.62, "aba_pct": 67.0, "mean_rows_key": 48.02}}, "inc-kl-r2": {"all": {"n": 4710, "hits": 1881, "final_top1": 39.94, "transitions": 70843, "flips_c1": 17938, "flip_c1_pct": 25.32, "flips_c2": 9543, "flip_c2_pct": 13.47, "aba_pct": 78.58, "mean_rows_key": 68.15}, "full": {"n": 797, "hits": 606, "final_top1": 76.04, "transitions": 17870, "flips_c1": 2802, "flip_c1_pct": 15.68, "flips_c2": 934, "flip_c2_pct": 5.23, "aba_pct": 86.7, "mean_rows_key": 85.77}, "mixed": {"n": 3116, "hits": 1154, "final_top1": 37.03, "transitions": 47067, "flips_c1": 12910, "flip_c1_pct": 27.43, "flips_c2": 7169, "flip_c2_pct": 15.23, "aba_pct": 80.49, "mean_rows_key": 68.8}, "initials": {"n": 797, "hits": 121, "final_top1": 15.18, "transitions": 5906, "flips_c1": 2226, "flip_c1_pct": 37.69, "flips_c2": 1440, "flip_c2_pct": 24.38, "aba_pct": 62.99, "mean_rows_key": 47.99}}}, "online_colloq_r2_test_cons_s6_descriptive": {"table": {"rs-p05": {"all": {"n": 4710, "hits": 1835, "final_top1": 38.96, "transitions": 70843, "flips_c1": 18854, "flip_c1_pct": 26.61, "flips_c2": 9517, "flip_c2_pct": 13.43, "aba_pct": 79.96, "mean_rows_key": 67.39}, "full": {"n": 797, "hits": 601, "final_top1": 75.41, "transitions": 17870, "flips_c1": 3040, "flip_c1_pct": 17.01, "flips_c2": 898, "flip_c2_pct": 5.03, "aba_pct": 87.08, "mean_rows_key": 84.51}, "mixed": {"n": 3116, "hits": 1117, "final_top1": 35.85, "transitions": 47067, "flips_c1": 13428, "flip_c1_pct": 28.53, "flips_c2": 7094, "flip_c2_pct": 15.07, "aba_pct": 81.68, "mean_rows_key": 68.04}, "initials": {"n": 797, "hits": 117, "final_top1": 14.68, "transitions": 5906, "flips_c1": 2386, "flip_c1_pct": 40.4, "flips_c2": 1525, "flip_c2_pct": 25.82, "aba_pct": 66.12, "mean_rows_key": 47.73}}, "inc-kl-r2": {"all": {"n": 4710, "hits": 1853, "final_top1": 39.34, "transitions": 70843, "flips_c1": 17699, "flip_c1_pct": 24.98, "flips_c2": 9192, "flip_c2_pct": 12.98, "aba_pct": 78.41, "mean_rows_key": 67.35}, "full": {"n": 797, "hits": 603, "final_top1": 75.66, "transitions": 17870, "flips_c1": 2834, "flip_c1_pct": 15.86, "flips_c2": 915, "flip_c2_pct": 5.12, "aba_pct": 87.2, "mean_rows_key": 84.48}, "mixed": {"n": 3116, "hits": 1134, "final_top1": 36.39, "transitions": 47067, "flips_c1": 12687, "flip_c1_pct": 26.96, "flips_c2": 6903, "flip_c2_pct": 14.67, "aba_pct": 80.3, "mean_rows_key": 68.0}, "initials": {"n": 797, "hits": 116, "final_top1": 14.55, "transitions": 5906, "flips_c1": 2178, "flip_c1_pct": 36.88, "flips_c2": 1374, "flip_c2_pct": 23.26, "aba_pct": 62.23, "mean_rows_key": 47.65}}}, "flips_paired": {"inputs": 4710, "clusters": 797, "transitions": 70843, "baseline_flips": 18854, "candidate_flips": 17699, "net_flips": -1155, "baseline_flip_rate": 26.6138, "candidate_flip_rate": 24.9834, "diff_points": -1.6304, "improved_clusters": 400, "worsened_clusters": 232, "p": 4.999750012499375e-05}, "top1_paired": {"inputs": 4710, "clusters": 797, "baseline_hits": 1835, "candidate_hits": 1853, "baseline_top1": 38.9597, "candidate_top1": 39.3418, "diff": 0.3822, "gained": 101, "lost": 83, "net": 18, "p": 0.3568321583920804}}, "online_colloq_r2_test_s2_cons_s7_descriptive": {"table": {"all": {"n": 4710, "hits": 1866, "final_top1": 39.62, "transitions": 70843, "flips_c1": 17911, "flip_c1_pct": 25.28, "flips_c2": 9543, "flip_c2_pct": 13.47, "aba_pct": 78.28, "mean_rows_key": 68.16}, "full": {"n": 797, "hits": 603, "final_top1": 75.66, "transitions": 17870, "flips_c1": 2759, "flip_c1_pct": 15.44, "flips_c2": 914, "flip_c2_pct": 5.11, "aba_pct": 85.95, "mean_rows_key": 85.79}, "mixed": {"n": 3116, "hits": 1141, "final_top1": 36.62, "transitions": 47067, "flips_c1": 12895, "flip_c1_pct": 27.4, "flips_c2": 7161, "flip_c2_pct": 15.21, "aba_pct": 80.3, "mean_rows_key": 68.82}, "initials": {"n": 797, "hits": 122, "final_top1": 15.31, "transitions": 5906, "flips_c1": 2257, "flip_c1_pct": 38.22, "flips_c2": 1468, "flip_c2_pct": 24.86, "aba_pct": 62.74, "mean_rows_key": 47.95}}, "flips_vs_rs_p05": {"inputs": 4710, "clusters": 797, "transitions": 70843, "baseline_flips": 19113, "candidate_flips": 17911, "net_flips": -1202, "baseline_flip_rate": 26.9794, "candidate_flip_rate": 25.2827, "diff_points": -1.6967, "improved_clusters": 407, "worsened_clusters": 232, "p": 4.999750012499375e-05}, "top1_vs_rs_p05": {"inputs": 4710, "clusters": 797, "baseline_hits": 1846, "candidate_hits": 1866, "baseline_top1": 39.1932, "candidate_top1": 39.6178, "diff": 0.4246, "gained": 100, "lost": 80, "net": 20, "p": 0.2770861456927154}}, "standard_blind": {"full": {"zh-v1": {"n": 1445, "in_pool": 1407, "top1": 1355, "top1_rate": 0.9377, "mrr": 0.9542, "fallbacks": 0}, "rs-p05": {"n": 1445, "in_pool": 1407, "top1": 1363, "top1_rate": 0.9433, "mrr": 0.9567, "fallbacks": 0}, "inc-kl-r2": {"n": 1445, "in_pool": 1407, "top1": 1367, "top1_rate": 0.946, "mrr": 0.9581, "fallbacks": 0}, "inc-kl-r2-s2": {"n": 1445, "in_pool": 1407, "top1": 1365, "top1_rate": 0.9446, "mrr": 0.9574, "fallbacks": 0}}, "abbrev": {"zh-v1": {"n": 964, "in_pool": 401, "top1": 337, "top1_rate": 0.3496, "mrr": 0.3767, "fallbacks": 0}, "rs-p05": {"n": 964, "in_pool": 401, "top1": 336, "top1_rate": 0.3485, "mrr": 0.376, "fallbacks": 0}, "inc-kl-r2": {"n": 964, "in_pool": 401, "top1": 333, "top1_rate": 0.3454, "mrr": 0.3746, "fallbacks": 0}, "inc-kl-r2-s2": {"n": 964, "in_pool": 401, "top1": 336, "top1_rate": 0.3485, "mrr": 0.3759, "fallbacks": 0}}}}, "ime_pinyin_zh_colloq_v1_r2_test": {"sentences": 797, "colloq_c40": {"all": {"inputs": 4710, "generation_top1": 36.3, "top3": 49.6, "rescored_top1": 41.8}, "full": {"inputs": 797, "generation_top1": 73.0, "top3": 85.6, "rescored_top1": 78.2}, "mixed": {"inputs": 3116, "generation_top1": 32.5, "top3": 46.9, "rescored_top1": 39.0}, "initials": {"inputs": 797, "generation_top1": 14.8, "top3": 24.1, "rescored_top1": 16.6}}, "rs_p05": {"all": {"inputs": 4710, "generation_top1": 36.6, "top3": 49.8, "rescored_top1": 42.4}, "full": {"inputs": 797, "generation_top1": 73.9, "top3": 85.7, "rescored_top1": 77.9}, "mixed": {"inputs": 3116, "generation_top1": 32.4, "top3": 47.1, "rescored_top1": 39.8}, "initials": {"inputs": 797, "generation_top1": 15.6, "top3": 24.1, "rescored_top1": 16.8}}, "v2_20m": {"all": {"inputs": 4710, "generation_top1": 37.7, "top3": 50.7, "rescored_top1": 42.4}, "full": {"inputs": 797, "generation_top1": 75.5, "top3": 85.7, "rescored_top1": 78.2}, "mixed": {"inputs": 3116, "generation_top1": 33.7, "top3": 48.1, "rescored_top1": 39.9}, "initials": {"inputs": 797, "generation_top1": 15.6, "top3": 25.8, "rescored_top1": 16.7}}}, "ime_pinyin_zh_v1_r2_test": {"sentences": 564, "colloq_c40": {"all": {"inputs": 3372, "generation_top1": 43.4, "top3": 58.9, "rescored_top1": 54.0}, "full": {"inputs": 564, "generation_top1": 79.4, "top3": 91.1, "rescored_top1": 85.5}, "mixed": {"inputs": 2244, "generation_top1": 40.0, "top3": 57.4, "rescored_top1": 52.5}, "initials": {"inputs": 564, "generation_top1": 20.7, "top3": 32.8, "rescored_top1": 28.7}}, "rs_p05": {"all": {"inputs": 3372, "generation_top1": 43.4, "top3": 59.2, "rescored_top1": 54.4}, "full": {"inputs": 564, "generation_top1": 79.3, "top3": 91.5, "rescored_top1": 86.7}, "mixed": {"inputs": 2244, "generation_top1": 40.0, "top3": 57.2, "rescored_top1": 52.6}, "initials": {"inputs": 564, "generation_top1": 21.1, "top3": 34.8, "rescored_top1": 28.9}}, "v2_20m": {"all": {"inputs": 3372, "generation_top1": 43.8, "top3": 59.2, "rescored_top1": 54.3}, "full": {"inputs": 564, "generation_top1": 79.6, "top3": 91.8, "rescored_top1": 86.3}, "mixed": {"inputs": 2244, "generation_top1": 40.5, "top3": 57.3, "rescored_top1": 52.8}, "initials": {"inputs": 564, "generation_top1": 21.5, "top3": 34.0, "rescored_top1": 28.4}}}, "ime_pinyin_zh_newword_v1_test": {"colloq_c40": {"b": {"inputs": 934, "clusters": 156, "gen_top1": 18.629550321199144, "rescored_top1": 24.73233404710921, "newword_hit": 57.38758029978587}, "a": {"inputs": 940, "clusters": 157, "gen_top1": 1.9148936170212767, "rescored_top1": 2.5531914893617023, "newword_hit": 5.957446808510638}, "a+b": {"inputs": 1874, "clusters": 157, "gen_top1": 10.245464247598719, "rescored_top1": 13.60725720384205, "newword_hit": 31.590181430096052}, "o": {"inputs": 934, "clusters": 157, "gen_top1": 21.734475374732334, "rescored_top1": 25.37473233404711, "newword_hit": 46.25267665952891}}, "rs_p05": {"b": {"inputs": 934, "clusters": 156, "gen_top1": 25.26766595289079, "rescored_top1": 31.156316916488223, "newword_hit": 73.66167023554604}, "a": {"inputs": 940, "clusters": 157, "gen_top1": 2.5531914893617023, "rescored_top1": 2.5531914893617023, "newword_hit": 6.382978723404255}, "a+b": {"inputs": 1874, "clusters": 157, "gen_top1": 13.874066168623266, "rescored_top1": 16.80896478121665, "newword_hit": 39.91462113127001}, "o": {"inputs": 934, "clusters": 157, "gen_top1": 22.59100642398287, "rescored_top1": 26.124197002141326, "newword_hit": 46.57387580299786}}, "v2_20m": {"b": {"inputs": 934, "clusters": 156, "gen_top1": 24.518201284796575, "rescored_top1": 30.728051391862955, "newword_hit": 74.19700214132763}, "a": {"inputs": 940, "clusters": 157, "gen_top1": 2.3404255319148937, "rescored_top1": 2.765957446808511, "newword_hit": 6.0638297872340425}, "a+b": {"inputs": 1874, "clusters": 157, "gen_top1": 13.393810032017075, "rescored_top1": 16.70224119530416, "newword_hit": 40.021344717182494}, "o": {"inputs": 934, "clusters": 157, "gen_top1": 23.019271948608136, "rescored_top1": 26.124197002141326, "newword_hit": 46.46680942184154}}}, "history_r2_tests_measured_on_rs_p05": {"use": "first opening of the r2 test splits, 2026-12-08, preregistered; sentence-clustered sign-flip, 20,000 permutations, two-sided, alpha 0.05", "decision": "passed", "h1_newword_test_B": {"description": "new word mentioned earlier in the context", "clusters": 156, "inputs": 934, "colloq_c40": 24.7, "v2_20m": 31.2, "diff_points": 6.4, "gained": 74, "lost": 14, "sign_flip_p": 5e-05, "newword_hit": {"colloq_c40": 57.4, "v2_20m": 73.7}}, "guard_ime_pinyin_zh_colloq_v1_r2_test": {"clusters": 797, "inputs": 4710, "colloq_c40": 41.8, "v2_20m": 42.4, "diff_points": 0.5, "gained": 91, "lost": 67, "sign_flip_p": 0.15}, "guard_ime_pinyin_zh_v1_r2_test": {"clusters": 564, "inputs": 3372, "colloq_c40": 54.0, "v2_20m": 54.4, "diff_points": 0.3, "gained": 74, "lost": 63, "sign_flip_p": 0.5}, "guard_newword_test_o": {"description": "original sentences, no replacement", "clusters": 157, "inputs": 934, "colloq_c40": 25.4, "v2_20m": 26.1, "diff_points": 0.7, "gained": 20, "lost": 13, "sign_flip_p": 0.49}, "newword_test_A": {"description": "new word without earlier mention, descriptive", "inputs": 940, "colloq_c40": 2.6, "v2_20m": 2.6}}, "history_r1_tests_measured_on_colloq_c40": {"note": "r1 test splits were opened for colloq-c40 on 2026-11-20 and 2026-11-23 and are not reopened; numbers below are colloq-c40\'s, labelled v2_20m in the 2026-11-23 release", "ime_pinyin_zh_colloq_v1_r1_test": {"use": "first opening, 2026-11-23, preregistered primary hypothesis", "sentences": 775, "kd_cont": {"all": {"inputs": 4560, "rescored_top1": 39.04, "generation_top1": 36.45, "top3": 48.84, "top10": 58.18}, "full": {"inputs": 775, "rescored_top1": 74.58, "generation_top1": 70.58, "top3": 83.61, "top10": 89.94}, "mixed": {"inputs": 3010, "rescored_top1": 35.75, "generation_top1": 33.39, "top3": 46.38, "top10": 56.21}, "initials": {"inputs": 775, "rescored_top1": 16.26, "generation_top1": 14.19, "top3": 23.61, "top10": 34.06}}, "v2_20m": {"all": {"inputs": 4560, "rescored_top1": 42.28, "generation_top1": 38.53, "top3": 51.54, "top10": 60.94}, "full": {"inputs": 775, "rescored_top1": 76.13, "generation_top1": 73.03, "top3": 85.55, "top10": 91.23}, "mixed": {"inputs": 3010, "rescored_top1": 39.53, "generation_top1": 35.25, "top3": 49.24, "top10": 59.47}, "initials": {"inputs": 775, "rescored_top1": 19.1, "generation_top1": 16.77, "top3": 26.45, "top10": 36.39}}, "vs_kd_cont": {"diff_points": 3.25, "gained": 217, "lost": 69, "sign_flip_p": 4.999750012499375e-05}}, "ime_pinyin_zh_v1_r1_test": {"use": "second opening, 2026-11-23, guard (first opening 2026-11-20 confirmed kd-cont over the shipped v1 path, 31.0 -> 49.1, p 5e-5)", "sentences": 576, "kd_cont": {"all": {"inputs": 3436, "rescored_top1": 49.1, "generation_top1": 39.9, "top3": 56.11, "top10": 67.05}, "full": {"inputs": 576, "rescored_top1": 82.64, "generation_top1": 76.56, "top3": 90.1, "top10": 95.66}, "mixed": {"inputs": 2284, "rescored_top1": 47.42, "generation_top1": 36.51, "top3": 54.6, "top10": 66.86}, "initials": {"inputs": 576, "rescored_top1": 22.22, "generation_top1": 16.67, "top3": 28.12, "top10": 39.24}}, "v2_20m": {"all": {"inputs": 3436, "rescored_top1": 51.37, "generation_top1": 41.97, "top3": 57.36, "top10": 67.87}, "full": {"inputs": 576, "rescored_top1": 84.38, "generation_top1": 77.78, "top3": 89.76, "top10": 96.01}, "mixed": {"inputs": 2284, "rescored_top1": 49.78, "generation_top1": 38.7, "top3": 56.35, "top10": 67.99}, "initials": {"inputs": 576, "rescored_top1": 24.65, "generation_top1": 19.1, "top3": 28.99, "top10": 39.24}}, "shipped_v1_path_rescored_top1": {"all": 31.0, "full": 81.6, "mixed": 23.7, "initials": 9.2}, "vs_kd_cont": {"diff_points": 2.27, "gained": 152, "lost": 74, "sign_flip_p": 0.000199990000499975}}, "ime_standard_zh_v1_r1_blind_full_rerank": {"items": 1445, "v1_top1": 1355, "v2_20m_top1": 1362, "vs_v1": {"gain": 21, "loss": 14, "net": 7, "exact_mcnemar_p": 0.31050465907901525, "clusters": 1445, "discordant_clusters": 35, "cluster_sign_flip_p": 0.3080345982700865, "cluster_bootstrap_95": [-4, 18], "design_effect": 1.0}}}, "coreml": {"stateless_fp32_vs_pytorch_max_abs": 5.01e-05, "kv4_source_vs_pytorch_max_abs": 4.67e-05, "kv4_all_functions_vs_pytorch_max_abs": 5.82e-05, "kv4_fixture_step_vs_stateless_max_abs": 1.91e-05, "kv4_fixture_score_sums_max_abs": 1.5e-05, "int8_merged_bytes": 23271109, "int8_search_vs_fp32_fixture": {"cases": 125, "shown_top1_equal": 123, "gate": 123, "exact_equal": 42, "max_common_score_diff": 0.1729, "p50_ms": 87.0, "decision": "passed"}, "swift_incremental_golden": {"cont_id": 37, "trajectories": 72, "step_top1_equal": 1990, "total_steps": 2036, "agreement_pct": 97.74, "gate_pct": 95.0, "backspace_cases_exact": "10/10"}, "mac_p50_ms_prompt48": {"prompt_prefix": 3.4, "extend_prefix_1": 1.25, "scored_step_b16": 3.36, "score_b16": 17.1}, "mac_p50_ms_prompt80": {"prompt_prefix": 4.87, "extend_prefix_1": 1.37, "scored_step_b16": 3.64, "score_b16": 17.9}, "iphone_13_pro_paired_240": {"baseline_unfrozen_top1_pct": {"full": 78.3, "initials": 25.0, "all": 51.7}, "baseline_freeze150_top1_pct": {"full": 77.5, "initials": 20.8, "all": 49.2}, "inc_kl_r2_cons_s6_freeze150_top1_pct": {"full": 77.5, "initials": 23.3, "all": 50.4}, "inc_kl_r2_cons_s7_top1_pct": {"full": 80.0, "initials": 22.5, "all": 51.2}, "baseline_gt150ms_change_pct": {"full": 4.2, "initials": 25.0, "all": 14.6}, "inc_kl_r2_gt150ms_change_pct": {"full": 0.0, "initials": 0.0, "all": 0.0}, "cons_s6_e2e_p50_p90_p95_ms": [64.6, 95.2, 105.1], "cons_s7_e2e_p50_p90_p95_ms": [67.1, 103.1, 113.8], "long_13plus_syl_p50_p95_ms": {"baseline": [223.6, 288.5], "cons_s6": [73.6, 106.2], "cons_s7": [68.2, 110.7]}, "rime_p50_p95_ms_cons_s7": [11.3, 26.0], "rime_within_60ms_pct_cons_s7": 99.66, "continuous_200s_phys_footprint_peak_mib": 41.52, "continuous_200s_p50_p95_drift_ms": [0.5, 0.8]}}, "benchmark_labels": "pinyin sets: three automatic readers agree on every character, not hand-reviewed; new-word test version: slot words replaced with held-out names and words; Standard: AI-reviewed"}'


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _verify_inference_bundle(bundle_dir: Path, allow_custom_hashes: bool = False) -> tuple[dict, str]:
    manifest_path = bundle_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing inference manifest: {manifest_path}")
    manifest_sha = _file_sha(manifest_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise SystemExit(f"Inference bundle not complete: {bundle_dir}")
    if not allow_custom_hashes:
        if manifest_sha != EXPECTED_BUNDLE_MANIFEST_SHA256:
            raise SystemExit(
                f"Inference manifest SHA256 mismatch: {manifest_sha} != {EXPECTED_BUNDLE_MANIFEST_SHA256}"
            )
        if manifest.get("checkpoint_sha256") != EXPECTED_CKPT_SHA256:
            raise SystemExit(
                f"checkpoint_sha256 mismatch: {manifest.get('checkpoint_sha256')} != {EXPECTED_CKPT_SHA256}"
            )
        if manifest.get("tokenizer_identity", {}).get("tokenizer_model_sha256") != EXPECTED_TOKENIZER_SHA256:
            raise SystemExit("tokenizer_model_sha256 mismatch in inference manifest")
    for fname, entry in manifest.get("files", {}).items():
        p = bundle_dir / fname
        if not p.is_file() or p.stat().st_size != entry["bytes"] or _file_sha(p) != entry["sha256"]:
            raise SystemExit(f"Inference file checksum mismatch: {p}")
    return manifest, manifest_sha


def _verify_coreml_dir(
    pkg_dir: Path,
    expected_bundle_sha: str,
    expected_ckpt_sha: str,
    expected_tok_sha: str,
    is_kvbatch4: bool,
) -> tuple[dict, str]:
    manifest_path = pkg_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"Missing Core ML manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("recipe") != "int8-b32":
        raise SystemExit(f"Unexpected Core ML recipe in {pkg_dir}: {manifest.get('recipe')}")
    bundle_meta = manifest.get("bundle", {})
    if bundle_meta.get("bundle_manifest_sha256") != expected_bundle_sha:
        raise SystemExit(
            f"Core ML bundle_manifest_sha256 mismatch in {pkg_dir}: "
            f"{bundle_meta.get('bundle_manifest_sha256')} != {expected_bundle_sha}"
        )
    if bundle_meta.get("checkpoint_sha256") != expected_ckpt_sha:
        raise SystemExit(
            f"Core ML checkpoint_sha256 mismatch in {pkg_dir}: "
            f"{bundle_meta.get('checkpoint_sha256')} != {expected_ckpt_sha}"
        )
    if bundle_meta.get("tokenizer_sha256") != expected_tok_sha:
        raise SystemExit(
            f"Core ML tokenizer_sha256 mismatch in {pkg_dir}: "
            f"{bundle_meta.get('tokenizer_sha256')} != {expected_tok_sha}"
        )
    if is_kvbatch4 and set(manifest.get("functions", {})) != KVBATCH4_FUNCTIONS:
        raise SystemExit(
            f"Unexpected kvbatch-v4 functions in {pkg_dir}: {sorted(manifest.get('functions', {}))}"
        )
    mlpkg = pkg_dir / "model.mlpackage"
    for rel in COREML_REQUIRED_FILES:
        f = mlpkg / rel
        if not f.is_file() or f.stat().st_size <= 0:
            raise SystemExit(f"Missing or empty Core ML payload file: {f}")
    return manifest, _file_sha(manifest_path)


def _copy_coreml(src_dir: Path, dst_dir: Path) -> None:
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src_dir / "manifest.json", dst_dir / "manifest.json")
    for rel in COREML_REQUIRED_FILES:
        target = dst_dir / "model.mlpackage" / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src_dir / "model.mlpackage" / rel, target)


def _load_eval_summary(confirm_summary: Path | None, descriptive_json: Path | None) -> dict:
    eval_doc = json.loads(BAKED_EVAL_SUMMARY_JSON)
    if confirm_summary is not None:
        s = json.loads(confirm_summary.read_text(encoding="utf-8"))
        eval_doc["r2_test_and_blind_confirmation"]["decision"] = s["decision"]
        eval_doc["r2_test_and_blind_confirmation"]["summary_sha256"] = _file_sha(confirm_summary)
        eval_doc["r2_test_and_blind_confirmation"]["h1_online_cons_s7_flips"] = {
            k: v for k, v in s["h1"].items() if not k.endswith("_cluster_ids")
        }
    if descriptive_json is not None:
        eval_doc["r2_test_and_blind_confirmation"]["descriptive_sha256"] = _file_sha(descriptive_json)
    return eval_doc


def _extract_source_snapshot(repo_root: Path, src_out: Path) -> None:
    archive_bytes = subprocess.check_output(
        ["git", "-C", str(repo_root), "archive", "--format=tar", "HEAD", *SOURCE_ENTRIES],
    )
    src_out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        for member in tf.getmembers():
            if (
                member.issym()
                or member.islnk()
                or Path(member.name).is_absolute()
                or ".." in Path(member.name).parts
            ):
                raise SystemExit(f"Unsafe archive entry in source snapshot: {member.name}")
            if member.isdir():
                (src_out / member.name).mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target = src_out / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                with tf.extractfile(member) as src_f, target.open("wb") as dst_f:
                    shutil.copyfileobj(src_f, dst_f)


def _run_verify_release(out_dir: Path) -> dict:
    spec = importlib.util.spec_from_file_location("verify_release", out_dir / "verify_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    manifest, files = mod.verify(out_dir, hashes=True)
    return {"verified_files": len(files), "source_commit": manifest["source_commit"]}


def build_release(
    repo_root: Path,
    base_dir: Path,
    inference_dir: Path,
    stateless_coreml: Path,
    kvbatch4_coreml: Path,
    out_dir: Path,
    confirm_summary: Path | None = None,
    descriptive_json: Path | None = None,
    allow_dirty: bool = False,
    allow_custom_hashes: bool = False,
) -> dict:
    repo_root = repo_root.resolve()
    base_dir = base_dir.resolve()
    inference_dir = inference_dir.resolve()
    stateless_coreml = stateless_coreml.resolve()
    kvbatch4_coreml = kvbatch4_coreml.resolve()
    out_dir = out_dir.resolve()

    if out_dir.exists():
        raise SystemExit(f"Output directory already exists: {out_dir}")
    if not allow_dirty:
        dirty = _git(repo_root, "status", "--porcelain", "--untracked-files=no")
        if dirty:
            raise SystemExit(f"Repository has uncommitted tracked changes:\n{dirty}")
    source_commit = _git(repo_root, "rev-parse", "--short", "HEAD")

    base_release = json.loads((base_dir / "RELEASE.json").read_text(encoding="utf-8"))
    if base_release.get("repo_id") != REPO_ID or base_release.get("format") != "vimeml_hf_release_v1":
        raise SystemExit(f"Unexpected base RELEASE.json in {base_dir}")

    inf_manifest, inf_manifest_sha = _verify_inference_bundle(
        inference_dir, allow_custom_hashes=allow_custom_hashes
    )
    ckpt_sha = inf_manifest["checkpoint_sha256"]
    tok_sha = inf_manifest["tokenizer_identity"]["tokenizer_model_sha256"]
    _, stateless_sha = _verify_coreml_dir(stateless_coreml, inf_manifest_sha, ckpt_sha, tok_sha, is_kvbatch4=False)
    _, kvbatch4_sha = _verify_coreml_dir(kvbatch4_coreml, inf_manifest_sha, ckpt_sha, tok_sha, is_kvbatch4=True)

    out_dir.mkdir(parents=True, exist_ok=False)

    # 1. Preserve 200m/, 800m/, readings/, LICENSE, LICENSE-EXCEPTION from base snapshot.
    for fname in PRESERVED_ROOT_FILES:
        src = base_dir / fname
        if src.is_file():
            shutil.copyfile(src, out_dir / fname)
        elif (repo_root / fname).is_file():
            shutil.copyfile(repo_root / fname, out_dir / fname)
        else:
            raise SystemExit(f"Missing preserved root file: {fname}")
    for tree in PRESERVED_TREES:
        src_tree = base_dir / tree
        if not src_tree.is_dir():
            raise SystemExit(f"Missing preserved directory in base snapshot: {src_tree}")
        shutil.copytree(src_tree, out_dir / tree)

    # 2. Replace 20m/inference/ and 20m/coreml/* packages.
    dst_inf = out_dir / "20m/inference"
    dst_inf.mkdir(parents=True, exist_ok=True)
    for fname in ("config.json", "manifest.json", "tokenizer.model", "weights.pt"):
        shutil.copyfile(inference_dir / fname, dst_inf / fname)
    _copy_coreml(stateless_coreml, out_dir / "20m/coreml/ios18-int8-block32")
    _copy_coreml(kvbatch4_coreml, out_dir / "20m/coreml/ios18-int8-block32-kvbatch-v4")

    # 3. Clean source snapshot from git archive HEAD.
    _extract_source_snapshot(repo_root, out_dir / "source")

    # 4. Evaluation summary and root metadata/scripts.
    eval_dir = out_dir / "20m/evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    eval_doc = _load_eval_summary(confirm_summary, descriptive_json)
    (eval_dir / "summary.json").write_text(
        json.dumps(eval_doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8", newline="\n"
    )
    (out_dir / ".gitattributes").write_text(GITATTRIBUTES_TEXT, encoding="utf-8", newline="\n")
    (out_dir / "verify_release.py").write_text(VERIFY_RELEASE_PY, encoding="utf-8", newline="\n")
    (out_dir / "infer.py").write_text(INFER_PY, encoding="utf-8", newline="\n")
    (out_dir / "NOTICE.md").write_text(NOTICE_MD, encoding="utf-8", newline="\n")
    (out_dir / "README.md").write_text(README_MD, encoding="utf-8", newline="\n")

    # 5. Recompute RELEASE.json and SHA256SUMS.txt.
    excluded = {".gitattributes", "RELEASE.json", "SHA256SUMS.txt"}
    files_meta = {}
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir).as_posix()
        if rel in excluded:
            continue
        files_meta[rel] = {"bytes": p.stat().st_size, "sha256": _file_sha(p)}

    models = dict(base_release["models"])
    models["20m"] = {
        "release_name": "vimeml-zh-v2-20m",
        "arm": "inc-kl-r2",
        "checkpoint_sha256": ckpt_sha,
        "bundle_manifest_sha256": inf_manifest_sha,
        "coreml_manifest_sha256": {
            "stateless_int8": stateless_sha,
            "kvbatch_v4_int8": kvbatch4_sha,
        },
        "default_incremental_policy": "inc_kl_r2_cons_s7",
        "cont_id": 37,
        "training_source_commit": source_commit,
        "updated_utc_date": "2026-12-22",
        "previous": PREVIOUS_20M,
    }
    release_doc = {
        "format": "vimeml_hf_release_v1",
        "repo_id": REPO_ID,
        "license": "gpl-3.0-or-later",
        "model_version": "zh-v2",
        "models": models,
        "architecture": base_release["architecture"],
        "source_repository": SOURCE_REPO,
        "source_commit": source_commit,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "files": files_meta,
    }
    release_path = out_dir / "RELEASE.json"
    release_path.write_text(
        json.dumps(release_doc, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    sums_lines = []
    for name in sorted(set(files_meta) | {"RELEASE.json"}):
        digest = files_meta[name]["sha256"] if name in files_meta else _file_sha(release_path)
        sums_lines.append(f"{digest}  {name}")
    (out_dir / "SHA256SUMS.txt").write_text("\n".join(sums_lines) + "\n", encoding="utf-8", newline="\n")

    verified = _run_verify_release(out_dir)
    return {
        "repo_id": REPO_ID,
        "source_commit": source_commit,
        "verified_files": verified["verified_files"],
        "out_dir": str(out_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--base-dir", type=Path, help="Local Voltline/vimeml-zh-v2 snapshot (downloads if omitted).")
    parser.add_argument(
        "--inference-dir",
        type=Path,
        default=ROOT / "artifacts/releases/vimeml-zh-v2-20m-inc-kl-r2/inference",
    )
    parser.add_argument("--stateless-coreml", type=Path, required=True)
    parser.add_argument("--kvbatch4-coreml", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--confirm-summary", type=Path)
    parser.add_argument("--descriptive-json", type=Path)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--allow-custom-hashes", action="store_true")
    parser.add_argument("--upload", action="store_true")
    parser.add_argument(
        "--commit-message",
        default="Update 20m to inc-kl-r2 (consensus sliding incremental stability)",
    )
    args = parser.parse_args()

    if args.base_dir is not None:
        base_dir = args.base_dir
    else:
        from huggingface_hub import snapshot_download

        base_dir = Path(
            snapshot_download(
                repo_id=REPO_ID,
                repo_type="model",
                ignore_patterns=["20m/*", "20m/**", "source/*", "source/**"],
            )
        )

    result = build_release(
        repo_root=args.repo_root,
        base_dir=base_dir,
        inference_dir=args.inference_dir,
        stateless_coreml=args.stateless_coreml,
        kvbatch4_coreml=args.kvbatch4_coreml,
        out_dir=args.out_dir,
        confirm_summary=args.confirm_summary,
        descriptive_json=args.descriptive_json,
        allow_dirty=args.allow_dirty,
        allow_custom_hashes=args.allow_custom_hashes,
    )

    if args.upload:
        token = os.environ.get("HF_TOKEN")
        if not token:
            raise SystemExit("HF_TOKEN environment variable is required with --upload.")
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        info = api.upload_folder(
            repo_id=REPO_ID,
            repo_type="model",
            folder_path=str(args.out_dir.resolve()),
            commit_message=args.commit_message,
            delete_patterns=["20m/**", "source/**"],
        )
        result["upload"] = str(info)

    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
