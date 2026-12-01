#!/usr/bin/env python
"""Light fine-tune (roadmap step 8): a small residual adapter on top of frozen SSCD features.

Goal: make the copy descriptor invariant to restyling (cartoon / paint / sketch) and heavy edits
without retraining the backbone (no big GPU needed). Training pairs are (archive frame, synthetic
edit of it); other frames in the batch are negatives (InfoNCE).

Leakage control: training frames come ONLY from archive videos whose incident is NOT in the frozen
TEST split, so evaluation on test clips uses incidents/videos the adapter never saw.

    python scripts/train_adapter.py --frames 3000 --epochs 40
    python scripts/build_copy_index.py --backend sscd_adapt   # then benchmark/calibrate as usual
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from src.config import settings  # noqa: E402
from src.features import copy_descriptor as cd  # noqa: E402

EVAL = ROOT / "data" / "eval"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    import bench_copy_descriptors as bench

    rows, _v2v, bp, incident, _lin = bench.load_archive()
    test_inc = {r["incident_id"] for r in csv.DictReader((EVAL / "frozen_v1" / "manifest.csv").open())
                if r["split"] == "test" and r["incident_id"]}
    test_vids = {r["expected_video_id"] for r in csv.DictReader((EVAL / "frozen_v1" / "manifest.csv").open())
                 if r["split"] == "test"} | {r["other_video_id"] for r in csv.DictReader((EVAL / "frozen_v1" / "manifest.csv").open())
                                             if r["split"] == "test" and r.get("other_video_id")}
    allowed = [r for r in rows if r["faiss_vector_id"] and int(r["faiss_vector_id"]) not in bp
               and incident.get(r["video_id"]) not in test_inc and r["video_id"] not in test_vids
               and (settings.keyframes_dir / r["video_id"] / Path(r["frame_path"]).name).exists()]
    print(f"{len(allowed)} eligible frames from {len({r['video_id'] for r in allowed})} videos "
          f"(test incidents excluded: {len(test_inc)})", flush=True)
    rng.shuffle(allowed)
    picks = []
    for r in allowed:
        with Image.open(settings.keyframes_dir / r["video_id"] / Path(r["frame_path"]).name) as im:
            im = im.convert("RGB")
        if np.asarray(im.convert("L")).std() < 25:
            continue
        picks.append((r, im))
        if len(picks) >= args.frames:
            break

    distractors = [im for _, im in picks[-60:]]
    T = bench.make_transforms(rng, distractors)
    aug_names = ["cartoon", "paint_filter", "pencil_sketch", "crop_50", "mirror_crop_70", "text_overlay",
                 "pip_45", "blur", "screen_record", "grayscale"]
    t0 = time.time()
    X = cd.embed([im for _, im in picks], "sscd")                     # originals (L2-normalised)
    A, owner = [], []
    for name in aug_names:
        imgs = []
        for i, (_, im) in enumerate(picks):
            if rng.random() < 0.6:                                     # 60% of frames per augmentation
                imgs.append(T[name](im))
                owner.append(i)
        A.append(cd.embed(imgs, "sscd"))
        print(f"  embedded {name}: {len(imgs)}  ({(time.time() - t0) / 60:.1f} min)", flush=True)
    A = np.concatenate(A)
    owner = np.asarray(owner)
    vid_of = np.asarray([hash(r["video_id"]) for r, _ in picks])

    adapter = cd.Adapter(512)
    opt = torch.optim.AdamW(adapter.parameters(), lr=1e-3, weight_decay=1e-4)
    Xt, At = torch.from_numpy(X), torch.from_numpy(A)
    ot, vt = torch.from_numpy(owner), torch.from_numpy(vid_of)
    tau = 0.05
    for ep in range(args.epochs):
        perm = torch.randperm(len(At))
        tot = 0.0
        for b in range(0, len(perm), 512):
            idx = perm[b:b + 512]
            a = adapter(At[idx])
            o = adapter(Xt[ot[idx]])
            logits = a @ o.T / tau
            # frames of the same video are not negatives of each other
            same_vid = vt[ot[idx]][:, None] == vt[ot[idx]][None, :]
            eye = torch.eye(len(idx), dtype=torch.bool)
            logits = logits.masked_fill(same_vid & ~eye, -1e4)
            target = torch.arange(len(idx))
            loss = 0.5 * (torch.nn.functional.cross_entropy(logits, target)
                          + torch.nn.functional.cross_entropy(logits.T, target))
            # stay close to SSCD on originals (don't forget plain copy detection)
            loss = loss + 2.0 * (1 - (adapter(Xt[ot[idx]]) * Xt[ot[idx]]).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * len(idx)
        if ep % 5 == 0 or ep == args.epochs - 1:
            print(f"  epoch {ep}: loss {tot / len(At):.4f}", flush=True)

    out = cd.ADAPTER_PATH
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(adapter.state_dict(), out)
    meta = {"frames": len(picks), "augmentations": aug_names, "epochs": args.epochs, "seed": args.seed,
            "excluded_test_incidents": sorted(test_inc), "minutes": round((time.time() - t0) / 60, 1)}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
