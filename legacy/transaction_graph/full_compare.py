"""Matched-budget HI-Small experiment. All three arms freeze before test evaluation."""
import argparse
import json
import os
import sys
import time
from array import array
from pathlib import Path

import numpy as np
import psutil
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from legacy.transaction_graph.dataset import TransactionDataset
from mugel.data.preprocess import DEFAULT_OUTPUT
from mugel.evaluation import binary_metrics, choose_threshold
from legacy.transaction_graph.evaluation import stage2_metrics
from legacy.transaction_graph.model import MuGEL, model_inputs
from legacy.transaction_graph.losses import TransactionLoss, joint_losses
from legacy.transaction_graph.trainer import joint_predict, make_loader, predict, seed_everything


def save(path, value):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def report(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def peak_mb():
    mem = psutil.Process().memory_info()
    if hasattr(mem, "peak_wset"):
        return mem.peak_wset / 2**20
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (2**20 if sys.platform == "darwin" else 1024)


@torch.no_grad()
def assess(model, ds, loader, thresholds, device):
    if model.stage == 1:
        pred = predict(model, loader, TransactionLoss().to(device), device)
        threshold = choose_threshold(pred["y"], pred["probability"]) if thresholds is None else thresholds["tx"]
        return {"tx": binary_metrics(pred["y"], pred["probability"], threshold)}, {"tx": threshold}

    # Keep exact scores only for valid supervision. Only event-eligible targets
    # need candidate transaction IDs for the gated/ungated set comparison.
    tasks = ("tx", "candidate_risk", "member")
    ys = {k: array("b") for k in tasks}
    ps = {k: array("f") for k in tasks}
    event_records, group_lengths = [], array("i")
    status = np.zeros(3, np.int64)
    masked = unknown = 0
    for batch in loader:
        for r in joint_predict(model, ds, [batch], device):
            status += np.bincount(r["status"], minlength=3)
            known = r["member"][0] >= 0
            masked += int((~known).sum())
            unknown += int((~r["known_tx"]).sum())
            sizes = np.bincount(r["group"][known])
            group_lengths.frombytes(sizes[sizes > 0].astype(np.int32).tobytes())
            for k in tasks:
                labels, probs = r[k]
                valid = labels >= 0
                ys[k].frombytes(labels[valid].astype(np.int8).tobytes())
                ps[k].frombytes(probs[valid].astype(np.float32).tobytes())
            if any(len(v) >= 2 for v in r["events"].values()):
                event_records.append(r)
    result, cuts = {}, {} if thresholds is None else dict(thresholds)
    for k in tasks:
        labels, probs = np.asarray(ys[k]), np.asarray(ps[k])
        if thresholds is None:
            cuts[k] = choose_threshold(labels, probs) if len(labels) else .5
        result[k] = binary_metrics(labels, probs, cuts[k]) if len(labels) else {"count": 0, "auprc": None}
    if group_lengths:
        starts = np.r_[0, np.cumsum(group_lengths)[:-1]]
        truth, pred = np.asarray(ys["member"]), np.asarray(ps["member"]) >= cuts["member"]
        tp = np.add.reduceat(truth * pred, starts, dtype=np.int64)
        den = np.add.reduceat(truth.astype(int) + pred, starts)
        result["member_macro_f1"] = float(np.mean(2 * tp / den.clip(min=1)))
    for mode, risk_cut in [("gated", cuts["candidate_risk"]), ("ungated", -1.)]:
        if event_records:
            m, _ = stage2_metrics(event_records, dict(cuts, candidate_risk=risk_cut))
            result[mode] = {k:v for k,v in m.items() if k.startswith("event_recovery_")}
        else:
            result[mode] = {"event_recovery_target_pairs": 0}
    result.update(match_counts=status.tolist(), masked_associations=masked, unknown_annotations=unknown)
    return result, cuts


def write_comparison(out):
    """Summarize completed arms and paired event metrics from the frozen test runs."""
    rows = ["| Arm | Epoch selected | AP | ROC-AUC | Precision | Recall | F1 | Fit + validation hours | Process high-water MiB | Effective tx/risk/member labels |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arm in ("stage1", "stage1_continued", "stage2"):
        folder = out / arm
        test = json.loads((folder / "test.json").read_text())
        progress = json.loads((folder / "progress.json").read_text())
        epoch = json.loads((folder / "frozen.json").read_text())["best_epoch"]
        scores = [test["tx"][key] for key in ("auprc","roc_auc","precision","recall","f1")]
        rows.append("| " + " | ".join([arm, str(epoch), *[f"{x:.5f}" for x in scores],
                    f"{progress['seconds']/3600:.2f}", f"{progress['peak_process_mb']:.0f}", str(progress["counts"])]) + " |")
    rows += ["", "| Stage 2 test task | Valid count | Positives | AP | Precision | Recall | F1 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ("candidate_risk","member"):
        rows.append("| " + name + " | " + " | ".join(str(test[name].get(k)) for k in
                    ("count","positives","auprc","precision","recall","f1")) + " |")
    rows += ["", "| Recovery mode | Eligible target-event pairs | DFS coverage | Mean Jaccard | Jaccard >= 0.5 |",
             "|---|---:|---:|---:|---:|"]
    for mode in ("gated","ungated"):
        rows.append("| " + mode + " | " + " | ".join(str(test[mode].get("event_recovery_"+k)) for k in
                    ("target_pairs","dfs_coverage","mean_jaccard","at_05")) + " |")
    if test["gated"]["event_recovery_target_pairs"]:
        delta = test["ungated"]["event_recovery_mean_jaccard"] - test["gated"]["event_recovery_mean_jaccard"]
        rows.append(f"\nRemoving the risk filter at the frozen member threshold changes mean Jaccard by {delta:+.5f}.")
    (out/"comparison.md").write_text("\n".join(rows)+"\n",encoding="utf8")


def run(args):
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    ds = TransactionDataset(args.data, "all")
    ids = [np.flatnonzero(ds.arrays["split"] == i) for i in range(3)]
    pos = int(ds.arrays["y"][ids[0]].sum())
    weight = (len(ids[0]) - pos) / pos
    cfg = dict(vars(args), splits=list(map(len, ids)), pos_weight=weight, seed=42,
               lr=.001, weight_decay=.0001, selection="full validation transaction average precision")
    manifest = out / "protocol.json"
    if manifest.exists() and json.loads(manifest.read_text()) != cfg:
        raise ValueError("Output directory belongs to a different protocol")
    report(manifest, cfg)
    criterion = TransactionLoss(weight).to(args.device)
    arms = ("stage1", "stage1_continued", "stage2")
    for arm in arms:
        folder = out / arm
        folder.mkdir(exist_ok=True)
        if (folder / "frozen.json").exists():
            continue
        stage = 2 if arm == "stage2" else 1
        seed_everything(42)
        model = MuGEL(stage=stage).to(args.device)
        if arm != "stage1":
            state = torch.load(out/"stage1/best.pt", map_location=args.device, weights_only=True)
            missing, extra = model.load_state_dict(state["model"], strict=False)
            assert not extra and all(k.startswith("group.") for k in missing)
        opt = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
        resume, best = folder/"latest.pt", folder/"best.pt"
        ep, offset, elapsed = 0, 0, 0.
        counts = np.zeros(3, np.int64)
        if resume.exists():
            s = torch.load(resume, map_location="cpu", weights_only=True)
            model.load_state_dict(s["model"])
            opt.load_state_dict(s["optimizer"])
            torch.set_rng_state(s["rng"])
            if args.device == "cuda":
                torch.cuda.set_rng_state(s["cuda_rng"])
            ep, offset, elapsed = s["epoch"], s["offset"], s["seconds"]
            counts[:] = s["counts"]
        start = time.monotonic()
        def progress(next_epoch, done):
            info = dict(epoch=next_epoch, offset=done, seconds=elapsed + time.monotonic()-start,
                        peak_process_mb=peak_mb(), counts=counts.tolist(),
                        peak_gpu_mb=torch.cuda.max_memory_allocated()/2**20 if args.device=="cuda" else 0)
            save(resume, dict(info, model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(),
                              cuda_rng=torch.cuda.get_rng_state() if args.device=="cuda" else None))
            report(folder/"progress.json", info)
            print(arm, info, flush=True)
        for epoch in range(ep,args.epochs):
            order = np.random.default_rng(42+epoch).permutation(ids[0])
            model.train()
            for b in make_loader(ds, order[offset:], args.batch, 42, False):
                b = b.to(args.device)
                opt.zero_grad(set_to_none=True)
                z = model(**model_inputs(b, stage))
                if stage == 1:
                    loss = criterion(z["transaction_logits"][b.y_mask], b.y[b.y_mask])
                else:
                    tx, risk, member = joint_losses(z,b,criterion)
                    loss = tx + .5*risk + .5*member
                    counts[1:] += [int(b.candidate_risk_mask.sum()), int(b.member_mask.sum())]
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),5.,error_if_nonfinite=True)
                opt.step()
                n = int(b.y_mask.sum())
                counts[0] += n
                offset += n
                if offset == args.batch or offset % (args.batch * 128) == 0:
                    progress(epoch, offset)
            progress(epoch, len(order))
            val, cuts = assess(model, ds, make_loader(ds,ids[1],args.batch,42),None,args.device)
            score = val["tx"]["auprc"]
            if not best.exists() or score > torch.load(best,map_location="cpu",weights_only=True)["score"]:
                save(best,dict(model=model.state_dict(), stage=stage, epoch=epoch+1, score=score, thresholds=cuts, config=cfg))
            report(folder/f"val-{epoch+1}.json", val)
            offset = 0
            progress(epoch+1,0)
        report(folder/"frozen.json", {"best_epoch":torch.load(best,map_location="cpu",weights_only=True)["epoch"]})
    for arm in arms:
        folder = out / arm
        if (folder/"test.json").exists():
            continue
        s = torch.load(folder/"best.pt",map_location=args.device,weights_only=True)
        model = MuGEL(stage=s["stage"]).to(args.device)
        model.load_state_dict(s["model"])
        start = time.monotonic()
        metrics,_ = assess(model,ds,make_loader(ds,ids[2],args.batch,42),s["thresholds"],args.device)
        report(folder/"test.json",dict(metrics,seconds=time.monotonic()-start,peak_process_mb=peak_mb()))
    results = {arm:json.loads((out/arm/"test.json").read_text()) for arm in arms}
    report(out/"comparison.json", results)
    write_comparison(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs",type=int,default=2)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    parser.add_argument("--data",default=str(DEFAULT_OUTPUT/"amlsim_hi_small"))
    parser.add_argument("--output",default="outputs/hi_small_full")
    run(parser.parse_args())
