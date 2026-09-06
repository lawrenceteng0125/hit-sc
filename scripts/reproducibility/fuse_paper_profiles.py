#!/usr/bin/env python3
"""Paper-profile fusion for frozen HIT branch predictions.

This is deliberately a post-training utility.  It never trains branches and
never uses a held-out outer fold/cohort label to choose its alpha, calibration
policy, or decision threshold.
"""
from __future__ import annotations

import argparse, json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, roc_auc_score


def metrics(y, p, threshold=None):
    y, p = np.asarray(y, int), np.asarray(p, float)
    if p.shape[1] == 2 and threshold is not None:
        pred = (p[:, 1] >= threshold).astype(int)
        auc = roc_auc_score(y, p[:, 1])
    else:
        pred = p.argmax(1)
        auc = roc_auc_score(y, p[:, 1]) if p.shape[1] == 2 else np.mean([roc_auc_score((y == c).astype(int), p[:, c]) for c in range(p.shape[1]) if len(np.unique(y == c)) == 2])
    bacc, mf1 = balanced_accuracy_score(y, pred), f1_score(y, pred, average="macro")
    return {"auroc": float(auc), "balanced_acc": float(bacc), "macro_f1": float(mf1), "composite": float((max(auc, 0)*max(bacc, 0)*max(mf1, 0)) ** (1/3))}


def prob_columns(frame):
    return sorted([c for c in frame if c.startswith("prob_")], key=lambda c: int(c.split("_")[1]))


def load_pair(root, cell_branch, state_branch, dataset, fold, prediction_fold=None):
    def load(branch):
        # Within-dataset OOF uses five physical fold files. Manifest-backed
        # LOCO tasks each write one physical fold_0 file; their logical source
        # identity is supplied separately through ``fold`` below.
        source_fold = fold if prediction_fold is None else prediction_fold
        path = root / branch / dataset / f"fold_{source_fold}_predictions.csv"
        if not path.exists(): raise FileNotFoundError(path)
        df = pd.read_csv(path); df["fold"] = fold; return df[["fold", "group", "y_true", *prob_columns(df)]]
    cell, state = load(cell_branch), load(state_branch)
    cp, sp = prob_columns(cell), prob_columns(state)
    merged = cell.rename(columns={c: c+"__cell" for c in cp}).merge(state.rename(columns={c: c+"__state" for c in sp}), on=["fold", "group", "y_true"], validate="one_to_one")
    if len(merged) != len(cell) or len(merged) != len(state): raise RuntimeError("Branch alignment dropped predictions")
    return merged.sort_values(["fold", "group"]).reset_index(drop=True)


def probs(frame, suffix):
    return frame[sorted([c for c in frame if c.endswith(suffix)], key=lambda c: int(c.split("_")[1]))].to_numpy(float)


def blend_probabilities(cell, state, alpha_cell):
    """Fuse branch probabilities using the public cell-branch convention."""
    return alpha_cell * cell + (1 - alpha_cell) * state


def choose_alpha(frame, epsilon=.01, branch_delta=.005, prior_cell=.9, prior_state=.2, prior_tie=.2):
    cell, state, y = probs(frame, "__cell"), probs(frame, "__state"), frame.y_true.to_numpy(int)
    # Historical selection pools the available outer-train OOF patients; the
    # held-out outer fold is absent from ``frame``.
    cm, sm = metrics(y, cell)["composite"], metrics(y, state)["composite"]
    prior = prior_cell if cm > sm + branch_delta else prior_state if sm > cm + branch_delta else prior_tie
    # Alpha is consistently the regulon-cell-branch weight.  The priors and
    # final tie-break complement the historical state-weight convention for
    # within-dataset OOF fusion.  In LOCO, this same cell-weight convention is
    # also used for source-only policy selection and held-out-cohort fusion.
    rows = [(round(alpha_cell, 2), metrics(y, blend_probabilities(cell, state, alpha_cell))["composite"]) for alpha_cell in np.arange(0, 1.001, .01)]
    best = max(score for _, score in rows)
    alpha_cell, score = min((row for row in rows if row[1] >= best-epsilon), key=lambda row: (abs(row[0]-prior), -row[1], -row[0]))
    return alpha_cell, {"selection_metric": "composite", "cell_score": cm, "state_score": sm, "prior_alpha_cell": prior, "best_score": best, "selected_score": score, "eligible_count": sum(score >= best-epsilon for _, score in rows)}


def write_summary(out, payload):
    out.mkdir(parents=True, exist_ok=True); (out / "summary.json").write_text(json.dumps(payload, indent=2, sort_keys=True)+"\n")


def within(args):
    root, out = Path(args.branch_root), Path(args.output_dir); all_metrics=[]
    for dataset in args.datasets.split(","):
        frames = [load_pair(root,args.cell_branch,args.state_branch,dataset,fold) for fold in range(5)]
        output=[]; selections=[]
        for fold, target in enumerate(frames):
            source = pd.concat([x for i,x in enumerate(frames) if i != fold], ignore_index=True)
            alpha_cell, diagnostic = choose_alpha(source); p=blend_probabilities(probs(target,"__cell"), probs(target,"__state"), alpha_cell)
            row=target[["fold","group","y_true"]].copy(); row["selected_alpha_cell_weight"]=alpha_cell; row["y_pred"]=p.argmax(1)
            for c in range(p.shape[1]): row[f"prob_{c}"]=p[:,c]
            ds=out/dataset; ds.mkdir(parents=True,exist_ok=True); row.to_csv(ds/f"fold_{fold}_predictions.csv",index=False); output.append(row); selections.append({"outer_fold":fold,"alpha_cell":alpha_cell,"selection":diagnostic})
        merged=pd.concat(output).sort_values(["fold","group"])
        # Patient-level OOF metrics are calculated after all five held-out
        # folds have been fused; the six dataset results are then averaged.
        fold_metrics=[metrics(row.y_true,row[prob_columns(row)].to_numpy(float)) for row in output]
        m=metrics(merged.y_true,merged[prob_columns(merged)].to_numpy(float))
        merged.to_csv(out/dataset/"oof_predictions.csv",index=False)
        write_summary(out/dataset,{"dataset":dataset,"fusion":"outer-fold-safe stabilized probability fusion","fold_selection":selections,"fold_metrics":fold_metrics,"metrics":m}); all_metrics.append(m)
    macro={k:float(np.mean([m[k] for m in all_metrics])) for k in all_metrics[0]}; write_summary(out,{"profile":"within_dataset_primary","macro_metrics":macro,"datasets":args.datasets.split(",")})


def rank(p):
    q=(pd.Series(p[:,1]).rank(method="average").to_numpy()-.5)/len(p); return np.c_[1-q,q]
def zlogit(source,target):
    s=np.clip(source[:,1],1e-12,1-1e-12); t=np.clip(target[:,1],1e-12,1-1e-12); a=np.log(s/(1-s)); b=np.log(t/(1-t)); mu,sd=a.mean(),max(a.std(),1e-12); x=1/(1+np.exp(-np.clip((b-mu)/sd,-50,50))); return np.c_[1-x,x]
def threshold(p,y,kind):
    score=p[:,1]
    if kind in {"source_prevalence", "source_prevalence_median"}: return float(np.quantile(score,1-np.mean(y==1)))
    candidate=np.unique(np.r_[np.linspace(0,1,201),score]); key="balanced_acc" if kind=="source_balanced" else "composite"; return max(candidate,key=lambda t:metrics(y,p,float(t))[key])


def loco(args):
    plan=json.loads(Path(args.plan).read_text())[args.task]; root,out=Path(args.branch_root),Path(args.output_dir); outer=[]
    policy_selection_metric = args.loco_policy_selection_metric
    policies=[("rank_sourceprev","rank","source_prevalence"),("rank_sourceprev_median","rank","source_prevalence_median"),("rank_sourcebalanced","rank","source_balanced"),("rank_sourcecomposite","rank","source_composite"),("raw_sourceprev","none","source_prevalence"),("raw_sourceprev_median","none","source_prevalence_median"),("raw_sourcebalanced","none","source_balanced"),("raw_sourcecomposite","none","source_composite"),("zlogit_sourceprev","zscore_logit","source_prevalence"),("zlogit_sourcebalanced","zscore_logit","source_balanced"),("zlogit_sourcecomposite","zscore_logit","source_composite")]
    allowed_normalizations = {item.strip() for item in args.loco_normalizations.split(",") if item.strip()}
    policies = [policy for policy in policies if policy[1] in allowed_normalizations]
    if not policies:
        raise ValueError("--loco-normalizations did not select a supported normalization")
    for outer_i, spec in enumerate(plan["outer"]):
        src=[load_pair(root,args.cell_branch,args.state_branch,x["dataset_name"],i,prediction_fold=0) for i,x in enumerate(spec["inner"])]; alpha_cell,ad=choose_alpha(pd.concat(src)); ranked=[]
        for name,norm,kind in policies:
            scores=[]
            for i,val in enumerate(src):
                train=src[1-i]; a=blend_probabilities(probs(train,"__cell"), probs(train,"__state"), alpha_cell); b=blend_probabilities(probs(val,"__cell"), probs(val,"__state"), alpha_cell); aa,bb=(rank(a),rank(b)) if norm=="rank" else (a,b) if norm=="none" else (zlogit(a,a),zlogit(a,b)); scores.append(metrics(val.y_true,bb,threshold(aa,train.y_true,kind))[policy_selection_metric])
            ranked.append((min(scores),-len(ranked),name,norm,kind))
        _,_,name,norm,kind=max(ranked); target=load_pair(root,args.cell_branch,args.state_branch,spec["dataset_name"],outer_i,prediction_fold=0); source=pd.concat(src); a=blend_probabilities(probs(source,"__cell"), probs(source,"__state"), alpha_cell); b=blend_probabilities(probs(target,"__cell"), probs(target,"__state"), alpha_cell); aa,bb=(rank(a),rank(b)) if norm=="rank" else (a,b) if norm=="none" else (zlogit(a,a),zlogit(a,b)); t=threshold(aa,source.y_true,kind); m=metrics(target.y_true,bb,t); ds=out/spec["dataset_name"]; ds.mkdir(parents=True,exist_ok=True); pred=target[["fold","group","y_true"]].copy(); pred["selected_alpha_cell_weight"]=alpha_cell; pred["selected_calibration_policy"]=name; pred["decision_threshold"]=t; pred["y_pred"]=(bb[:,1]>=t).astype(int); pred["prob_0"],pred["prob_1"]=bb[:,0],bb[:,1]; pred.to_csv(ds/"fold_0_predictions.csv",index=False); write_summary(ds,{"dataset":spec["dataset_name"],"alpha_selection":ad,"policy":name,"normalization":norm,"threshold_mode":kind,"policy_selection_metric":policy_selection_metric,"metrics":m}); outer.append(m)
    write_summary(out,{"profile":args.profile_label,"evaluation":"strictly source-only nested calibration","policy_selection_metric":policy_selection_metric,"cohort_macro_metrics":{k:float(np.mean([m[k] for m in outer])) for k in outer[0]}})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", choices=["within", "loco"])
    parser.add_argument("--branch-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cell-branch", default="regulon_cell_branch")
    parser.add_argument("--state-branch", default="raw_hvg512_state_branch")
    parser.add_argument("--datasets", default="Ren_2021,Haniffa_2021,Su_2020,Perez_2022,Stier_2026,Lee_2020")
    parser.add_argument("--plan")
    parser.add_argument("--task", default="covid3_binary_primary")
    parser.add_argument("--profile-label", default="covid3_loco_primary")
    parser.add_argument(
        "--loco-normalizations",
        default="rank,none,zscore_logit",
        help="Comma-separated source-only LOCO calibration normalizations to consider.",
    )
    parser.add_argument(
        "--loco-policy-selection-metric",
        choices=["composite", "balanced_acc", "macro_f1", "auroc"],
        default="composite",
        help="Source-only maximin metric used to select the LOCO calibration policy.",
    )
    args = parser.parse_args()
    if args.profile == "within":
        within(args)
    else:
        if not args.plan:
            parser.error("loco requires --plan")
        loco(args)


if __name__ == "__main__":
    main()
