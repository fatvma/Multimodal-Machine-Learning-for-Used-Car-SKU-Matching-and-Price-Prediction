"""`python -m kavak_pricing validate`: the full validation suite, optionally tracked in MLflow."""
from __future__ import annotations

import json
import pickle
import time
from pathlib import Path

import numpy as np

from . import config
from .data import load_dataset
from .pipeline import predict_mapping, prepare
from .predict import set_seed
from .validate import run_mapping_validation
from .validate_pricing import run_pricing_validation


def _flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}".replace(" ", "_").replace("(", "").replace(")", "")
        if isinstance(v, dict):
            out.update(_flatten(v, key + "."))
        elif isinstance(v, (int, float, np.floating, np.integer)) and np.isfinite(v):
            out[key] = float(v)
    return out


def run_validation(data_dir, out_dir="artifacts/validation", cache_dir=".cache", seed=0,
                   use_mlflow=False, mlflow_uri="mlruns") -> dict:
    t0 = time.time()
    set_seed(seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    p = prepare(load_dataset(data_dir), cache_dir)
    map_res, fitted = run_mapping_validation(p, out, C_pair=config.MAPPING_C_PAIR)
    unl_early = predict_mapping(fitted["early_model"], fitted["early_decider"], p, p.unlabeled, p.X_unl)
    price_res, best = run_pricing_validation(p, out, unl_early)
    (out / "mapping_metrics.json").write_text(json.dumps(map_res, indent=1, default=str))
    (out / "pricing_metrics.json").write_text(json.dumps(price_res, indent=1, default=str))
    with open(out / "mapping_model_all_train.pkl", "wb") as f:
        pickle.dump({"model": fitted["model"], "decider": fitted["decider"]}, f)
    runtime = time.time() - t0
    print(f"[validate] done in {runtime:.0f}s -> {out}")
    print("  mapping V2 (time split):", {k: map_res["V2_time_split"][k] for k in
                                         ("cost_per_listing", "precision_auto", "coverage_auto", "top1_acc")})

    if use_mlflow:
        import mlflow

        # Local SQLite file as the tracking store (no server); artifacts in a local folder.
        # (MLflow 3 put the plain ./mlruns file store into maintenance mode.)
        root = Path(mlflow_uri).resolve()
        root.mkdir(parents=True, exist_ok=True)
        mlflow.set_tracking_uri(f"sqlite:///{(root / 'mlflow.db').as_posix()}")
        name = "kavak_pricing_validation"
        if mlflow.get_experiment_by_name(name) is None:
            mlflow.create_experiment(name, artifact_location=(root / "artifacts").as_uri())
        mlflow.set_experiment(name)
        with mlflow.start_run(run_name=f"validate_seed{seed}"):
            mlflow.log_params({"seed": seed, "mapping_C_pair": config.MAPPING_C_PAIR,
                               "pseudo_label_min_conf": config.PSEUDO_LABEL_MIN_CONF,
                               "interval_nominal": config.INTERVAL_NOMINAL, "interval_k": config.INTERVAL_K,
                               "thr_sku": map_res["thresholds"]["sku"],
                               "thr_nomatch": map_res["thresholds"]["no_match"],
                               **{f"price_{k}": v for k, v in config.PRICE_PARAMS.items()},
                               "selected_price_params": json.dumps(best)})
            m = {}
            for k in ("V1_grouped_oof_clean", "V2_time_split", "V2_time_split_excl_suspect_labels",
                      "V3_sibling_holdout", "label_suspects"):
                m.update(_flatten(map_res[k], f"map.{k}."))
            for row in price_res["P1_time_split"]:
                for metric in ("mape", "mdape", "coverage", "width"):
                    m[f"price.P1.{row['model']}.{row['group']}.{metric}"] = float(row[metric])
            m.update(_flatten(price_res["P2_oof_by_group"], "price.P2."))
            m.update(_flatten(price_res["P3_thin_simulation"], "price.P3."))
            m["runtime_s"] = runtime
            mlflow.log_metrics({k.replace("/", "_"): v for k, v in m.items()})
            mlflow.log_artifacts(str(out), artifact_path="validation")
        print(f"[validate] logged to MLflow in {root} "
              f"(view: mlflow ui --backend-store-uri sqlite:///{(root / 'mlflow.db').as_posix()})")
    return {"mapping": map_res, "pricing": price_res}
