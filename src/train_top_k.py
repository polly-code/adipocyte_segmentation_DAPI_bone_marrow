import wandb
from train import train  # import your train() and everything else

ENTITY = "mcom_unibas"
PROJECT = "adipocyte-segmentation-if-dist-atrous"

TOP_K = 3
EXTENDED_EPOCHS = 200

# ---- choose how "best" is defined ----
METRIC = "val_iou"
HIGHER_IS_BETTER = True    # set False if sorting by loss


def best_metric(run, metric):
    """Read the metric from run summary. With Lightning's on_epoch logging the
    summary holds the last epoch's value; the sweep maximized it, so it's the
    selection signal. (scan_history is broken on wandb 0.27 / py3.14.)"""
    v = run.summary.get(metric)
    return float(v) if v is not None else None


def select_top_runs():
    api = wandb.Api()
    runs = api.runs(f"{ENTITY}/{PROJECT}")

    # Hyperband-killed runs are still valid candidates; only skip in-progress/failed.
    skip_states = {"running", "crashed", "failed"}
    candidates = []
    for r in runs:
        if r.state in skip_states:
            continue
        val = best_metric(r, METRIC)
        if val is None:
            continue
        candidates.append((val, r))

    candidates.sort(key=lambda x: x[0], reverse=HIGHER_IS_BETTER)
    return [r for _, r in candidates[:TOP_K]]


def main():
    top_runs = select_top_runs()

    print(f"Found {len(top_runs)} runs in top-{TOP_K} by '{METRIC}':")
    for i, r in enumerate(top_runs, 1):
        print(f"{i:>2}. {r.path[-1]}  name={r.name!r}  {METRIC}={r.summary.get(METRIC)}")

    for rank, best_run in enumerate(top_runs, 1):
        best_cfg = dict(best_run.config)
        best_cfg["max_epochs"] = EXTENDED_EPOCHS
        best_cfg["source_run_path"] = "/".join(best_run.path)  # entity/project/run_id

        extended_run = wandb.init(
            entity=ENTITY,
            project=PROJECT,
            config=best_cfg,
            name=f"top{rank}-{best_run.name}-{EXTENDED_EPOCHS}ep",
            group=f"extend-{best_run.path[-1]}",
            tags=["extend", f"top{rank}", f"{EXTENDED_EPOCHS}ep"],
            reinit="finish_previous",  # was reinit=True (deprecated on wandb 0.27)
        )

        try:
            train(extended_run, save_artifact=True)
        finally:
            extended_run.finish()


if __name__ == "__main__":
    main()