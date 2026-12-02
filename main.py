"""Short end-to-end test of the Split Federated Unlearning toolkit."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
import csv
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch


ROOT = Path(__file__).resolve().parent
SEED, BASE_ROUNDS, FU_ROUNDS = 42, 10, 3
TASKS = {"client": "iid", "class": "dirichlet_0.1"}
COSTS = ("cost_actual_rounds", "actual_communication_bytes", "actual_computation_flops",
         "cost_projected_rounds", "projected_40_communication_bytes",
         "projected_40_computation_flops", "unlearning_seconds", "recovery_seconds",
         "training_seconds", "extra_storage_MB")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def write_excel(filename, tables, pictures):
    # Keep the report portable with the project's existing Excel dependency.
    from openpyxl import Workbook
    from openpyxl.drawing.image import Image
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    for title, records in tables.items():
        sheet = book.create_sheet(title)
        headers = list(dict.fromkeys(key for row in records for key in row)) or ["result"]
        sheet.append(headers)
        for row in records:
            values = [row.get(key) for key in headers]
            sheet.append([None if isinstance(v, float) and not math.isfinite(v) else v for v in values])
        for cell in sheet[1]:
            cell.fill = PatternFill("solid", fgColor="173653")
            cell.font = Font(bold=True, color="FFFFFF")
        sheet.freeze_panes, sheet.auto_filter.ref = "B2", sheet.dimensions
        for i, column in enumerate(sheet.columns, 1):
            width = max(len(str(cell.value or "")) for cell in column)
            sheet.column_dimensions[get_column_letter(i)].width = min(72, max(13, width + 2))
            for cell in column[1:]:
                if isinstance(cell.value, float):
                    cell.number_format = "0.000000" if abs(cell.value) < 1 else "#,##0.0000"
                elif cell.value in ("PASS", "FAIL", "BLOCKED"):
                    color = {"PASS": "DCFCE7", "FAIL": "FEE2E2", "BLOCKED": "FEF3C7"}[cell.value]
                    cell.fill = PatternFill("solid", fgColor=color)
                elif isinstance(cell.value, str) and len(cell.value) > 69:
                    cell.alignment = Alignment(wrap_text=True, vertical="top")
                    sheet.row_dimensions[cell.row].height = 42
    if pictures:
        sheet = book.create_sheet("Representations")
        for i, (title, path) in enumerate(pictures):
            row = i * 29 + 1
            sheet.cell(row, 1, title).font = Font(bold=True, color="173653")
            plot = Image(path)
            plot.height = int(plot.height * 680 / plot.width)
            plot.width = 680
            sheet.add_image(plot, f"A{row + 1}")
    book.save(filename)


def run_suite(work, output, real, data_root):
    import numpy as np
    import pandas as pd
    import torch
    from sfu._engine import initial_model as initial
    from sfu._engine import run_algorithm_batch as batch
    from sfu._engine.batch_mnist_protocol import DISTRIBUTIONS, partition
    from sfu._engine.checkpoints import load_tensor_checkpoint
    from sfu.analysis import visualize
    from sfu.cli import parser
    from sfu.evaluation import evaluate
    from sfu.methods import MODES, SUPPORTED, unlearn
    from sfu.training import train

    if data_root:
        os.environ["SFU_DATA_ROOT"] = str(data_root.resolve())
    torch.set_num_threads(1)
    cli = parser()
    common = ["--dataset", "mnist", "--seed", str(SEED), "--cpu"]
    if not real:
        common.append("--synthetic")
    baselines = work / "baselines"
    logs = work / "logs"
    logs.mkdir()
    checks, models, epochs, accuracy, mia, cka, pictures = ([] for _ in range(7))
    class_fixture = None

    def record(name, action):
        start = perf_counter()
        log = logs / f"{len(checks) + 1:03d}.log"
        try:
            with log.open("w", encoding="utf-8", errors="replace") as stream:
                with redirect_stdout(stream), redirect_stderr(stream):
                    detail = action()
            status = "PASS"
        except Exception as exc:
            import traceback
            with log.open("a", encoding="utf-8") as stream:
                stream.write(traceback.format_exc())
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
            print(f"{status}: {name}: {detail}", flush=True)
        checks.append(dict(check=name, status=status, seconds=perf_counter() - start,
                           detail=detail, log=log.name))
        return status == "PASS"

    def call(command, implementation, *flags):
        nonlocal class_fixture
        options = cli.parse_args([command, *common, *map(str, flags)])
        if real or options.distribution != TASKS["class"]:
            return implementation(options)
        if class_fixture is None:
            # Enlarge only the target class so MIA can keep three disjoint splits.
            labels = np.repeat(np.arange(10), [480] + [120] * 9)
            images = torch.randn(len(labels), 1, 28, 28, generator=torch.Generator().manual_seed(SEED))
            targets = torch.as_tensor(labels, dtype=torch.long)
            class_fixture = (torch.utils.data.TensorDataset(images, targets), labels)
        with patch.object(initial, "load_data", return_value=class_fixture), \
             patch.object(batch, "load_data", return_value=class_fixture):
            return implementation(options)

    def forward_models():
        for dataset, family, key, channels, side, split, classes in (
            ("mnist", "resnet18", "mnist", 1, 28, 1, 10),
            ("cifar10", "cnn", "cifar10_cnn", 3, 32, 2, 10),
            ("cifar10", "resnet18", "cifar10", 3, 32, 4, 10),
            ("cifar100", "resnet18", "cifar100", 3, 32, 4, 100),
        ):
            torch.manual_seed(SEED)
            config = dict(initial.SETTINGS[key], split=split)
            client, server = initial.build_pair(dict(dataset=dataset, model_family=family,
                                                     seed=SEED, settings=config))
            with torch.no_grad():
                out = server.eval()(client.eval()(torch.zeros(2, channels, side, side)))
            require(out.shape == (2, classes) and torch.isfinite(out).all(), f"Invalid logits: {key}")
        return "All four split model configurations produced finite logits."

    def check_partitions():
        labels = np.repeat(np.arange(10), 600)
        for distribution in DISTRIBUTIONS:
            manifest = partition(labels, distribution, SEED, data_name="mnist")
            groups = [c["train"] + c["val"] for c in manifest["clients"]]
            flat = [sample for group in groups for sample in group]
            require(len(groups) == 10 and all(groups) and len(flat) == len(set(flat)),
                    f"Invalid partition: {distribution}")
        return "Seven distributions produced 10 nonempty, disjoint client assignments."

    def collect_training(path, task, method):
        frame = pd.read_excel(path, sheet_name="epochs")
        require(list(frame["epoch"]) == list(range(1, BASE_ROUNDS + 1)),
                f"{method} did not train for exactly {BASE_ROUNDS} rounds")
        for row in frame.to_dict("records"):
            keys = ("epoch", "learning_rate", "train_loss", "validation_accuracy",
                    "validation_loss", "training_seconds")
            epochs.append(dict(task=task, mode="baseline", method=method,
                               **{key: row.get(key) for key in keys}))
        return f"{BASE_ROUNDS} completed rounds."

    record("Four split model configurations", forward_models)
    record("Seven data distributions", check_partitions)
    for task, distribution in TASKS.items():
        print(f"Testing {task}-wise unlearning on MNIST / {distribution}", flush=True)
        group = baselines / str(SEED) / "MNIST" / distribution
        destination = work / task
        run_root = destination / str(SEED) / "MNIST"
        original = group / "models" / "Original.pt"
        options = ("--distribution", distribution)
        task_options = (*options, "--task", task, "--baselines", baselines)
        supported = SUPPORTED[task]

        def train_task():
            flags = ("--save-history",) if task == "client" else ("--original-only",)
            call("train", train, *options, "--rounds", BASE_ROUNDS, "--output", baselines, *flags)
            refs = ("Original", "Retrain", "Retrain_client_only", "Retrain_server_only")
            for method in refs if task == "client" else refs[:1]:
                collect_training(group / f"{method}.xlsx", task, method)
            return f"Verified {BASE_ROUNDS} rounds for each applicable baseline."

        if not record(f"{task}: train baselines", train_task):
            checks.append(dict(check=f"{task}: subsequent stages", status="BLOCKED",
                               detail="Original training did not complete."))
            continue
        record(f"{task}: run all methods in three modes", lambda: str(call(
            "unlearn", unlearn, *task_options, "--rounds", FU_ROUNDS, "--output", destination,
            "--methods", *supported, "--modes", *MODES)))
        overall = destination / "overall_final_summary.xlsx"
        rows = pd.read_excel(overall, sheet_name="final_results").to_dict("records") if overall.is_file() else []
        indexed = {(row["mode"], row["algorithm"]): row for row in rows}
        if task == "class":
            for mode in MODES:
                ref = f"Retrain_{mode}"
                record(f"{task}: verify {ref} training rounds", lambda ref=ref: collect_training(
                    run_root / "shared_baselines" / distribution / f"{ref}.xlsx", task, ref))

        original_state = load_tensor_checkpoint(original)
        for mode in MODES:
            for method in supported:
                row = indexed.get((mode, method), {})
                prefix = dict(task=task, mode=mode, method=method)
                line = dict(**prefix, distribution=distribution, checkpoint=row.get("checkpoint"),
                            selected_epoch=row.get("epoch"), constraint_met=row.get("constraint_met"),
                            **{key: row.get(key) for key in COSTS})
                name = f"{task}/{mode}/{method}"

                def verify_checkpoint():
                    require(bool(row), "No representative result in the experiment summary")
                    path = Path(row["model_path"])
                    require(path.is_file(), "Selected checkpoint is missing")
                    if method != "Original":
                        for key in COSTS[:6]:
                            require(number(row.get(key)) and row[key] >= 0, f"Missing or invalid cost: {key}")
                    if method not in ("Original", "Retrain"):
                        rounds = int(row["cost_actual_rounds"])
                        require(0 < rounds <= FU_ROUNDS, f"Unexpected iterative round count: {rounds}")
                    frozen = {"client_only": "server", "server_only": "client"}.get(mode)
                    if frozen:
                        weights, ref = load_tensor_checkpoint(path)[frozen], original_state[frozen]
                        require(weights.keys() == ref.keys() and all(torch.equal(weights[k], ref[k]) for k in ref),
                                f"Frozen {frozen} endpoint differs from Original")
                    return f"{path.name}; costs and fixed endpoint checked."

                line["status"] = "PASS" if record(f"{name}: checkpoint/cost/freeze", verify_checkpoint) else "FAIL"
                models.append(line)
                if not isinstance(row.get("model_path"), str):
                    continue
                epoch_file = run_root / mode / distribution / f"{method}.xlsx"
                if epoch_file.is_file():
                    for item in pd.read_excel(epoch_file).to_dict("records"):
                        keys = ("epoch", "stage", "accuracy", "loss", "forget_train_accuracy",
                                "retain_train_accuracy", "forget_val_accuracy", "eligible")
                        epochs.append(dict(**prefix, **{key: item.get(key) for key in keys}))

                def evaluate_one():
                    path = work / f"eval_{task}_{mode}_{method}.json"
                    call("evaluate", evaluate, *task_options, "--checkpoint", row["model_path"],
                         "--mia", "--output", path)
                    result = json.loads(path.read_text(encoding="utf-8"))
                    metrics, privacy = result["metrics"], result["mia"]
                    auc = privacy["MIA_ROC_AUC"]
                    require(0 <= auc <= 1, "MIA ROC-AUC out of range")
                    for scope, values in metrics.items():
                        require(0 <= values["accuracy"] <= 100 and math.isfinite(values["loss"])
                                and values["sample_count"] > 0, f"Invalid metric values for {scope}")
                        accuracy.append(dict(**prefix, scope=scope, **values))
                    mia.append(dict(**prefix, **privacy))
                    line.update(test_accuracy=metrics["test"]["accuracy"],
                                retain_probe_accuracy=metrics["retain_train_probe"]["accuracy"],
                                forget_probe_accuracy=metrics["forget_train_probe"]["accuracy"],
                                forget_class_test_accuracy=metrics.get("forget_class_test", {}).get("accuracy"),
                                mia_roc_auc=auc)
                    return f"{len(metrics)} accuracy/loss scopes and a valid MIA ROC-AUC."

                if not record(f"{name}: evaluate + MIA", evaluate_one):
                    line["status"] = "FAIL"

        target = indexed.get(("joint", "SURE"), {}).get("model_path")
        for embedding in ("pca", "tsne"):
            def check_plot():
                require(bool(target), "No Joint SURE checkpoint to visualize")
                path = work / f"{task}_{embedding}"
                call("visualize", visualize, *task_options, "--checkpoint", original,
                     "--checkpoint", target, "--embedding", embedding, "--max-samples", 40,
                     "--cka", "--output", path)
                with np.load(path / "coordinates.npz") as coords:
                    for key in ("cut", "pre_classifier"):
                        require(coords[key].shape == (2, len(coords["labels"]), 2)
                                and np.isfinite(coords[key]).all(), f"Invalid {key} coordinates")
                with (path / "layer_cka.csv").open(encoding="utf-8", newline="") as stream:
                    layers = list(csv.DictReader(stream))
                require(layers and all(r["linear_cka"] and 0 <= float(r["linear_cka"]) <= 1 for r in layers),
                        "Layer CKA absent or out of range")
                plot = path / "representations.png"
                require(plot.stat().st_size > 0, "Representation PNG is empty")
                if embedding == "pca":
                    cka.extend(dict(task=task, layer=r["layer"], linear_cka=float(r["linear_cka"]))
                               for r in layers)
                pictures.append((f"{task} | {embedding.upper()} | Original vs Joint SURE", plot))
                return f"Shared embedding, finite coordinates, {len(layers)} CKA values."

            record(f"{task}: {embedding.upper()} + CKA", check_plot)

    return finish(output, real, checks, models, epochs, accuracy, mia, cka, pictures)


def finish(output, real, checks, models, epochs, accuracy, mia, cka, pictures):
    references = {(r["task"], r["mode"]): r for r in models if r["method"] == "Retrain"}
    for row in models:
        ref = references.get((row["task"], row["mode"]), {})
        for key in ("test_accuracy", "retain_probe_accuracy", "forget_probe_accuracy",
                    "forget_class_test_accuracy", "mia_roc_auc"):
            if number(row.get(key)) and number(ref.get(key)):
                row[f"{key}_abs_gap_to_retrain"] = abs(row[key] - ref[key])
    failures = [r for r in checks if r["status"] != "PASS"]
    passed = len(checks) - len(failures)
    protocol = [
        ("Outcome", "FAIL" if failures else "PASS"), ("Passed checks", passed),
        ("Failed or blocked checks", len(failures)), ("Seed", SEED),
        ("Original and each Retrain: rounds", BASE_ROUNDS), ("FU budget", FU_ROUNDS),
        ("Data", "Real MNIST" if real else "Synthetic MNIST; offline functional test only"),
        ("Model selection", "Native selection; constraint_not_met is a valid diagnostic checkpoint"),
        ("Costs", "Logical communication and estimated FLOPs; 40-round columns are projections"),
    ]
    write_excel(output / "SFU_Test_Results.xlsx", {
        "Overview": [dict(item=k, value=v) for k, v in protocol],
        "Model Results": models, "Checks": checks, "Epoch Metrics": epochs,
        "Accuracy Details": accuracy, "MIA": mia, "CKA": cka,
    }, pictures)
    report = [
        "# Split Federated Unlearning Test Report", "",
        f"- Result: {passed} passed, {len(failures)} failed or blocked.",
        f"- Seed {SEED}; Original and each Retrain ran for {BASE_ROUNDS} rounds. "
        f"Unlearning uses the default algorithm settings with a budget of {FU_ROUNDS} rounds.",
        f"- MNIST ({'real' if real else 'offline synthetic'}): IID for client-wise removal and Dirichlet alpha=0.1 for class-wise removal. "
        "Other dataset/model combinations and partitions are checked for forward passes or partitioning only.",
        f"- Recorded {len(models)} combinations of update modes and methods or reference models, "
        f"ran standalone MIA on {len(mia)} checkpoints, and embedded {len(pictures)} representation plots in Excel.",
        "- Costs are logical communication and estimated FLOPs. The 40-round columns are projections, not observed runs. "
        "Accuracy gaps are in percentage points. MIA ROC-AUC and its gaps are on a 0-1 scale.",
        "- Synthetic data checks the workflow only; do not use it to compare algorithm performance. The table explicitly marks checkpoints that miss the forgetting threshold, "
        "independently of whether the test itself passed.", "",
    ]
    if not real:
        report.append("- The class-wise fixture adds target-class samples so MIA fitting, calibration, and evaluation use disjoint examples.")
    if failures:
        report += ["## Failed or Blocked Checks", ""] + [f"- {r['check']}: {r['detail']}" for r in failures]
    (output / "SFU_Test_Report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(f"{passed} passed, {len(failures)} failed or blocked. Reports: {output}", flush=True)
    return int(bool(failures))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=ROOT / "runs" / datetime.now().strftime("smoke_%Y%m%d_%H%M%S"))
    cli.add_argument("--artifacts", type=Path, help="Keep the logs and intermediate model files in a new directory")
    cli.add_argument("--real-data", action="store_true", help="Use real MNIST instead of offline synthetic data")
    cli.add_argument("--data-root", type=Path)
    args = cli.parse_args()
    output = args.output.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        cli.error("Choose an empty output directory")
    output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    sys.dont_write_bytecode = True
    if args.artifacts:
        work = args.artifacts.resolve()
        work.mkdir(parents=True, exist_ok=False)
        return run_suite(work, output, args.real_data, args.data_root)
    with TemporaryDirectory(prefix="sfu-full-test-") as directory:
        return run_suite(Path(directory), output, args.real_data, args.data_root)


if __name__ == "__main__":
    sys.exit(main())
