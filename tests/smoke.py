"""Run the offline end-to-end benchmark from the repository root."""

import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


def smoke():
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

    def run(*args):
        process = subprocess.run(
            [sys.executable, "-m", "sfu", *map(str, args)],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            encoding="utf-8", errors="replace",
        )
        if process.returncode:
            raise RuntimeError(process.stdout)

    with TemporaryDirectory(prefix="sfu-test-") as directory:
        root = Path(directory)
        baseline, output = root / "baselines", root / "unlearning"
        common = ("--dataset", "mnist", "--cpu", "--synthetic", "--distribution", "iid")
        run("train", *common, "--rounds", 1, "--batch-size", 64, "--output", baseline)
        run("unlearn", *common, "--rounds", 1, "--methods", "SURE", "Retrain", "NoT",
            "--baselines", baseline, "--output", output)
        base = baseline / "42" / "MNIST" / "iid" / "models" / "Original.pt"
        run_root = output / "42" / "MNIST"
        for mode in ("client_only", "server_only", "joint"):
            assert (run_root / mode / "iid" / "completed.json").is_file()
            assert (run_root / mode / "iid" / "SURE.xlsx").is_file()
            assert (run_root / mode / "iid" / "NoT.xlsx").is_file()
        target = run_root / "joint" / "iid" / "models" / "SURE" / "last.pt"
        report = root / "evaluation.json"
        run("evaluate", *common, "--baselines", baseline, "--checkpoint", target,
            "--mia", "--output", report)
        assert 0 <= json.loads(report.read_text(encoding="utf-8"))["mia"]["MIA_ROC_AUC"] <= 1
        for embedding in ("pca", "tsne"):
            destination = root / embedding
            run("visualize", *common, "--baselines", baseline, "--checkpoint", base,
                "--checkpoint", target, "--embedding", embedding, "--cka",
                "--max-samples", 40, "--output", destination)
            assert (destination / "layer_cka.csv").is_file()
            assert (destination / "representations.png").stat().st_size > 0
        assert (output / "overall_final_summary.xlsx").is_file()
        class_output = root / "class_unlearning"
        class_args = ("--dataset", "mnist", "--cpu", "--synthetic", "--distribution", "dirichlet_0.1")
        run("train", *class_args, "--rounds", 1, "--original-only", "--output", baseline)
        run("unlearn", *class_args, "--task", "class", "--rounds", 1,
            "--methods", "Retrain", "--baselines", baseline, "--output", class_output)
        reports = class_output / "42" / "MNIST"
        shared = reports / "shared_baselines" / "dirichlet_0.1"
        protocol = json.loads((shared / "protocol.json").read_text(encoding="utf-8"))
        assert 0 in protocol["physical_retained_clients"]
        for mode in ("client_only", "server_only", "joint"):
            assert (shared / f"Retrain_{mode}.xlsx").is_file()
            assert (reports / mode / "dirichlet_0.1" / "completed.json").is_file()
    print("Offline SFL, three-mode unlearning, class Retrain, MIA, PCA/t-SNE and CKA passed.")


if __name__ == "__main__":
    smoke()
