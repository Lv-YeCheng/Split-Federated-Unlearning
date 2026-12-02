import io
import json
from pathlib import Path
import pickletools
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import zipfile

import numpy as np
import pandas as pd
import torch

from sfu._engine import initial_model
from sfu._engine.batch_mnist_protocol import select_checkpoints
from sfu._engine.checkpoints import load_tensor_checkpoint, plain_metadata, save_tensor_checkpoint
from sfu._engine.experiment_costs import estimate_algorithm_cost
from sfu._engine.run_algorithm_batch import (
    args_parser, consolidate_overall_summary, make_params, register_comparison_config,
)
from sfu._engine.SFL_Unlearn_base import _history_epoch_boundaries, unlearning_learning_rate
from sfu._engine.task_provenance import resolve_evaluation_task, task_metadata
from sfu.analysis import linear_cka
from sfu.cli import parser
from sfu.methods import HISTORY_METHODS, MODES, SUPPORTED


class FrameworkTests(unittest.TestCase):
    def test_split_model_shapes(self):
        torch.set_num_threads(1)
        for dataset, family, shape, split, classes in (
            ("mnist", "resnet18", (1, 28, 28), 1, 10),
            ("cifar10", "cnn", (3, 32, 32), 2, 10),
            ("cifar10", "resnet18", (3, 32, 32), 4, 10),
            ("cifar100", "resnet18", (3, 32, 32), 4, 100),
        ):
            with self.subTest(dataset=dataset, family=family):
                settings = dict(initial_model.SETTINGS["cifar10_cnn" if family == "cnn" else dataset], split=split)
                client, server = initial_model.build_pair(
                    {"dataset": dataset, "model_family": family, "seed": 42, "settings": settings})
                with torch.no_grad():
                    self.assertEqual(tuple(server(client(torch.zeros(2, *shape))).shape), (2, classes))

    def test_examples_and_method_registry(self):
        root = Path(__file__).resolve().parents[1]
        for path in (root / "configs" / "examples").glob("*.json"):
            parser().parse_args(json.loads(path.read_text(encoding="utf-8"))["arguments"])
        self.assertEqual(set(SUPPORTED["client"]) - set(SUPPORTED["class"]), set(HISTORY_METHODS))
        self.assertEqual(MODES, ("client_only", "server_only", "joint"))

    def test_evaluation_infers_tagged_task_and_rejects_mismatch(self):
        for task in ("client", "class"):
            with self.subTest(task=task):
                metadata = task_metadata(task)
                self.assertEqual(resolve_evaluation_task("copied.pt", metadata, None), (task, task))
                self.assertEqual(resolve_evaluation_task("copied.pt", metadata, task), (task, task))
                other = "client" if task == "class" else "class"
                with self.assertRaisesRegex(ValueError, "checkpoint task is"):
                    resolve_evaluation_task("copied.pt", metadata, other)
        with self.assertRaisesRegex(ValueError, "unexpected forget target"):
            resolve_evaluation_task("copied.pt", dict(unlearning_task="class",
                                                      forget_target={"client_id": 0}), None)
        options = ["--checkpoint", "copied.pt", "--output", "result.json"]
        self.assertIsNone(parser().parse_args(["evaluate", *options]).task)
        self.assertEqual(parser().parse_args(["unlearn"]).task, "client")

    def test_legacy_evaluation_requires_task_when_provenance_is_missing(self):
        metadata = dict(algorithm="SURE", mode="joint", dataset="mnist", seed=42,
                        distribution="dirichlet_0.1")
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "run_protocol.json").write_text('{"task":"class"}', encoding="utf-8")
            inside = root / "42/MNIST/both/dirichlet_0.1/models/AdaNot/last.pt"
            outside = root / "last.pt"
            self.assertEqual(resolve_evaluation_task(inside, metadata, None), ("class", "class"))
            with self.assertRaisesRegex(ValueError, "cannot infer"):
                resolve_evaluation_task(outside, metadata, None)
            self.assertEqual(resolve_evaluation_task(outside, metadata, "class"), ("class", None))
            self.assertEqual(resolve_evaluation_task(outside, {"algorithm": "Original"}, None),
                             ("client", None))

    def test_legacy_checkpoint_names_are_read_as_canonical(self):
        metadata = {"dataset": "mnist", "seed": 42, "settings": {"split": 1},
                    "mode": "both", "retrain_mode": "both", "algorithm": "AdaNot"}
        client, server = initial_model.build_pair(metadata)
        buffer = io.BytesIO()
        save_tensor_checkpoint(
            {"client": client.state_dict(), "server": server.state_dict(), "metadata": metadata},
            buffer,
        )
        buffer.seek(0)
        (loaded_client, _), loaded = initial_model.load_initial_checkpoint(buffer)
        self.assertEqual((loaded["mode"], loaded["retrain_mode"], loaded["algorithm"]),
                         ("joint", "joint", "SURE"))
        for key, tensor in client.state_dict().items():
            self.assertTrue(torch.equal(tensor, loaded_client.state_dict()[key]))

    def test_cka(self):
        x = np.random.RandomState(3).normal(size=(20, 8))
        self.assertAlmostEqual(linear_cka(x, x * 3 + 2), 1.0)
        self.assertIsNone(linear_cka(x, np.ones_like(x)))

    def test_comparison_identifier_ignores_seed_and_paths_but_not_settings(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)

            def identify(seed, *, split=4, rounds=40, gamma=1.0, class_unlearning=False):
                args = SimpleNamespace(
                    split=split, total_rounds=rounds, synthetic=False, forget_threshold=5.0,
                    skip_mia=True, class_unlearning=class_unlearning,
                    baseline_metadata={
                        "settings": {"split": split, "lr": 0.05},
                        "backend_config": {"seed": seed, "data_root": f"data-{seed}", "momentum": 0.9},
                    },
                )
                params = SimpleNamespace(seed=seed, unlearning_round_budget=rounds, sure_dual_R_gamma=gamma)
                saved = register_comparison_config(args, params, "dirichlet_0.1", {}, root)
                return saved["comparison_config_id"]

            expected = identify(41)
            self.assertEqual(expected, identify(42))
            self.assertNotEqual(expected, identify(42, split=2))
            self.assertNotEqual(expected, identify(42, rounds=5))
            self.assertNotEqual(expected, identify(42, gamma=0.5))
            self.assertNotEqual(expected, identify(42, class_unlearning=True))

    def test_cross_seed_workbook_never_pools_distinct_or_unverified_configs(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            common = dict(dataset="cifar10", model_family="resnet18", distribution="dirichlet_0.1",
                          mode="joint", checkpoint="validation_best", constraint_met=True)
            for folder, seed, config, split, rounds, rows in (
                ("seed41", 41, "cfg-one", 4, 40, [("SURE", 80), ("Retrain", 90)]),
                ("seed42", 42, "cfg-one", 4, 40, [("SURE", 82), ("Retrain", 88)]),
                ("different", 42, "cfg-two", 2, 5, [("SURE", 50)]),
                ("legacy", 42, None, 4, 40, [("SURE", 99)]),
            ):
                (root / folder).mkdir()
                pd.DataFrame([
                    dict(common, seed=seed, comparison_config_id=config, split_position=split,
                         total_round_budget=rounds, algorithm=method, accuracy=accuracy)
                    for method, accuracy in rows
                ]).to_excel(root / folder / "summary.xlsx", index=False)
            result = consolidate_overall_summary(root, seeds=(41, 42))
            sheets = pd.read_excel(result, sheet_name=None)
            paper = sheets["mean_std_abs_gap"].set_index(["comparison_config_id", "algorithm"])
            first, second = paper.loc[("cfg-one", "SURE")], paper.loc[("cfg-two", "SURE")]
            self.assertEqual(first["test_accuracy_mean"], 81)
            self.assertEqual(first["test_accuracy_abs_gap_vs_retrain"], 8)
            self.assertTrue(first["seed_complete"])
            self.assertEqual(second["test_accuracy_mean"], 50)
            self.assertTrue(pd.isna(second["test_accuracy_abs_gap_vs_retrain"]))
            self.assertFalse(second["seed_complete"])
            grouped = sheets["grouped_means"].set_index(["comparison_config_id", "algorithm"])
            self.assertEqual(grouped.loc[("cfg-one", "SURE"), "accuracy_count"], 2)
            self.assertEqual(grouped.loc[("cfg-two", "SURE"), "accuracy_count"], 1)
            detail = sheets["final_results"]
            self.assertEqual(len(detail), 6)
            self.assertEqual(detail["comparison_config_status"].eq("legacy_unverified").sum(), 1)
            self.assertEqual(set(sheets["gaps_vs_retrain"]["comparison_config_id"]), {"cfg-one"})

    def test_checkpoint_metadata_uses_builtin_scalars(self):
        value = plain_metadata({"accuracy": np.float64(99), "count": np.int64(5)})
        self.assertIs(type(value["accuracy"]), float)
        self.assertIs(type(value["count"]), int)

    def test_checkpoint_has_no_binfloat_and_preserves_values(self):
        buffer = io.BytesIO()
        tensor = torch.tensor([1.25])
        save_tensor_checkpoint({
            "metadata": {"settings": {"lr": 0.005}},
            "cache": {-1: [np.float32(0.25), (float("inf"), tensor)]},
        }, buffer)
        with zipfile.ZipFile(buffer) as archive:
            name = next(name for name in archive.namelist() if name.endswith("/data.pkl"))
            instructions = list(pickletools.genops(archive.read(name)))
        self.assertNotIn("BINFLOAT", [op.name for op, _, _ in instructions])
        buffer.seek(0)
        saved = load_tensor_checkpoint(buffer)
        self.assertEqual(saved["metadata"]["settings"]["lr"], 0.005)
        cache = saved["cache"][-1]
        self.assertEqual(cache[0], 0.25)
        self.assertEqual(cache[1][0], float("inf"))
        self.assertTrue(torch.equal(cache[1][1], tensor))

    def test_loader_still_accepts_legacy_tensor_only_checkpoints(self):
        buffer = io.BytesIO()
        torch.save({"client": {"weight": torch.tensor([2])}, "metadata": {"epoch": 1}}, buffer)
        buffer.seek(0)
        self.assertEqual(load_tensor_checkpoint(buffer)["metadata"]["epoch"], 1)

    def test_federaser_initial_checkpoint_is_not_a_reconstruction_step(self):
        pair = torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)
        data = torch.utils.data.TensorDataset(torch.zeros(4, 4), torch.zeros(4, dtype=torch.long))
        loaders = [torch.utils.data.DataLoader(data, batch_size=2) for _ in range(2)]
        estimate = estimate_algorithm_cost(
            "FedEraser", "joint", pair, loaders,
            SimpleNamespace(forget_client_idx=0), SimpleNamespace(total_rounds=3),
            [0, 3, 6, 10],
        )
        self.assertEqual(estimate["cost_actual_rounds"], 3)
        self.assertEqual(estimate["cost_projected_rounds"], 3)
        self.assertFalse(estimate["cost_projection_applicable"])

    def test_class_selection_ranks_retained_accuracy_after_forget_filter(self):
        rows = [
            {"accuracy": 90, "retain_val_accuracy": 95, "forget_val_accuracy": 0, "eligible": False},
            {"accuracy": 83, "retain_val_accuracy": 92, "forget_val_accuracy": 6, "eligible": True},
            {"accuracy": 80, "retain_val_accuracy": 88, "forget_val_accuracy": 5, "eligible": True},
            {"accuracy": 81, "retain_val_accuracy": 87, "forget_val_accuracy": 4, "eligible": True},
        ]
        self.assertEqual(select_checkpoints(rows, "SURE", "dirichlet_0.1", 5, True),
                         [("validation_best", 2, True)])
        self.assertEqual(select_checkpoints(rows, "SURE", "dirichlet_0.1", 3, True),
                         [("constraint_not_met", 3, False)])
        self.assertEqual(select_checkpoints(rows, "SURE", "mix_class", 5),
                         [("validation_best", 3, True)])

    def test_fixed_budget_and_stages(self):
        for dataset in ("mnist", "cifar10", "cifar100"):
            args = args_parser().parse_args(["--dataset", dataset])
            config = make_params(args)
            self.assertEqual(args.total_rounds, 40)
            self.assertEqual(config.not_finetune_rounds, 40)
            self.assertEqual(config.salun_unlearn_rounds, 40)
            self.assertEqual(config.mode_total_rounds, 40)
            self.assertEqual(config.fedmemprune_rounds, 40)
            self.assertEqual(config.fedcare_unlearning_epochs + config.fedcare_recovery_rounds, 40)
            self.assertEqual(config.fedosd_unlearn_rounds + config.fedosd_posttrain_rounds, 40)
            self.assertEqual(len(_history_epoch_boundaries(50, config)) - 1, 40)
            self.assertEqual(len(_history_epoch_boundaries(7, config)) - 1, 7)
        self.assertEqual(unlearning_learning_rate(10, 40, 0.1), 0.1)
        self.assertAlmostEqual(unlearning_learning_rate(40, 40, 0.1), 0.01)

    def test_fedcare_uses_no_recovery_cost_for_ascent_only_run(self):
        pair = torch.nn.Linear(4, 3), torch.nn.Linear(3, 2)
        data = torch.utils.data.TensorDataset(torch.zeros(4, 4), torch.zeros(4, dtype=torch.long))
        loaders = [torch.utils.data.DataLoader(data, batch_size=2) for _ in range(2)]
        estimate = estimate_algorithm_cost(
            "FedCARE", "joint", pair, loaders,
            SimpleNamespace(forget_client_idx=0, fedcare_unlearning_epochs=1),
            SimpleNamespace(total_rounds=1), [1],
        )
        self.assertEqual(estimate["cost_actual_rounds"], 1)
        self.assertEqual(estimate["recovery_computation_flops"], 0)
        self.assertGreater(estimate["projected_40_computation_flops"],
                           estimate["actual_computation_flops"])


if __name__ == "__main__":
    unittest.main()
