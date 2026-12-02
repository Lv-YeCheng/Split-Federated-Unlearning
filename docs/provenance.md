# Method Provenance

The private engine preserves SFLEraser's SFL adaptations rather than claiming
to reproduce the original standalone implementations exactly.

| Implementation | Migrated source |
| --- | --- |
| SplitFedV1 and model definitions | `SFL_base.py`, `initial_model.py`, `model_initiation.py`, CIFAR backends |
| SURE and FU dispatch | `SFL_Unlearn_base.py`, `SFL_Unlearn_SURE.py`, the two comparison runners |
| FedCARE and FedMemPrune adaptations | `fedcare_sfl.py` and `fedmemprune_sfl.py`; upstream paper links are in the corresponding modules |
| Benchmark MIA and costs | `mia_core.py`, `experiment_costs.py` |

`SURE` in the private engine identifies the historical SURE code path.
The public CLI and selected result records use `SURE`. This release only
routes SplitFedV1; it does not claim baseline support on SplitFedV2.

The project code is released under the [MIT License](../LICENSE). This does
not grant rights to third-party datasets, checkpoints, or upstream source
code. No datasets, checkpoints, lab documents, or execution logs are required
to be committed.
