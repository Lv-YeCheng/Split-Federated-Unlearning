"""Compatibility names used at the boundaries of the experiment engine."""

CLIENT_ONLY_RECOVERY_JOINT_MODE = "client_only_recovery_joint"

LEGACY_MODES = {
    "both": "joint",
    "client_only_recovery_both": CLIENT_ONLY_RECOVERY_JOINT_MODE,
    "client_only_recover_both": CLIENT_ONLY_RECOVERY_JOINT_MODE,
    "client_only_both_recovery": CLIENT_ONLY_RECOVERY_JOINT_MODE,
    "client_recovery_both": CLIENT_ONLY_RECOVERY_JOINT_MODE,
}
LEGACY_METHODS = {"AdaNot": "SURE", "AdaNoT": "SURE", "adanot": "SURE"}


def normalize_checkpoint_names(metadata):
    metadata = dict(metadata)
    for key in ("mode", "retrain_mode", "unlearning_mode"):
        if key in metadata:
            metadata[key] = LEGACY_MODES.get(metadata[key], metadata[key])
    if "algorithm" in metadata:
        metadata["algorithm"] = LEGACY_METHODS.get(metadata["algorithm"], metadata["algorithm"])
    return metadata
