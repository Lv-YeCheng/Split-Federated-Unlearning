from copy import deepcopy
import math
import torch


class SURENegationController:
    """
    General NoT / SURE Negation Controller.

    Granularity design:
    - negation_target='layer':   one scalar alpha for each selected layer.
    - negation_target='channel': one alpha for each output channel/output feature in the selected layer.
    - negation_target='neuron':  one alpha for each selected parameter element.

    fixed_negation_alpha is still supported. When it is not None, R is used for
    selecting layers/channels/parameters, and the actual multiplier is fixed.
    """

    FEATURE_KEYS = ['D', 'A', 'Flip', 'C', 'RUpd', 'Acc', 'Rec', 'Grow']

    def __init__(self, enabled=True, lambda_phys=0.4, lambda_mag=0.6,
                 negation_strategy='single_end_once', negation_target='layer',
                 top_k_layer=1, top_k_channel=1, top_k_neuron=1, negation_ratio=0.0,
                 smooth_beta=0.9,
                 use_alpha_for_layer_selection=True, fixed_negation_alpha=None,
                 use_gamma_negation=False, gamma_min_abs=0.1, gamma_max_abs=1.0,
                 gamma_kappa=8.0, gamma_lambda=1.0, gamma_epsilon=1e-8,
                 alpha_gate_mode='raw_r', alpha_gate_posterior_threshold=0.5,
                 alpha_gate_epsilon=1e-6,
                 use_dual_R=False, dual_R_gamma=0.0,
                 restrict_to_precomputed_params=False,
                 rupd_clip_percentile=99.0,
                 verbose=True, debug_top_n=8, debug_prefix='[SURE]',
                 uniform_channel_r=False, collect_diagnostics=False):
        self.enabled = bool(enabled)
        self.lambda_phys = float(lambda_phys)
        self.lambda_mag = float(lambda_mag)
        self.negation_strategy = negation_strategy
        self.negation_target = str(negation_target).strip().lower()
        self.top_k_layer = int(top_k_layer)
        self.top_k_channel = int(top_k_channel)
        self.top_k_neuron = int(top_k_neuron)
        self.negation_ratio = float(negation_ratio)
        self.smooth_beta = float(smooth_beta)
        self.prev_alpha = dict()
        self.use_alpha_for_layer_selection = bool(use_alpha_for_layer_selection)
        self.fixed_negation_alpha = fixed_negation_alpha
        # The original gamma option is disabled here.
        # It used both forgotten and retained client alpha values to scale negation.
        # This path uses forgotten alpha values for negation and reserves retained values for recovery.
        self.use_gamma_negation = False
        self.gamma_min_abs = float(gamma_min_abs)
        self.gamma_max_abs = max(float(gamma_max_abs), self.gamma_min_abs)
        self.gamma_kappa = float(gamma_kappa)
        self.gamma_lambda = float(gamma_lambda)
        self.gamma_epsilon = float(gamma_epsilon)
        self.alpha_gate_mode = str(alpha_gate_mode).strip().lower().replace('-', '_')
        if self.alpha_gate_mode != 'raw_r':
            raise ValueError(
                'GMM perturbation gates were removed from SURE; '
                "alpha_gate_mode must be 'raw_r'."
            )
        self.alpha_gate_posterior_threshold = min(
            max(float(alpha_gate_posterior_threshold), 0.0),
            1.0 - 1e-8,
        )
        self.alpha_gate_epsilon = max(float(alpha_gate_epsilon), 1e-12)
        self.use_dual_R = bool(use_dual_R)
        # Values above one are valid stress settings: after clipping they
        # suppress perturbation wherever retained importance >= 1 / gamma.
        self.dual_R_gamma = max(float(dual_R_gamma), 0.0)
        self.restrict_to_precomputed_params = bool(restrict_to_precomputed_params)
        self.rupd_clip_percentile = float(rupd_clip_percentile)
        self.verbose = bool(verbose)
        self.debug_top_n = int(debug_top_n)
        self.debug_prefix = str(debug_prefix)
        self.last_debug_info = {}
        self.last_layer_priority = {}
        self.last_layer_importance = {}
        self.last_granular_alpha_info = {}
        self.last_soft_gate_info = {}
        self.uniform_channel_r = bool(uniform_channel_r)
        self.collect_diagnostics = bool(collect_diagnostics)
        self.last_negation_diagnostics = {}
        if self.uniform_channel_r and (self.negation_target != 'channel'
                                       or self.alpha_gate_mode != 'raw_r'
                                       or self.fixed_negation_alpha is not None):
            raise ValueError('Uniform channel R requires channel target, raw_r and adaptive alpha')

    # ---------- printing helpers ----------
    def _log(self, message):
        if self.verbose:
            print(f"{self.debug_prefix} {message}")

    @staticmethod
    def _to_float_tensor(x):
        if not torch.is_tensor(x):
            x = torch.tensor(float(x))
        return x.detach().float().cpu()

    @classmethod
    def _stats(cls, x):
        t = cls._to_float_tensor(x)
        if t.numel() == 0:
            return {'mean': 0.0, 'min': 0.0, 'max': 0.0, 'std': 0.0}
        flat = t.reshape(-1)
        std = flat.std(unbiased=False).item() if flat.numel() > 1 else 0.0
        return {
            'mean': float(flat.mean().item()),
            'min': float(flat.min().item()),
            'max': float(flat.max().item()),
            'std': float(std),
        }

    @staticmethod
    def _fmt_stats(stats):
        return (
            f"mean={stats['mean']:.6g}, min={stats['min']:.6g}, "
            f"max={stats['max']:.6g}, std={stats['std']:.6g}"
        )

    @staticmethod
    def _shape_text(x):
        if torch.is_tensor(x):
            return list(x.shape)
        return []

    def _uses_fixed_multiplier(self):
        return self.fixed_negation_alpha is not None and not self.use_gamma_negation

    def _uses_adaptive_distribution_gate(self):
        return (
            not self._uses_fixed_multiplier()
            and not self.use_gamma_negation
            and self.alpha_gate_mode == 'raw_r'
        )

    def _alpha_to_unit_importance(self, alpha_tensor):
        """Map negative alpha/gamma-like values back to a [0, 1] importance scale."""
        alpha = self._to_float_tensor(alpha_tensor)
        return torch.clamp(-alpha, 0.0, 1.0)

    @staticmethod
    def _gaussian_log_prob_1d(values, mean, variance):
        variance = torch.clamp(variance, min=1e-12)
        return -0.5 * (
            torch.log(2.0 * math.pi * variance)
            + (values - mean).pow(2) / variance
        )

    def _deterministic_gmm_sample(self, values):
        # Legacy GMM source is intentionally retained for reference only.
        # Construction rejects every non-raw gate mode, so SURE cannot call it.
        values = values.reshape(-1)
        max_samples = 200000
        if max_samples <= 0 or values.numel() <= max_samples:
            return values
        indices = torch.linspace(
            0,
            values.numel() - 1,
            steps=max_samples,
            dtype=torch.float64,
        ).long()
        return values.index_select(0, indices)

    def _fit_two_component_gmm(self, logit_importance):
        """Fit a deterministic two-component 1-D GMM and compare it with one Gaussian."""
        raise RuntimeError('GMM gates were removed from SURE and cannot be invoked.')
        # The unreachable implementation below is retained as commented-out
        # reference code for reproducing historical experiments.
        sample = self._deterministic_gmm_sample(logit_importance.detach().float().cpu())
        sample = sample[torch.isfinite(sample)]
        count = int(sample.numel())
        if count < 8:
            return None

        variance_floor = 1e-4
        sample_mean = sample.mean()
        sample_variance = sample.var(unbiased=False).clamp(min=variance_floor)
        if float(sample_variance.item()) <= variance_floor * 1.0001:
            return None

        means = torch.stack([
            torch.quantile(sample, 0.25),
            torch.quantile(sample, 0.75),
        ]).float()
        if float(torch.abs(means[1] - means[0]).item()) <= self.alpha_gate_epsilon:
            return None
        variances = torch.full((2,), float(sample_variance.item()), dtype=torch.float32)
        weights = torch.full((2,), 0.5, dtype=torch.float32)
        previous_log_likelihood = None
        log_likelihood = None

        for _ in range(50):
            component_log_probs = torch.stack([
                torch.log(weights[idx].clamp(min=self.alpha_gate_epsilon))
                + self._gaussian_log_prob_1d(sample, means[idx], variances[idx])
                for idx in range(2)
            ], dim=1)
            log_normalizer = torch.logsumexp(component_log_probs, dim=1)
            responsibilities = torch.exp(component_log_probs - log_normalizer.unsqueeze(1))
            log_likelihood = log_normalizer.sum()

            effective_counts = responsibilities.sum(dim=0).clamp(
                min=self.alpha_gate_epsilon
            )
            new_weights = effective_counts / float(count)
            new_means = (
                responsibilities * sample.unsqueeze(1)
            ).sum(dim=0) / effective_counts
            centered = sample.unsqueeze(1) - new_means.unsqueeze(0)
            new_variances = (
                responsibilities * centered.pow(2)
            ).sum(dim=0) / effective_counts
            new_variances = new_variances.clamp(min=variance_floor)

            means = new_means
            variances = new_variances
            weights = new_weights.clamp(min=self.alpha_gate_epsilon)
            weights = weights / weights.sum()

            if previous_log_likelihood is not None:
                improvement = torch.abs(log_likelihood - previous_log_likelihood)
                scale = 1.0 + torch.abs(previous_log_likelihood)
                if float(improvement.item()) <= 1e-4 * float(scale.item()):
                    break
            previous_log_likelihood = log_likelihood

        order = torch.argsort(means)
        means = means.index_select(0, order)
        variances = variances.index_select(0, order)
        weights = weights.index_select(0, order)

        component_log_probs = torch.stack([
            torch.log(weights[idx].clamp(min=self.alpha_gate_epsilon))
            + self._gaussian_log_prob_1d(sample, means[idx], variances[idx])
            for idx in range(2)
        ], dim=1)
        mixture_log_likelihood = torch.logsumexp(component_log_probs, dim=1).sum()
        single_log_likelihood = self._gaussian_log_prob_1d(
            sample,
            sample_mean,
            sample_variance,
        ).sum()
        log_count = torch.log(torch.tensor(float(count)))
        bic_one = -2.0 * single_log_likelihood + 2.0 * log_count
        bic_two = -2.0 * mixture_log_likelihood + 5.0 * log_count
        use_two_components = (
            float(bic_two.item()) < float(bic_one.item())
        )
        if not use_two_components:
            return {
                'use_two_components': False,
                'bic_one': float(bic_one.item()),
                'bic_two': float(bic_two.item()),
            }

        return {
            'use_two_components': True,
            'means': means,
            'variances': variances,
            'weights': weights,
            'bic_one': float(bic_one.item()),
            'bic_two': float(bic_two.item()),
            'fit_samples': count,
        }

    def _adaptive_gate_multiplier(self, alpha_tensor, importance_tensor=None):
        """
        Infer high-importance probability directly from R and interpolate alpha smoothly:
            multiplier = 1 - gate * (1 - alpha).
        Low-confidence entries remain at multiplier 1; high-confidence entries
        approach the original negative alpha multiplier.

        ``importance_tensor`` is the preferred direct R input. The alpha inversion
        is retained only as a compatibility fallback for legacy feature caches.
        """
        alpha = self._to_float_tensor(alpha_tensor)
        if importance_tensor is None:
            importance = self._alpha_to_unit_importance(alpha)
            importance_source = 'legacy_alpha_inverse'
        else:
            importance = torch.clamp(
                self._to_float_tensor(importance_tensor).reshape(tuple(alpha.shape)),
                0.0,
                1.0,
            )
            importance_source = 'direct_R'
        flat_importance = importance.reshape(-1)
        eps = self.alpha_gate_epsilon
        clipped = torch.clamp(flat_importance, eps, 1.0 - eps)
        logit_importance = torch.log(clipped) - torch.log1p(-clipped)
        fit = None

        method = 'raw_r'
        posterior = flat_importance
        gate = torch.clamp(posterior, 0.0, 1.0)

        flat_alpha = alpha.reshape(-1)
        multiplier = 1.0 - gate * (1.0 - flat_alpha)
        selected = gate > 0.0
        sign_flipped = multiplier < 0.0
        info = {
            'method': method,
            'importance_source': importance_source,
            'alpha_endpoint_mode': 'negative_forget_r',
            'total': int(gate.numel()),
            'active': int(selected.sum().item()),
            'active_ratio': float(selected.float().mean().item()) if gate.numel() else 0.0,
            'sign_flipped': int(sign_flipped.sum().item()),
            'sign_flipped_ratio': float(sign_flipped.float().mean().item()) if gate.numel() else 0.0,
            'unchanged': int(torch.isclose(multiplier, torch.ones_like(multiplier), atol=1e-7, rtol=0.0).sum().item()),
            'attenuated': int(((multiplier >= 0.0) & (multiplier < 1.0 - 1e-7)).sum().item()),
            'gate_input_zero': int((flat_importance <= eps).sum().item()),
            'gate_input_zero_ratio': float((flat_importance <= eps).float().mean().item()) if flat_importance.numel() else 0.0,
            'gate_mean': float(gate.mean().item()) if gate.numel() else 0.0,
            'posterior_mean': float(posterior.mean().item()) if posterior.numel() else 0.0,
            'bic_one': fit.get('bic_one') if fit else None,
            'bic_two': fit.get('bic_two') if fit else None,
        }
        return (
            multiplier.reshape(tuple(alpha.shape)),
            gate.reshape(tuple(alpha.shape)),
            info,
        )

    def _common_importance(self, retain_importances, like_shape):
        valid = []
        expected_numel = int(torch.zeros(like_shape).numel())
        for importance in retain_importances or []:
            if importance is None:
                continue
            t = self._to_float_tensor(importance).reshape(-1)
            if t.numel() != expected_numel:
                continue
            valid.append(torch.clamp(t.reshape(like_shape), 0.0, 1.0))
        if not valid:
            return None

        stack = torch.stack(valid, dim=0)
        mu_r = stack.mean(dim=0)
        sigma_r = stack.std(dim=0, unbiased=False) if stack.shape[0] > 1 else torch.zeros_like(mu_r)
        c_r = torch.clamp(1.0 - sigma_r / (mu_r + self.gamma_epsilon), 0.0, 1.0)
        return torch.clamp(mu_r * c_r, 0.0, 1.0)

    def _dual_R_gate_input(self, forget_importance, retain_importances=None):
        """Build selected-layer gate input without changing layer selection."""
        forget = torch.clamp(self._to_float_tensor(forget_importance), 0.0, 1.0)
        if not self.use_dual_R or self.dual_R_gamma <= 0.0:
            return forget, None
        retained = self._common_importance(retain_importances, tuple(forget.shape))
        if retained is None:
            return forget, None
        discriminative = forget * (1.0 - self.dual_R_gamma * retained)
        return torch.clamp(discriminative, 0.0, 1.0), retained

    def _retain_param_importances(self, retain_layer_updates, layer, param_name):
        values = []
        for updates in retain_layer_updates or []:
            feats = self._get_param_features(updates, layer, param_name)
            importance = self._importance_from_feature(
                feats,
                importance_key='precomputed_neuron_importance',
                alpha_key='precomputed_neuron_alpha',
            )
            if importance is not None:
                values.append(importance)
        return values

    def _gamma_from_importance(self, forget_importance, common_importance=None):
        a_forget = torch.clamp(self._to_float_tensor(forget_importance), 0.0, 1.0)
        if common_importance is None:
            a_common = torch.zeros_like(a_forget)
        else:
            a_common = torch.clamp(self._to_float_tensor(common_importance).reshape(tuple(a_forget.shape)), 0.0, 1.0)

        raw_strength = a_forget * torch.sigmoid(self.gamma_kappa * (a_forget - self.gamma_lambda * a_common))
        clipped_strength = torch.clamp(raw_strength, self.gamma_min_abs, self.gamma_max_abs)
        return -clipped_strength

    def _importance_from_feature(self, feats, importance_key, alpha_key, fallback_alpha=None):
        if isinstance(feats, dict):
            if torch.is_tensor(feats.get(importance_key, None)):
                return torch.clamp(self._to_float_tensor(feats[importance_key]), 0.0, 1.0)
            if torch.is_tensor(feats.get(alpha_key, None)):
                return self._alpha_to_unit_importance(feats[alpha_key])
        if fallback_alpha is not None:
            return self._alpha_to_unit_importance(fallback_alpha)
        return None

    def _retain_layer_importances(self, retain_layer_updates, layer_name):
        values = []
        for updates in retain_layer_updates or []:
            feats = (updates or {}).get(layer_name, None)
            imp = self._importance_from_feature(
                feats,
                importance_key='precomputed_layer_importance',
                alpha_key='precomputed_layer_alpha',
            )
            if imp is not None:
                values.append(imp)
        return values

    def _gamma_layer_alpha(self, layer_name, layer_alpha, retain_layer_updates):
        forget_importance = self._alpha_to_unit_importance(layer_alpha).reshape(())
        common = self._common_importance(
            self._retain_layer_importances(retain_layer_updates, layer_name),
            tuple(forget_importance.shape),
        )
        return self._gamma_from_importance(forget_importance, common).reshape(())

    def _gamma_channel_alpha_for_layer(self, layer_updates, retain_layer_updates, layer, source_name, channel_alpha):
        feats = self._get_param_features(layer_updates, layer, source_name)
        forget_importance = self._importance_from_feature(
            feats,
            importance_key='precomputed_channel_importance',
            alpha_key='precomputed_channel_alpha',
            fallback_alpha=channel_alpha,
        ).reshape(-1)

        retain_importances = []
        for updates in retain_layer_updates or []:
            rfeats = self._get_param_features(updates, layer, source_name)
            r_imp = self._importance_from_feature(
                rfeats,
                importance_key='precomputed_channel_importance',
                alpha_key='precomputed_channel_alpha',
            )
            if r_imp is not None:
                retain_importances.append(r_imp.reshape(-1))

        common = self._common_importance(retain_importances, tuple(forget_importance.shape))
        return self._gamma_from_importance(forget_importance, common).reshape(-1)

    def _gamma_neuron_alpha_map_for_layer(self, layer_updates, retain_layer_updates, layer, alpha_map):
        gamma_map = {}
        for param_name, alpha_tensor in (alpha_map or {}).items():
            feats = self._get_param_features(layer_updates, layer, param_name)
            forget_importance = self._importance_from_feature(
                feats,
                importance_key='precomputed_neuron_importance',
                alpha_key='precomputed_neuron_alpha',
                fallback_alpha=alpha_tensor,
            ).reshape(tuple(alpha_tensor.shape))

            retain_importances = []
            for updates in retain_layer_updates or []:
                rfeats = self._get_param_features(updates, layer, param_name)
                r_imp = self._importance_from_feature(
                    rfeats,
                    importance_key='precomputed_neuron_importance',
                    alpha_key='precomputed_neuron_alpha',
                )
                if r_imp is not None:
                    retain_importances.append(r_imp.reshape(-1))

            common = self._common_importance(retain_importances, tuple(forget_importance.shape))
            gamma_map[param_name] = self._gamma_from_importance(forget_importance, common).reshape(tuple(alpha_tensor.shape))
        return gamma_map

    def _summarize_layer_updates(self, layer_updates):
        if not self.verbose:
            return
        self._log(f"Input layer_updates received: {len(layer_updates) if layer_updates else 0} layer(s).")
        if not layer_updates:
            return
        self._log("Layer feature summary before alpha computation:")
        for idx, (layer_name, feats) in enumerate(layer_updates.items()):
            if idx >= self.debug_top_n:
                remain = len(layer_updates) - self.debug_top_n
                if remain > 0:
                    self._log(f"  ... {remain} more layer(s) omitted from feature print.")
                break
            feature_text = []
            for key in self.FEATURE_KEYS:
                if key in feats:
                    feature_text.append(f"{key}={self._stats(feats[key])['mean']:.6g}")
            param_count = len(feats.get('param_features', {}) or {})
            if param_count:
                feature_text.append(f"param_features={param_count}")
            self._log(f"  {idx + 1:02d}. {layer_name}: " + ", ".join(feature_text))

    # ---------- alpha utilities ----------
    @staticmethod
    def _minmax_norm_vector(values, eps=1e-8):
        if not torch.is_tensor(values) or values.numel() == 0:
            return values
        v = values.detach().float().cpu()
        v_min = v.min()
        v_max = v.max()
        v_range = v_max - v_min
        if float(v_max.item()) <= eps:
            return torch.zeros_like(v, dtype=torch.float32)
        if float(v_range.item()) <= eps:
            return torch.full_like(v, 0.5, dtype=torch.float32)
        return torch.clamp((v - v_min) / (v_range + eps), 0.0, 1.0)

    def _normalize_layer_scalar_features_cross_layer(self, layer_updates):
        """Normalize layer-level scalar features jointly across all layers before H."""
        if not layer_updates:
            return {}
        normalized = {}
        for layer_name, feats in layer_updates.items():
            copied = dict(feats)
            if 'param_features' in feats:
                copied['param_features'] = feats.get('param_features', {})
            normalized[layer_name] = copied

        for key in self.FEATURE_KEYS:
            layer_names = []
            values = []
            for layer_name, feats in layer_updates.items():
                if key not in feats:
                    continue
                t = self._to_float_tensor(feats[key]).mean().reshape(1)
                layer_names.append(layer_name)
                values.append(t)
            if not values:
                continue
            flat = torch.cat(values)
            if key == 'RUpd':
                flat = torch.clamp(flat, min=0.0)
                pct = min(max(float(self.rupd_clip_percentile), 0.0), 100.0)
                if pct < 100.0 and flat.numel() > 0:
                    try:
                        threshold = torch.quantile(flat, pct / 100.0)
                    except Exception:
                        threshold = torch.tensor(float(torch.median(flat).item()), dtype=flat.dtype)
                    if torch.isfinite(threshold):
                        flat = torch.clamp(flat, min=0.0, max=float(threshold.item()))
            flat_norm = self._minmax_norm_vector(flat)
            for idx, layer_name in enumerate(layer_names):
                normalized[layer_name][key] = flat_norm[idx].reshape(())
        return normalized

    def _compute_h(self, feats):
        """Compute H = S_phys + S_mag from normalized scalar/vector/tensor features."""
        S_phys = self.lambda_phys * (
            0.25 * feats['D'] + 0.25 * feats['A'] + 0.25 * feats['Flip'] + 0.25 * feats['C']
        )
        S_mag = self.lambda_mag * (
            0.25 * feats['RUpd'] + 0.25 * feats['Acc'] + 0.25 * feats['Rec'] + 0.25 * feats['Grow']
        )
        return S_phys, S_mag, S_phys + S_mag

    def _normalize_score_to_alpha(self, score, min_value=None, max_value=None, smooth_key=None):
        """
        Convert a score tensor to alpha with min-max normalization.
        score can be scalar, vector, or full parameter tensor.
        """
        score = self._to_float_tensor(score)
        if score.numel() == 0:
            return score

        if min_value is None:
            min_value = score.min()
        if max_value is None:
            max_value = score.max()
        min_value = self._to_float_tensor(min_value).reshape(())
        max_value = self._to_float_tensor(max_value).reshape(())
        value_range = max_value - min_value

        if float(value_range.item()) <= 1e-12:
            M = torch.full_like(score, 0.5, dtype=torch.float32)
        else:
            M = (score - min_value) / (value_range + 1e-8)
            M = torch.clamp(M, 0.0, 1.0)

        alpha = -M

        if smooth_key is not None:
            prev = self.prev_alpha.get(smooth_key)
            if torch.is_tensor(prev) and tuple(prev.shape) == tuple(alpha.shape):
                alpha = self.smooth_beta * prev.to(dtype=alpha.dtype) + (1.0 - self.smooth_beta) * alpha
            self.prev_alpha[smooth_key] = alpha.detach().clone()
        return alpha

    def _get_param_features(self, layer_updates, layer, param_name):
        if not layer_updates or layer not in layer_updates:
            return None
        param_features = layer_updates[layer].get('param_features', {}) or {}
        return param_features.get(param_name)

    def _fallback_param_features_from_param(self, param, eps=1e-8):
        """Fallback features used only if build_layer_updates_from_model was produced by older code."""
        cur = param.detach().float().cpu()
        abs_cur = torch.abs(cur)
        rupd = abs_cur / (abs_cur.mean() + eps)
        return {
            'D': abs_cur,
            'A': abs_cur,
            'Flip': torch.zeros_like(abs_cur),
            'C': abs_cur,
            'RUpd': rupd,
            'Acc': abs_cur,
            'Rec': abs_cur,
            'Grow': rupd,
        }

    # ---------- layer-level SURE computation ----------
    def compute_alpha(self, layer_updates):
        """
        Returns layer-level alpha:
            alpha_dict[layer_name] = scalar alpha.

        Layer selection uses the corresponding layer-level R. For
        negation_target='layer', alpha is the actual multiplier when
        fixed_negation_alpha is None. For channel/neuron targets, finer-grained
        alpha is used only after R-based selection/gating.
        """
        if not self.enabled:
            self.last_layer_importance = {}
            self._log("Disabled. compute_alpha() returns None.")
            return None

        if not layer_updates:
            self.last_layer_importance = {}
            self._log("Empty layer_updates. compute_alpha() returns empty dict.")
            return {}

        # Temporal-beta path can provide already computed alpha tensors.
        # In that case we do not re-normalize the layer alpha again; the temporal
        # state R has already been restricted to [0, 1] and mapped to -R by
        # SFL_Unlearn_base.py.
        if any('precomputed_layer_alpha' in (feats or {}) for feats in layer_updates.values()):
            self._summarize_layer_updates(layer_updates)
            self._log(
                "Using PRECOMPUTED TEMPORAL-BETA layer alpha. "
                "Layer selection priority is direct mean(layer_R)."
            )
            alpha_dict = {}
            layer_importance_dict = {}
            debug_info = {}
            for layer_name, feats in layer_updates.items():
                if 'precomputed_layer_alpha' in feats:
                    alpha = self._to_float_tensor(feats['precomputed_layer_alpha']).reshape(())
                    if torch.is_tensor(feats.get('precomputed_layer_importance', None)):
                        importance = self._to_float_tensor(
                            feats['precomputed_layer_importance']
                        ).mean()
                    else:
                        importance = self._alpha_to_unit_importance(alpha).mean()
                    beta_stats = feats.get('temporal_beta_stats', {}) or {}
                    round_count = int(feats.get('temporal_round_count', 0) or 0)
                else:
                    if not all(key in feats for key in self.FEATURE_KEYS):
                        continue
                    _, _, H = self._compute_h(feats)
                    alpha = self._normalize_score_to_alpha(H.mean(), smooth_key=f"layer::{layer_name}")
                    importance = self._alpha_to_unit_importance(alpha).mean()
                    beta_stats = {}
                    round_count = 0
                alpha_dict[layer_name] = alpha
                layer_importance_dict[layer_name] = torch.clamp(
                    self._to_float_tensor(importance).mean().reshape(()),
                    0.0,
                    1.0,
                )
                debug_info[layer_name] = {
                    'S_phys': self._stats(torch.tensor(0.0)),
                    'S_mag': self._stats(torch.tensor(0.0)),
                    'H': self._stats(importance),
                    'H_score': float(self._to_float_tensor(importance).mean().item()),
                    'cross_layer_H_min': 0.0,
                    'cross_layer_H_max': 1.0,
                    'M': self._stats(importance),
                    'm': self._stats(-alpha),
                    'alpha': self._stats(alpha),
                    'alpha_shape': self._shape_text(alpha),
                    'temporal_round_count': round_count,
                    'temporal_beta_stats': beta_stats,
                }
            self.last_debug_info = debug_info
            self.last_layer_importance = layer_importance_dict
            if self.verbose:
                self._log("Precomputed temporal layer alpha result:")
                for idx, (layer_name, info) in enumerate(debug_info.items()):
                    if idx >= self.debug_top_n:
                        remain = len(debug_info) - self.debug_top_n
                        if remain > 0:
                            self._log(f"  ... {remain} more layer(s) omitted from alpha print.")
                        break
                    beta_stats = info.get('temporal_beta_stats', {}) or {}
                    beta_text = ''
                    if beta_stats:
                        beta_text = (
                            f", beta_mean={beta_stats.get('mean', 0.0):.6g}, "
                            f"beta_min={beta_stats.get('min', 0.0):.6g}, "
                            f"beta_max={beta_stats.get('max', 0.0):.6g}"
                        )
                    self._log(
                        f"  {idx + 1:02d}. {layer_name}: rounds={info.get('temporal_round_count', 0)}, "
                        f"importance={info['M']['mean']:.6g}, "
                        f"alpha_shape={info['alpha_shape']}, "
                        f"alpha({self._fmt_stats(info['alpha'])})" + beta_text
                    )
            return alpha_dict

        self._summarize_layer_updates(layer_updates)
        layer_updates = self._normalize_layer_scalar_features_cross_layer(layer_updates)
        self._log(
            "Computing layer-level alpha with feature-wise CROSS-LAYER normalization before H, "
            "equal feature weights, and cross-layer H normalization after H: "
            f"lambda_phys={self.lambda_phys}, lambda_mag={self.lambda_mag}, "
            f"RUpd_clip_percentile={self.rupd_clip_percentile}, "
            f"alpha=-R, smooth_beta={self.smooth_beta}"
        )

        raw_info = {}
        h_score_values = []
        h_score_layers = []
        for layer_name, feats in layer_updates.items():
            if not all(key in feats for key in self.FEATURE_KEYS):
                continue
            S_phys, S_mag, H = self._compute_h(feats)
            H_score = self._to_float_tensor(H).mean()
            raw_info[layer_name] = {
                'S_phys': S_phys,
                'S_mag': S_mag,
                'H': H,
                'H_score': H_score,
            }
            h_score_values.append(H_score)
            h_score_layers.append(layer_name)

        if not h_score_values:
            self.last_layer_importance = {}
            self._log("No valid H scores. compute_alpha() returns empty dict.")
            return {}

        h_scores = torch.stack(h_score_values).float()
        h_min = h_scores.min()
        h_max = h_scores.max()
        h_range = h_max - h_min

        if float(h_range.item()) <= 1e-12:
            self._log(
                "Warning: all cross-layer H_score values are almost identical. "
                "All layers will receive the middle alpha strength."
            )

        alpha_dict = {}
        layer_importance_dict = {}
        debug_info = {}
        for layer_name in h_score_layers:
            item = raw_info[layer_name]
            H_score = item['H_score']
            alpha = self._normalize_score_to_alpha(
                H_score,
                min_value=h_min,
                max_value=h_max,
                smooth_key=f"layer::{layer_name}",
            )
            M_stats_source = torch.full_like(alpha, 0.5) if float(h_range.item()) <= 1e-12 else (H_score - h_min) / (h_range + 1e-8)
            M_stats_source = torch.clamp(M_stats_source, 0.0, 1.0)
            alpha_dict[layer_name] = alpha
            layer_importance_dict[layer_name] = M_stats_source.detach().reshape(())
            debug_info[layer_name] = {
                'S_phys': self._stats(item['S_phys']),
                'S_mag': self._stats(item['S_mag']),
                'H': self._stats(item['H']),
                'H_score': float(H_score.item()),
                'cross_layer_H_min': float(h_min.item()),
                'cross_layer_H_max': float(h_max.item()),
                'M': self._stats(M_stats_source),
                'm': self._stats(-alpha),
                'alpha': self._stats(alpha),
                'alpha_shape': self._shape_text(alpha),
            }

        self.last_debug_info = debug_info
        self.last_layer_importance = layer_importance_dict

        if self.verbose:
            self._log(
                f"Cross-layer H_score range: min={float(h_min.item()):.6g}, "
                f"max={float(h_max.item()):.6g}, range={float(h_range.item()):.6g}"
            )
            self._log("Layer-level alpha computation result:")
            for idx, (layer_name, info) in enumerate(debug_info.items()):
                if idx >= self.debug_top_n:
                    remain = len(debug_info) - self.debug_top_n
                    if remain > 0:
                        self._log(f"  ... {remain} more layer(s) omitted from alpha print.")
                    break
                self._log(
                    f"  {idx + 1:02d}. {layer_name}: "
                    f"S_phys({self._fmt_stats(info['S_phys'])}), "
                    f"S_mag({self._fmt_stats(info['S_mag'])}), "
                    f"H_score={info['H_score']:.6g}, "
                    f"M_cross_layer={info['M']['mean']:.6g}, "
                    f"alpha_shape={info['alpha_shape']}, "
                    f"alpha({self._fmt_stats(info['alpha'])})"
                )

        return alpha_dict

    def select_negation_layers(self, alpha_dict, layer_importance_dict=None):
        """
        Select layers directly according to layer-level R importance.

        Alpha inversion is retained only as a compatibility fallback when an old
        caller/cache does not provide layer R.
        """
        if not alpha_dict:
            self._log("No alpha_dict available. selected_layers=[]")
            self.last_layer_priority = {}
            return []

        if self.use_alpha_for_layer_selection:
            direct_importance = layer_importance_dict
            if direct_importance is None:
                direct_importance = self.last_layer_importance
            if direct_importance and all(layer in direct_importance for layer in alpha_dict):
                layer_priority = {
                    layer: torch.clamp(
                        self._to_float_tensor(direct_importance[layer]),
                        0.0,
                        1.0,
                    ).mean().item()
                    for layer in alpha_dict
                }
                priority_source = "mean(layer_R)"
            else:
                layer_priority = {
                    layer: self._alpha_to_unit_importance(alpha).mean().item()
                    for layer, alpha in alpha_dict.items()
                }
                priority_source = "legacy_alpha_inverse"
        else:
            # Keep insertion order when alpha is not used for layer selection.
            layer_priority = {layer: float(len(alpha_dict) - idx) for idx, layer in enumerate(alpha_dict.keys())}
            priority_source = "dict_order"

        sorted_layers = sorted(layer_priority.items(), key=lambda x: x[1], reverse=True)
        selected_layers = [layer for layer, _ in sorted_layers[:self.top_k_layer]]
        self.last_layer_priority = dict(sorted_layers)

        if self.verbose:
            self._log(f"Layer selection uses priority={priority_source}, top_k_layer={self.top_k_layer}.")
            self._log("Layer priority ranking:")
            for rank, (layer, score) in enumerate(sorted_layers[:max(self.debug_top_n, self.top_k_layer)], 1):
                mark = "  <-- selected" if layer in selected_layers else ""
                self._log(f"  rank {rank:02d}: {layer}, priority={score:.6g}{mark}")
            if len(sorted_layers) > max(self.debug_top_n, self.top_k_layer):
                self._log(f"  ... {len(sorted_layers) - max(self.debug_top_n, self.top_k_layer)} more layer(s) omitted.")

        return selected_layers

    # ---------- matching/selection helpers ----------
    @staticmethod
    def _belongs_to_layer(param_name, layer_name):
        """Exact layer-prefix match. Avoids matching conv1 against conv10."""
        return param_name == layer_name or param_name.startswith(layer_name + '.')

    def _resolve_top_k(self, total_count, target_kind):
        """Resolve how many channels/neurons to modify."""
        total_count = int(total_count)
        if total_count <= 0:
            return 0

        if self.negation_ratio > 0:
            k = int(torch.ceil(torch.tensor(float(total_count) * self.negation_ratio)).item())
        elif target_kind == 'channel':
            k = self.top_k_channel
        elif target_kind == 'neuron':
            k = self.top_k_neuron
        else:
            k = total_count

        k = max(1, int(k))
        return min(total_count, k)

    @staticmethod
    def _format_indices(indices, max_items=12):
        values = [int(x) for x in indices.detach().cpu().tolist()]
        if len(values) <= max_items:
            return str(values)
        return str(values[:max_items])[:-1] + f", ... total={len(values)}]"

    def _fixed_or_tensor_alpha(self, alpha_tensor, param):
        """Return fixed scalar alpha or adaptive tensor alpha on param's device/dtype."""
        if self._uses_fixed_multiplier():
            return torch.tensor(float(self.fixed_negation_alpha), device=param.device, dtype=param.dtype)
        if not torch.is_tensor(alpha_tensor):
            return torch.tensor(float(alpha_tensor), device=param.device, dtype=param.dtype)
        return alpha_tensor.detach().to(device=param.device, dtype=param.dtype)

    def _get_layer_multiplier(self, alpha_dict, layer_name, param, retain_layer_updates=None):
        multiplier = alpha_dict[layer_name]
        if self.use_gamma_negation:
            multiplier = self._gamma_layer_alpha(layer_name, multiplier, retain_layer_updates)
        multiplier = self._fixed_or_tensor_alpha(multiplier, param)
        if multiplier.numel() != 1:
            multiplier = multiplier.float().mean().to(device=param.device, dtype=param.dtype)
        return multiplier

    @staticmethod
    def _channel_scores_from_tensor(tensor):
        """Return one score for each output channel / output feature from a tensor."""
        if tensor.dim() == 0:
            return None
        t = tensor.detach().float().cpu()
        if t.dim() == 1:
            return t
        return t.reshape(t.shape[0], -1).mean(dim=1)

    def _channel_alpha_for_layer(self, layer_updates, layer, params_this_layer):
        """
        Compute one adaptive alpha for each output channel/output feature in a layer.
        The preferred source is a multi-dimensional *.weight tensor. The same channel
        alpha vector is applied to weight rows and corresponding bias entries.
        """
        if not params_this_layer:
            return None, None, None

        score_source = None
        for name, param in params_this_layer:
            if name.endswith('.weight') and param.dim() >= 2:
                score_source = (name, param)
                break
        if score_source is None:
            score_source = params_this_layer[0]

        source_name, source_param = score_source
        feats = self._get_param_features(layer_updates, layer, source_name)
        if feats is None:
            feats = self._fallback_param_features_from_param(source_param)

        if isinstance(feats, dict) and torch.is_tensor(feats.get('precomputed_channel_alpha', None)):
            channel_alpha = self._to_float_tensor(feats['precomputed_channel_alpha']).reshape(-1)
            if torch.is_tensor(feats.get('precomputed_channel_importance', None)):
                channel_scores = self._to_float_tensor(feats['precomputed_channel_importance']).reshape(-1)
            else:
                channel_scores = -channel_alpha
            return source_name, channel_scores, channel_alpha

        _, _, H = self._compute_h(feats)
        channel_scores = self._channel_scores_from_tensor(H)
        if channel_scores is None or channel_scores.numel() == 0:
            return source_name, None, None

        channel_alpha = self._normalize_score_to_alpha(
            channel_scores,
            smooth_key=f"channel::{layer}::{source_name}"
        )
        return source_name, channel_scores, channel_alpha

    def _neuron_alpha_map_for_layer(self, layer_updates, layer, params_this_layer):
        """
        Compute one alpha for every parameter element in a selected layer.
        Normalization is performed jointly across all parameter tensors of this layer,
        so alpha values are comparable between weight and bias in the same layer.
        """
        direct_alpha_map = {}
        direct_alpha_available = False
        direct_alpha_complete = True
        for name, param in params_this_layer:
            feats = self._get_param_features(layer_updates, layer, name)
            if isinstance(feats, dict) and torch.is_tensor(feats.get('precomputed_neuron_alpha', None)):
                direct_alpha_map[name] = self._to_float_tensor(feats['precomputed_neuron_alpha']).reshape(tuple(param.shape))
                direct_alpha_available = True
            else:
                direct_alpha_complete = False
                break
        if direct_alpha_available and direct_alpha_complete:
            return direct_alpha_map

        h_map = {}
        flat_scores = []
        for name, param in params_this_layer:
            if param.numel() <= 0:
                continue
            feats = self._get_param_features(layer_updates, layer, name)
            if feats is None:
                feats = self._fallback_param_features_from_param(param)
            _, _, H = self._compute_h(feats)
            H = self._to_float_tensor(H).reshape(tuple(param.shape))
            h_map[name] = H
            flat_scores.append(H.reshape(-1))

        if not flat_scores:
            return {}

        all_scores = torch.cat(flat_scores)
        h_min = all_scores.min()
        h_max = all_scores.max()

        alpha_map = {}
        for name, H in h_map.items():
            alpha_map[name] = self._normalize_score_to_alpha(
                H,
                min_value=h_min,
                max_value=h_max,
                smooth_key=f"neuron::{layer}::{name}",
            )
        return alpha_map

    def _neuron_importance_map_for_layer(self, layer_updates, layer, params_this_layer, alpha_map):
        """Return direct parameter-level R, with alpha inversion only for legacy caches."""
        importance_map = {}
        for name, param in params_this_layer:
            feats = self._get_param_features(layer_updates, layer, name)
            if isinstance(feats, dict) and torch.is_tensor(
                feats.get('precomputed_neuron_importance', None)
            ):
                importance = self._to_float_tensor(
                    feats['precomputed_neuron_importance']
                ).reshape(tuple(param.shape))
            else:
                alpha = alpha_map.get(name)
                if alpha is None:
                    continue
                importance = self._alpha_to_unit_importance(alpha).reshape(tuple(param.shape))
            importance_map[name] = torch.clamp(importance, 0.0, 1.0)
        return importance_map

    # ---------- applying negation ----------
    def _apply_layer_negation(self, layer_params, alpha_dict, retain_layer_updates=None):
        changed_param_count = 0
        changed_numel = 0
        printed = 0
        for name, param, layer in layer_params:
            before_norm = float(torch.norm(param.detach().float()).item()) if param.numel() > 0 else 0.0
            multiplier = self._get_layer_multiplier(alpha_dict, layer, param, retain_layer_updates=retain_layer_updates)
            param.mul_(multiplier)
            after_norm = float(torch.norm(param.detach().float()).item()) if param.numel() > 0 else 0.0
            changed_param_count += 1
            changed_numel += int(param.numel())
            if self.verbose and printed < self.debug_top_n:
                self._log(
                    f"  layer-target negated param: {name}, layer={layer}, "
                    f"alpha_shape={self._shape_text(multiplier)}, "
                    f"multiplier({self._fmt_stats(self._stats(multiplier))}), "
                    f"norm {before_norm:.6g} -> {after_norm:.6g}"
                )
                printed += 1
        return changed_param_count, changed_numel

    def _apply_channel_negation(self, layer_params, alpha_dict, layer_updates=None, retain_layer_updates=None):
        """
        Channel mode:
        - Conv weight alpha shape:   [out_channels]
        - Linear weight alpha shape: [out_features]
        - Bias uses the same output-channel alpha vector.
        """
        changed_param_count = 0
        changed_numel = 0
        printed = 0
        layers = []
        for _, _, layer in layer_params:
            if layer not in layers:
                layers.append(layer)

        for layer in layers:
            params_this_layer = [(n, p) for n, p, l in layer_params if l == layer and p.numel() > 0 and p.dim() >= 1]
            if not params_this_layer:
                continue

            source_name, channel_scores, channel_alpha = self._channel_alpha_for_layer(layer_updates, layer, params_this_layer)
            if channel_scores is None or channel_alpha is None or channel_scores.numel() == 0:
                continue

            original_r_stats = self._stats(channel_scores)
            # Layer ranking has already used the original Fisher R values.
            if self.uniform_channel_r:
                channel_scores = torch.full_like(channel_scores, channel_scores.mean().item())
                channel_alpha = -channel_scores

            gate_scores = channel_scores
            retained_channel_scores = []
            if self.use_dual_R:
                for updates in retain_layer_updates or []:
                    rfeats = self._get_param_features(updates, layer, source_name)
                    r_score = self._importance_from_feature(
                        rfeats,
                        importance_key='precomputed_channel_importance',
                        alpha_key='precomputed_channel_alpha',
                    )
                    if r_score is not None:
                        retained_channel_scores.append(r_score.reshape(-1))
                gate_scores, retained_common = self._dual_R_gate_input(
                    channel_scores,
                    retained_channel_scores,
                )
            else:
                retained_common = None

            multiplier_alpha = channel_alpha
            multiplier_alpha = -torch.clamp(channel_scores, 0.0, 1.0)
            if self.use_gamma_negation:
                multiplier_alpha = self._gamma_channel_alpha_for_layer(
                    layer_updates, retain_layer_updates, layer, source_name, channel_alpha
                )

            if self._uses_fixed_multiplier():
                priority_scores = channel_scores
                alpha_for_selection = torch.full_like(channel_alpha, float(self.fixed_negation_alpha))
                adaptive_multiplier = None
                gate_info = None
            elif self._uses_adaptive_distribution_gate():
                priority_scores = channel_scores
                alpha_for_selection = multiplier_alpha
                adaptive_multiplier, gate_values, gate_info = self._adaptive_gate_multiplier(
                    alpha_for_selection,
                    importance_tensor=gate_scores,
                )
                selected_idx = torch.nonzero(
                    gate_values.reshape(-1) > 0.0,
                    as_tuple=False,
                ).reshape(-1)
                self.last_soft_gate_info[f'channel::{layer}'] = gate_info
                gate_info.update(
                    uniform_channel_r=self.uniform_channel_r,
                    original_r_stats=original_r_stats,
                    applied_r_stats=self._stats(channel_scores),
                    gate_input_stats=self._stats(gate_scores),
                    retained_R_stats=(self._stats(retained_common)
                                      if retained_common is not None else None),
                    dual_R_gamma=self.dual_R_gamma if self.use_dual_R else 0.0,
                    multiplier_stats=self._stats(adaptive_multiplier),
                )
            else:
                priority_scores = channel_scores if self.use_gamma_negation else -channel_alpha
                alpha_for_selection = multiplier_alpha
                adaptive_multiplier = None
                gate_info = None

            if not self._uses_adaptive_distribution_gate():
                k = self._resolve_top_k(priority_scores.numel(), 'channel')
                selected_idx = torch.topk(priority_scores, k=k, largest=True).indices
            else:
                k = int(selected_idx.numel())
            multiplier_for_log = None

            if self.verbose and printed < self.debug_top_n:
                gate_text = ""
                if gate_info is not None:
                    gate_text = (
                        f", gate_method={gate_info['method']}, "
                        f"active={gate_info['active']}/{gate_info['total']}, "
                        f"sign_flipped={gate_info['sign_flipped']}/{gate_info['total']}, "
                        f"gate_mean={gate_info['gate_mean']:.6g}"
                    )
                self._log(
                    f"  channel R-gate/alpha-multiplier summary: layer={layer}, source={source_name}, "
                    f"alpha_shape={self._shape_text(alpha_for_selection)}, "
                    f"alpha({self._fmt_stats(self._stats(alpha_for_selection))}), "
                    f"selected_k={k}/{priority_scores.numel()}, indices={self._format_indices(selected_idx)}"
                    f"{gate_text}"
                )
                printed += 1

            if selected_idx.numel() == 0:
                continue

            for name, param in params_this_layer:
                if param.shape[0] <= int(selected_idx.max().item()):
                    continue
                before_norm = float(torch.norm(param.detach().float()).item()) if param.numel() > 0 else 0.0
                idx = selected_idx.to(device=param.device)
                selected_before = param.index_select(0, idx).detach().clone()

                if self._uses_fixed_multiplier():
                    multiplier = torch.tensor(float(self.fixed_negation_alpha), device=param.device, dtype=param.dtype)
                    selected_after = selected_before.to(dtype=param.dtype, device=param.device) * multiplier
                elif adaptive_multiplier is not None:
                    multiplier_vec = adaptive_multiplier.reshape(-1).index_select(
                        0,
                        selected_idx,
                    ).to(device=param.device, dtype=param.dtype)
                    view_shape = [multiplier_vec.numel()] + [1] * (param.dim() - 1)
                    multiplier = multiplier_vec.reshape(view_shape)
                    selected_after = selected_before.to(dtype=param.dtype, device=param.device) * multiplier
                else:
                    alpha_vec = alpha_for_selection.index_select(0, selected_idx).to(device=param.device, dtype=param.dtype)
                    view_shape = [alpha_vec.numel()] + [1] * (param.dim() - 1)
                    multiplier = alpha_vec.reshape(view_shape)
                    selected_after = selected_before.to(dtype=param.dtype, device=param.device) * multiplier

                param.index_copy_(0, idx, selected_after)
                write_delta = float(torch.sum(torch.abs(selected_after.detach().float() - selected_before.detach().float())).item())
                after_norm = float(torch.norm(param.detach().float()).item()) if param.numel() > 0 else 0.0
                changed_param_count += 1
                changed_numel += int(selected_after.numel())
                multiplier_for_log = multiplier

                if self.verbose and printed < self.debug_top_n:
                    self._log(
                        f"  channel-target negated param: {name}, layer={layer}, "
                        f"source={source_name}, channels={self._format_indices(idx)}, "
                        f"alpha_shape={self._shape_text(multiplier)}, "
                        f"multiplier({self._fmt_stats(self._stats(multiplier))}), "
                        f"norm {before_norm:.6g} -> {after_norm:.6g}, "
                        f"selected_abs_delta={write_delta:.6g}"
                    )
                    printed += 1

            if self.verbose and multiplier_for_log is not None and printed < self.debug_top_n:
                self._log(
                    f"  selected channel summary: layer={layer}, k={k}/{priority_scores.numel()}, "
                    f"indices={self._format_indices(selected_idx)}"
                )
                printed += 1

        return changed_param_count, changed_numel

    def _apply_neuron_negation(self, layer_params, alpha_dict, layer_updates=None, retain_layer_updates=None):
        """
        Neuron mode here means parameter-element-level alpha:
        - Conv weight alpha shape equals Conv weight shape.
        - Linear weight alpha shape equals Linear weight shape.
        - Bias alpha shape equals bias shape.
        """
        changed_param_count = 0
        changed_numel = 0
        printed = 0
        layers = []
        for _, _, layer in layer_params:
            if layer not in layers:
                layers.append(layer)

        for layer in layers:
            params_this_layer = [(n, p) for n, p, l in layer_params if l == layer and p.numel() > 0]
            alpha_map = self._neuron_alpha_map_for_layer(layer_updates, layer, params_this_layer)
            importance_map = self._neuron_importance_map_for_layer(
                layer_updates,
                layer,
                params_this_layer,
                alpha_map,
            )
            multiplier_map = (
                self._gamma_neuron_alpha_map_for_layer(layer_updates, retain_layer_updates, layer, alpha_map)
                if self.use_gamma_negation else alpha_map
            )
            adaptive_multiplier_map = {}
            adaptive_gate_map = {}
            adaptive_gate_info = None
            resolved_alpha_map = {}
            gate_importance_map = {}

            for name, importance in importance_map.items():
                retain_values = self._retain_param_importances(
                    retain_layer_updates,
                    layer,
                    name,
                )
                gate_importance_map[name], _ = self._dual_R_gate_input(
                    importance,
                    retain_values,
                )

            if self._uses_adaptive_distribution_gate():
                alpha_pieces = []
                importance_pieces = []
                alpha_names = []
                for name, param in params_this_layer:
                    alpha_tensor = multiplier_map.get(name)
                    alpha_tensor = importance_map.get(name)
                    if alpha_tensor is not None:
                        alpha_tensor = -torch.clamp(
                            self._to_float_tensor(alpha_tensor), 0.0, 1.0
                        ).reshape(tuple(param.shape))
                    if alpha_tensor is None:
                        feats = self._fallback_param_features_from_param(param)
                        _, _, H = self._compute_h(feats)
                        alpha_tensor = self._normalize_score_to_alpha(H).reshape(tuple(param.shape))
                    alpha_tensor = self._to_float_tensor(alpha_tensor).reshape(tuple(param.shape))
                    resolved_alpha_map[name] = alpha_tensor
                    alpha_names.append(name)
                    alpha_pieces.append(alpha_tensor.reshape(-1))
                    importance_tensor = gate_importance_map.get(name, importance_map.get(name))
                    if importance_tensor is None:
                        importance_tensor = self._alpha_to_unit_importance(alpha_tensor)
                    importance_pieces.append(importance_tensor.reshape(-1))

                if alpha_pieces:
                    layer_alpha = torch.cat(alpha_pieces, dim=0)
                    layer_importance = torch.cat(importance_pieces, dim=0)
                    layer_multiplier, layer_gate, adaptive_gate_info = self._adaptive_gate_multiplier(
                        layer_alpha,
                        importance_tensor=layer_importance,
                    )
                    offset = 0
                    for name in alpha_names:
                        shape = tuple(resolved_alpha_map[name].shape)
                        count = int(resolved_alpha_map[name].numel())
                        adaptive_multiplier_map[name] = layer_multiplier.reshape(-1)[
                            offset:offset + count
                        ].reshape(shape)
                        adaptive_gate_map[name] = layer_gate.reshape(-1)[
                            offset:offset + count
                        ].reshape(shape)
                        offset += count
                    self.last_soft_gate_info[f'neuron::{layer}'] = adaptive_gate_info
                    adaptive_gate_info.update(
                        dual_R_gamma=self.dual_R_gamma if self.use_dual_R else 0.0,
                        forget_R_stats=self._stats(torch.cat([
                            value.reshape(-1) for value in importance_map.values()
                        ])) if importance_map else self._stats(torch.tensor([])),
                        gate_input_stats=self._stats(layer_importance),
                    )

            for name, param in params_this_layer:
                flat = param.view(-1)
                if param.numel() <= 0:
                    continue

                if self._uses_fixed_multiplier():
                    adaptive_alpha_for_priority = alpha_map.get(name)
                    if adaptive_alpha_for_priority is not None:
                        priority_scores = (-adaptive_alpha_for_priority).reshape(-1)
                    else:
                        priority_scores = param.detach().abs().float().cpu().reshape(-1)
                    alpha_tensor = torch.full(tuple(param.shape), float(self.fixed_negation_alpha), dtype=torch.float32)
                else:
                    alpha_tensor = resolved_alpha_map.get(name, multiplier_map.get(name))
                    if alpha_tensor is None:
                        feats = self._fallback_param_features_from_param(param)
                        _, _, H = self._compute_h(feats)
                        alpha_tensor = self._normalize_score_to_alpha(H).reshape(tuple(param.shape))
                    adaptive_alpha_for_priority = alpha_map.get(name)
                    if adaptive_alpha_for_priority is None:
                        adaptive_alpha_for_priority = alpha_tensor
                    priority_scores = (-adaptive_alpha_for_priority).reshape(-1)

                if self._uses_adaptive_distribution_gate():
                    gate_tensor = adaptive_gate_map.get(name)
                    if gate_tensor is None:
                        idx_cpu = torch.zeros(0, dtype=torch.long)
                    else:
                        idx_cpu = torch.nonzero(
                            gate_tensor.reshape(-1) > 0.0,
                            as_tuple=False,
                        ).reshape(-1)
                    k = int(idx_cpu.numel())
                else:
                    k = self._resolve_top_k(priority_scores.numel(), 'neuron')
                    idx_cpu = torch.topk(priority_scores, k=k, largest=True).indices
                idx = idx_cpu.to(device=param.device)
                before_norm = float(torch.norm(param.detach().float()).item()) if param.numel() > 0 else 0.0

                if k <= 0:
                    if self.verbose and printed < self.debug_top_n:
                        self._log(
                            f"  neuron soft gate selected no parameter: "
                            f"name={name}, layer={layer}"
                        )
                        printed += 1
                    continue

                selected_before = flat.index_select(0, idx).detach().clone()
                if self._uses_fixed_multiplier():
                    multiplier = torch.tensor(float(self.fixed_negation_alpha), device=param.device, dtype=param.dtype)
                    selected_after = selected_before.to(dtype=param.dtype, device=param.device) * multiplier
                    alpha_for_log = multiplier
                elif self._uses_adaptive_distribution_gate():
                    multiplier = adaptive_multiplier_map[name].reshape(-1).index_select(
                        0,
                        idx_cpu,
                    ).to(device=param.device, dtype=param.dtype)
                    selected_after = selected_before.to(dtype=param.dtype, device=param.device) * multiplier
                    alpha_for_log = alpha_tensor
                else:
                    alpha_flat = alpha_tensor.reshape(-1).to(device=param.device, dtype=param.dtype)
                    multiplier = alpha_flat.index_select(0, idx)
                    selected_after = selected_before.to(dtype=param.dtype, device=param.device) * multiplier
                    alpha_for_log = alpha_tensor

                flat.index_copy_(0, idx, selected_after)
                write_delta = float(torch.sum(torch.abs(selected_after.detach().float() - selected_before.detach().float())).item())
                after_norm = float(torch.norm(param.detach().float()).item()) if param.numel() > 0 else 0.0
                changed_param_count += 1
                changed_numel += int(k)

                if self.verbose and printed < self.debug_top_n:
                    gate_text = ""
                    if adaptive_gate_info is not None:
                        gate_text = (
                            f", gate_method={adaptive_gate_info['method']}, "
                            f"layer_active={adaptive_gate_info['active']}/{adaptive_gate_info['total']}, "
                            f"layer_sign_flipped={adaptive_gate_info['sign_flipped']}/"
                            f"{adaptive_gate_info['total']}, "
                            f"gate_mean={adaptive_gate_info['gate_mean']:.6g}"
                        )
                    self._log(
                        f"  neuron-target negated param: {name}, layer={layer}, "
                        f"alpha_shape={self._shape_text(alpha_for_log)}, "
                        f"alpha({self._fmt_stats(self._stats(alpha_for_log))}), "
                        f"k={k}/{priority_scores.numel()}, flat_indices={self._format_indices(idx)}, "
                        f"multiplier_selected({self._fmt_stats(self._stats(multiplier))}), "
                        f"norm {before_norm:.6g} -> {after_norm:.6g}, "
                        f"selected_abs_delta={write_delta:.6g}{gate_text}"
                    )
                    printed += 1

        return changed_param_count, changed_numel

    def apply_negation(self, model, alpha_dict, layers_to_negate, layer_updates=None, retain_layer_updates=None):
        """
        Apply fixed/adaptive negation to the selected target granularity.

        negation_target:
        - layer   : selected layer parameters share one scalar alpha.
        - channel : each selected output channel/output feature has its own alpha.
        - neuron  : each selected parameter element has its own alpha.
        """
        new_model = deepcopy(model)
        layers_to_negate = list(layers_to_negate or [])
        if not layers_to_negate:
            self._log("No selected layer. Model is copied without negation.")
            return new_model

        target = str(self.negation_target).strip().lower()
        if target not in ['layer', 'channel', 'neuron']:
            raise ValueError(f"Unknown negation_target={self.negation_target}. Valid values: ['layer', 'channel', 'neuron']")

        if self.use_gamma_negation:
            retain_count = len(retain_layer_updates or [])
            mode_text = (
                "adaptive gamma negation from forget alpha and retained-client common importance "
                f"(retain_clients={retain_count}, gamma_abs=[{self.gamma_min_abs}, {self.gamma_max_abs}], "
                f"kappa={self.gamma_kappa}, lambda={self.gamma_lambda})"
            )
        elif self.fixed_negation_alpha is not None:
            mode_text = f"fixed alpha={self.fixed_negation_alpha}; computed alpha is used for selection only"
        elif self._uses_adaptive_distribution_gate() and target in ['channel', 'neuron']:
            mode_text = (
                "direct-R continuous gate with the NewFormula multiplier"
            )
        else:
            if target == 'layer':
                mode_text = "adaptive layer-level alpha"
            elif target == 'channel':
                mode_text = "adaptive channel-level alpha"
            else:
                mode_text = "adaptive parameter-element-level alpha"
        self._log(
            f"Applying negation with {mode_text}; target={target}; "
            f"top_k_layer={self.top_k_layer}, top_k_channel={self.top_k_channel}, "
            f"top_k_neuron={self.top_k_neuron}, negation_ratio={self.negation_ratio}"
            f"{' (ignored by adaptive distribution gate)' if self._uses_adaptive_distribution_gate() and target in ['channel', 'neuron'] else ''}."
        )

        layer_params = []
        precomputed_param_names = set()
        if self.restrict_to_precomputed_params:
            for feats in (layer_updates or {}).values():
                if isinstance(feats, dict):
                    precomputed_param_names.update(
                        (feats.get('param_features', {}) or {}).keys()
                    )
        with torch.no_grad():
            for name, param in new_model.named_parameters():
                if param is None or not param.requires_grad or not torch.is_floating_point(param):
                    continue
                if self.restrict_to_precomputed_params and name not in precomputed_param_names:
                    continue
                for layer in layers_to_negate:
                    if self._belongs_to_layer(name, layer):
                        layer_params.append((name, param, layer))
                        break

            if not layer_params:
                self._log("No trainable floating parameter matched selected layers. Model is copied without negation.")
                return new_model

            if target == 'layer':
                changed_param_count, changed_numel = self._apply_layer_negation(
                    layer_params, alpha_dict, retain_layer_updates=retain_layer_updates
                )
            elif target == 'channel':
                changed_param_count, changed_numel = self._apply_channel_negation(
                    layer_params, alpha_dict, layer_updates, retain_layer_updates=retain_layer_updates
                )
            else:
                changed_param_count, changed_numel = self._apply_neuron_negation(
                    layer_params, alpha_dict, layer_updates, retain_layer_updates=retain_layer_updates
                )

        self._log(
            f"Negation applied. target={target}, changed_param_tensors={changed_param_count}, "
            f"changed_numel={changed_numel}."
        )
        return new_model

    def run_negation(self, model, layer_updates, retain_layer_updates=None,
                     forced_layers=None, precomputed_alpha=None):
        """
        One-step process: compute layer alpha -> select layers -> apply target-granularity negation.

        ``forced_layers`` and ``precomputed_alpha`` let a caller rank several
        model endpoints first and then apply exactly one globally selected
        layer without recomputing its endpoint scores.
        """
        self._log("run_negation() started.")
        self.last_soft_gate_info = {}
        self.last_negation_diagnostics = {}
        alpha_dict = (
            precomputed_alpha
            if precomputed_alpha is not None
            else self.compute_alpha(layer_updates)
        )
        if alpha_dict is None:
            self._log("alpha_dict=None. Return original model copy and empty selected layers.")
            return model, []

        if forced_layers is None:
            selected_layers = self.select_negation_layers(
                alpha_dict,
                layer_importance_dict=self.last_layer_importance,
            )
        else:
            selected_layers = list(forced_layers)
            self._log(
                "Using externally selected global endpoint layer(s): "
                f"{selected_layers}"
            )
        negated_model = self.apply_negation(
            model,
            alpha_dict,
            selected_layers,
            layer_updates=layer_updates,
            retain_layer_updates=retain_layer_updates,
        )
        if self.collect_diagnostics:
            before_sq = delta_sq = 0.0
            changed = 0
            with torch.no_grad():
                after = dict(negated_model.named_parameters())
                for name, param in model.named_parameters():
                    old = param.detach().double()
                    delta = after[name].detach().double() - old
                    before_sq += float(old.square().sum().item())
                    delta_sq += float(delta.square().sum().item())
                    changed += int(torch.count_nonzero(delta).item())
            self.last_negation_diagnostics = {
                'selected_layers': list(selected_layers),
                'layer_priorities': self.last_layer_priority,
                'channel_gates': deepcopy(self.last_soft_gate_info),
                'delta_l2': delta_sq ** 0.5,
                'reference_l2': before_sq ** 0.5,
                'relative_delta_l2': delta_sq ** 0.5 / (before_sq ** 0.5 + 1e-12),
                'changed_parameters': changed,
            }
        self._log(f"run_negation() finished. selected_layers={selected_layers}")
        return negated_model, selected_layers
