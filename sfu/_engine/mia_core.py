"""Shared fixed gradient-boosting MIA with held-out calibration."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, accuracy_score, roc_curve

PROTOCOL = 'target_member_gradient_boosting_v3'


def extract_features(pair, data_loader, device):
    states = [(m, m.training) for root in pair for m in root.modules()]
    devices = [next(root.parameters(), torch.empty(0)).device for root in pair]
    chunks = []
    try:
        for root in pair:
            root.to(device).eval()
        with torch.no_grad():
            for x, y in data_loader:
                z = pair[1](pair[0](x.to(device))).double()
                if not torch.isfinite(z).all():
                    raise FloatingPointError('Non-finite model logits in MIA')
                y = y.to(device).long()
                logp = z.log_softmax(1)
                p = logp.exp()
                iy = y[:, None]
                py = p.gather(1, iy).squeeze(1)
                ly = logp.gather(1, iy).squeeze(1)
                other = z.clone().scatter_(1, iy, float("-inf"))
                margin = z.gather(1, iy).squeeze(1) - other.max(1).values
                odds = z.gather(1, iy).squeeze(1) - torch.logsumexp(other, 1)
                onehot = torch.nn.functional.one_hot(y, z.shape[1]).double()
                ment = -(1-py)*ly - ((1-onehot)*p*torch.log1p(-p.clamp(max=1-1e-15))).sum(1)
                # First three columns are monotone member scores for scalar attacks.
                f = torch.cat((torch.stack((ly, py, -ment, margin, odds,
                    -(p*logp).sum(1), (p.argmax(1)==y).double()), 1),
                    p, p.sort(1).values, onehot), 1)
                chunks.append(f.cpu().numpy())
    finally:
        for root, old_device in zip(pair, devices):
            root.to(old_device)
        for module, training in states:
            module.training = training
    if not chunks:
        raise ValueError('Empty MIA dataset')
    result = np.concatenate(chunks)
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite MIA features')
    return result


def split_pairs(members, nonmembers, labels, seed=42):
    rng = np.random.RandomState(seed)
    labels = np.asarray(labels)
    result = {s+'_'+r: [] for s in ('fit', 'cal', 'eval') for r in ('members', 'nonmembers')}
    for k in np.unique(labels[members]):
        m = np.asarray(members)[labels[members] == k].copy()
        n = np.asarray(nonmembers)[labels[nonmembers] == k].copy()
        rng.shuffle(m); rng.shuffle(n)
        size = min(len(m), len(n))
        if size < 3:
            continue
        a = max(1, int(size*.5)); b = max(1, int(size*.2))
        for role, ids in (('members', m[:size]), ('nonmembers', n[:size])):
            for stage, values in zip(('fit', 'cal', 'eval'), (ids[:a], ids[a:a+b], ids[a+b:])):
                result[stage+'_'+role].extend(values.tolist())
    flat = sum(result.values(), [])
    if len(flat) != len(set(flat)):
        raise ValueError('Overlapping MIA sample identities')
    if min(map(len, result.values())) < 5:
        raise ValueError('Insufficient class-matched MIA samples; need >=5 per role per split')
    return result


class CalibratedAttack:
    def __init__(self, name, model, sign, threshold, report):
        # Persist the version on each object so old pickles cannot inherit it.
        self.protocol = PROTOCOL
        self.name, self.model, self.sign = name, model, sign
        self.threshold, self.report = float(threshold), report

    def decision_function(self, x):
        raw = x[:, self.model] if isinstance(self.model, int) else self.model.predict_proba(x)[:, 1]
        return self.sign * raw

    def predict(self, x):
        return (self.decision_function(x) >= self.threshold).astype(int)


def fit_attack(x, y, xc, yc, seed=42):
    from sklearn.ensemble import GradientBoostingClassifier
    candidates = [('gradient_boosting', GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=2,
        min_samples_leaf=5, random_state=seed))]
    report, fitted = [], []
    for name, model in candidates:
        if not isinstance(model, int):
            model.fit(x, y)
        scores = xc[:, model] if isinstance(model, int) else model.predict_proba(xc)[:, 1]
        auc = roc_auc_score(yc, scores)
        sign = 1 if auc >= .5 else -1
        scores = sign*scores
        fpr, tpr, thresholds = roc_curve(yc, scores, drop_intermediate=False)
        threshold = thresholds[np.argmax(tpr-fpr)]
        report.append(dict(name=name, calibration_auc=float(max(auc, 1-auc)),
            calibration_accuracy=float(accuracy_score(yc, scores >= threshold)), threshold=float(threshold), sign=sign))
        fitted.append((name, model, sign, threshold))
    return CalibratedAttack(*fitted[0], report)


def fit_candidates(x, y, xc, yc, seed=42):
    """Compatibility entry point; always fit the fixed gradient-boosting attack."""
    return fit_attack(x, y, xc, yc, seed)


def metrics(attack, x, y, seed=42):
    if getattr(attack, 'protocol', None) != PROTOCOL or attack.name != 'gradient_boosting':
        raise ValueError('Incompatible MIA cache: refit the fixed attack on the Original model')
    from sklearn.metrics import precision_score, recall_score, f1_score
    scores = attack.decision_function(x)
    predictions = attack.predict(x)
    rng = np.random.RandomState(seed)
    positives, negatives = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    boot = []
    for _ in range(300):
        ids = np.r_[rng.choice(positives, len(positives)), rng.choice(negatives, len(negatives))]
        boot.append(roc_auc_score(y[ids], scores[ids]))
    return dict(MIA_ROC_AUC=float(roc_auc_score(y, scores)), MIA_accuracy=float(accuracy_score(y, predictions)),
        MIA_precision=float(precision_score(y, predictions, zero_division=0)),
        MIA_recall=float(recall_score(y, predictions, zero_division=0)),
        MIA_f1=float(f1_score(y, predictions, zero_division=0)),
        MIA_AUC_CI_low=float(np.percentile(boot, 2.5)), MIA_AUC_CI_high=float(np.percentile(boot, 97.5)),
        MIA_threshold=attack.threshold, MIA_attack=attack.name, MIA_protocol=PROTOCOL,
        MIA_member_count=len(positives), MIA_nonmember_count=len(negatives))
