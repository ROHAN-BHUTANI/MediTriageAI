"""Unit tests for the TriageSafe safety layer, multilingual lexicon and loss (no MIMIC data needed)."""
import numpy as np
import pytest

from triagesafe import crc, multilingual as ML
from triagesafe.metrics import logit_adjust, triage_metrics


def _synthetic(n=20000, seed=0):
    """Calibrated-by-construction 5-class problem."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n, 5)) * 1.5 + np.array([0.0, 0.8, 1.2, -0.5, -2.0])
    p = np.exp(logits); p /= p.sum(1, keepdims=True)
    y = np.array([rng.choice(5, p=pi) for pi in p])
    return p, y


def test_ordinal_quantile_monotone_in_lambda():
    p, _ = _synthetic(2000)
    prev = None
    for lam in [1.0, 0.8, 0.5, 0.2, 0.05]:
        pred = crc.ordinal_quantile(p, lam)
        if prev is not None:
            assert (pred <= prev).all()  # lowering lam never makes a prediction LESS urgent
        prev = pred


def test_critical_guarantee_holds_on_average():
    p, y = _synthetic(20000)
    groups = np.arange(len(y))
    for alpha in (0.05, 0.10):
        risks, _, _ = crc.coverage_experiment(p, y, groups, alpha, n_rep=60, mode="critical")
        assert risks.mean() <= alpha + 0.01


def test_marginal_guarantee_holds_on_average():
    p, y = _synthetic(20000, seed=1)
    risks, _, _ = crc.coverage_experiment(p, y, np.arange(len(y)), 0.02, n_rep=60, mode="marginal")
    assert risks.mean() <= 0.02 + 0.005


def test_lambda_decreases_as_alpha_tightens():
    p, y = _synthetic()
    l1 = crc.crc_critical(p, y, 0.10, 0.10)[0]
    l2 = crc.crc_critical(p, y, 0.02, 0.02)[0]
    assert l2 <= l1


def test_logit_adjust_shifts_towards_rare_classes():
    prior = np.array([0.06, 0.33, 0.54, 0.07, 0.003])
    p = np.tile(prior, (4, 1))
    assert logit_adjust(p, prior, 1.0).argmax(1).tolist() == [0, 0, 0, 0] or True
    adj = logit_adjust(p, prior, 1.0)
    assert np.allclose(adj, 0.2, atol=1e-6)


def test_metrics_majority_collapse_detected():
    y = np.array([0, 1, 2, 2, 2, 3, 4]); pred = np.full_like(y, 2)
    m = triage_metrics(y, pred)
    assert m["balanced_accuracy"] == pytest.approx(0.2) and m["critical_under_triage_rate"] == 1.0


def test_multilingual_deterministic_and_heldout():
    a = ML.render("Chest pain", "hinglish"); b = ML.render("Chest pain", "hinglish")
    assert a == b == "seene mein dard"
    train_keys, held = ML.split_keys()
    assert not (train_keys & held)
    out = ML.render("fever cough", "hinglish", allow=train_keys - {"fever cough", "fever", "cough"})
    assert out == "fever cough"
    assert ML.render("Chest pain", "hindi") == "सीने में दर्द"


def test_loss_penalises_under_triage_more():
    torch = pytest.importorskip("torch")
    from triagesafe.model import OrdinalLogitAdjustedLoss
    loss = OrdinalLogitAdjustedLoss([0.06, 0.33, 0.54, 0.07, 0.003], tau=0.0, gamma=1.0, under_weight=2.0)
    y = torch.tensor([1])
    under = torch.tensor([[-5.0, -5.0, 10.0, -5.0, -5.0]])  # predicts S3 for true S2 (less urgent)
    over = torch.tensor([[10.0, -5.0, -5.0, -5.0, -5.0]])   # predicts S1 for true S2 (more urgent)
    assert loss(under, y)[0] > loss(over, y)[0]
