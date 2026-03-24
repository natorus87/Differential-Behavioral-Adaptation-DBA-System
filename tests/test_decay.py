"""
Tests for DecayEngine – Beta-Binomial math and hot_score formula.
"""

import math
import pytest
from datetime import datetime, timezone, timedelta

from dba.rule_store import _compute_confidence, _compute_hot_score, _derive_tier


class TestBetaBinomial:
    def test_laplace_prior_no_evidence(self):
        """With zero evidence, confidence = alpha / (alpha + beta) = 0.5."""
        conf = _compute_confidence(0, 0, alpha=1.0, beta=1.0)
        assert conf == pytest.approx(0.5)

    def test_positive_evidence_increases_confidence(self):
        c0 = _compute_confidence(0, 0, 1.0, 1.0)
        c1 = _compute_confidence(5, 0, 1.0, 1.0)
        assert c1 > c0

    def test_negative_evidence_decreases_confidence(self):
        c0 = _compute_confidence(5, 0, 1.0, 1.0)
        c1 = _compute_confidence(5, 5, 1.0, 1.0)
        assert c1 < c0

    def test_confidence_bounded_zero_one(self):
        for pos, neg in [(0, 0), (100, 0), (0, 100), (50, 50), (100, 1)]:
            c = _compute_confidence(pos, neg, 1.0, 1.0)
            assert 0.0 < c < 1.0

    def test_symmetric_pos_neg_returns_half(self):
        c = _compute_confidence(10, 10, 1.0, 1.0)
        assert c == pytest.approx(0.5)

    def test_custom_priors(self):
        """Stronger prior (alpha=5, beta=1) biases toward positive."""
        c = _compute_confidence(0, 0, alpha=5.0, beta=1.0)
        assert c == pytest.approx(5 / 6)


class TestHotScore:
    def _recent(self):
        return datetime.now(timezone.utc)

    def _old(self, days=30):
        return datetime.now(timezone.utc) - timedelta(days=days)

    def test_zero_access_gives_zero_hot_score(self):
        hs = _compute_hot_score(0.8, self._recent(), 0, 7.0)
        assert hs == pytest.approx(0.0)

    def test_higher_confidence_gives_higher_hot_score(self):
        hs_high = _compute_hot_score(0.9, self._recent(), 5, 7.0)
        hs_low = _compute_hot_score(0.1, self._recent(), 5, 7.0)
        assert hs_high > hs_low

    def test_older_access_decreases_hot_score(self):
        hs_new = _compute_hot_score(0.8, self._recent(), 10, 7.0)
        hs_old = _compute_hot_score(0.8, self._old(60), 10, 7.0)
        assert hs_new > hs_old

    def test_log1p_access_factor(self):
        """Doubling access count should increase score but not linearly."""
        hs1 = _compute_hot_score(0.8, self._recent(), 1, 7.0)
        hs10 = _compute_hot_score(0.8, self._recent(), 10, 7.0)
        hs100 = _compute_hot_score(0.8, self._recent(), 100, 7.0)
        assert hs10 > hs1
        assert hs100 > hs10
        # Sublinear growth
        assert (hs100 - hs10) < (hs10 - hs1) * 10

    def test_recency_decay_halflife(self):
        """At exactly halflife_days, recency_factor ≈ e^(-1) ≈ 0.368."""
        halflife = 7.0
        old_date = datetime.now(timezone.utc) - timedelta(days=halflife)
        hs = _compute_hot_score(1.0, old_date, 1, halflife)
        expected = math.exp(-1.0) * math.log1p(1)
        assert hs == pytest.approx(expected, rel=1e-3)


class TestTierDerivation:
    def test_hot_tier(self):
        assert _derive_tier(0.7, 0.6, 0.3) == "hot"

    def test_warm_tier(self):
        assert _derive_tier(0.5, 0.6, 0.3) == "warm"

    def test_cold_tier(self):
        assert _derive_tier(0.1, 0.6, 0.3) == "cold"

    def test_boundary_hot(self):
        # Exactly at hot_threshold is still "warm" (strictly greater than)
        assert _derive_tier(0.6, 0.6, 0.3) == "warm"

    def test_boundary_cold(self):
        assert _derive_tier(0.3, 0.6, 0.3) == "cold"
