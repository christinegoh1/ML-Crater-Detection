"""Unit tests for the geometry package.  Run:  python -m pytest geometry/geometry_tests.py -q
(or: python -m geometry.geometry_tests)
"""
from __future__ import annotations

import numpy as np

from .border_refinement import clipped_sides, fit_crater
from .centroid_baselines import bbox_center, circle_fit_all, mask_centroid
from .synthetic_craters import make_clipped_crater
from .uncertainty import bootstrap_spread, reliability_features


def _err(c, t):
    return float(np.hypot(c[0] - t[0], c[1] - t[1]))


def test_complete_crater_is_exact():
    rng = np.random.default_rng(0)
    for _ in range(20):
        s = make_clipped_crater(rng, 1.0)
        f = fit_crater(s.mask)
        assert f.accepted and not f.clipped_sides
        assert _err(f.center, s.true_center) < 1.0
        assert abs(f.r - s.true_radius) < 1.5


def test_clipping_detected_per_side():
    rng = np.random.default_rng(1)
    for side in ("left", "right", "top", "bottom"):
        s = make_clipped_crater(rng, 0.5, side=side)
        assert side in clipped_sides(s.mask)


def test_visible_fraction_matches_target():
    rng = np.random.default_rng(2)
    for fr in (0.9, 0.75, 0.5, 0.25):
        s = make_clipped_crater(rng, fr)
        assert abs(s.visible_fraction - fr) < 0.03


def test_border_aware_beats_baselines_when_half_clipped():
    rng = np.random.default_rng(3)
    ours, centroid, circ = [], [], []
    for _ in range(40):
        s = make_clipped_crater(rng, 0.5)
        ours.append(_err(fit_crater(s.mask, loss="linear").center, s.true_center))
        centroid.append(_err(mask_centroid(s.mask), s.true_center))
        circ.append(_err(circle_fit_all(s.mask)[:2], s.true_center))
    assert np.median(ours) < 1.5                       # near-exact on clean masks
    assert np.median(ours) < 0.3 * np.median(centroid)
    assert np.median(ours) < 0.5 * np.median(circ)


def test_center_can_lie_outside_frame():
    rng = np.random.default_rng(4)
    s = make_clipped_crater(rng, 0.25, side="left")
    f = fit_crater(s.mask)
    x, y = s.true_center
    assert x < 0 or x >= s.mask.shape[1] or y < 0 or y >= s.mask.shape[0]
    assert f.accepted and _err(f.center, s.true_center) < 4.0


def test_tiny_sliver_is_rejected():
    m = np.zeros((128, 128), np.uint8)
    m[40:44, 0:3] = 255                                 # a few pixels in the corner of the frame
    f = fit_crater(m)
    assert f is not None and not f.accepted


def test_empty_mask_returns_none():
    assert fit_crater(np.zeros((64, 64), np.uint8)) is None
    assert bbox_center(np.zeros((8, 8))) is None


def test_robust_loss_not_worse_with_noisy_rim():
    rng = np.random.default_rng(5)
    lin, rob = [], []
    for _ in range(40):
        s = make_clipped_crater(rng, 0.5, noise=1.5)
        lin.append(_err(fit_crater(s.mask, loss="linear").center, s.true_center))
        rob.append(_err(fit_crater(s.mask, loss="soft_l1").center, s.true_center))
    assert np.median(rob) <= 1.2 * np.median(lin)


def test_spread_increases_with_rim_noise():
    rng = np.random.default_rng(6)
    clean = [bootstrap_spread(fit_crater(make_clipped_crater(rng, 0.5, noise=0).mask)) for _ in range(10)]
    noisy = [bootstrap_spread(fit_crater(make_clipped_crater(rng, 0.5, noise=2.0).mask)) for _ in range(10)]
    assert np.median(noisy) > np.median(clean)


def test_reliability_features_keys():
    rng = np.random.default_rng(7)
    feats = reliability_features(make_clipped_crater(rng, 0.5).mask, n_boot=10)
    for k in ("cx", "cy", "r", "spread_over_r", "coverage_deg", "geom_ok", "clipped"):
        assert k in feats


if __name__ == "__main__":
    import sys
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in fns:
        fn()
        print("PASS", fn.__name__)
    print(f"{len(fns)} tests passed")
    sys.exit(0)
