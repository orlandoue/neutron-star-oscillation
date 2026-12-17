import numpy as np
import pytest
from via1.eos.kinetic_response import disk, peaks, read, sector


def test_equal_times():
    args = (6., np.ones(2), np.ones(2), np.eye(2))
    expected = np.sqrt(24.)
    np.testing.assert_allclose(disk(*args, 0.), [5., 1., expected])
    np.testing.assert_allclose(peaks(*args, np.eye(2)), [1., 1/expected])


def test_odd_term():
    args = (4., np.array([1., 0.]), np.ones(2), np.eye(2))
    def peak(k):
        return peaks(*args, np.array([[1., -k], [k, 2.]]))[0]
    h = 1e-5
    assert (peak(h)-peak(-h))/(2*h) == pytest.approx(.1, rel=1e-6)


def test_disk_and_stationary_points():
    rng = np.random.default_rng(314)
    w = np.geomspace(1e-6, 1e6, 8001)
    for _ in range(15):
        def matrix():
            X = rng.normal(size=(2, 2))
            S = X.T @ X + np.eye(2)
            k = rng.uniform(-.2, .2)*np.sqrt(np.linalg.det(S))
            return S + np.array([[0., k], [-k, 0.]])
        G, K = matrix(), matrix()
        a, b = rng.normal(size=(2, 2))
        args = (20., a, b, G)
        center, radius, q = disk(*args, sector(K))
        M = 20. - a @ np.linalg.inv(G + 1j*w[:, None, None]*np.linalg.inv(K)) @ b
        assert np.max(abs(M-center)) <= radius + 1e-12
        peak, loss = peaks(*args, K)
        assert loss <= 1/q + 1e-12
        np.testing.assert_allclose([peak, loss], [max(0., M.imag.max()), max(0., (M.imag/M.real).max())],
                                   rtol=2e-5, atol=1e-8)


def test_stored_results():
    grid = read("eos_kinetic_disk.csv")
    sample = read("eos_kinetic_response.csv")
    assert len(grid) == 108 and len(sample) == 8
    assert min(float(r["Q_disk"]) for r in grid) > 11.
    assert all(float(r["sector_K"]) < .005 and float(r["peak_over_half"]) < 1
               and abs(float(r["change"])) < 1e-4 for r in sample)


def test_two_positive_relaxation_times_and_refinement():
    def indexed(name):
        return {(r["model"], r["n_n0"], r["T"]): r for r in read(name)}
    main = indexed("eos_kinetic_peaks.csv")
    refined = indexed("eos_kinetic_refined_peaks.csv")
    disk_grid = indexed("eos_kinetic_disk.csv")
    assert len(main) == 108 and len(refined) == 6
    assert sum(float(r["sector_K"]) > .02 for r in main.values()) == 5
    assert min(float(r["Q_disk"]) for r in disk_grid.values()) >= 12.5
    for grid in (main, refined):
        for k,r in grid.items():
            t, b = float(r["trace"]), float(r["slope"])
            assert float(r["sector_K"]) < .03
            assert t > 2 and b*(t-b)-1 > .0104
            hi = (t+np.sqrt(t*t-4))/2
            lo = 1/hi
            weight = (b-lo)/(hi-lo)
            assert 0 < weight < 1
            z = 1j*np.geomspace(1e-4, 1e4, 101)
            np.testing.assert_allclose((1+b*z)/(1+t*z+z*z),
                weight/(1+lo*z)+(1-weight)/(1+hi*z), atol=1e-13)
            assert float(r["peak_over_half"]) < .996
            assert float(r["Q_direct"]) >= max(15.5,float(disk_grid[k]["Q_disk"]))
            for col in ("Q_direct", "peak_over_half"):
                assert abs(float(r[col])/float(main[k][col])-1) < .0016
