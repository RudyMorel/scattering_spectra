import numpy as np
import pytest

from scatspectra.utils.option_pricing import Softmax, compute_smile

T = 25
N_CLOSE = N_FAR = 4000


@pytest.fixture(scope="module")
def paths():
    """ Half "close" paths with 30% vol, half "far" paths with 10% vol. """
    rng = np.random.default_rng(0)
    vol = np.repeat([0.3, 0.1], [N_CLOSE, N_FAR])[:, None]
    distances = np.repeat([0.2, 0.5], [N_CLOSE, N_FAR])
    dlnx = vol / np.sqrt(252) * rng.standard_normal((N_CLOSE + N_FAR, T))
    lnx = np.concatenate([np.zeros((len(dlnx), 1)), np.cumsum(dlnx, axis=-1)], axis=-1)
    return 100.0 * np.exp(lnx), distances


def atm_vol(x, ave=None):
    smile = compute_smile(x, Ts=np.array([T]), Ms=np.array([-1., 0., 1.]), ave=ave)
    return smile.vol[0][1]


def test_uniform_smile(paths):
    x, _ = paths
    assert atm_vol(x) == pytest.approx(0.1994, abs=1e-4)


def test_softmax_weights_change_smile(paths):
    x, distances = paths
    vol = atm_vol(x, ave=Softmax(distances, eta=0.1))
    assert vol == pytest.approx(0.3002, abs=1e-4)


def test_close_paths_only(paths):
    x, _ = paths
    assert atm_vol(x[:N_CLOSE]) == pytest.approx(0.3003, abs=1e-4)


def test_detrend_uses_weights(paths):
    """ Opposite drifts on close and far paths should not affect the weighted smile. """
    x, distances = paths
    drift = np.repeat([2.0, -2.0], [N_CLOSE, N_FAR])[:, None]
    x = x * np.exp(drift * np.arange(T + 1) / 252)
    vol = atm_vol(x, ave=Softmax(distances, eta=0.1))
    assert vol == pytest.approx(0.3002, abs=1e-4)
