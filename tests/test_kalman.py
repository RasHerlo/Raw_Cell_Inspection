import numpy as np
import pytest

from raw_cell_inspection.analysis import Cancelled
from raw_cell_inspection.kalman import kalman_stack, write_kalman_stack
from raw_cell_inspection.stack_io import load_stack


def test_kalman_matches_imagej_update():
    stack = np.zeros((3, 1, 2), dtype=np.float64)
    stack[:, 0, 0] = [100, 200, 100]
    stack[:, 0, 1] = 40
    out = kalman_stack(stack, 0.05, 0.8)
    assert out[0, 0, 0] == 100
    assert out[1, 0, 0] == pytest.approx(170)
    expected = 0.8 * 170 + 0.2 * 100 + (1 / 3) * (100 - 170)
    assert out[2, 0, 0] == pytest.approx(expected)
    np.testing.assert_array_equal(out[:, 0, 1], 40)


def test_kalman_uint16_keeps_the_first_frame_and_truncates(tmp_path):
    stack = np.zeros((3, 2, 2), dtype=np.uint16)
    stack[:, 0, 0] = [100, 200, 100]
    out = kalman_stack(stack, 0.05, 0.8)
    assert out.dtype == np.uint16
    assert out[0, 0, 0] == 100
    assert out[1, 0, 0] == 170
    assert out[2, 0, 0] == 132
    assert out[2, 1, 1] == 0
    path = tmp_path / "filtered.tif"
    write_kalman_stack(stack, path, 0.05, 0.8)
    loaded = np.asarray(load_stack(path))
    np.testing.assert_array_equal(loaded, out)


def test_constant_stack_is_unchanged():
    stack = np.full((4, 3, 3), 40, dtype=np.uint16)
    np.testing.assert_array_equal(kalman_stack(stack), stack)


def test_zero_acquisition_noise_stays_finite():
    stack = np.arange(12, dtype=np.float32).reshape(3, 2, 2) + 10
    out = kalman_stack(stack, 0.0, 0.8)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()


def test_cancel_leaves_no_file(tmp_path):
    stack = np.zeros((4, 3, 3), dtype=np.uint16)
    dest = tmp_path / "filtered.tif"
    with pytest.raises(Cancelled):
        write_kalman_stack(stack, dest, progress=lambda _fraction: False)
    assert not dest.exists()
    assert not list(tmp_path.iterdir())
