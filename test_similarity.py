import numpy as np
import pytest

from revise_numpy import cosine_similarity


def test_identical_vectors() -> None:
    vec = np.array([1.0, 2.0, 3.0])
    assert cosine_similarity(vec, vec) == pytest.approx(1.0)


def test_orthogonal_vectors() -> None:
    a = np.array([1.0, 0.0])
    b = np.array([0.0, 1.0])
    assert cosine_similarity(a, b) == pytest.approx(0.0)


def test_zero_vector_safe() -> None:
    a = np.array([1.0, 2.0, 3.0])
    zero = np.array([0.0, 0.0, 0.0])
    assert cosine_similarity(a, zero) == 0.0
