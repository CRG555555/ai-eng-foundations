import numpy as np
import pytest

from revise_numpy import batch_cosine_similarity, cosine_similarity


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


# for the batch_cosine_similarity
def test_batch_zero_doc_row() -> None:
    query = np.array([10.0, 11.0, 12.0])
    docs = np.zeros(shape=(1, 3), dtype=float)
    scores = batch_cosine_similarity(query, docs)
    assert scores.shape == (1,)
    assert scores == pytest.approx([0.0])


def test_batch_identical_row() -> None:
    query = np.array([1.0, 2.0, 3.0])
    docs = np.array(
        [
            [1.0, 2.0, 3.0],  # identical to query -> 1.0
            [1.0, 0.0, 0.0],
        ]
    )
    scores = batch_cosine_similarity(query, docs)
    expected_second = float(
        (query @ docs[1]) / (np.linalg.norm(query) * np.linalg.norm(docs[1]))
    )
    assert scores.shape == (2,)
    assert scores == pytest.approx([1.0, expected_second])
