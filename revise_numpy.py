import numpy as np

# 1. Creating 2-D array
scores = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
print(scores.shape)
print(scores.ndim)
print(scores.dtype)

# 2. Vectorized math & Axis
scaled = scores * 2 + 5
print(scaled.shape)
m = np.mean(scores, axis=1, keepdims=True)

# 3. Boolean mask
gt_five = scores[scores > 5]
print(gt_five)


# 4. Cosine Similarity Function
def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-8) -> float:
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b) / max(denom, eps)


vec_a = np.array([1.0, 2.0, 3.0])
vec_b = np.array([4.0, 5.0, 6.0])
zero_vec = np.array([0.0, 0.0, 0.0])

if __name__ == "__main__":
    vec_a = np.array([1.0, 2.0, 3.0])
    vec_b = np.array([4.0, 5.0, 6.0])
    zero_vec = np.array([0.0, 0.0, 0.0])

    print("cosine (vec_a, vec_b):", cosine_similarity(vec_a, vec_b))
    print("cosine (vec_a, zero_vec):", cosine_similarity(vec_a, zero_vec))


def batch_cosine_similarity(
    query: np.ndarray, docs: np.ndarray, eps: float = 1e-8
) -> np.ndarray:
    dots = docs @ query
    query_norm = float(np.linalg.norm(query))
    doc_norms = np.linalg.norm(docs, axis=1)
    denom = np.maximum(doc_norms * query_norm, eps)
    return dots / denom
