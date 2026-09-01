import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    dot_p = np.dot(a, b)

    a_norm = float(np.linalg.norm(a))
    b_norm = float(np.linalg.norm(b))

    if a_norm == 0.0 or b_norm == 0.0:
        return 0.0

    return float(dot_p / (a_norm * b_norm))