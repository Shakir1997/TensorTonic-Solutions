import numpy as np

def cosine_similarity(a: list, b: list) -> float:
    """
    Returns the cosine similarity as a Python float.
    """
    dpt_p = np.dot(a, b)
    return dpt_p / (np.linalg.norm(a) * np.linalg.norm(b)) if dpt_p else 0