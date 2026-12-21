import numpy as np

def matrix_transpose(A: list) -> np.ndarray:
    """
    Returns the transposed matrix as a NumPy array.
    """
    rows, cols = len(A), len(A[0])
    res_a = np.zeros((cols, rows))

    for i in range(rows):
        for j in range(cols):
            res_a[j][i] = A[i][j]

    return np.asarray(res_a)
            
