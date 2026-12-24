import numpy as np

def cross_entropy_loss(y_true: list[int], y_pred: list[list[float]]) -> float:
    """
    Returns the mean multiclass cross-entropy loss as a Python float.
    """
    # Write code here
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    # print(np.eye(2) [y_true_arr] * np.log(y_pred_arr))

    loss = np.mean(-np.sum((np.eye(len(y_pred[0])) [y_true_arr] * np.log(y_pred_arr)), axis=1))

    return loss