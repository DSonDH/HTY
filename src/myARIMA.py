import numpy as np


def difference(data, order):
    """
    Differencing the data to make it stationary.
    """
    diff = np.diff(data, n=order)
    return diff


def inverse_difference(original_data, differenced_data, order):
    """
    Reverses differencing to return to original scale.
    """
    for i in range(order):
        differenced_data = np.r_[original_data[-(i + 1)], differenced_data].cumsum()
    return differenced_data


def fit_arima(data, p, d, q, max_iter=100, tol=1e-5):
    """
    Fit an ARIMA(p, d, q) model.
    Parameters:
    data (array-like): The time series data to fit the ARIMA model to.
    p (int): The number of lag observations included in the model (autoregressive part).
    d (int): The number of times that the raw observations are differenced (differencing part).
    q (int): The size of the moving average window (moving average part).
    max_iter (int, optional): The maximum number of iterations for the gradient descent algorithm. Default is 100.
    tol (float, optional): The tolerance for the convergence of the gradient descent algorithm. Default is 1e-5.

    Returns:
    tuple: A tuple containing the fitted AR parameters, MA parameters, and residuals.
    """
    differenced_data = difference(data, d) if d > 0 else data

    n = len(differenced_data)

    # Initialize AR and MA coefficients
    ar_params = np.random.randn(p)
    ma_params = np.random.randn(q)

    # Initialize residuals
    residuals = np.zeros_like(differenced_data)

    # Gradient descent for ARIMA fitting
    for iteration in range(max_iter):
        # Compute predictions
        predictions = np.zeros(n)
        for t in range(max(p, q), n):
            ar_part = (
                np.dot(ar_params, differenced_data[t - p : t][::-1]) if p > 0 else 0
            )
            ma_part = np.dot(ma_params, residuals[t - q : t][::-1]) if q > 0 else 0
            predictions[t] = ar_part + ma_part

        # Update residuals
        new_residuals = differenced_data - predictions

        # Compute gradients for AR parameters
        ar_grads = np.zeros(p)
        for i in range(p):
            ar_grads[i] = -2 * np.sum(
                new_residuals[max(p, q) :]
                * differenced_data[max(p, q) - i - 1 : -i - 1]
            )

        # Compute gradients for MA parameters
        ma_grads = np.zeros(q)
        for i in range(q):
            ma_grads[i] = -2 * np.sum(
                new_residuals[max(p, q) :] * residuals[max(p, q) - i - 1 : -i - 1]
            )

        # Update parameters
        ar_params -= tol * ar_grads
        ma_params -= tol * ma_grads

        # Check for convergence
        if np.linalg.norm(new_residuals - residuals) < tol:
            break

        residuals = new_residuals

    return ar_params, ma_params, residuals


# Example usage:
data = np.sin(np.linspace(0, 10, 100)) + np.random.normal(0, 0.1, 100)
p, d, q = 2, 1, 2
ar_params, ma_params, residuals = fit_arima(data, p, d, q)
print("AR coefficients:", ar_params)
print("MA coefficients:", ma_params)
