from typing import Self

import numpy as np
from numpy.typing import NDArray

from dsm_project.algorithms.student._validation import check_features, check_targets, check_is_fitted

class LinearRegression: 
    def __init__(self, *, alpha=0.0, solver="normal", learning_rate=0.01, max_iterations=10000, tolerance=1e-8) -> None: 
        allowed = ["normal", "gradient_descent"]
        if alpha < 0: 
            raise ValueError("alpha must be greater than or equal to 0")

        if solver not in allowed: 
            raise ValueError("solver must be 'normal' or 'gradient_descent'")

        if learning_rate <= 0: 
            raise ValueError("learning_rate must greater than 0") 

        if max_iterations <= 0: 
            raise ValueError("max_iterations must be greater than 0")

        self.alpha = alpha
        self.solver = solver 
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def fit(self, X, y) -> Self: 
        features = check_features(X)
        targets = check_targets(y, features.shape[0], numeric=True)

        if self.solver == "normal": 
            coef, intercept = self._fit_normal(features, targets)
            history: list[float] = []
        else: 
            coef, intercept, history = self._fit_gradient_descent(features, targets)

        self.coef_ = coef
        self.intercept_ = intercept
        self.loss_history = np.asarray(history, dtype=float)
        self.n_features_in_ = features.shape[1]
        return self

    def predict(self, X) -> NDArray: 
        check_is_fitted(self, "coef_")
        features = check_features(X, self.n_features_in_)
        return features @ self.coef_ + self.intercept_

    def _fit_normal(self, features, targets) -> tuple[NDArray[np.float64], float]: 
        xbar = features.mean(axis = 0)
        ybar = targets.mean()
        centered_x = features - xbar
        centered_y = targets - ybar

        if self.alpha == 0: 
            coef, *_ = np.linalg.lstsq(centered_x, centered_y, rcond=None)
        else: 
            gram = centered_x.T @ centered_x + self.alpha * np.eye(features.shape[1])
            coef = np.linalg.solve(gram, centered_x.T @ centered_y)

        intercept = float(ybar - xbar @ coef)
        return coef, intercept

    def _fit_gradient_descent(self, features, targets) -> tuple[NDArray[np.float64], float, list[float]]: 
        n_samples, n_features = features.shape
        coef = np.zeros(n_features)
        intercept = 0.0
        history: list[float] = []

        for _ in range(self.max_iterations): 
            resid = features @ coef + intercept - targets
            loss = (resid @ resid + self.alpha * coef @ coef) / (2 * n_samples)
            history.append(float(loss))

            grad_coef = (features.T @ resid + self.alpha * coef) / n_samples
            grad_intercept = float(resid.mean())

            if np.sqrt(grad_coef @ grad_coef + grad_intercept**2) <= self.tolerance: 
                break

            coef -= self.learning_rate * grad_coef
            intercept -= self.learning_rate * grad_intercept

        return coef, intercept, history
