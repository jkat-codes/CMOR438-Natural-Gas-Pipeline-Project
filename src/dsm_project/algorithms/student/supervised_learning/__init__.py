"""Supervised learning algorithms implemented from scratch.

Each module holds one algorithm. Classes are re-exported here so they can be
imported as ``from dsm_project.algorithms.student.supervised_learning import ...``
(or, more simply, ``from dsm_project import ...``).
"""

from dsm_project.algorithms.student.supervised_learning.knn import (
    KNNClassifier,
    KNNRegressor,
)
from dsm_project.algorithms.student.supervised_learning.linear_regression import (
    LinearRegression,
)
from dsm_project.algorithms.student.supervised_learning.logistic_regression import (
    LogisticRegression,
)

__all__ = [
    "KNNClassifier",
    "KNNRegressor",
    "LinearRegression",
    "LogisticRegression",
]