"""Supervised learning algorithms implemented from scratch.

Each module holds one algorithm. Classes are re-exported here so they can be
imported as ``from dsm_project.algorithms.student.supervised_learning import ...``
(or, more simply, ``from dsm_project import ...``).
"""

from dsm_project.algorithms.student.supervised_learning.decision_tree import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
)
from dsm_project.algorithms.student.supervised_learning.gradient_boosting import (
    GradientBoostingRegressor,
)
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
from dsm_project.algorithms.student.supervised_learning.mlp import (
    MLPClassifier,
    MLPRegressor,
)
from dsm_project.algorithms.student.supervised_learning.random_forest import (
    RandomForestClassifier,
    RandomForestRegressor,
)

__all__ = [
    "DecisionTreeClassifier",
    "DecisionTreeRegressor",
    "GradientBoostingRegressor",
    "KNNClassifier",
    "KNNRegressor",
    "LinearRegression",
    "LogisticRegression",
    "MLPClassifier",
    "MLPRegressor",
    "RandomForestClassifier",
    "RandomForestRegressor",
]
