"""Reusable package for the final machine-learning product.

Every from-scratch algorithm is importable from the top level, for example
``from dsm_project import LogisticRegression``.
"""

from dsm_project.algorithms.student.supervised_learning import (
    DecisionTreeClassifier,
    DecisionTreeRegressor,
    GradientBoostingRegressor,
    KNNClassifier,
    KNNRegressor,
    LinearRegression,
    LogisticRegression,
    MLPClassifier,
    MLPRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.unsupervised_learning import DBSCAN, PCA, KMeans
from dsm_project.config import ProjectConfig, load_config
from dsm_project.contracts import DatasetAdapter, ProjectDataset, TaskDefinition

__all__ = [
    # Supervised learning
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
    # Unsupervised learning
    "PCA",
    "KMeans", 
    "DBSCAN", 
    # Project configuration and data contracts
    "DatasetAdapter",
    "ProjectConfig",
    "ProjectDataset",
    "TaskDefinition",
    "load_config",
]

__version__ = "0.1.0"