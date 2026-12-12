"""Reusable package for the final machine-learning product.

Every from-scratch algorithm is importable from the top level, for example
``from dsm_project import LogisticRegression``.
"""

from dsm_project.algorithms.student.supervised_learning import (
    KNNClassifier,
    KNNRegressor,
    LinearRegression,
    LogisticRegression,
)

# from dsm_project.algorithms.student.unsupervised_learning import DBSCAN, PCA, KMeans
from dsm_project.config import ProjectConfig, load_config
from dsm_project.contracts import DatasetAdapter, ProjectDataset, TaskDefinition

__all__ = [
    # Supervised learning
    "KNNClassifier",
    "KNNRegressor",
    "LinearRegression",
    "LogisticRegression",
    # Unsupervised learning
    # "DBSCAN",
    # "KMeans",
    # "PCA",
    # Project configuration and data contracts
    "DatasetAdapter",
    "ProjectConfig",
    "ProjectDataset",
    "TaskDefinition",
    "load_config",
]

__version__ = "0.1.0"