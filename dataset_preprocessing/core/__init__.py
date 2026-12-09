"""Core of the dataset preprocessing pipeline (features/17_dataset_preprocessing).

Shared by every step. It imports only the standard library, PyYAML, numpy, pyarrow and matplotlib,
so it runs inside every step's environment; model libraries are imported inside their step.
"""
