"""Core of the dataset preprocessing pipeline, shared by every step.

It imports only the standard library, PyYAML, numpy, pyarrow and matplotlib, so it runs inside
every step's environment; model libraries are imported inside their step.
"""
