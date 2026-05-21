"""Evaluation framework for the DataSpace Query Agent.

This package contains the benchmark methodology described in Chapter 8 of
the memoria. It is deliberately model-agnostic where possible and
parameterized by model otherwise, so that any future LLM can be evaluated
through ``python -m eval.runner --models <id> ...``.
"""
