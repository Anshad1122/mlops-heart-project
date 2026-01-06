import pytest

def test_addition():
    assert 1 + 1 == 2

def test_model_exists():
    import os
    assert os.path.exists("models/random_forest.pkl")
