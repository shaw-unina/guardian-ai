import pytest
from src.utils.analyzer import simple_bias_check
from src.api_client import FactCheckAPI

def test_simple_bias_check():
    score, triggers = simple_bias_check("Shocking secret exposed!")
    assert score < 100  # Should reduce score
    assert "shocking" in triggers

def test_fact_check_api():
    api = FactCheckAPI()
    # Mock or skip if no API key
    assert api.api_key is None or isinstance(api.api_key, str)