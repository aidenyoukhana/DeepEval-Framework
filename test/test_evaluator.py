import pytest
from deepeval import assert_test
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

def test_evaluate_response():
    """Test that a relevant response passes evaluation"""
    query = "What is the capital of France?"
    response = "The capital of France is Paris."
    
    test_case = LLMTestCase(
        input=query,
        actual_output=response,
        expected_output="Paris"
    )
    
    metric = AnswerRelevancyMetric(threshold=0.7)
    assert_test(test_case, [metric])

def test_evaluate_irrelevant_response():
    """Test that an irrelevant response fails evaluation"""
    query = "What is the capital of France?"
    response = "I like pizza."
    
    test_case = LLMTestCase(
        input=query,
        actual_output=response,
        expected_output="Paris"
    )
    
    metric = AnswerRelevancyMetric(threshold=0.7)
    with pytest.raises(AssertionError):
        assert_test(test_case, [metric])