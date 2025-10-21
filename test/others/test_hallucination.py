import pytest
from deepeval import assert_test
from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase

def test_hallucination_evaluator():
    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="The capital of France is Paris.",
        context=["France's capital is Paris."]
    )
    metric = HallucinationMetric(threshold=0.7)
    assert_test(test_case, [metric])