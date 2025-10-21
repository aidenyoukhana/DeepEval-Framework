import pytest
from deepeval import assert_test
from deepeval.metrics import ContextualPrecisionMetric
from deepeval.test_case import LLMTestCase

def test_contextual_precision_evaluator():
    test_case = LLMTestCase(
        input="What if these shoes don't fit?",
        actual_output="We offer a 30-day full refund at no extra costs.",
        retrieval_context=["All customers are eligible for a 30 day full refund at no extra costs."],
        expected_output="We offer a 30-day full refund at no extra costs."
    )
    metric = ContextualPrecisionMetric(threshold=0.7)
    assert_test(test_case, [metric])