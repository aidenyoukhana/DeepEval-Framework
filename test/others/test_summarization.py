import pytest
from deepeval import assert_test
from deepeval.metrics import SummarizationMetric
from deepeval.test_case import LLMTestCase

def test_summarization_evaluator():
    test_case = LLMTestCase(
        input="This article discusses AI advancements in various fields, including machine learning and natural language processing.",
        actual_output="The article discusses AI advancements."
    )
    metric = SummarizationMetric(threshold=0.2)
    assert_test(test_case, [metric])