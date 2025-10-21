import pytest
from deepeval import assert_test
from deepeval.metrics import TaskCompletionMetric
from deepeval.test_case import LLMTestCase

def test_task_completion_evaluator():
    test_case = LLMTestCase(
        input="Book a flight to Paris.",
        actual_output="Flight booked successfully.",
        expected_output="Flight booked successfully.",
        tools_called=[]
    )
    metric = TaskCompletionMetric(threshold=0.7)
    assert_test(test_case, [metric])