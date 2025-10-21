import pytest
from deepeval import assert_test
from deepeval.metrics import ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

def test_tool_correctness_evaluator():
    test_case = LLMTestCase(
        input="Calculate 2+2.",
        actual_output="The answer is 4.",
        expected_output="4",
        tools_called=[ToolCall(name="calculator")],
        expected_tools=[ToolCall(name="calculator")]
    )
    metric = ToolCorrectnessMetric(threshold=0.7)
    assert_test(test_case, [metric])