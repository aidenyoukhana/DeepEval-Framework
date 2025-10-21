from dotenv import load_dotenv
import os
from deepeval.metrics import TaskCompletionMetric, ToolCorrectnessMetric
from deepeval.test_case import LLMTestCase, ToolCall

# Load environment variables from .env file
load_dotenv()

class TaskCompletionEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = TaskCompletionMetric(threshold=threshold)

    def evaluate(self, query, response, expected_output=None, tools_called=None):
        """
        Evaluates an LLM response using Task Completion metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            expected_output (str): The expected output
            tools_called (list): List of tools called

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            expected_output=expected_output,
            tools_called=tools_called
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ToolCorrectnessEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = ToolCorrectnessMetric(threshold=threshold)

    def evaluate(self, query, response, expected_output=None, tools_called=None, expected_tools=None):
        """
        Evaluates an LLM response using Tool Correctness metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            expected_output (str): The expected output
            tools_called (list): List of tools called
            expected_tools (list): List of expected tools

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            expected_output=expected_output,
            tools_called=tools_called or [],
            expected_tools=expected_tools or []
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }