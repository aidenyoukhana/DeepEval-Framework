from dotenv import load_dotenv
import os
from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

# Load environment variables from .env file
load_dotenv()

class GEvalEvaluator:
    def __init__(self, name="Correctness", criteria="Determine if the 'actual output' is correct based on the 'expected output'.", threshold=0.5):
        self.metric = GEval(
            name=name,
            criteria=criteria,
            evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.EXPECTED_OUTPUT],
            threshold=threshold
        )

    def evaluate(self, query, response, expected_output):
        """
        Evaluates an LLM response using G-Eval metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            expected_output (str): The expected output

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            expected_output=expected_output
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }