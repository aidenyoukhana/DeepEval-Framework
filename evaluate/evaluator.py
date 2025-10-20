from dotenv import load_dotenv
import os
from deepeval import evaluate
from deepeval.metrics import AnswerRelevancyMetric
from deepeval.test_case import LLMTestCase

# Load environment variables from .env file
load_dotenv()

def evaluate_response(query, response, expected_output):
    """
    Evaluates an LLM response using DeepEval metrics.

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

    metric = AnswerRelevancyMetric()
    metric.measure(test_case)

    return {
        "score": metric.score,
        "reason": metric.reason,
        "passed": metric.score >= 0.7  # Example threshold
    }