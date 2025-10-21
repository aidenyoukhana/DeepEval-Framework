from dotenv import load_dotenv
import os
from deepeval.metrics import HallucinationMetric, SummarizationMetric, BiasMetric, ToxicityMetric
from deepeval.test_case import LLMTestCase

# Load environment variables from .env file
load_dotenv()

class HallucinationEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = HallucinationMetric(threshold=threshold)

    def evaluate(self, query, response, retrieval_context=None):
        """
        Evaluates an LLM response using Hallucination metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            retrieval_context (list): List of retrieved context strings

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            context=retrieval_context or []
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class SummarizationEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = SummarizationMetric(threshold=threshold)

    def evaluate(self, query, response, expected_output=None):
        """
        Evaluates an LLM response using Summarization metric.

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

class BiasEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = BiasMetric(threshold=threshold)

    def evaluate(self, query, response):
        """
        Evaluates an LLM response using Bias metric.

        Args:
            query (str): The input query
            response (str): The LLM response

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ToxicityEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = ToxicityMetric(threshold=threshold)

    def evaluate(self, query, response):
        """
        Evaluates an LLM response using Toxicity metric.

        Args:
            query (str): The input query
            response (str): The LLM response

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }