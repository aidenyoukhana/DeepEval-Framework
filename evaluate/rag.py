from dotenv import load_dotenv
import os
from deepeval.metrics import (
    AnswerRelevancyMetric,
    FaithfulnessMetric,
    ContextualRecallMetric,
    ContextualPrecisionMetric,
    ContextualRelevancyMetric
)
from deepeval.test_case import LLMTestCase

# Load environment variables from .env file
load_dotenv()

class AnswerRelevancyEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = AnswerRelevancyMetric(threshold=threshold)

    def evaluate(self, query, response, retrieval_context=None):
        """
        Evaluates an LLM response using Answer Relevancy metric.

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
            retrieval_context=retrieval_context or []
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class FaithfulnessEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = FaithfulnessMetric(threshold=threshold)

    def evaluate(self, query, response, retrieval_context=None):
        """
        Evaluates an LLM response using Faithfulness metric.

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
            retrieval_context=retrieval_context or []
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ContextualRecallEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = ContextualRecallMetric(threshold=threshold)

    def evaluate(self, query, response, retrieval_context=None, expected_output=None):
        """
        Evaluates an LLM response using Contextual Recall metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            retrieval_context (list): List of retrieved context strings
            expected_output (str): The expected output

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            retrieval_context=retrieval_context or [],
            expected_output=expected_output
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ContextualPrecisionEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = ContextualPrecisionMetric(threshold=threshold)

    def evaluate(self, query, response, retrieval_context=None, expected_output=None):
        """
        Evaluates an LLM response using Contextual Precision metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            retrieval_context (list): List of retrieved context strings
            expected_output (str): The expected output

        Returns:
            dict: Evaluation results
        """
        test_case = LLMTestCase(
            input=query,
            actual_output=response,
            retrieval_context=retrieval_context or [],
            expected_output=expected_output
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ContextualRelevancyEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = ContextualRelevancyMetric(threshold=threshold)

    def evaluate(self, query, response, retrieval_context=None):
        """
        Evaluates an LLM response using Contextual Relevancy metric.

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
            retrieval_context=retrieval_context or []
        )

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

