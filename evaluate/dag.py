from dotenv import load_dotenv
import os
from deepeval.metrics import DAGMetric
from deepeval.metrics.dag import DeepAcyclicGraph
from deepeval.test_case import LLMTestCase

# Load environment variables from .env file
load_dotenv()

class DAGEvaluator:
    def __init__(self, threshold=0.5, name="test_dag", dag=None):
        if dag is None:
            dag = DeepAcyclicGraph(root_nodes=["query"])
        self.metric = DAGMetric(name=name, dag=dag, threshold=threshold)

    def evaluate(self, query, response, expected_output):
        """
        Evaluates an LLM response using DAG metric.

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