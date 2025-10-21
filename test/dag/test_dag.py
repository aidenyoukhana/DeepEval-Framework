import pytest
from deepeval import assert_test
from deepeval.test_case import LLMTestCase
from deepeval.metrics import DAGMetric
from deepeval.metrics.dag import DeepAcyclicGraph

def test_dag_evaluator():
    test_case = LLMTestCase(
        input="What is the capital of France?",
        actual_output="The capital of France is Paris.",
        expected_output="Paris"
    )
    dag = DeepAcyclicGraph(root_nodes=["query"])
    metric = DAGMetric(name="test_dag", dag=dag, threshold=0.5)
    assert_test(test_case, [metric])