import pytest
from deepeval import assert_test
from deepeval.metrics import KnowledgeRetentionMetric
from deepeval.test_case import ConversationalTestCase

def test_knowledge_retention_evaluator():
    turns = [
        {"content": "My name is John.", "role": "user"},
        {"content": "Hello John.", "role": "assistant"},
        {"content": "What is my name?", "role": "user"},
        {"content": "Your name is John.", "role": "assistant"}
    ]
    test_case = ConversationalTestCase(turns=turns)
    metric = KnowledgeRetentionMetric(threshold=0.7)
    assert_test(test_case, [metric])