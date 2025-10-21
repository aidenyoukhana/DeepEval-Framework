import pytest
from deepeval import assert_test
from deepeval.metrics import RoleAdherenceMetric
from deepeval.test_case import ConversationalTestCase

def test_role_adherence_evaluator():
    turns = [
        {"content": "What is 2+2?", "role": "user"},
        {"content": "As a math teacher, the answer is 4.", "role": "assistant"}
    ]
    test_case = ConversationalTestCase(turns=turns, chatbot_role="math teacher")
    metric = RoleAdherenceMetric(threshold=0.7)
    assert_test(test_case, [metric])