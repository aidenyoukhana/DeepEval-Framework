import pytest
from deepeval import assert_test
from deepeval.metrics import TurnRelevancyMetric
from deepeval.test_case import ConversationalTestCase

def test_conversation_relevancy_evaluator():
    turns = [
        {"content": "How is the weather?", "role": "user"},
        {"content": "It's sunny today.", "role": "assistant"}
    ]
    test_case = ConversationalTestCase(turns=turns)
    metric = TurnRelevancyMetric(threshold=0.7)
    assert_test(test_case, [metric])