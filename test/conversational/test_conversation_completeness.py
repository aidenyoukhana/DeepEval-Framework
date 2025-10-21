import pytest
from deepeval import assert_test
from deepeval.metrics import ConversationCompletenessMetric
from deepeval.test_case import ConversationalTestCase

def test_conversation_completeness_evaluator():
    turns = [
        {"content": "Tell me a story.", "role": "user"},
        {"content": "Once upon a time, there was a dragon. The end.", "role": "assistant"}
    ]
    test_case = ConversationalTestCase(turns=turns)
    metric = ConversationCompletenessMetric(threshold=0.7)
    assert_test(test_case, [metric])