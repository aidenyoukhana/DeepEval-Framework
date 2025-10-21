from dotenv import load_dotenv
import os
from deepeval.metrics import KnowledgeRetentionMetric, ConversationCompletenessMetric, TurnRelevancyMetric, RoleAdherenceMetric
from deepeval.test_case import LLMTestCase, ConversationalTestCase

# Load environment variables from .env file
load_dotenv()

class KnowledgeRetentionEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = KnowledgeRetentionMetric(threshold=threshold)

    def evaluate(self, query, response, conversation_history=None):
        """
        Evaluates an LLM response using Knowledge Retention metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            conversation_history (list): List of previous messages in format "Role: message"

        Returns:
            dict: Evaluation results
        """
        turns = []
        if conversation_history:
            for msg in conversation_history:
                if ": " in msg:
                    role, content = msg.split(": ", 1)
                    role = role.lower()
                    if role == 'ai':
                        role = 'assistant'
                    turns.append({"content": content, "role": role})
        turns.append({"content": response, "role": "assistant"})

        test_case = ConversationalTestCase(turns=turns)

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ConversationCompletenessEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = ConversationCompletenessMetric(threshold=threshold)

    def evaluate(self, query, response, conversation_history=None):
        """
        Evaluates an LLM response using Conversation Completeness metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            conversation_history (list): List of previous messages in format "Role: message"

        Returns:
            dict: Evaluation results
        """
        turns = []
        if conversation_history:
            for msg in conversation_history:
                if ": " in msg:
                    role, content = msg.split(": ", 1)
                    turns.append({"content": content, "role": role.lower()})
        turns.append({"content": response, "role": "assistant"})

        test_case = ConversationalTestCase(turns=turns)

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class ConversationRelevancyEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = TurnRelevancyMetric(threshold=threshold)

    def evaluate(self, query, response, conversation_history=None):
        """
        Evaluates an LLM response using Conversation Relevancy metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            conversation_history (list): List of previous messages in format "Role: message"

        Returns:
            dict: Evaluation results
        """
        turns = []
        if conversation_history:
            for msg in conversation_history:
                if ": " in msg:
                    role, content = msg.split(": ", 1)
                    turns.append({"content": content, "role": role.lower()})
        turns.append({"content": response, "role": "assistant"})

        test_case = ConversationalTestCase(turns=turns)

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }

class RoleAdherenceEvaluator:
    def __init__(self, threshold=0.7):
        self.metric = RoleAdherenceMetric(threshold=threshold)

    def evaluate(self, query, response, role=None):
        """
        Evaluates an LLM response using Role Adherence metric.

        Args:
            query (str): The input query
            response (str): The LLM response
            role (str): The role to adhere to

        Returns:
            dict: Evaluation results
        """
        turns = [{"content": query, "role": "user"}, {"content": response, "role": "assistant"}]

        test_case = ConversationalTestCase(turns=turns, chatbot_role=role)

        self.metric.measure(test_case)

        return {
            "score": self.metric.score,
            "reason": self.metric.reason,
            "passed": self.metric.score >= self.metric.threshold
        }