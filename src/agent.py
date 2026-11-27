import re

from src.retriever import HybridRetriever


class FinsightAgent:
    def __init__(self):
        self.retriever = HybridRetriever()

    @staticmethod
    def is_calculation(query: str) -> bool:
        return bool(re.search(r"\b(calculate|compute|percentage|ratio|growth|sum|average|median)\b", query, re.I))

    @staticmethod
    def calculate(expression: str) -> str:
        # Restrict evaluation to arithmetic and common percentage calculations.
        allowed = set("0123456789+-*/(). %")
        if any(character not in allowed for character in expression):
            raise ValueError("Only basic arithmetic is supported")
        safe_expression = expression.replace("%", "/100")
        return str(eval(safe_expression, {"__builtins__": {}}, {}))

    def answer(self, query: str) -> dict:
        if self.is_calculation(query):
            try:
                match = re.search(r"[-+*/().0-9 %]+$", query)
                result = self.calculate(match.group(0).strip()) if match else "Unable to isolate an expression"
                return {"answer": f"Calculated result: {result}", "citations": [], "route": "calculator"}
            except (SyntaxError, NameError, ZeroDivisionError, ValueError) as error:
                return {"answer": str(error), "citations": [], "route": "calculator"}

        documents = self.retriever.retrieve(query)
        context = "\n\n".join(doc["text"] for doc in documents)
        answer = context if context else "No relevant documents were found."
        return {
            "answer": answer,
            "citations": [
                {"source": doc["source"], "page": doc["page"], "text": doc["text"][:500]}
                for doc in documents
            ],
            "route": "rag",
        }
