import os
from groq import Groq
from memory_store import BrowserMemoryStore

MODEL = "llama-3.3-70b-versatile"

class ContextComposer:
    def __init__(self, groq_api_key: str = None):
        self.memory = BrowserMemoryStore()
        self.client = Groq(api_key=groq_api_key or os.environ.get("GROQ_API_KEY"))

    def get_response_without_context(self, current_title: str, user_query: str) -> str:
        """Generic response — no memory injected."""
        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": "You are a helpful browser assistant."},
                {"role": "user",   "content": f"I'm on: {current_title}\n\nQuestion: {user_query}"}
            ],
            max_tokens=300
        )
        return response.choices[0].message.content

    def get_response_with_context(
        self,
        current_url: str,
        current_title: str,
        current_content: str,
        user_query: str
    ):
        """
        Retrieve relevant memories, compose context,
        and return a personalised LLM response + the memories used.
        """
        search_query = f"{current_title} {current_content} {user_query}"
        relevant_memories = self.memory.retrieve_relevant(search_query, n_results=3)

        if not relevant_memories:
            return "No relevant memories found. Try seeding the memory store first.", []

        memory_lines = "\n".join(
            f"• [{m['relevance']}% match] {m['content']}" for m in relevant_memories
        )

        system_prompt = f"""You are a personalized browser assistant with memory of this user's work history.

WHAT YOU KNOW ABOUT THIS USER (most relevant memories):
{memory_lines}

Use this context to give a highly specific, personalised answer.
Reference their actual stack, preferences, and past issues where relevant."""

        user_message = (
            f"Current page: {current_title}\n"
            f"URL: {current_url}\n"
            f"Page snippet: {current_content}\n\n"
            f"My question: {user_query}"
        )

        response = self.client.chat.completions.create(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user",   "content": user_message}
            ],
            max_tokens=400
        )
        return response.choices[0].message.content, relevant_memories
