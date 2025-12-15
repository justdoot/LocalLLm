from langchain_core.prompts  import ChatPromptTemplate
from langchain_ollama.llms import OllamaLLM

rewrite_model = OllamaLLM(model="tinyllama")

rewrite_prompt = ChatPromptTemplate.from_template(
    """
Rewrite the user question to be optimal for semantic search
over restaurant reviews.

Focus on:
- food quality
- service
- ambiance
- value
- overall sentiment

Return ONLY the rewritten query.

User question:
{question}

Rewritten query:
""")

rewrite_chain = rewrite_prompt |  rewrite_model

