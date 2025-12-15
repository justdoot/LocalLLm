from  langchain_ollama.llms import OllamaLLM
from langchain_core.prompts  import ChatPromptTemplate
from vector import  retriever
from rewrite import rewrite_chain
model = OllamaLLM(model="tinyllama")

template = """
You are an assistant answering questions about restaurants.

Use ONLY the information in the reviews below.
If the reviews do not contain enough information,
say "I don't have enough information."

For every claim, cite the review number in brackets.

REVIEWS:
{reviews}

QUESTION:
{question}

ANSWER:
"""


prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
        print("\n\n--------------------------------")
        question   = input("Ask and you shall recieve: ")
        print("\n\n")
        if(question ==  "quit"):
            break
        rewritten_query = rewrite_chain.invoke({"question":question})
        print("\n\n"+rewritten_query+"\n\n")
        reviews = retriever.invoke(rewritten_query)
        result = chain.invoke({"reviews":reviews,"question":question})
        print(result)



