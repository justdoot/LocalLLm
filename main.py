from  langchain_ollama.llms import OllamaLLM
from langchain_core.prompts  import ChatPromptTemplate
from vector import  retriever
model = OllamaLLM(model="tinyllama")

template = """
    Ask us a question darling
    {reviews}
    {question}
"""

prompt = ChatPromptTemplate.from_template(template)

chain = prompt | model

while True:
        print("\n\n--------------------------------")
        question   = input("Ask and you shall recieve: ")
        print("\n\n")
        if(question ==  "quit"):
            break
        reviews = retriever.invoke(question)
        result = chain.invoke({"reviews":reviews,"question":question})
        print(result)



