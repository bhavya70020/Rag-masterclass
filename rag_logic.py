import os
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

def load_vectorstore(data_dir="data", index_path="faiss_index"):
    """Loads or initializes the FAISS vector database."""
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    if os.path.exists(index_path):
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        loader = PyPDFDirectoryLoader(data_dir)
        documents = loader.load()
        if not documents:
            raise ValueError(f"No PDFs found in the '{data_dir}' folder. Ingestion failed.")
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = text_splitter.split_documents(documents)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(index_path)
        return vectorstore

def get_rag_chain(vectorstore, llm):
    """Compiles the LCEL RAG chain that returns both answer and source documents."""
    retriever = vectorstore.as_retriever(
        search_type='mmr',
        search_kwargs={'k': 4, 'fetch_k': 10, 'lambda_mult': 0.5}
    )
    
    RAG_PROMPT = ChatPromptTemplate.from_messages([
        ("system", """You are a professional HR assistant for Zyro Dynamics. Use ONLY the provided context to answer the question.

Note:
- The user's question may refer to the company as "Acrux Dynamics", "Zyro Dynamics", or "the company". Treat them as the same company, and answer the question using the context of "Zyro Dynamics".
- If the information is not in the context, respond exactly with: "I can only answer HR-related questions from Zyro Dynamics policy documents." Do not answer out-of-scope queries.

Context:
{context}"""),
        ("user", "{question}")
    ])
    
    def format_docs(docs):
        return "\n\n".join(doc.page_content for doc in docs)
    
    retrieve_and_question = RunnableParallel(
        context=retriever,
        question=RunnablePassthrough()
    )
    
    prompt_inputs = {
        "context": lambda x: format_docs(x["context"]),
        "question": lambda x: x["question"]
    }
    
    generation = RAG_PROMPT | llm | StrOutputParser()
    
    rag_chain = retrieve_and_question | {
        "answer": prompt_inputs | generation,
        "source_documents": lambda x: x["context"]
    }
    
    return rag_chain

def get_guardrail_chain(llm):
    """Compiles the guardrail scope classification chain."""
    OOS_PROMPT = ChatPromptTemplate.from_messages([
        ("system", """You are a professional HR assistant. Determine if the user's question is related to the company's internal HR policies (such as employee handbook, leaves, work-from-home, performance reviews, salary credit dates, CTC ranges for grades, health insurance, PIP) or if it is out-of-scope.

Note:
- The user might refer to the company as "Acrux Dynamics", "Zyro Dynamics", or "the company". Treat all of these as in-scope company names.
- Questions about company financial performance (e.g. revenue, sales), external job applications/recruitment process, product features (e.g. AcruxCRM vs Salesforce), ESOPs/stock options, or comparison with external companies (e.g. Zoho, Freshworks) are strictly OUT_OF_SCOPE.

Respond with exactly 'IN_SCOPE' if the question is related to internal HR policies, or 'OUT_OF_SCOPE' if it is unrelated. Do not explain your reasoning or output any other words."""),
        ("user", "Question: {question}")
    ])
    return OOS_PROMPT | llm | StrOutputParser()
