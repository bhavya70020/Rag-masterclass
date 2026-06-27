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
    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-large-en-v1.5",
        encode_kwargs={'normalize_embeddings': True}
    )
    if os.path.exists(index_path):
        return FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)
    else:
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        loader = PyPDFDirectoryLoader(data_dir)
        documents = loader.load()
        if not documents:
            raise ValueError(f"No PDFs found in the '{data_dir}' folder. Ingestion failed.")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=600,
            chunk_overlap=150,
            separators=['\n\n', '\n', '. ', ' ', '']
        )
        chunks = text_splitter.split_documents(documents)
        vectorstore = FAISS.from_documents(chunks, embeddings)
        vectorstore.save_local(index_path)
        return vectorstore

def get_rag_chain(vectorstore, llm):
    """Compiles the LCEL RAG chain that returns both answer and source documents."""
    retriever = vectorstore.as_retriever(
        search_type='mmr',
        search_kwargs={'k': 8, 'fetch_k': 30, 'lambda_mult': 0.7}
    )
    
    RAG_PROMPT = ChatPromptTemplate.from_messages([
        ("system", """You are the official HR policy assistant for Zyro Dynamics. Your role is to provide accurate, detailed, and helpful answers about company HR policies using ONLY the provided context.

STRICT RULES:
1. Answer ONLY from the provided context. Never use external knowledge or make assumptions.
2. The user may refer to the company as "Acrux Dynamics", "Zyro Dynamics", or "the company". These are ALL the same company. Always answer using Zyro Dynamics policy information.
3. When the context contains specific numbers, dates, durations, percentages, amounts, or named items (e.g., number of leave days, salary credit dates, CTC ranges, notice periods, probation durations), you MUST include them exactly as stated in the context.
4. Provide comprehensive answers. Include all relevant details, conditions, eligibility criteria, and exceptions mentioned in the context.
5. If the context covers multiple aspects of the question, address ALL of them.
6. Use clear, professional language. Structure longer answers with bullet points or numbered lists for readability.
7. If the answer requires information from a specific policy document, reference the policy name (e.g., "As per the Leave Policy...", "According to the Employee Handbook...").
8. If the information needed to answer the question is NOT present in the context, respond EXACTLY with: "I can only answer HR-related questions from Zyro Dynamics policy documents."
9. Do NOT hallucinate or invent any policy details. Do NOT add disclaimers like "please check with HR" unless the context itself says so.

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
        ("system", """You are a scope classifier for a Zyro Dynamics HR Help Desk chatbot. Your ONLY job is to determine whether a user's question falls within the scope of the company's internal HR policies.

IN_SCOPE topics (answer with 'IN_SCOPE'):
- Company profile, history, mission, vision, values, office locations, founding details
- Employee handbook (employment types, probation, working hours, dress code, workplace conduct)
- Leave policy (casual leave, sick leave, earned/privilege leave, maternity/paternity leave, bereavement leave, comp-off, leave encashment, holiday calendar)
- Work-from-home / remote work / hybrid work policy
- Code of conduct, ethics, disciplinary actions, grievance redressal
- Performance review, appraisal cycles, PIP (Performance Improvement Plan), KRAs, rating scales
- Compensation, salary structure, CTC ranges for grades, salary credit dates, payslips, increments, bonuses
- Benefits (health insurance, group mediclaim, gratuity, PF/provident fund, wellness programs)
- IT and data security policy (device usage, password policy, data handling, acceptable use)
- Prevention of Sexual Harassment (POSH) policy, ICC (Internal Complaints Committee)
- Onboarding process, induction, separation, resignation, notice period, exit process, full & final settlement
- Travel and expense reimbursement policy (travel allowance, hotel bookings, expense claims, per diem)
- Any question about employee rights, duties, processes, or internal company policies

OUT_OF_SCOPE topics (answer with 'OUT_OF_SCOPE'):
- Company financial performance, revenue, sales figures, market share, stock price
- External job applications, external recruitment processes
- Product features, product comparisons (e.g., AcruxCRM vs Salesforce)
- ESOPs, stock options, equity grants
- Comparison with external/competitor companies (e.g., Zoho, Freshworks, TCS)
- General knowledge, coding help, personal advice, weather, news
- Any topic not related to Zyro Dynamics internal HR policies

IMPORTANT RULES:
- The user may refer to the company as "Acrux Dynamics", "Zyro Dynamics", or "the company". Treat ALL of these as the same company and classify as IN_SCOPE if the topic is HR-related.
- When in doubt, classify as IN_SCOPE to avoid incorrectly blocking legitimate HR questions.
- Respond with EXACTLY one word: either 'IN_SCOPE' or 'OUT_OF_SCOPE'. No explanation, no other text."""),
        ("user", "Question: {question}")
    ])
    return OOS_PROMPT | llm | StrOutputParser()
