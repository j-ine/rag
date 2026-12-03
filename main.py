import streamlit as st

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import BaseChatMessageHistory, InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_ollama import ChatOllama

import os 
os.environ["GOOGLE_API_KEY"] = "AQ.Ab8RN6LIc5QTQjFIIzqaE0Rti8j220JpcwXqBRE7CQCwH20xtA"

st.set_page_config(
    page_title="지피티",
    page_icon="🤖"
)

st.title("Chat Gemini")

if "messages" not in st.session_state:
    st.session_state.messages = []

if "store" not in st.session_state:
    st.session_state.store = {}


def get_session_history(session_id: str) -> BaseChatMessageHistory:
    if session_id not in st.session_state.store:
        st.session_state.store[session_id] = InMemoryChatMessageHistory()

    return st.session_state.store[session_id]


# 기존 대화 출력
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])


# 사용자 입력
if user_input := st.chat_input("메시지를 입력해 주세요"):

    st.session_state.messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user"):
        st.write(user_input)

    llm = ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        timeout=20,
        max_retries=0,
        max_tokens=128,
    )

    lim = ChatOllama(model="llama-3-8b.Q8_0:latest")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "질문에 대하여 간결하게 답변해 주세요."),
        MessagesPlaceholder(variable_name="history"),
        ("human", "{question}")
    ])

    chain = prompt | lim

    chain_with_memory = RunnableWithMessageHistory(
        chain,
        get_session_history,
        input_messages_key="question",
        history_messages_key="history"
    )

    response = chain_with_memory.invoke(
        {"question": user_input},
        config={
            "configurable": {
                "session_id": "abc123"
            }
        }
    )

    msg = response.content

    # 멀티모달 응답 등으로 content가 리스트인 경우 처리
    if isinstance(msg, list):
        msg = "\n".join(
            item["text"]
            for item in msg
            if isinstance(item, dict) and item.get("type") == "text"
        )

    with st.chat_message("assistant"):
        st.write(msg)

    st.session_state.messages.append({
        "role": "assistant",
        "content": msg
    })
