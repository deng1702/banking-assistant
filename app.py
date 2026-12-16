import streamlit as st
from convassess.assistant import build_engine, reply

st.set_page_config(
    page_title="Banking AI Assistant",
    page_icon="🏦",
    layout="centered",
)

st.title("Banking AI Assistant")
st.caption("An English-language NLP demonstration using banking and credit-card intents.")

st.info(
    "Demo only: this chatbot does not connect to a real bank, access accounts, "
    "block cards, transfer money, or make payments. Do not enter personal or financial information."
)

@st.cache_resource(show_spinner="Training the intent classifier...")
def load_assistant():
    return build_engine("classical")

try:
    model, threshold = load_assistant()
except Exception as exc:
    st.error("The assistant could not start. Check the installation and dataset.")
    st.exception(exc)
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Hello! I can answer general questions about banking and credit cards. "
                "How can I help you today?"
            ),
        }
    ]

with st.sidebar:
    st.header("About")
    st.write("Engine: TF-IDF + Logistic Regression")
    st.write(f"Intent confidence threshold: {threshold:.3f}")
    st.caption("This is an educational prototype, not an actual banking service.")
    if st.button("Clear chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a banking or credit-card question...")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    answer, intent, confidence = reply(model, threshold, prompt)
    with st.chat_message("assistant"):
        st.markdown(answer)
        with st.expander("Classification details"):
            st.write(f"Predicted intent: `{intent}`")
            st.write(f"Confidence: `{confidence:.2%}`")

    st.session_state.messages.append(
        {"role": "assistant", "content": answer}
    )
