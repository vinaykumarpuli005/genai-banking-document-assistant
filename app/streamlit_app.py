import logging

import streamlit as st
from rag.config import TOP_K
from rag.pipeline import RAGPipeline

logger = logging.getLogger(__name__)

st.set_page_config(page_title="GenAI Banking Document Assistant", page_icon="🏦", layout="wide")
st.title("🏦 GenAI Banking Document Assistant")
st.caption("RAG + Prompt Engineering + Embeddings + FAISS + REST API")


@st.cache_resource
def get_pipeline():
    pipeline = RAGPipeline()
    pipeline.load_index()
    return pipeline

try:
    pipeline = get_pipeline()
except FileNotFoundError:
    st.error("The knowledge index is unavailable. Run `python -m scripts.ingest` first.")
    st.stop()
except Exception:
    logger.exception("Unable to initialize the Streamlit application")
    st.error("The application could not start. Check the server logs and configuration.")
    st.stop()

question = st.text_input(
    "Ask a question about the banking policies",
    placeholder="Example: What is the maximum daily ATM withdrawal limit?",
)
top_k = st.slider("Retrieved chunks", 1, 10, TOP_K)

if st.button("Ask") and question.strip():
    with st.spinner("Retrieving context and generating answer..."):
        try:
            result = pipeline.ask(question, top_k)
            st.subheader("Answer")
            st.write(result["answer"])
            st.subheader("Retrieved Sources")
            for source in result["sources"]:
                st.write(f"**{source['source']} — chunk {source['chunk']}** (similarity: {source['score']:.3f})")
                st.caption(source["text"])
        except RuntimeError:
            logger.exception("Answer service is not configured")
            st.error("The answer service is not configured. Set the LLM values in `.env`.")
        except Exception:
            logger.exception("Unable to answer question")
            st.error("Unable to answer the question right now. Please try again.")
