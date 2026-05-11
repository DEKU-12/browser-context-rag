import streamlit as st
from memory_store import BrowserMemoryStore
from context_composer import ContextComposer

st.set_page_config(
    page_title="Browser Context RAG — Dex Demo",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Browser Context RAG")
st.markdown(
    "**The problem Dex faces:** When a user asks something, which of their hundreds of "
    "browsing memories are actually relevant right now?  \n"
    "**This demo:** Retrieves only the top-3 most relevant memories and injects them "
    "into the prompt — the same approach used in [NL2SQL](https://huggingface.co/spaces/DEKU02/nl2sql)."
)
st.divider()

groq_key = st.sidebar.text_input("🔑 Groq API Key", type="password",
                                  help="Get one free at console.groq.com")
st.sidebar.markdown("---")
st.sidebar.markdown("### 💾 Memory Store")

store = BrowserMemoryStore()

if st.sidebar.button("🌱 Seed Memory Store"):
    store.seed_memories()
    st.sidebar.success(f"Seeded! {store.count()} memories stored.")

st.sidebar.info(f"Memories in store: **{store.count()}**")

st.markdown("### 🎬 Quick Scenarios")
st.markdown("Pick one to auto-fill the inputs below:")

scenarios = {
    "Stripe Webhooks": {
        "url":     "https://stripe.com/docs/webhooks",
        "title":   "Stripe Webhooks Documentation",
        "content": "Learn how to build and scale webhook endpoints to receive real-time notifications from Stripe.",
        "query":   "Why is my webhook signature verification failing?"
    },
    "React useEffect": {
        "url":     "https://react.dev/reference/react/useEffect",
        "title":   "useEffect – React Docs",
        "content": "useEffect is a React Hook that lets you synchronize a component with an external system.",
        "query":   "How do I fetch data without causing infinite re-renders?"
    },
    "Docker Multi-stage": {
        "url":     "https://docs.docker.com/develop/develop-images/multistage-build/",
        "title":   "Use multi-stage builds — Docker Docs",
        "content": "Multi-stage builds allow you to drastically reduce the size of your final image.",
        "query":   "How do I containerize my app for production?"
    },
}

cols = st.columns(len(scenarios))
selected = {}
for col, (name, data) in zip(cols, scenarios.items()):
    if col.button(f"📄 {name}"):
        selected = data

st.markdown("### 🌐 Current Browser Context")

col1, col2 = st.columns(2)
with col1:
    url   = st.text_input("URL",        value=selected.get("url",     "https://stripe.com/docs/webhooks"))
    title = st.text_input("Page Title", value=selected.get("title",   "Stripe Webhooks Documentation"))
with col2:
    content = st.text_area("Page Content Snippet", height=100,
                            value=selected.get("content",
                                "Learn how to build and scale webhook endpoints to receive real-time notifications from Stripe."))

query = st.text_input("💬 Your Question",
                       value=selected.get("query", "Why is my webhook signature verification failing?"))

if st.button("🚀 Run Context RAG", type="primary", use_container_width=True):

    if not groq_key:
        st.error("Please enter your Groq API key in the sidebar.")
        st.stop()

    if store.count() == 0:
        st.warning("Memory store is empty. Click 'Seed Memory Store' in the sidebar first.")
        st.stop()

    composer = ContextComposer(groq_api_key=groq_key)

    with st.spinner("Retrieving relevant memories and generating responses..."):
        response_plain = composer.get_response_without_context(title, query)
        response_smart, memories = composer.get_response_with_context(
            url, title, content, query
        )

    st.divider()
    st.markdown("## 📊 Results")

    st.markdown("### 🔍 Memories Retrieved (Top 3 most relevant)")
    if memories:
        for i, m in enumerate(memories, 1):
            relevance = m["relevance"]
            color = "🟢" if relevance > 70 else "🟡" if relevance > 50 else "🔴"
            st.markdown(f"{color} **Memory {i}** — `{relevance}% match`  \n> {m['content']}")
    else:
        st.warning("No memories retrieved.")

    st.divider()

    left, right = st.columns(2)
    with left:
        st.markdown("### ❌ Without Context")
        st.markdown("*Generic response — no memory injected*")
        st.info(response_plain)
    with right:
        st.markdown("### ✅ With Context RAG")
        st.markdown("*Personalised using retrieved memories*")
        st.success(response_smart)

    st.divider()
    st.caption(
        "Built by Ayush Meshram · "
        "[NL2SQL Demo](https://huggingface.co/spaces/DEKU02/nl2sql) · "
        "[GitHub](https://github.com/DEKU-12)"
    )
