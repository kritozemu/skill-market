
"""Streamlit frontend for Skill Q&A Agent."""

import streamlit as st
import requests
import os

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Skill Q&A Agent",
    page_icon="🔍",
    layout="wide",
)

# === Sidebar ===
with st.sidebar:
    st.title("⚙️ Config")
    st.markdown("---")
    api_url = st.text_input("API URL", value=API_URL)
    top_k = st.slider("检索数量", 1, 10, 5)
    st.markdown("---")
    st.caption("AI Agent Skill 智能助手")
    st.caption("Powered by LangChain + Qdrant")

# === Main ===
st.title("🤖 Skill Q&A Agent", anchor=False)
st.caption("用自然语言搜索和推荐适合你的 AI Agent 技能 | 240+ 技能库")

# Check API health
try:
    r = requests.get(f"{api_url}/api/health", timeout=3)
    health = r.json()
    status_color = "green" if health.get("qdrant_ok") else "orange"
    st.markdown(
        f"API: :{status_color}[●] | "
        f"技能数: **{health.get('skill_count', 0)}** | "
        f"Qdrant: {'✅' if health.get('qdrant_ok') else '❌'}"
    )
except Exception:
    st.warning("⚠️\" 无法连接后端 API，请确保 FastAPI 服务已启动")

st.markdown("---")

# === Chat Input ===
query = st.chat_input("输入你的需求，例如: 我需要一个测试 Python 代码的技能...")

# === Chat History ===
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle query
if query:
    # Add user message
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)

    # Call API
    with st.chat_message("assistant"):
        with st.spinner("正在搜索技能库..."):
            try:
                resp = requests.post(
                    f"{api_url}/api/recommend",
                    json={"query": query, "top_k": top_k},
                    timeout=30,
                )
                data = resp.json()

                # Display answer
                answer = data.get("answer", "")
                st.markdown(answer)

                # Display results in expander
                results = data.get("results", [])
                if results:
                    with st.expander(f"查看原始检索结果 ({len(results)} 个)", expanded=False):
                        for r in results:
                            skill = r["skill"]
                            score = r["score"]
                            st.markdown(
                                f"**{skill['name']}** | 相似度: {score:.2f} | {skill['category']}\n\n"
                                f"{skill.get('description', '')}\n\n"
                                f"来源: {skill.get('source', '?')} | "
                                f"[链接]({skill.get('link', '#')})"
                            )
                            st.divider()

                st.session_state.messages.append({"role": "assistant", "content": answer})

            except Exception as e:
                error_msg = f"请求失败: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# === Quick Examples ===
st.markdown("---")
st.caption("快速尝试:")
cols = st.columns(5)
examples = [
    "自动生成 PPT 的技能",
    "Python API 测试工具",
    "React 前端设计",
    "向量数据库搜索",
    "多智能体协作"
]
for i, example in enumerate(examples):
    with cols[i]:
        if st.button(example, key=f"ex_{i}"):
            st.session_state.messages = [{"role": "user", "content": example}]
            st.rerun()
