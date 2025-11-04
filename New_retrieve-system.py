"""
重构版：RAG问答工具
启动方式：
在终端运行 streamlit run New_retrieve-system.py
功能：
1. 选择所需领域知识库并输入query，在知识库内检索相应的文字+图片
2. 将检索结果以及用户query传入LLM(此程序为qwen-plus),组织生成回答
4. 在页面展示完整回答和检索到的图片
5. 优化格式与错误处理，确保模型优先使用检索内容
依赖：pip install streamlit dashscope sentence-transformers torch faiss-cpu
"""
import streamlit as st
import sys
import time
import os
from typing import List, Dict, Any
import dashscope
from dashscope import Generation
# 项目内模块导入
from Utils.Path import (
    CAMPUS_INDEX_DIR, CAMPUS_IMAGES_MAPPING_PATH
)
from multiRAG import MultiRAG
from ClassAssistant.RAGlibrary import (
    RAG_psychology, RAG_fitness, RAG_paper
)
from retrieve_model import retrieve_relevant_chunks
from Text_Processor.faiss_store_y import FAISSVectorStore
from sentence_transformers import SentenceTransformer
from sentence_transformers import CrossEncoder
import torch


# ----------------------------
# 核心工具函数（强化文本处理）
# ----------------------------
def format_matches(results: List[Dict[str, Any]]) -> str:
    """格式化检索结果，确保文字内容优先显示且完整"""
    if not results:
        return "未检索到任何内容"
    output = "\n\n"
    text_count = 0  # 统计文字结果数量
    image_count = 0  # 统计图片结果数量
    for res in results:
        rtype = res.get('type', 0)  # 0=文字，1=图片
        content = res.get('document', '').strip()  # 文字内容
        source = res.get('source', '').strip()  # 图片路径
        score = res.get('score', 0.0)  # 匹配分
        if rtype == 0 and content:  # 文字结果
            text_count += 1
            output += f"📄 文字结果 {text_count}（匹配分：{score:.4f}）\n"
            output += f"内容：{content[:500]}...\n" if len(content) > 500 else f"内容：{content}\n"
            output += "-" * 60 + "\n"
        elif rtype == 1 and source:  # 图片结果
            image_count += 1
            output += f"🖼️ 图片结果 {image_count}（匹配分：{score:.4f}）\n"
            output += f"路径：{source}\n"
            output += "-" * 60 + "\n"
    # 输出统计信息，确保用户明确结果构成
    output += f"\n总计：文字结果 {text_count} 条 | 图片结果 {image_count} 条"
    return output


def validate_image_path(path: str) -> bool:
    """验证图片路径有效性（支持常见格式）"""
    valid_extensions = ('.png', '.jpg', '.jpeg', '.bmp', '.gif')
    return os.path.exists(path) and os.path.isfile(path) and path.lower().endswith(valid_extensions)


# ----------------------------
# 主应用逻辑
# ----------------------------
def main():
    st.set_page_config(page_title = "RAG问答工具", layout = "wide")
    st.title("RAG问答工具")

    # 侧边栏配置
    with st.sidebar:
        st.title("系统配置")
        domain = st.selectbox(
            "请选择领域",
            ["campus", "paper", "fitness", "psychology"],
            format_func = lambda x: {
                "campus": "校园",
                "paper": "论文",
                "fitness": "健身",
                "psychology": "心理"
            }[x]
        )
        top_k = st.slider("检索结果数量", 1, 10, 5)
        show_sources = st.checkbox("显示检索原始结果", True)
        enable_thinking = st.checkbox("显示模型思考过程", False)
        st.info("请确保API Key可用")

    # 初始化百炼API基础配置
    dashscope.base_http_api_url = 'https://dashscope.aliyuncs.com/api/v1'

    # 缓存RAG实例（避免重复加载）
    if "rag_instances" not in st.session_state:
        st.session_state.rag_instances = {}

    # 用户输入区域
    query = st.text_area("请输入你的问题", height = 100)
    submit_btn = st.button("提交查询", type = "primary", use_container_width = True)

    if submit_btn and query:

        with st.spinner("处理中：1. 检索知识库 → 2. 生成回答 → 3. 展示结果..."):
            # --------------------------
            # 文字+图片全流程检索
            # --------------------------
                # 1. 执行MultiRAG检索（获取文字+图片）
                try:
                    rag = MultiRAG(
                        scene = domain,
                    )
                    results = rag.retrieve(query, top_k = top_k)
                    # 调试：显示原始检索结果（方便排查数据问题）
                    with st.expander("🔍 原始检索数据（调试用）", expanded=False):
                        st.write(results)
                except Exception as e:
                    st.error(f"知识库检索失败：{str(e)}")
                    st.error("排查方向：1. MultiRAG参数是否正确 2. 索引文件是否存在")
                    return

                # 2. 提取并验证图片路径
                candidate_image_paths = []
                for res in results:
                    if res.get("type") == 1:  # 图片类型
                        img_path = res.get("source", "").strip()
                        if img_path and validate_image_path(img_path):
                            candidate_image_paths.append(img_path)
                        elif img_path:
                            st.warning(f"无效图片路径：{img_path}（格式错误或文件不存在）")

                # 3. 显示检索结果（强制展示文字内容）
                if show_sources:
                    with st.expander("📋 检索到的文字+图片结果", expanded=True):
                        formatted_results = format_matches(results)
                        st.text(formatted_results)  # 确保文字结果可见

                # 4. 构造Prompt+ 流式处理
                st.subheader("💡 基于检索结果的回答", divider = "blue")
                answer_container = st.empty()
                full_answer = ""
                #跟踪上一次完整content的长度，用于提取增量内容
                last_content_length = 0
                thinking_process = ""

                try:
                    # 系统提示：强制模型使用检索内容
                    system_prompt = """你是严格基于检索结果回答的多领域助手，规则如下：
                                      1. 生成回答时结合相应领域的情况，领域会在用户输入中的【领域】给出
                                      2. 必须结合用户输入中的【用户问题】和【检索结果】整理后输出回答；
                                      3. 若提到图片，必须说明“相关图片已在页面下方展示”；
                                      4. 回答结构：先总述，再分点列出关键信息（引用文字结果中的具体描述）；
                                      5. 严格检查并删除所有重复信息，确保回答中每个要点仅出现一次，避免任何形式的内容重复（包括同义反复、相同信息多次表述）；
                                      6. 若检索结果中无相关信息，仅回复“未检索到足够信息回答该问题”，不编造内容。
                                      7. 不要在回答中出现文字结果的字样
                                    """

                    # 用户提示：包含问题+领域+完整检索结果
                    user_prompt = f"""【用户问题】：{query}
                                      【领域】： {domain}
                                      【检索结果】
                                      {format_matches(results)}  
                                    """

                    response = Generation.call(
                        model="qwen-plus",
                        api_key= os.getenv("DASHSCOPE_API_KEY"),
                        messages=[
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt}
                        ],
                        result_format="message",
                        enable_thinking=enable_thinking,
                        stream=True
                    )


                    # 流式响应处理（只追加增量内容，避免重复）
                    for chunk in response:
                        if chunk.status_code == 200:
                            # 校验chunk是否包含有效回答内容（避免空值报错）
                            current_choice = chunk.output.choices[0] if chunk.output.choices else None
                            if not current_choice or not hasattr(current_choice.message, 'content'):
                                continue  # 无有效内容，跳过当前chunk

                            content = current_choice.message.content.strip()
                            if not content:
                                continue  # 空文本，跳过当前chunk

                            # 只提取「新增内容」（排除已追加的历史文本）
                            if len(content) > last_content_length:
                                incremental_content = content[last_content_length:]  # 仅取新增片段
                                full_answer += incremental_content  # 追加新增片段（无重复）
                                last_content_length = len(content)  # 更新已处理长度（下次基准）

                            # 实时更新页面显示（保留换行格式）
                            answer_container.markdown(full_answer.replace("\n", "  \n"))

                            # 处理思考过程（避免无效追加）
                            if enable_thinking and hasattr(current_choice.message, 'reasoning_content'):
                                reasoning = current_choice.message.reasoning_content or ""
                                if reasoning:
                                    thinking_process += reasoning

                        else:
                            st.error(f"API调用错误：{chunk.message}（错误码：{chunk.code}）")
                            return

                    # 显示模型思考过程
                    if enable_thinking and thinking_process:
                        with st.expander("模型推理过程（点击展开）", expanded=False):
                            st.text(thinking_process)

                except Exception as e:
                    st.error(f"LLM调用失败：{str(e)}")
                    st.error("可能原因：1. API Key错误 2. 未开通对应的LLM权限 3. 网络问题")

                # 5. 显示相关图片
                if candidate_image_paths:
                    st.subheader("🖼️ 相关图片（检索结果）", divider = "blue")
                    cols = st.columns(min(3, len(candidate_image_paths)))  # 最多3列
                    for idx, (col, img_path) in enumerate(zip(cols, candidate_image_paths)):
                        with col:
                            st.image(
                                img_path,
                                caption=f"图片 {idx + 1}（{os.path.basename(img_path)}）",
                                use_container_width=True
                            )
                            st.code(f"路径：{img_path}", language="none")  # 显示路径便于验证
                else:
                    st.info("ℹ️ 未检索到相关图片")




# ----------------------------
# 主程序入口
# ----------------------------
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        st.error(f"系统运行错误：{str(e)}")
        st.error("建议操作：1. 检查项目模块路径是否正确 2. 执行pip install -r requirements.txt安装依赖")
        sys.exit(1)