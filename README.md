# 我的专属 AI 工作室 (My Personal AI)

一个基于 Python + Streamlit 构建的轻量级个人 AI 应用，集成了多模型接入、自定义人设与长期记忆、本地个人知识库（RAG）、自主工具调用（Agent），并支持一键切换为**服务端 Secrets 公开分享模式**。

## 核心功能

1. **多模型 API 接入**：支持 DeepSeek、Google Gemini、OpenAI、通义千问、硅基流动、本地 Ollama 及任意 OpenAI 兼容接口，支持流式输出与工具调用。
2. **自定义人设与长期记忆**：本地模式使用 SQLite (`data/ai_studio.db`) 持久化保存多轮会话、AI 人设和长期记忆；公开分享模式自动切换为访客内存隔离存储，彼此互不串数据。
3. **本地个人知识库 (RAG)**：支持上传 `.txt`, `.md`, `.docx`, `.py`, `.json`, `.csv`, `.html` 等文档或直接粘贴笔记，使用 TF-IDF + 关键词混合检索，在回答时展示引用来源。
4. **智能体工具箱 (Agent)**：内置知识库检索、长期记忆读写、时间查询、安全数学计算、工作区文件读写（仅本地模式）及可选 Python 代码执行（仅本地模式）。

## 本地运行

```powershell
pip install -r requirements.txt
python -m streamlit run app.py
```

## 分享给朋友体验（最推荐：Streamlit Community Cloud 免费部署）

1. 将本项目上传到你自己的 **GitHub 仓库**（已自带 `.gitignore`，会自动排除 `.env`、`.streamlit/secrets.toml`、`data/` 和 `workspace/`）。
2. 登录 [Streamlit Community Cloud](https://share.streamlit.io/)，点击 **Create app**，选择你的仓库与主文件 `app.py`。
3. 在 **Advanced settings -> Secrets** 中粘贴 `.streamlit/secrets.toml.example` 的内容，填入你自己的 `AI_API_KEY`（并保持 `PUBLIC_SHARE_MODE = true`）。
4. 点击 Deploy，几分钟后就能获得一个永久的 `https://xxx.streamlit.app` 链接，直接发给朋友点开就能用！

### 本地开启公开体验模式测试

复制 `.streamlit/secrets.toml.example` 为 `.streamlit/secrets.toml` 并填入配置即可在本地预览“公开体验模式”的界面与隔离效果。
