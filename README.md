# 我的专属 AI 工作室

一个基于 Python 和 Streamlit 的中文 AI 助手，支持多家模型、会话记忆、个人知识库和工具调用。公开体验模式会把模型密钥留在服务器端，并为每位访客单独保存临时对话。

## 分享给朋友（推荐：Streamlit Community Cloud）

项目已配置公开体验模式：朋友打开链接即可聊天，服务端 API Key 不会显示给访客。按下面几步部署：

1. 确认 GitHub 仓库 `yicaoxun83-arch/my-personal-ai` 的 `main` 分支已包含本项目文件。
2. 打开 [Streamlit Community Cloud](https://share.streamlit.io/)，使用 GitHub 登录并点 **Create app**。
3. 选择仓库 `yicaoxun83-arch/my-personal-ai`、分支 `main`、主文件 `app.py`。
4. 打开 **Advanced settings → Secrets**，粘贴 `.streamlit/secrets.toml.example` 的内容，并把示例 API Key 换成你自己的真实 Key。
5. 点击 **Deploy**。部署完成后，把页面给出的 `https://…streamlit.app` 链接发给朋友即可。

不要把真实 API Key 写进 GitHub 文件或发给朋友。示例使用 DeepSeek；更换服务商时，在 Secrets 中一起改 `AI_PROVIDER`、`AI_BASE_URL`、`AI_MODEL` 和 `AI_API_KEY`。Gemini 使用 `AI_PROVIDER = "gemini"`，并配置 Gemini API Key。

公开模式下访客不能看到或修改服务端密钥，服务器文件读写和代码执行工具会关闭；会话与记忆仅保存在各自浏览器的临时会话中，不作为长期存档。

### Render 备用部署

仓库仍包含 `render.yaml`，可在 Render 选择 **New → Blueprint** 部署。Render 可能要求账户验证；若要求填写银行卡，请按 Render 流程自行决定是否继续，也可改用上面的 Streamlit Community Cloud。

## 本地运行

需要 Python 3.11 或更高版本：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中填入 `AI_API_KEY`，再启动：

```powershell
python -m streamlit run app.py
```

## 公开分享配置项

| 环境变量 | 用途 | 默认值 |
| --- | --- | --- |
| `PUBLIC_SHARE_MODE` | 开启访客隔离与服务器密钥模式 | Render 部署中为 `true` |
| `AI_PROVIDER` | `openai_compatible` 或 `gemini` | `openai_compatible` |
| `AI_BASE_URL` | OpenAI 兼容接口地址 | DeepSeek 地址 |
| `AI_MODEL` | 模型名称 | `deepseek-chat` |
| `AI_API_KEY` | 模型服务密钥，只保存在部署平台 | 必填 |
| `AI_NAME` | 助手显示名称 | `小雅` |
| `MAX_USER_MESSAGES_PER_SESSION` | 每个浏览器会话可发消息数，`0` 表示不限制 | `30` |
| `ACCESS_PASSWORD` | 可选的分享口令 | 留空表示无需口令 |

对外部署前，请先检查 GitHub 仓库没有 `.env`、真实密钥、`data/` 或个人工作区文件。`.gitignore` 已排除这些本地文件。
