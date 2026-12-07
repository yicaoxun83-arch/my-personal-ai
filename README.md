# 我的专属 AI 工作室

一个基于 Python 和 Streamlit 的中文 AI 助手，支持多家模型、会话记忆、个人知识库和工具调用。公开体验模式会把模型密钥留在服务器端，并为每位访客单独保存临时对话。

## 一键部署到 Render 并分享

仓库已经包含 `render.yaml`。部署时按下面几步操作：

1. 将仓库推送到自己的 GitHub 账号，并确认 `main` 分支包含 `render.yaml`。
2. 登录 [Render](https://dashboard.render.com/)，选择 **New → Blueprint**，连接该 GitHub 仓库。
3. Render 会读取 `render.yaml`。在环境变量页面填写 `AI_API_KEY`（例如你自己的 DeepSeek API Key）。不要把密钥写进 GitHub 文件或发给朋友。
4. 创建并等待部署完成。打开 Render 显示的 `https://…onrender.com` 地址，就可以分享给朋友。
5. 默认无需口令，朋友打开链接即可体验。如需限制访问，可在 Render 服务的 **Environment** 页面额外添加 `ACCESS_PASSWORD`。

配置默认使用 DeepSeek。更换服务商时，在 Render 服务的 **Environment** 页面同时调整 `AI_PROVIDER`、`AI_BASE_URL`、`AI_MODEL` 和 `AI_API_KEY`，然后重新部署。Gemini 使用 `AI_PROVIDER=gemini`；Gemini API Key 仍需由服务端配置。

公开模式下访客不能看到或修改服务端密钥，服务器文件读写和代码执行工具会关闭；会话与记忆仅保存在各自浏览器的临时会话中。Render 免费服务可能在空闲时休眠，首次打开会稍慢；免费实例的本地文件不保证跨重启保存，所以不要把用户资料当作长期存档。详见 [Render 免费实例说明](https://render.com/docs/free)。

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
