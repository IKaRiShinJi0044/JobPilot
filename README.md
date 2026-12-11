# JobPilot AI

> 基于大语言模型与检索增强生成（RAG）的智能求职助手。项目目标是帮助求职者理解岗位要求、分析简历与
> JD 的匹配情况，并生成有依据、可解释的求职建议。

## 项目简介

JobPilot AI 面向 AI
应用开发岗位作品集场景，采用轻量、可迭代的技术架构，将简历解析、向量检索、岗位要求分析和结构化评分整合为一条
Agent 工作流。

当前项目处于 MVP 开发阶段。核心 LangGraph
工作流及简历上传、存储能力已经建立，FastAPI
岗位分析接口仍处于占位实现阶段，尚未完成 API 到 Agent 的端到端集成。

## 当前功能与开发状态

  ----------------------------------------------------------------------------------------------
  模块                    当前状态                说明
  ----------------------- ----------------------- ----------------------------------------------
  PDF 简历上传            已实现                  支持 PDF 文件，限制 10 MB，并检查 PDF 文件头

  PDF 文本提取            已实现                  使用 PyMuPDF 提取文本

  SQLite 简历存储         已实现                  保存文件名、提取文本和创建时间

  简历读取                已实现                  根据 `resume_id` 查询简历记录

  简历结构化分析          已建立                  由 Agent 节点调用 LLM，并使用结构化 Schema

  向量化与检索            已建立                  使用本地 BGE 模型与 FAISS

  JD 分项检索             已建立                  按岗位要求分别检索简历证据

  岗位匹配分析            已建立                  包含 Pydantic 校验、证据来源验证和自动评分

  JSON 输出自动修复       已建立                  首次解析或校验失败时尝试修复一次，并重新校验

  LangGraph 工作流        已建立                  简历分析 → 检索 → 岗位匹配

  FastAPI 岗位分析接口    占位实现                当前仅接收岗位名称和 JD，尚未调用 Agent

  Streamlit 前端          规划中/待核实           以当前本地实现为准
  ----------------------------------------------------------------------------------------------

## 技术栈

-   **语言：** Python 3.12
-   **API 服务：** FastAPI
-   **工作流编排：** LangGraph
-   **数据校验：** Pydantic
-   **大语言模型：** DeepSeek API（OpenAI 兼容客户端）
-   **Embedding：** BGE-small-zh-v1.5（本地模型）
-   **向量检索：** FAISS
-   **数据库：** SQLite
-   **PDF 解析：** PyMuPDF
-   **计划中的前端：** Streamlit
-   **部署方向：** Docker

## 系统架构

``` text
用户
 │
 ▼
FastAPI
 ├── POST /resume/upload
 │      └── PDF 校验与文本提取
 │              └── SQLite 保存简历
 │
 ├── GET /resume/{resume_id}
 │      └── SQLite 查询简历
 │
 └── POST /job/analyze
        └── 当前为 JD 接收占位接口
            （尚未接入 LangGraph）

LangGraph Agent（核心工作流）
 │
 ├── resume_analysis_node
 │      └── 简历结构化分析
 │
 ├── retrieval_node
 │      ├── 简历文本切分
 │      ├── BGE 向量化
 │      ├── FAISS 检索
 │      └── JD 岗位要求分项检索
 │
 └── job_match_node
        ├── LLM 逐项匹配分析
        ├── Pydantic Schema 校验
        ├── 证据来源验证
        ├── Python 计算匹配分数
        └── 失败时自动修复一次
```

## 项目目录

以下为核心模块说明，具体目录和文件以仓库当前版本为准。

``` text
JobPilot-AI/
├── backend/
│   ├── main.py                 # FastAPI 应用入口
│   ├── api/
│   │   └── resume.py           # 简历上传与读取接口
│   ├── agent/
│   │   ├── graph.py             # LangGraph 工作流与统一执行入口
│   │   ├── state.py             # Agent 状态定义
│   │   ├── resume_node.py       # 简历分析节点
│   │   ├── retrieval_node.py    # 简历证据检索节点
│   │   └── job_match_node.py    # 岗位匹配节点
│   ├── schemas/
│   │   └── job_match.py         # 岗位匹配数据模型与评分逻辑
│   ├── services/
│   │   ├── database.py          # SQLite 数据访问
│   │   ├── pdf_service.py       # PDF 文本提取
│   │   ├── embedding_service.py # 本地 Embedding 服务
│   │   ├── vector_store.py      # FAISS 向量存储
│   │   └── llm_service.py       # LLM 客户端与简历分析服务
│   └── prompts/                 # Prompt 管理与提示词（按本地配置为准）
├── data/                        # 本地 SQLite 数据等运行数据
├── models/                      # 本地 Embedding 模型
├── tests/                       # 测试与验证脚本
└── README.md
```

## 环境要求

-   Python 3.12
-   可访问 DeepSeek API 的网络环境及有效 API Key
-   本地 BGE 模型文件
-   Windows、macOS 或 Linux 均可；以下命令以 Windows PowerShell 为例

## 本地运行

### 1. 克隆项目

``` powershell
git clone <your-repository-url>
cd JobPilot-AI
```

### 2. 创建并激活虚拟环境

``` powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. 安装依赖

如果仓库提供 `requirements.txt`：

``` powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

如果尚未维护依赖清单，请先根据项目实际导入的库整理依赖，不要直接使用未经核对的依赖版本。

### 4. 配置环境变量

在项目根目录创建本地 `.env` 文件，并按 `backend/services/llm_service.py`
中的配置填写：

``` dotenv
DEEPSEEK_API_KEY=替换为你自己的API密钥
```

不要将 `.env`、API Key 或其他密钥提交到 Git 仓库。请确认 `.gitignore`
已忽略 `.env`。

### 5. 放置本地 Embedding 模型

将 BGE-small-zh-v1.5
模型放置到项目配置所指向的目录。当前代码预期路径为：

``` text
models/bge-small-zh-v1.5/
```

模型目录需要包含代码检查的配置、权重和 tokenizer
文件。模型加载使用本地文件，不依赖运行时在线下载。

### 6. 启动 FastAPI

在项目根目录执行：

``` powershell
uvicorn backend.main:app --reload
```

默认本地地址：

-   API：`http://127.0.0.1:8000`
-   Swagger 文档：`http://127.0.0.1:8000/docs`
-   ReDoc：`http://127.0.0.1:8000/redoc`

应用启动时会初始化 SQLite 数据库。

## 当前 API

### 健康检查

``` http
GET /
GET /health
```

### 上传简历

``` http
POST /resume/upload
Content-Type: multipart/form-data
```

表单字段：

-   `file`：PDF 简历文件，最大 10 MB

成功响应示例：

``` json
{
  "resume_id": 1,
  "filename": "resume.pdf",
  "text_length": 1234,
  "status": "success"
}
```

### 读取简历

``` http
GET /resume/{resume_id}
```

返回数据库中的简历记录，包含 `id`、`filename`、`extracted_text` 和
`created_at` 等字段。

### 岗位分析（当前占位接口）

``` http
POST /job/analyze
Content-Type: application/json
```

当前请求模型：

``` json
{
  "job_title": "Python 后端开发工程师",
  "job_description": "岗位职责及任职要求……"
}
```

**注意：** 当前接口只接收岗位名称和 JD，并返回 JD
字符长度及接收成功信息；它尚未读取 `resume_id`，也尚未调用
`run_jobpilot_agent()`。不要将此接口描述为已经完成真实简历匹配。

## 匹配分析设计

岗位匹配节点采用"LLM 分析、程序校验与评分"的方式：

1.  从 JD 提取岗位要求。
2.  针对每项要求检索简历片段。
3.  将岗位要求与对应检索证据交给 LLM 分析。
4.  使用 Pydantic 校验结构化输出。
5.  检查评估项目是否完整、唯一，权重总和是否符合要求。
6.  验证模型引用的证据文本是否能在该岗位要求对应的检索结果中找到。
7.  由 Python 根据证据等级和权重计算匹配分数。
8.  首次输出解析或校验失败时，尝试自动修复一次，并对修复结果重新执行完整校验。

当前匹配分数是基于简历证据和岗位要求计算的辅助指标，**不代表获得面试或录用的概率**。证据来源验证也不等同于语义真实性的完全证明，分析结果仍需用户核对。

## 隐私与安全

-   简历包含个人敏感信息，应仅在获得用户授权后处理。
-   不要把真实简历、API Key、访问令牌或数据库文件提交到公开仓库。
-   `.env`、本地数据库、上传文件和模型文件应按项目需要加入
    `.gitignore`。
-   对外提供服务前，应补充身份认证、访问控制、简历删除能力、日志脱敏和数据保留策略。
-   当前 SQLite 版本适用于 MVP
    和本地开发，不应直接视为多用户生产环境方案。

## 测试

项目已有针对部分岗位匹配逻辑的测试与验证记录，包括
Schema/权重校验、Prompt 自动修复、简历证据来源验证和 Prompt Manager
集成。

这些测试结果仅说明相应测试范围内的逻辑通过，不代表 PDF
上传、数据库、FastAPI、Embedding、FAISS 和 LangGraph
已全部完成端到端集成测试。

运行测试前，请先确认仓库中的测试框架和配置。若使用 pytest，可执行：

``` powershell
pytest -q
```

## 后续开发计划

-   [ ] 完成简历分析节点与全流程状态契约检查
-   [ ] 将 `POST /job/analyze` 接入 `run_jobpilot_agent()`
-   [ ] 为岗位分析请求增加 `resume_id`，从 SQLite 读取简历文本
-   [ ] 统一 Agent 返回结果并确保 JSON 可序列化
-   [ ] 增加 API 层输入校验、异常处理和日志
-   [ ] 增加端到端测试，覆盖上传、读取、检索、匹配和结果返回
-   [ ] 完善简历删除、数据保留和隐私保护能力
-   [ ] 完成 Streamlit 前端与 FastAPI 的集成
-   [ ] 增加检索质量评估、匹配结果评测和调用成本记录
-   [ ] 使用 Docker 完成部署验证
-   [ ] 编写演示文档并准备项目作品集材料

## 免责声明

JobPilot AI
提供的是辅助性简历分析与岗位匹配建议。系统输出可能存在遗漏或判断偏差，用户应结合真实经历和岗位信息自行核实。请勿将自动评分作为求职、招聘或录用决策的唯一依据。
