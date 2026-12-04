
import os
import json

from dotenv import load_dotenv
from openai import OpenAI

from backend.prompts.resume_analysis import RESUME_ANALYSIS_SYSTEM_PROMPT
from backend.schemas.resume import ResumeAnalysis


# 加载项目根目录中的 .env
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有找到 DEEPSEEK_API_KEY，请检查 .env 文件")


# 创建 DeepSeek 客户端
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com",
    timeout=60.0
)


def chat_with_ai(prompt: str) -> str:
    """调用 DeepSeek，返回模型生成的文本。"""

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": RESUME_ANALYSIS_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        stream=False,
        extra_body={
            "thinking": {
                "type": "disabled"
            }
        }
    )

    return response.choices[0].message.content or ""


def analyze_resume(resume_text: str) -> ResumeAnalysis:
    """分析简历，并返回经过 Pydantic 校验的结构化结果。"""

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": RESUME_ANALYSIS_SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": f"请分析下面这份简历：\n{resume_text}"
            }
        ],
        stream=False,
        extra_body={
            "thinking": {
                "type": "disabled"
            }
        }
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("AI 没有返回有效内容")

    data = json.loads(content)

    return ResumeAnalysis.model_validate(data)