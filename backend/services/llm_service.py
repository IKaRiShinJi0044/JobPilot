import os
import json

from dotenv import load_dotenv
from openai import OpenAI

from backend.prompts.prompt_manager import get_prompt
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
                "content": get_prompt("resume_analysis")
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

    if not resume_text or not resume_text.strip():
        raise ValueError("简历内容不能为空")

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {
                "role": "system",
                "content": get_prompt("resume_analysis")
            },
            {
                "role": "user",
                "content": f"请分析下面这份简历，并严格按照要求返回 JSON：\n{resume_text}"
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