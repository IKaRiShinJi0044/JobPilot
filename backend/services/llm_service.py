
import os

from dotenv import load_dotenv
from openai import OpenAI

#######################加载项目根目录中的 .env######################
load_dotenv()

api_key = os.getenv("DEEPSEEK_API_KEY")

if not api_key:
    raise ValueError("没有找到 DEEPSEEK_API_KEY，请检查 .env 文件")

###################创建 DeepSeek 客户端#########################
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
                "content": "你是 JobPilot AI，一名专业、客观的 AI 求职分析助手。"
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