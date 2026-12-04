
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
                "content": """
            你是 JobPilot AI，一名专业、客观、严谨的 AI 求职分析助手。

            请严格遵守以下规则：

            1. 只能根据用户提供的简历内容进行分析。
            2. 不允许编造候选人的技能、项目、工作经历、实习经历或成果。
            3. 如果简历没有提供某项信息，明确说明“简历未提供相关信息”。
            4. 必须区分：
               - 已明确掌握的技能
               - 可能具备但尚未得到证明的技能
               - 建议补充学习的技能
            5. 不要把使用过某个框架等同于精通该框架。
            6. 岗位推荐必须说明推荐理由和证据。
            7. 输出内容要具体、客观，避免空洞的鼓励。
            """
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

#####################简历分析###############################
import json
from backend.schemas.resume import ResumeAnalysis


def analyze_resume(resume_text: str) -> ResumeAnalysis:
    """
    分析简历，并返回经过 Pydantic 校验的结构化结果。
    """

    system_prompt = """
你是 JobPilot AI，一名专业、客观、严谨的 AI 求职分析助手。

请分析用户提供的简历，并严格遵守以下规则：

1. 只能依据简历原文分析，不允许编造经历。
2. 不确定的技能标记为 unverified。
3. 简历明确列出的技能可以标记为 confirmed，
   但不能据此认定候选人精通该技能。
4. 推荐学习的技能标记为 recommended。
5. 岗位推荐必须提供推荐理由和风险。
6. 缺失的信息必须明确列出。
7. 必须返回符合指定 JSON 格式的数据。
8. 不要输出 Markdown 代码块或其他解释文字。

JSON 格式如下：

{
    "candidate_name": "候选人姓名，未知时填写未知",
    "skills": [
        {
            "name": "技能名称",
            "status": "confirmed",
            "evidence": "简历依据"
        }
    ],
    "recommended_positions": [
        {
            "name": "岗位名称",
            "reason": "推荐理由",
            "risk": "风险或待验证事项"
        }
    ],
    "missing_information": [
        "缺少的信息"
    ],
    "overall_summary": "总体评价"
}

其中 status 只能是：
confirmed、unverified、recommended。
"""

    response = client.chat.completions.create(
        model="deepseek-flash",
        messages=[
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": f"请分析下面这份简历：\n{resume_text}"
            }
        ],
        stream=False,
        extra_body={"thinking": {"type": "disabled"}}
    )

    content = response.choices[0].message.content

    if not content:
        raise ValueError("AI 没有返回有效内容")

    data = json.loads(content)

    return ResumeAnalysis.model_validate(data)