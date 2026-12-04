
from backend.services.llm_service import chat_with_ai


def main():
    prompt = """
    请你作为一名 AI 求职顾问，分析下面这段简历：

    姓名：张三
    学历：本科，人工智能专业
    技能：Python、机器学习、PyTorch、LangChain
    项目经历：开发过一个基于大语言模型的智能问答系统

    请回答：
    1. 候选人的核心技能是什么？
    2. 候选人适合什么类型的 AI 岗位？
    3. 还需要补充哪些技能？
    """

    result = chat_with_ai(prompt)

    print("===== JobPilot AI 分析结果 =====")
    print(result)

if __name__ == "__main__":
    main()