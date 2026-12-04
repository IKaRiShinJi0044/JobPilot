from backend.services.llm_service import analyze_resume

def main():
    resume_text = """
    姓名：张三
    学历：本科，人工智能专业

    技能：
    Python、机器学习、PyTorch、LangChain

    项目经历：
    开发过一个基于大语言模型的智能问答系统。
    """

    result = analyze_resume(resume_text)

    print("===== JobPilot AI 结构化分析结果 =====")

    print(result.model_dump_json(
        indent=2,
        ensure_ascii=False
    ))

    print("\n===== 单独读取字段 =====")
    print("候选人：", result.candidate_name)

    print("技能列表：")
    for skill in result.skills:
        print(
            skill.name,
            skill.status,
            skill.evidence
        )

    print("\n推荐岗位：")
    for position in result.recommended_positions:
        print(position.name, position.reason)

if __name__ == "__main__":
    main()