from backend.schemas.resume import (
    ResumeAnalysis,
    SkillAnalysis,
    PositionRecommendation
)


def main():
    result = ResumeAnalysis(
        candidate_name="张三",
        skills=[
            SkillAnalysis(
                name="Python",
                status="confirmed",
                evidence="简历技能栏明确列出"
            ),
            SkillAnalysis(
                name="RAG",
                status="unverified",
                evidence="简历未提供相关技术细节"
            )
        ],
        recommended_positions=[
            PositionRecommendation(
                name="LLM应用开发工程师",
                reason="具备LangChain技能和智能问答项目经历",
                risk="缺少RAG技术细节"
            )
        ],
        missing_information=[
            "项目技术架构",
            "个人负责模块"
        ],
        overall_summary="适合初级LLM应用开发方向"
    )

    print(result.model_dump_json(indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()