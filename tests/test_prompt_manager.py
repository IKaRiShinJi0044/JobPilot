from backend.prompts.prompt_manager import get_prompt

prompt_names = [
    "resume_analysis",
    "rag_analysis",
    "job_match",
]

for name in prompt_names:
    prompt = get_prompt(name)

    print(f"\n===== {name} =====")
    print("Prompt 长度：", len(prompt))
    print("是否为空：", not bool(prompt.strip()))

try:
    get_prompt("not_exists")
except ValueError as e:
    print("\n异常处理测试通过：", e)