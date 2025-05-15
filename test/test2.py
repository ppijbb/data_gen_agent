import os
from crewai import Agent, LLM, Task, Crew

# 환경 변수 설정 (Google Cloud 서비스 계정 인증)
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "path/to/your/credentials.json"

# CrewAI에서 사용할 Google Gemini LLM 설정
gemini_llm = LLM(
    model="gemini-1.5-pro-002",  # 최신 Google Gemini 모델
    api_key=os.environ.get("GEMINI_API_KEY"),  # Google Cloud API 키
    temperature=0.01,  # 창의성 낮게 설정 (기본적으로 논리적인 답변 생성)
    max_tokens=100
)

# CrewAI 에이전트 설정
agent = Agent(
    role="AI 도우미",
    goal="사용자의 질문에 정확한 답변을 제공",
    backstory="이 에이전트는 Gemini 모델을 사용하여 사용자의 요청을 처리합니다.",
    llm=gemini_llm  # Google Gemini API 연동
)

# CrewAI 작업(Task) 설정
task = Task(
    description="사용자의 질문에 대해 Gemini 모델을 사용하여 답변하세요.",
    agent=agent
)

# Crew 생성 (여러 에이전트를 사용할 수도 있음)
crew = Crew(
    agents=[agent],  # 사용할 에이전트
    tasks=[task]  # 실행할 작업
)

# Crew 실행 (Gemini API를 통해 작업 수행)
result = crew.kickoff()
print(result)