import os
import vertexai
from vertexai.generative_models import GenerativeModel, Part, GenerationConfig
from google.cloud.aiplatform_v1beta1.types import content as gapic_content_types
import google.cloud.aiplatform_v1beta1.types.tool as gapic_tool_types
import vertexai.generative_models

os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "application_default_credentials.json"

def generate_syntax_data_with_gemini(project_id: str, location: str) -> str:
    """
    Vertex AI에서 Gemini 모델을 호출하여 구문 데이터(Python 함수)를 생성합니다.

    Args:
        project_id: Google Cloud 프로젝트 ID.
        location: Vertex AI 리소스 위치 (예: "us-central1").

    Returns:
        생성된 Python 함수 코드 문자열.
    """
    vertexai.init(
        project=project_id, 
        location=location,
        )

    # 사용할 Gemini 모델을 지정합니다.
    # 최신 모델은 Vertex AI 문서를 참고하세요. (예: "gemini-1.5-pro-001", "gemini-1.5-flash-001")
    model = GenerativeModel(
        model_name="publishers/google/models/gemini-2.5-pro-preview-05-06",
        system_instruction="You are a helpful assistant that can answer questions and help with tasks. Go CoT.",
        generation_config=GenerationConfig(
            temperature=0.7,
            max_output_tokens=2048,
            # model_config=gapic_content_types.GenerationConfig.ModelConfig(
                
            # )
            # thinking_config=gapic_content_types.GenerationConfig.ThinkingConfig(
            #         thinking_budget=10
            #     )
        )
    )
    # 모델에 전달할 프롬프트를 작성합니다.
    # 여기서는 특정 작업을 수행하는 Python 함수 생성을 요청합니다.
    prompt = """
Please generate a Python function that performs the following task:
Task: Given a list of integers, return a new list containing only the even numbers from the input list.
The function should:
1. Be named `filter_even_numbers`.
2. Accept one argument: `numbers` (a list of integers).
3. Return a new list of integers.
4. Include a clear docstring explaining its purpose, arguments, and what it returns.
5. Handle potential empty list input gracefully.

Example:
Input: [1, 2, 3, 4, 5, 6]
Output: [2, 4, 6]
""".lstrip()

    # 모델에 콘텐츠 생성을 요청합니다.
    response = model.generate_content(prompt)

    # 생성된 텍스트(코드)를 반환합니다.
    return response.text

if __name__ == "__main__":
    # TODO(developer): 아래 변수를 실제 프로젝트 ID와 위치로 업데이트하세요.
    PROJECT_ID = "ai-dev1-451303"
    LOCATION = "us-central1"  # 예: "us-central1", "europe-west4", 등

    try:
        generated_code = generate_syntax_data_with_gemini(PROJECT_ID, LOCATION)
        print("Generated Python Function:\n")
        print(generated_code)
    except Exception as e:
        print(f"An error occurred: {e}")

