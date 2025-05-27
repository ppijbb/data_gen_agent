# 문서화 학습을 위한 합성 데이터 생성 프로젝트

CrewAI 기반의 멀티 에이전트 시스템으로, 실제 의료 상황을 시뮬레이션하여 의사-환자 대화를 생성하고 이를 체계적인 SOAP 노트로 변환하는 프로젝트입니다.

## 🎯 프로젝트 개요

의료 문서 요약을 위한 멀티 에이전트 기능

- **의료 대화 데이터 생성**: 다양한 의료 상황에서의 실제적인 의사-환자 대화 생성
- **SOAP 노트 자동화**: 대화 내용을 체계적인 의료 문서(SOAP 형식)로 변환
- **의료 교육 지원**: 의료진 교육용 시나리오 및 문서화 예시 제공
- **임상 데이터 구조화**: 비정형 의료 대화를 구조화된 임상 정보로 변환

### 🏥 치의학 도메인인

> - 구강안면통증 및 구강내과 (Orofacial Pain and Oral Medicine)
> - 구강병리학 (Oral Pathology)  
> - 구강악안면외과 (Oral and Maxillofacial Surgery)
> - 소아치과 (Pediatric Dentistry)
> - 교정과 (Orthodontics)
> - 보존치료과 (Conservative Dentistry)
> - 보철과 (Prosthodontics)
> - 치주과 (Periodontics)
> - 통합치의학과 (Advanced General Dentistry)

## 🤖 AI 에이전트 구성

### 1. 의료 도메인 연구 에이전트 (Medical Domain Research Specialist)
- 의료 상황에 맞는 근거 기반 의료 정보 수집
- 최신 치료 프로토콜 및 진단 기준 조사
- 신뢰할 수 있는 의료 문헌 검토

### 2. 의료 대화 에이전트 (Medical Dialogue Specialist)  
- 실제 임상 상황을 반영한 자연스러운 의사-환자 대화 생성
- 적절한 의료 용어와 환자 친화적 설명 포함
- 한국어 의료 커뮤니케이션 패턴 적용

### 3. 임상 의도 분석 에이전트 (Clinical Intent Analysis Expert)
- 의료 대화에서 핵심 임상 정보 추출
- 환자 증상, 의료진 판단, 치료 계획 분류
- 의료 의사결정 패턴 분석

### 4. 임상 데이터 종합 에이전트 (Clinical Data Synthesis Specialist)
- 복잡한 의료 대화를 구조화된 임상 정보로 변환
- 증상, 진단, 치료 권고사항 체계적 정리

### 5. 임상 문서화 에이전트 (Clinical Documentation Specialist)
- 표준 의료 문서 형식(SOAP 노트)으로 종합 보고서 작성
- 의료진 간 소통을 위한 전문적 문서화

## 📋 SOAP 노트 생성 과정

시스템은 Chain of Thought와 Self-Reflection 방법론을 사용하여 다음 단계로 SOAP 노트를 생성합니다:

1. **Subjective (주관적 정보)**: 환자가 보고한 증상 및 병력 분석
2. **Objective (객관적 정보)**: 의료진의 관찰 소견 및 검사 결과 정리  
3. **Assessment (평가)**: 진단 및 임상적 판단 종합
4. **Plan (계획)**: 치료 계획 및 후속 조치 수립
5. **Report (종합 보고서)**: 완전한 SOAP 노트 형태의 최종 문서

## 🛠 기술 스택

- **AI 프레임워크**: CrewAI (다중 에이전트 협업)
- **LLM**: Google Vertex AI (Gemini 2.0 Flash)
- **패키지 관리**: UV (Python 패키지 매니저)
- **의료 정보 검색**: PubMed MCP 서버 연동
- **언어**: Python 3.12+

## 🚀 설치 및 실행

### 1. 환경 설정

```bash
# 프로젝트 클론
git clone <repository-url>
cd llm_data_gen_agent

# UV를 사용한 의존성 설치
uv sync --index-strategy unsafe-best-match

# 환경 변수 설정
cp .env.example .env
# .env 파일에 Google Cloud 인증 정보 설정
```

### 2. Google Cloud 설정

```bash
# Google Cloud 프로젝트 ID -> .env 파일에 작성성
GOOGLE_CLOUD_PROJECT="your-project-id"
GOOGLE_CLOUD_LOCATION="us-central1"
GOOGLE_APPLICATION_CREDENTIALS="path/to/credentials.json"
MODEL_NAME="your-model-name"
```

### 3. 실행

```bash
# 기본 실행 (2회 반복)
uv --env-file .env run run_crew

# 훈련 모드
uv --env-file .env run train <iterations> <filename>

# 테스트 모드  
uv --env-file .env run test <iterations> <model_name>

# 특정 태스크 재실행
uv --env-file .env run replay <task_id>
```

## 📁 프로젝트 구조

```
llm_data_gen_agent/
├── src/doc_gen/
│   ├── config/
│   │   ├── agents.yaml      # AI 에이전트 설정
│   │   ├── tasks.yaml       # 태스크 정의
│   │   └── crew.yaml        # 크루 설정
│   ├── tools/
│   │   ├── custom_tool.py   # 커스텀 도구 정의
│   │   └── tool_data.py     # 샘플 데이터
│   ├── crew.py              # 메인 크루 로직
│   └── main.py              # 실행 진입점
├── outputs/                 # 생성된 대화 및 문서
├── pyproject.toml          # 프로젝트 설정
└── README.md
```

## 📊 출력 예시

### 생성된 의료 대화
```
의사: 안녕하세요. 오늘 어떤 불편함으로 오셨나요?
환자: 며칠 전부터 오른쪽 어금니 쪽이 아파서 왔어요.
의사: 언제부터 아프기 시작하셨나요?
환자: 3일 정도 됐는데, 처음엔 살짝 아팠는데 어제부터 더 심해졌어요.
...
```

### SOAP 노트 출력
```markdown
## SOAP Note - 2024/01/15

### Subjective (주관적 정보)
- 주요 증상: 우측 하악 대구치 부위 통증 (3일간 지속)
- 통증 강도: 7/10 (VAS)
- 악화 요인: 저작 시, 찬 음식 섭취 시
...

### Objective (객관적 정보)  
- 구강 내 소견: 우측 하악 제1대구치 교합면 우식 관찰
- 타진 검사: 양성 반응
...
```

## 🔧 커스터마이징

### 새로운 의료 분야 추가
`src/doc_gen/main.py`의 `departments` 리스트에 새로운 진료과 추가

### 에이전트 설정 변경
`src/doc_gen/config/agents.yaml`에서 각 에이전트의 역할과 목표 수정

### 태스크 플로우 조정
`src/doc_gen/config/tasks.yaml`에서 Chain of Thought 프로세스 커스터마이징
