import os
import json
from datetime import datetime
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
import vertexai
import logging

from langchain.agents import Tool
from mcp import StdioServerParameters
from crewai_tools import MCPServerAdapter
from .tools.custom_tool import (
    MedicalDocumentTemplateTool, MedicalDialogueSampleTool,
    final_parser, DuckDuckGoSearchRun, ArxivTool, CrewQuery) #PubmedTool

# 로깅 설정
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# MCP 서버 파라미터 설정
serverparams = [
    # StdioServerParameters(
    #     name="pubmed",
	# 	command="uvx",
	# 	args=["pubmedmcp@latest"],
	# 	env={
    #   		"UV_PYTHON": "3.12",
    #     	"UV_PRERELEASE": "allow",
    #     }),
    # StdioServerParameters(
    #     name="fetch",
    #     command="uvx",
    #     args=["mcp-server-fetch"]),
    StdioServerParameters(
            name="g-search",
            command="npx",
            args=["-y", "g-search-mcp"]),
    StdioServerParameters(
            name="naver-search",
            command="npx",
            args=["-y", "@smithery/cli@latest", "run", "@block/code-mcp", "--key", "8416adbd-cb03-490d-b33c-2598883358b0"]),
    # StdioServerParameters(
    #      name="filesystem",
	# 	command="npx",
	# 	args=["-y", "@modelcontextprotocol/server-filesystem"])
 ]

def safe_mcp_adapter(server_params):
    available_tools = [
        DuckDuckGoSearchRun(),
        ArxivTool(),
        ]
    try:
        adapter = MCPServerAdapter(server_params)
        tools = adapter.__enter__()
        logger.info(f"MCP Adapter 성공적으로 초기화됨. 도구 수: {len(tools) if tools else 0}({[tool.name for tool in tools]})")
        available_tools.extend(tools)
    except Exception as e:
        logger.info(f"MCP Adapter 초기화 실패: {e}")
        logger.info("기본 검색 도구로 대체합니다.")
        # 대체 도구들 반환
    finally:
    	return available_tools

# Vertex AI 설정
project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
model = os.getenv("MODEL", "openai/gemini-2.0-flash-lite-001")
creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")

# Agent 출력 루트: AGENT_OUTPUT_BASE 미설정 시 기존 경로, "outputs" 등으로 설정 시 로컬 테스트용
AGENT_OUTPUT_BASE = os.getenv("AGENT_OUTPUT_BASE", "/outputs")

# Vertex AI 초기화
vertexai.init(project=project_id, location=location)
llm = LLM(
    model=model,
    temperature=0.3,
    max_tokens=1024
)
print(llm.model)

# PubMed 검색 도구 설정
# pub = PubmedQueryRun()
# PubTool = Tool(
#     name=pub.name,
#     description=pub.description,
#     func=pub.run
# )


@CrewBase
class Crewagent():
	"""Crewagent crew"""

	#agents_config = 'config/agents.yaml'
	#tasks_config = 'config/tasks.yaml'
	def _get_time_now(self):
		return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
	
	@agent
	def domain_searcher(self) -> Agent:
		# MCP Adapter를 안전하게 초기화
		return Agent(
			config=self.agents_config['Domain_Searcher'],
			tools=safe_mcp_adapter(serverparams),
			step_callback=final_parser,
			verbose=True,
			max_iter=3,
			llm=llm,
		)

	@agent
	def conversation_generator(self) -> Agent:
		return Agent(
			config=self.agents_config['Conversation_Generator'],
			verbose=True,
			max_iter=5,
			step_callback=final_parser,
			llm=llm,
		)		


	@agent
	def medical_intent_extractor(self) -> Agent:
		return Agent(
			config=self.agents_config['Medical_Intent_Extractor'],
			verbose=True,
			max_iter=5,
			step_callback=final_parser,
			llm=llm,
		)

	@agent
	def medical_interpreter(self) -> Agent:
		return Agent(
			config=self.agents_config['Medical_Interpreter'],
			verbose=True,
			max_iter=5,
			step_callback=final_parser
		)

	@agent
	def medical_report_writer(self) -> Agent:
		return Agent(
			config=self.agents_config['Medical_Report_Writer'],
			verbose=True,
			max_iter=5,
			step_callback=final_parser
        )

	@task 
	def domain_searching_task(self) -> Task:
		return Task(
			config=self.tasks_config['domain_searching_task'],
			#output_file=f'{AGENT_OUTPUT_BASE}/domain_report_{self._get_time_now()}.txt'
		)

	@task 
	def conversation_generation_task(self) -> Task:
		return Task(
			config=self.tasks_config['conversation_generation_task'],
			context=[self.domain_searching_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/dialogue_{self._get_time_now()}.txt'
		)

	@task 
	def intent_extraction_task(self) -> Task:
		return Task(
			config=self.tasks_config['intent_extraction_task'],
			context=[self.conversation_generation_task()],
			#output_file=f'{AGENT_OUTPUT_BASE}/intents_{self._get_time_now()}.txt',
	        output_file=f'{AGENT_OUTPUT_BASE}/intents_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/intents_{self._get_time_now()}.xml'		
		)

	@task
	def consultation_analysis_task(self) -> Task:
		return Task(
			config=self.tasks_config['consultation_analysis_task'],
			context=[self.conversation_generation_task(), self.intent_extraction_task()],
			#output_file=f'{AGENT_OUTPUT_BASE}/summary_{self._get_time_now()}.txt'
			output_file=f'{AGENT_OUTPUT_BASE}/summary_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/summary_{self._get_time_now()}.xml'		
		)

	@task 
	def report_generation_task(self) -> Task:
		return Task(
			config=self.tasks_config['report_generation_task'],
			context=[self.conversation_generation_task(), self.intent_extraction_task(), self.consultation_analysis_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/report_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/report_{self._get_time_now()}.xml'
		)

	@task 
	def treatment_searching_task(self) -> Task:
		return Task(
			config=self.tasks_config['treatment_searching_task'],
			context=[self.conversation_generation_task(), self.intent_extraction_task(), self.consultation_analysis_task(), self.report_generation_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/treatment_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/treatment_{self._get_time_now()}.xml'
		)

	@task
	def soap_subjective_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_subjective_task'],
			context=[self.conversation_generation_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/soap_subject_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/soap_subject_{self._get_time_now()}.xml'
	
		)


	@task
	def soap_objective_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_objective_task'],
			context=[self.conversation_generation_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/soap_object_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/soap_object_{self._get_time_now()}.xml'
		)
	
	@task
	def soap_assessment_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_assessment_task'],
			context=[self.conversation_generation_task(), self.soap_subjective_task(), self.soap_objective_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/soap_assessment_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/soap_assessment_{self._get_time_now()}.xml'
		)

	@task
	def soap_plan_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_plan_task'],
			context=[self.conversation_generation_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/soap_plan_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/soap_plan_{self._get_time_now()}.xml'


		)

	@task
	def soap_report_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_report_task'],
			context=[self.conversation_generation_task(), self.soap_subjective_task(), self.soap_objective_task(), self.soap_assessment_task(), self.soap_plan_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/soap_report_{self._get_time_now()}.md'
			#output_file=f'{AGENT_OUTPUT_BASE}/soap_report_{self._get_time_now()}.xml'
		)

	@task
	def simple_comments(self) -> Task:
		return Task(
			config=self.tasks_config['simple_comments'],
			context=[self.conversation_generation_task()],
			output_file=f'{AGENT_OUTPUT_BASE}/simple_comments_{self._get_time_now()}.md'
		)

	
	@crew
	def crew(self) -> Crew:
		"""Creates the DocGen crew"""
		return Crew(
			agents=self.agents,
			tasks=self.tasks,
			process=Process.sequential,
			verbose=True,
			share_crew=True,
		)

