# from crewai import agent, crew, task

# from crewai.agent import Agent
# from crewai.crew import Crew
# from crewai.process import Process
# from crewai.task import Task

#from crewai.project import CrewBase, agent, crew, task
# from langchain_community.tools import PubmedQueryRun
# from langchain.agents import Tool
# from crewagent.tools.custom_tool import (MedicalDocumentTemplateTool, MedicalDialogueSampleTool, 
#                                            final_parser,google_search, PubmedTool, ArxivTool, CrewQuery)

#from tools.custom_tool import (MedicalDocumentTemplateTool, MedicalDialogueSampleTool, 
                                           #final_parser, google_search, PubmedTool, ArxivTool, CrewQuery)

#from crewai.tools import (DirectoryReadTool, FileReadTool,SerperDevTool,WebsiteSearchTool)


#from crewai import Agent, Crew, Process, Task, agent, crew, task
import os
import json
from datetime import datetime
from crewai import Agent, Crew, Process, Task, LLM
from crewai.project import CrewBase, agent, crew, task
import vertexai


#from langchain_community.tools import PubmedQueryRun
from langchain.agents import Tool
from .tools.custom_tool import (
    MedicalDocumentTemplateTool, MedicalDialogueSampleTool,
    final_parser, DuckDuckGoSearchRun, ArxivTool, CrewQuery) #PubmedTool


# Vertex AI 설정
project_id = os.getenv("GOOGLE_CLOUD_PROJECT")
location = os.getenv("GOOGLE_CLOUD_LOCATION", "us-central1")
model = os.getenv("MODEL", "google/gemini-2.0-flash-001")
creds = os.getenv("GOOGLE_APPLICATION_CREDENTIALS")
# Vertex AI 초기화
vertexai.init(project=project_id, location=location)

llm = LLM(
    model=model,
    temperature=0.7,
    max_tokens=2048
)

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
		return Agent(
			config=self.agents_config['Domain_Searcher'],
			tools=[DuckDuckGoSearchRun()],
			step_callback=final_parser,
			verbose=True,
			max_iter=1,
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

	# @agent
	# def medical_interpreter(self) -> Agent:
	# 	return Agent(
	# 		config=self.agents_config['Medical_Interpreter'],
	# 		verbose=True,
	# 		max_iter=5,
	# 		step_callback=final_parser
	# 	)

	# @agent
	# def medical_report_writer(self) -> Agent:
	# 	return Agent(
	# 		config=self.agents_config['Medical_Report_Writer'],
	# 		verbose=True,
	# 		max_iter=5,
	# 		step_callback=final_parser
    #     )

	@task 
	def domain_searching_task(self) -> Task:
		return Task(
			config=self.tasks_config['domain_searching_task'],
			#output_file=f'outputs/domain_report_{self._get_time_now()}.txt'
		)

	@task 
	def conversation_generation_task(self) -> Task:
		return Task(
			config=self.tasks_config['conversation_generation_task'],
			context=[self.domain_searching_task()],
			output_file=f'outputs/dialouge_{self._get_time_now()}.txt'
		)

	# @task 
	# def intent_extraction_task(self) -> Task:
	# 	return Task(
	# 		config=self.tasks_config['intent_extraction_task'],
	# 		context=[self.conversation_generation_task()],
	# 		#output_file=f'outputs/intents_{self._get_time_now()}.txt',
	#         output_file=f'outputs/intents_{self._get_time_now()}.md'
	# 		#output_file=f'outputs/intents_{self._get_time_now()}.xml'		
	# 	)

	# @task
	# def consultation_analysis_task(self) -> Task:
	# 	return Task(
	# 		config=self.tasks_config['consultation_analysis_task'],
	# 		context=[self.conversation_generation_task(), self.intent_extraction_task()],
	# 		#output_file=f'outputs/summary_{self._get_time_now()}.txt'
	# 		output_file=f'outputs/summary_{self._get_time_now()}.md'
	# 		#output_file=f'outputs/summary_{self._get_time_now()}.xml'		
	# 	)

	# @task 
	# def report_generation_task(self) -> Task:
	# 	return Task(
	# 		config=self.tasks_config['report_generation_task'],
	# 		context=[self.conversation_generation_task(), self.intent_extraction_task(), self.consultation_analysis_task()],
	# 		output_file=f'outputs/report_{self._get_time_now()}.md'
	# 		#output_file=f'outputs/report_{self._get_time_now()}.xml'
	# 	)

	# @task 
	# def treatment_searching_task(self) -> Task:
	# 	return Task(
	# 		config=self.tasks_config['treatment_searching_task'],
	# 		context=[self.conversation_generation_task(), self.intent_extraction_task(), self.consultation_analysis_task(), self.report_generation_task()],
	# 		output_file=f'/nas/glory/agent_output/treatment_{self._get_time_now()}.md'
	# 		#output_file=f'outputs/treatment_{self._get_time_now()}.xml'
	# 	)

	@task
	def soap_subjective_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_subjective_task'],
			context=[self.conversation_generation_task()],
			output_file=f'/nas/glory/agent_output/soap_subject_{self._get_time_now()}.md'
			#output_file=f'outputs/soap_subject_{self._get_time_now()}.xml'
	
		)


	@task
	def soap_objective_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_objective_task'],
			context=[self.conversation_generation_task()],
			output_file=f'/nas/glory/agent_output/soap_object_{self._get_time_now()}.md'
			#output_file=f'outputs/soap_object_{self._get_time_now()}.xml'
		)
	
	@task
	def soap_assessment_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_assessment_task'],
			context=[self.conversation_generation_task(), self.soap_subjective_task(), self.soap_objective_task()],
			output_file=f'/nas/glory/agent_output/soap_assessment_{self._get_time_now()}.md'
			#output_file=f'outputs/soap_assessment_{self._get_time_now()}.xml'
		)

	@task
	def soap_plan_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_plan_task'],
			context=[self.conversation_generation_task()],
			output_file=f'/nas/glory/agent_output/soap_plan_{self._get_time_now()}.md'
			#output_file=f'outputs/soap_plan_{self._get_time_now()}.xml'


		)

	@task
	def soap_report_task(self) -> Task:
		return Task(
			config=self.tasks_config['soap_report_task'],
			context=[self.conversation_generation_task(), self.soap_subjective_task(), self.soap_objective_task(), self.soap_assessment_task(), self.soap_plan_task()],
			output_file=f'/nas/glory/agent_output/soap_report_{self._get_time_now()}.md'
			#output_file=f'outputs/soap_report_{self._get_time_now()}.xml'
		)

	# @task
	# def simple_comments(self) -> Task:
	# 	return Task(
	# 		config=self.tasks_config['simple_comments'],
	# 		context=[self.conversation_generation_task()],
	# 		output_file=f'outputs/simple_comments_{self._get_time_now()}.md'
	# 	)

	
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

