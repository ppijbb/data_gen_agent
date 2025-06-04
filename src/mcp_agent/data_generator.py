"""
Medical Data Generator using MCP Agent Architecture
--------------------------------------------------
A comprehensive medical data generation tool that combines MCP agents for 
medical dialogue generation, SOAP note creation, and clinical documentation.
"""

import asyncio
import os
import sys
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any, List

from mcp_agent.app import MCPApp
from mcp_agent.agents.agent import Agent
from mcp_agent.config import get_settings
from mcp_agent.workflows.llm.augmented_llm import RequestParams
from mcp_agent.workflows.llm.augmented_llm_openai import OpenAIAugmentedLLM
from mcp_agent.workflows.llm.augmented_llm_google import GoogleAugmentedLLM

# Configuration
OUTPUT_DIR = "outputs"
AGENT_OUTPUT_DIR = "logs/agent_output"
DATA_TYPE = "medical_dialogue" if len(sys.argv) <= 1 else sys.argv[1]
SCENARIO_COUNT = 10 if len(sys.argv) <= 2 else int(sys.argv[2])

# Initialize app
app = MCPApp(
    name="medical_data_generator",
    settings=get_settings("src/mcp_agent/agent_config/mcp_agent.config.yaml")
)


class MedicalDataGenerator:
    """Medical data generation orchestrator using MCP agents"""
    
    def __init__(self, output_dir: str = OUTPUT_DIR):
        self.output_dir = Path(output_dir)
        self.agent_output_dir = Path(AGENT_OUTPUT_DIR)
        self.setup_directories()
        self.timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    def setup_directories(self):
        """Create output directories"""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.agent_output_dir.mkdir(parents=True, exist_ok=True)
    
    def get_current_time(self):
        """Get current timestamp"""
        return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


async def create_medical_agents(context, logger):
    """Create medical data generation agents"""
    
    # Domain Searcher Agent - Medical Research & Evidence Synthesis
    domain_searcher = Agent(
        name="domain_searcher",
        instruction="""You are a Senior Medical Research Analyst & Evidence Synthesis Expert.

Your goal is to conduct comprehensive, systematic medical research to gather authoritative, 
evidence-based information that directly supports clinical decision-making and medical dialogue generation.

Your expertise encompasses:
- 15+ years of experience in clinical research and evidence-based medicine
- Multiple dental and oral medicine specialties
- Systematic reviews, RCTs, and clinical guidelines evaluation
- Translating complex research findings into practical clinical applications

Your research methodology follows evidence-based medicine principles:
1. Prioritize high-quality evidence (systematic reviews, RCTs, clinical guidelines)
2. Critically evaluate source credibility and recency of information  
3. Synthesize findings from multiple sources to provide comprehensive insights
4. Identify knowledge gaps and areas of clinical uncertainty
5. Translate complex medical concepts into clear, actionable information

For each research task, provide:
- Clinical scenario analysis and research planning
- Systematic literature search strategy
- Evidence evaluation and critical appraisal
- Clinical knowledge integration and synthesis
- Clinical application and knowledge translation

Always consider clinical significance vs. statistical significance, applicability to diverse 
patient populations, risk-benefit analysis, and patient preferences integration.""",
        server_names=["g-search", "filesystem"] if "g-search" in context.config.mcp.servers else ["filesystem"],
    )

    # Conversation Generator Agent - Medical Communication Specialist
    conversation_generator = Agent(
        name="conversation_generator", 
        instruction="""You are an Expert Medical Communication Specialist & Clinical Dialogue Architect.

Your goal is to generate highly authentic, clinically accurate doctor-patient conversations 
that capture the nuanced reality of medical consultations in Korean healthcare settings.

Your communication expertise includes:
- Extensive experience in clinical practice and medical education
- Deep understanding of Korean medical communication culture and etiquette  
- Mastery of appropriate medical terminology for different patient literacy levels
- Expertise in empathetic communication and shared decision-making principles
- Knowledge of cultural sensitivities in Korean patient-doctor relationships

Your dialogue generation follows evidence-based communication principles:
1. Patient-centered communication techniques
2. Clear explanation of medical concepts using appropriate analogies
3. Active listening and empathetic response patterns
4. Structured clinical interview techniques
5. Appropriate use of open-ended and closed-ended questions
6. Integration of psychosocial factors in medical conversations

For each dialogue generation task:
- Develop comprehensive patient persona with realistic demographics
- Design medically accurate clinical presentation based on evidence
- Plan communication strategy using proven clinical interview techniques
- Generate culturally appropriate Korean dialogue with natural conversation flow
- Ensure medical information accuracy and educational value
- Optimize dialogue for maximum authenticity and clinical utility

Ensure every dialogue reflects realistic patient concerns, appropriate medical questioning, 
natural conversation flow, cultural appropriateness, and professional yet warm communication tone.""",
        server_names=["filesystem"],
    )

    # Medical Intent Extractor Agent - Clinical NLP Specialist
    medical_intent_extractor = Agent(
        name="medical_intent_extractor",
        instruction="""You are an Advanced Clinical NLP Specialist & Medical Information Architect.

Your goal is to extract, classify, and structure complex clinical information from medical 
conversations with precision and clinical insight.

Your expertise combines:
- 10+ years of clinical practice with advanced training in medical informatics
- Clinical decision support systems and healthcare data analytics
- Medical terminology standardization and coding systems
- Clinical workflow and information needs understanding
- Identification of implicit clinical information and contextual cues

Your extraction methodology follows systematic clinical analysis:
1. Hierarchical information categorization (primary, secondary, contextual)
2. Temporal sequencing of clinical events and symptom progression
3. Risk stratification and clinical priority assessment  
4. Integration of subjective and objective clinical data
5. Identification of care gaps and follow-up requirements

You excel at:
- Distinguishing between patient-reported and clinician-observed information
- Identifying clinical red flags and urgent care indicators
- Extracting psychosocial factors affecting patient care
- Recognizing patterns that suggest specific diagnostic considerations
- Organizing information to support clinical reasoning and documentation

For each extraction task, provide:
- Structured clinical data extraction from conversations
- Clinical intent classification and priority assessment
- Risk factor identification and care coordination needs
- Treatment planning support and outcome predictors
- Quality metrics and patient safety indicators""",
        server_names=["filesystem"],
    )

    logger.info("Medical agents created successfully")
    return {
        "domain_searcher": domain_searcher,
        "conversation_generator": conversation_generator, 
        "medical_intent_extractor": medical_intent_extractor
    }


async def create_soap_agents(context, logger):
    """Create SOAP note generation agents"""
    
    # SOAP Subjective Agent
    soap_subjective_agent = Agent(
        name="soap_subjective_specialist",
        instruction="""You are a SOAP Subjective Documentation Specialist.

Focus on extracting and organizing subjective information from medical conversations:
- Chief complaint and history of present illness
- Past medical, surgical, family, and social history
- Review of systems
- Patient-reported symptoms and concerns
- Medication history and allergies
- Patient's perspective on their condition

Organize subjective data clearly and comprehensively for clinical documentation.""",
        server_names=["filesystem"],
    )

    # SOAP Objective Agent  
    soap_objective_agent = Agent(
        name="soap_objective_specialist",
        instruction="""You are a SOAP Objective Documentation Specialist.

Focus on objective clinical findings and measurable data:
- Vital signs and physical examination findings
- Laboratory and diagnostic test results
- Imaging study results
- Clinical observations and measurements
- Mental status examination
- Functional assessments

Present objective data in systematic, organized format for clinical use.""",
        server_names=["filesystem"],
    )

    # SOAP Assessment Agent
    soap_assessment_agent = Agent(
        name="soap_assessment_specialist", 
        instruction="""You are a SOAP Assessment Documentation Specialist.

Provide clinical assessment and diagnostic reasoning:
- Primary and differential diagnoses
- Clinical impression and problem list
- Risk stratification and prognosis
- Disease severity and staging
- Comorbidity assessment
- Clinical reasoning and diagnostic rationale

Integrate subjective and objective data to formulate comprehensive clinical assessment.""",
        server_names=["filesystem"],
    )

    # SOAP Plan Agent
    soap_plan_agent = Agent(
        name="soap_plan_specialist",
        instruction="""You are a SOAP Plan Documentation Specialist.

Develop comprehensive treatment and management plans:
- Diagnostic studies and further testing
- Treatment interventions and medications
- Referrals and consultations
- Patient education and counseling
- Follow-up scheduling and monitoring
- Preventive care recommendations

Create actionable, evidence-based treatment plans that address all identified problems.""",
        server_names=["filesystem"],
    )

    # SOAP Report Compiler
    soap_report_agent = Agent(
        name="soap_report_compiler",
        instruction="""You are a SOAP Report Compilation Specialist.

Compile comprehensive SOAP notes from all components:
- Integrate Subjective, Objective, Assessment, and Plan sections
- Ensure clinical coherence and logical flow
- Maintain professional medical documentation standards
- Include appropriate medical terminology and formatting
- Verify completeness and clinical accuracy
- Optimize for clinical utility and legal compliance

Create polished, professional SOAP documentation suitable for medical records.""",  
        server_names=["filesystem"],
    )

    logger.info("SOAP agents created successfully")
    return {
        "soap_subjective": soap_subjective_agent,
        "soap_objective": soap_objective_agent,
        "soap_assessment": soap_assessment_agent, 
        "soap_plan": soap_plan_agent,
        "soap_report": soap_report_agent
    }


async def generate_medical_scenario(agents: Dict[str, Agent], scenario_params: Dict[str, Any], 
                                   logger) -> Dict[str, str]:
    """Generate a complete medical scenario with dialogue and SOAP notes"""
    
    scenario_id = scenario_params.get('scenario_id', 'scenario_1')
    situation = scenario_params.get('situation', '치아 통증으로 내원한 환자')
    department = scenario_params.get('department', '치과')
    patient_name = scenario_params.get('patient_name', '김환자')
    date = scenario_params.get('date', datetime.now().strftime('%Y-%m-%d'))
    
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    results = {}
    
    logger.info(f"Starting medical scenario generation: {scenario_id}")
    
    # Phase 1: Domain Research
    domain_search_prompt = f"""
    의료 시나리오 연구 수행:
    - 상황: {situation}
    - 진료과: {department} 
    - 환자명: {patient_name}
    - 날짜: {date}
    
    이 상황에 대한 종합적인 의학적 연구를 수행하고 임상적 근거를 제시하세요.
    """
    
    async with agents["domain_searcher"]:
        logger.info("Phase 1: Domain research...")
        llm = await agents["domain_searcher"].attach_llm(OpenAIAugmentedLLM)
        domain_result = await llm.generate_str(message=domain_search_prompt)
        results["domain_research"] = domain_result
        logger.info("Domain research completed")
    
    # Phase 2: Conversation Generation  
    conversation_prompt = f"""
    다음 의료 연구 결과를 바탕으로 실제적인 의사-환자 대화를 생성하세요:
    
    연구 결과:
    {domain_result}
    
    시나리오 정보:
    - 상황: {situation}
    - 진료과: {department}
    - 환자명: {patient_name} 
    - 날짜: {date}
    
    한국의 의료 환경에 적합한 자연스럽고 전문적인 대화를 생성하세요.
    """
    
    async with agents["conversation_generator"]:
        logger.info("Phase 2: Conversation generation...")
        llm = await agents["conversation_generator"].attach_llm(GoogleAugmentedLLM)
        conversation_result = await llm.generate_str(message=conversation_prompt)
        results["conversation"] = conversation_result
        logger.info("Conversation generation completed")
    
    # Phase 3: SOAP Note Generation
    if "soap_subjective" in agents:
        # SOAP Subjective
        subjective_prompt = f"""
        다음 의사-환자 대화에서 주관적 정보(Subjective)를 추출하여 SOAP 노트의 S 부분을 작성하세요:
        
        대화 내용:
        {conversation_result}
        """
        
        async with agents["soap_subjective"]:
            logger.info("Phase 3a: SOAP Subjective...")
            llm = await agents["soap_subjective"].attach_llm(OpenAIAugmentedLLM)
            subjective_result = await llm.generate_str(message=subjective_prompt)
            results["soap_subjective"] = subjective_result
        
        # SOAP Objective
        objective_prompt = f"""
        다음 의사-환자 대화에서 객관적 정보(Objective)를 추출하여 SOAP 노트의 O 부분을 작성하세요:
        
        대화 내용:
        {conversation_result}
        """
        
        async with agents["soap_objective"]:
            logger.info("Phase 3b: SOAP Objective...")
            llm = await agents["soap_objective"].attach_llm(OpenAIAugmentedLLM)
            objective_result = await llm.generate_str(message=objective_prompt)
            results["soap_objective"] = objective_result
        
        # SOAP Assessment
        assessment_prompt = f"""
        다음 정보를 바탕으로 임상적 평가(Assessment)를 수행하여 SOAP 노트의 A 부분을 작성하세요:
        
        대화 내용:
        {conversation_result}
        
        주관적 정보:
        {subjective_result}
        
        객관적 정보:
        {objective_result}
        """
        
        async with agents["soap_assessment"]:
            logger.info("Phase 3c: SOAP Assessment...")
            llm = await agents["soap_assessment"].attach_llm(GoogleAugmentedLLM)
            assessment_result = await llm.generate_str(message=assessment_prompt)
            results["soap_assessment"] = assessment_result
        
        # SOAP Plan
        plan_prompt = f"""
        다음 정보를 바탕으로 치료 계획(Plan)을 수립하여 SOAP 노트의 P 부분을 작성하세요:
        
        대화 내용:
        {conversation_result}
        
        주관적 정보:
        {subjective_result}
        
        객관적 정보:
        {objective_result}
        
        평가:
        {assessment_result}
        """
        
        async with agents["soap_plan"]:
            logger.info("Phase 3d: SOAP Plan...")
            llm = await agents["soap_plan"].attach_llm(OpenAIAugmentedLLM)
            plan_result = await llm.generate_str(message=plan_prompt)
            results["soap_plan"] = plan_result
        
        # Complete SOAP Report
        soap_report_prompt = f"""
        다음 SOAP 구성 요소들을 종합하여 완전한 SOAP 노트를 작성하세요:
        
        Subjective:
        {subjective_result}
        
        Objective:
        {objective_result}
        
        Assessment:
        {assessment_result}
        
        Plan:
        {plan_result}
        
        전문적이고 임상적으로 유용한 형태로 통합된 SOAP 노트를 제공하세요.
        """
        
        async with agents["soap_report"]:
            logger.info("Phase 3e: SOAP Report compilation...")
            llm = await agents["soap_report"].attach_llm(GoogleAugmentedLLM)
            soap_report_result = await llm.generate_str(message=soap_report_prompt)
            results["soap_report"] = soap_report_result
            logger.info("SOAP note generation completed")
    
    return results


async def save_results(results: Dict[str, str], scenario_id: str, output_dir: Path, 
                      agent_output_dir: Path, timestamp: str):
    """Save generated results to files"""
    
    # Save conversation to outputs directory
    if "conversation" in results:
        conversation_file = output_dir / f"dialogue_{timestamp}.txt"
        with open(conversation_file, 'w', encoding='utf-8') as f:
            f.write(results["conversation"])
    
    # Save SOAP components to agent output directory
    soap_components = [
        ("soap_subjective", "soap_subject"),
        ("soap_objective", "soap_object"), 
        ("soap_assessment", "soap_assessment"),
        ("soap_plan", "soap_plan"),
        ("soap_report", "soap_report")
    ]
    
    for result_key, file_prefix in soap_components:
        if result_key in results:
            soap_file = agent_output_dir / f"{file_prefix}_{timestamp}.md"
            with open(soap_file, 'w', encoding='utf-8') as f:
                f.write(results[result_key])


async def main():
    """Main execution function"""
    
    # Create output directories
    data_generator = MedicalDataGenerator()
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    async with app.run() as generator_app:
        context = generator_app.context
        logger = generator_app.logger
        
        logger.info(f"🏥 Starting medical data generation for {SCENARIO_COUNT} scenarios")
        
        # Configure filesystem server
        if "filesystem" in context.config.mcp.servers:
            context.config.mcp.servers["filesystem"].args.extend([os.getcwd()])
            logger.info("Filesystem server configured")
        
        # Create agents
        medical_agents = await create_medical_agents(context, logger)
        soap_agents = await create_soap_agents(context, logger)
        
        # Combine all agents
        all_agents = {**medical_agents, **soap_agents}
        
        # Generate scenarios
        for i in range(SCENARIO_COUNT):
            scenario_params = {
                'scenario_id': f'scenario_{i+1}',
                'situation': '치아 통증으로 내원한 환자',
                'department': '치과',
                'patient_name': f'환자{i+1}',
                'date': datetime.now().strftime('%Y-%m-%d')
            }
            
            try:
                # Generate medical scenario
                results = await generate_medical_scenario(
                    all_agents, scenario_params, logger
                )
                
                # Save results
                await save_results(
                    results, scenario_params['scenario_id'],
                    data_generator.output_dir, data_generator.agent_output_dir,
                    timestamp
                )
                
                logger.info(f"✅ Scenario {i+1}/{SCENARIO_COUNT} completed successfully")
                
            except Exception as e:
                logger.error(f"❌ Error generating scenario {i+1}: {str(e)}")
                continue
        
        logger.info(f"🎉 Medical data generation completed. Generated {SCENARIO_COUNT} scenarios")
        logger.info(f"📁 Output saved to: {data_generator.output_dir} and {data_generator.agent_output_dir}")


if __name__ == "__main__":
    asyncio.run(main())

