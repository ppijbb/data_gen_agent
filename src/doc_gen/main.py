#!/usr/bin/env python
import asyncio
import os
import sys

import datetime
import time
import random
import crewai.tools
from crewai.tools.structured_tool import CrewStructuredTool
from .crew import Crewagent
from .text_to_arrow import merge_agent_outputs_to_arrow  

#warnings.filterwarnings("ignore", category=SyntaxWarning, module="pysbd")

departments = [
    "Orofacial Pain and Oral Medicine",
    "Oral Pathology",
    "Oral and Maxillofacial Surgery",
    "Pediatric Dentistry",
    "Orthodontics",
    "Conservative Dentistry",
    "Prosthodontics",
    "Periodontics",
    "Advanced General Dentistry"
    ]
situations = [
    "a surgery", 
    "a medical consultation", 
    "discharge procedures", 
    "inpatient status check",
    "a dental checkup",
    "a regular dental checkup",
    "a dental treatment",
    "an esthetic dental procedure"
    ]

def get_today(date=(datetime.datetime.now() + datetime.timedelta(hours=9)).strftime("%Y%m%d")):
    return f"{int(date[:4])}/{int(date[4:-2]):02d}/{int(date[-2:]):02d}"

def log_execution_time(func):
    """
    Decorator that logs the execution time of a function.
    """
    def wrapper(*args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        end_time = time.time()
        print(f"\n\nFunction <{func.__name__}> executed in {end_time - start_time:.4f} seconds\n\n")
        return result
    return wrapper

def _run_iterations(inputs: dict, n: int, out_path: str, output_dirs: list[str]):
    for _ in range(n):
        Crewagent().crew().kickoff(inputs=inputs)
        table = merge_agent_outputs_to_arrow(
            output_dirs=output_dirs,
            out_path=out_path,
        )
        print(f"[PyArrow] rows={table.num_rows} columns={table.column_names} path={out_path}")
        if table.num_rows > 0:
            row0 = table.slice(0, 1)
            did = row0.column("dialogue_id")[0].as_py()
            stype = row0.column("summary_type")[0].as_py()
            msgs = row0.column("messages")[0].as_py()
            preview = str(msgs)[:200] + "..." if len(str(msgs)) > 200 else str(msgs)
            print(f"[PyArrow] sample dialogue_id={did!r} summary_type={stype!r} messages={preview!r}")


@log_execution_time
def run():
    """
    Run the crew; agent 생성 종료 시점에 생성된 데이터를 PyArrow로 자동 병합 저장.
    RUN_ITERATIONS=1 이면 1회만 실행 (테스트용).
    """
    inputs = {
        "department": random.choice(departments),
        "situation": random.choice(situations),
        "date": get_today(),
        "patient_name": "사용자1"
    }
    output_dirs = [d.strip() for d in os.environ.get("AGENT_OUTPUT_DIRS", "outputs").split(",") if d.strip()]
    out_path = os.environ.get("ARROW_OUTPUT_PATH") or "outputs/agent_outputs.arrow"
    n = int(os.environ.get("RUN_ITERATIONS", "2"))
    _run_iterations(inputs, n, out_path, output_dirs)
    # asyncio.run(
    # Crewagent().crew().kickoff_async(
    #     inputs=inputs))
    # while True:
    #     log_execution_time(
    #         Crewagent().crew().kickoff(inputs=inputs)
    #         )

@log_execution_time
def train():
    """
    Train the crew for a given number of iterations.
    """
    inputs = {
        "department": random.choice(departments),
        "situation": random.choice(situations),
        "date": get_today(),
        "patient_name": "김덕배"
    }
    try:
        Crewagent().crew().train(
            n_iterations=int(sys.argv[1]), 
            filename=sys.argv[2], 
            inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while training the crew: {e}")

@log_execution_time
def replay():
    """
    Replay the crew execution from a specific task.
    """
    try:
        Crewagent().crew().replay(
            task_id=sys.argv[1])

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")

@log_execution_time
def test():
    """
    Test the crew execution and returns the results.
    """
    inputs = {
        "department": random.choice(departments),
        "situation": random.choice(situations),
        "date": get_today(),
        "patient_name": "덴컴 테스트 유저"
    }
    try:
        Crewagent().crew().test(
            n_iterations=int(sys.argv[1]), 
            openai_model_name=sys.argv[2], 
            inputs=inputs)

    except Exception as e:
        raise Exception(f"An error occurred while replaying the crew: {e}")
