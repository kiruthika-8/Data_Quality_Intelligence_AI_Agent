import os

from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM

load_dotenv()


def analyze_quality(scores, overall_score):

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:

        return (
            "AI API key not configured. "
            "Please add GEMINI_API_KEY to .env."
        )

    llm = LLM(
        model="gemini/gemini-3.5-flash-lite",
        api_key=api_key
    )

    analyst = Agent(
        role="Data Quality Analyst",

        goal="Identify weak data quality dimensions",

        backstory=(
            "You are an expert in payment "
            "data quality and financial analytics."
        ),

        llm=llm,
        verbose=False
    )

    advisor = Agent(
        role="Data Quality Improvement Advisor",

        goal="Recommend practical data quality improvements",

        backstory=(
            "You help fintech companies "
            "improve transaction data reliability."
        ),

        llm=llm,
        verbose=False
    )

    analysis_task = Task(

        description=f"""
        Analyze these payment data quality scores:

        Overall score: {overall_score}

        Dimension scores: {scores}

        Identify the weakest dimensions.

        Explain the issues using only the provided scores.
        Do not invent transaction-level findings.
        """,

        expected_output=(
            "A concise analysis of dataset quality "
            "and weak dimensions."
        ),

        agent=analyst

    )

    recommendation_task = Task(

        description="""
        Based on the previous analyst's findings:

        1. Recommend practical improvements.
        2. Explain why they matter.
        3. Suggest preventive validation rules.

        Do not claim that records have been corrected.
        """,

        expected_output=(
            "A clear list of practical "
            "data quality recommendations."
        ),

        agent=advisor,

        context=[analysis_task]

    )

    crew = Crew(

        agents=[analyst, advisor],

        tasks=[
            analysis_task,
            recommendation_task
        ],

        process=Process.sequential,

        verbose=False

    )

    result = crew.kickoff()

    return str(result)