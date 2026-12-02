
import os
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM

# Load environment variables
load_dotenv()

# Configure Groq LLM
llm = LLM(
    model="groq/openai/gpt-oss-120b",
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0.5
)

# --------------------------------
# AGENT 1: RESEARCHER
# --------------------------------

researcher = Agent(
    role="Business Researcher",
    goal="Research business ideas and identify market trends",
    backstory=(
        "You are an experienced business researcher "
        "who identifies market opportunities and challenges."
    ),
    llm=llm,
    verbose=True
)

# --------------------------------
# AGENT 2: BUSINESS ANALYST
# --------------------------------

analyst = Agent(
    role="Business Analyst",
    goal="Analyze research and identify business opportunities",
    backstory=(
        "You are a professional business analyst "
        "who evaluates risks, strengths and opportunities."
    ),
    llm=llm,
    verbose=True
)

# --------------------------------
# AGENT 3: REPORT WRITER
# --------------------------------

writer = Agent(
    role="Business Report Writer",
    goal="Create a professional business research report",
    backstory=(
        "You are a professional writer who creates "
        "clear and structured business reports."
    ),
    llm=llm,
    verbose=True
)

# --------------------------------
# TASK 1: RESEARCH
# --------------------------------

research_task = Task(
    description=(
        "Research the business idea: {business_idea}. "
        "Identify the target customers, customer needs, "
        "market trends, and main competitors. "
        "Keep the research concise and focus on the "
        "10 most important findings. "
        "Separate verified facts from assumptions."
    ),
    expected_output="A concise research summary of around 500 words.",
    agent=researcher
)

# --------------------------------
# TASK 2: ANALYSIS
# --------------------------------

analysis_task = Task(
    description=(
        "Analyze the research provided to you. "
        "Identify the 5 strongest opportunities, "
        "main risks, challenges, revenue models, "
        "and practical recommendations. "
        "Avoid repeating the research."
    ),
    expected_output="A concise business analysis of around 500 words.",
    agent=analyst,
    context=[research_task]
)

# --------------------------------
# TASK 3: REPORT
# --------------------------------

report_task = Task(
    description=(
        "Create a professional business report based on "
        "the business analysis. Include an executive summary, "
        "market overview, opportunities, risks, recommendations, "
        "and conclusion. Keep the report concise."
    ),
    expected_output="A professional Markdown report of around 700 words.",
    agent=writer,
    context=[analysis_task],
    output_file="output/business_report_new.md"
)

# --------------------------------
# CREATE CREW
# --------------------------------

crew = Crew(
    agents=[researcher, analyst, writer],
    tasks=[research_task, analysis_task, report_task],
    process=Process.sequential,
    verbose=True
)

# --------------------------------
# RUN CREW
# --------------------------------

if __name__ == "__main__":

    idea = input("Enter your business idea: ")

    result = crew.kickoff(
        inputs={"business_idea": idea}
    )

    print("\n========== FINAL REPORT ==========")
    print(result)
