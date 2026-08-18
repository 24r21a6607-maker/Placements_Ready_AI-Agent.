%%writefile app.py

import os
import requests

from fastapi import FastAPI
from pydantic import BaseModel, Field

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableLambda

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.tools import DuckDuckGoSearchResults
from langchain.agents import create_agent
from langserve import add_routes


# ============================================================
# 1. LLM
# ============================================================

GOOGLE_API_KEY = os.environ.get("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise RuntimeError(
        "GOOGLE_API_KEY is not set. "
        "Please add GOOGLE_API_KEY to your environment variables."
    )

llm = ChatGoogleGenerativeAI(
    model="gemma-4-31b-it",
    google_api_key=GOOGLE_API_KEY,
    temperature=0.3,
)


# ============================================================
# 2. Search Engine
# ============================================================

search_engine = DuckDuckGoSearchResults()


# ============================================================
# 3. Tools
# ============================================================

@tool
def job_search(role: str) -> str:
    """Search the web for current job openings matching a given role."""

    query = f"{role} job openings India 2026"

    try:
        return search_engine.invoke(query)
    except Exception as e:
        return f"Job search failed: {str(e)}"


@tool
def skill_gap_analysis(role: str, resume_text: str) -> str:
    """Compare the student's resume skills against the requirements of a target role."""

    prompt = (
        f"You are a technical recruiter.\n\n"
        f"Student resume:\n{resume_text}\n\n"
        f"Target role: {role}\n\n"
        f"Analyze the resume against the target role.\n"
        f"List:\n"
        f"1. Skills the candidate already has\n"
        f"2. Skills the candidate is missing\n"
        f"3. Most important skills to learn first\n\n"
        f"Be concise and use bullet points."
    )

    try:
        response = llm.invoke(prompt)

        if hasattr(response, "content"):
            return response.content

        return str(response)

    except Exception as e:
        return f"Skill gap analysis failed: {str(e)}"


@tool
def project_ideas(missing_skills: str) -> str:
    """Suggest 3 practical project ideas to help a student build missing skills."""

    prompt = (
        f"Suggest 3 practical, resume-worthy project ideas that would help "
        f"a student learn and demonstrate these missing skills:\n\n"
        f"{missing_skills}\n\n"
        f"For each project provide:\n"
        f"- Project name\n"
        f"- One-line description\n"
        f"- Main technologies to use"
    )

    try:
        response = llm.invoke(prompt)

        if hasattr(response, "content"):
            return response.content

        return str(response)

    except Exception as e:
        return f"Project idea generation failed: {str(e)}"


@tool
def github_check(github_username: str) -> str:
    """Check a student's GitHub profile for recent public repository activity."""

    url = (
        f"https://api.github.com/users/"
        f"{github_username}/repos?sort=updated&per_page=5"
    )

    try:
        response = requests.get(
            url,
            timeout=10,
            headers={
                "Accept": "application/vnd.github+json"
            }
        )

        if response.status_code != 200:
            return (
                f"Could not fetch GitHub data for user: "
                f"{github_username}. "
                f"GitHub returned status {response.status_code}."
            )

        repos = response.json()

        if not repos:
            return "No public repositories found."

        summary = []

        for repo in repos:
            name = repo.get("name", "Unknown")
            language = repo.get("language", "N/A")
            updated_at = repo.get("updated_at", "")

            if updated_at:
                updated_at = updated_at[:10]

            summary.append(
                f"{name} "
                f"(language: {language}, updated: {updated_at})"
            )

        return "Recent repositories:\n" + "\n".join(summary)

    except requests.RequestException as e:
        return f"GitHub request failed: {str(e)}"


# ============================================================
# 4. Register Tools
# ============================================================

tools = [
    job_search,
    skill_gap_analysis,
    project_ideas,
    github_check,
]


# ============================================================
# 5. Career Agent
# ============================================================

career_agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=(
        "You are a Placement-Ready AI Career Agent for engineering students.\n\n"

        "Given a student's resume, target role, and GitHub username, "
        "help the student become placement-ready.\n\n"

        "You should:\n"
        "1. Find matching job openings.\n"
        "2. Analyze the student's skill gaps.\n"
        "3. Suggest practical projects for missing skills.\n"
        "4. Check the student's GitHub activity.\n\n"

        "Use multiple tools when necessary before producing the final answer.\n\n"

        "End your response with a clear structured summary containing:\n"
        "- Target role\n"
        "- Job opportunities\n"
        "- Existing skills\n"
        "- Missing skills\n"
        "- Recommended projects\n"
        "- GitHub analysis\n"
        "- Recommended next steps"
    ),
)


# ============================================================
# 6. Request Schema
# ============================================================

class CareerAgentInput(BaseModel):
    resume_text: str = Field(
        ...,
        description="Full text extracted from the student's resume PDF"
    )

    target_role: str = Field(
        ...,
        description="Role the student is targeting, "
                    "for example Machine Learning Engineer"
    )

    github_username: str = Field(
        ...,
        description="Student's GitHub username"
    )


# ============================================================
# 7. Extract Final Agent Response
# ============================================================

def extract_final_text(agent_result: dict) -> str:

    messages = agent_result.get("messages", [])

    for msg in reversed(messages):

        if msg.__class__.__name__ != "AIMessage":
            continue

        content = getattr(msg, "content", "")

        # Normal string response
        if isinstance(content, str) and content.strip():
            return content

        # Gemini/LangChain block-style response
        if isinstance(content, list):

            for block in content:

                if isinstance(block, dict):

                    if block.get("type") == "text":

                        text = block.get("text", "")

                        if text and text.strip():
                            return text

    return "No final response was generated."


# ============================================================
# 8. Run Career Agent
# ============================================================

def run_career_agent(payload: CareerAgentInput) -> dict:

    query = (
        f"My target role is '{payload.target_role}'.\n"
        f"My GitHub username is '{payload.github_username}'.\n\n"

        f"Here is my resume:\n"
        f"{payload.resume_text}\n\n"

        f"Please:\n"
        f"1. Find relevant job openings.\n"
        f"2. Analyze my skill gaps.\n"
        f"3. Suggest practical projects.\n"
        f"4. Check my GitHub activity.\n"
        f"5. Give me a clear placement preparation plan."
    )

    try:

        result = career_agent.invoke(
            {
                "messages": [
                    HumanMessage(content=query)
                ]
            }
        )

        tool_calls_made = []

        for msg in result.get("messages", []):

            if hasattr(msg, "tool_calls") and msg.tool_calls:

                for tc in msg.tool_calls:

                    if isinstance(tc, dict):
                        tool_name = tc.get("name")

                        if tool_name:
                            tool_calls_made.append(tool_name)

        return {
            "student_role": payload.target_role,
            "github_username": payload.github_username,
            "tools_used": tool_calls_made,
            "final_summary": extract_final_text(result),
        }

    except Exception as e:

        return {
            "student_role": payload.target_role,
            "github_username": payload.github_username,
            "tools_used": [],
            "final_summary": f"Agent execution failed: {str(e)}",
        }


# ============================================================
# 9. LangChain Runnable
# ============================================================

career_chain = RunnableLambda(run_career_agent)


# ============================================================
# 10. FastAPI Application
# ============================================================

app = FastAPI(
    title="Placement-Ready AI Career Agent",
    description="AI agent for job search, skill gap analysis, projects, and GitHub analysis.",
    version="1.0.0",
)


# ============================================================
# 11. Home Endpoint
# ============================================================

@app.get("/")
def home():

    return {
        "message": "Placement-Ready AI Career Agent is running!",
        "playground": "/career-agent/playground/",
        "docs": "/docs",
        "health": "/health",
    }


# ============================================================
# 12. Health Endpoint
# ============================================================

@app.get("/health")
def health():

    return {
        "status": "healthy"
    }


# ============================================================
# 13. LangServe Route
# ============================================================

add_routes(
    app,
    career_chain,
    path="/career-agent",
    playground_type="default",
)


# ============================================================
# 14. Run Server
# ============================================================

if __name__ == "__main__":

    import uvicorn

    port = int(os.environ.get("PORT", 8000))

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=port,
    )
