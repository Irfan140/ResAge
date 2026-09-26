from src.utils.states import GenerateAnalystsState, InterviewState, ResearchGraphState, SearchQuery
from src.utils.objects import Perspectives, Analyst
from src.utils.models import llm
from src.utils.config import TAVILY_MAX_RESULTS
from langchain.messages import SystemMessage, HumanMessage
from src.utils.prompts import (
    analyst_instructions,
    question_instructions,
    answer_instructions,
    section_writer_instructions,
    report_writer_instructions,
    intro_conclusion_instructions,
    search_instructions,
)
from langchain_core.messages import get_buffer_string
from langchain_tavily import TavilySearch
from langgraph.types import interrupt


# nodes
_TITLE_TOKENS = {"dr", "prof", "mr", "ms", "mrs", "miss"}


def _genericize_analyst(analyst, index: int):
    """Rename an analyst to `Agent <n>` and update the description to match.

    The LLM writes descriptions referencing the name it invented
    (e.g. "Dr. Chen focuses..."), so every mention of the old name —
    full name plus first/last name parts — is replaced with the new one.
    """
    new_name = f"Agent {index + 1}"
    old_name = analyst.name or ""
    description = analyst.description or ""

    replacements = {old_name} if old_name else set()
    surname_tokens = []
    for token in old_name.split():
        clean = token.strip(".,")
        if clean.lower() in _TITLE_TOKENS or len(clean) <= 1:
            continue
        replacements.add(clean)
        surname_tokens.append(clean)

    # Titles are often attached only in the description ("Dr. Chen"),
    # so cover title+surname combos with and without the period.
    # Title+full-name goes first in length order, beating shorter parts.
    for title in ("Dr", "Prof", "Mr", "Ms", "Mrs", "Miss"):
        replacements.add(f"{title}. {old_name}")
        replacements.add(f"{title} {old_name}")
    for surname in surname_tokens:
        for title in ("Dr", "Prof", "Mr", "Ms", "Mrs", "Miss"):
            replacements.add(f"{title}. {surname}")
            replacements.add(f"{title} {surname}")

    for old in sorted(replacements, key=len, reverse=True):
        if old:
            description = description.replace(old, new_name)

    return analyst.model_copy(update={"name": new_name, "description": description})


def create_analysts(state: GenerateAnalystsState):

    """ Create analysts """

    topic=state['topic']
    max_analysts=state['max_analysts']
    human_analyst_feedback=state.get('human_analyst_feedback', '')

    # Enforce structured output
    structured_llm = llm.with_structured_output(Perspectives)

    # System message
    system_message = analyst_instructions.format(topic=topic,
                                                            human_analyst_feedback=human_analyst_feedback,
                                                            max_analysts=max_analysts)

    # Generate question 
    analysts = structured_llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content="Generate the set of analysts.")])

    # Use generic sequential names instead of LLM-generated ones
    # (descriptions are updated to match, so no stale names leak through)
    named_analysts = [
        _genericize_analyst(analyst, i)
        for i, analyst in enumerate(analysts.analysts)
    ]

    # Write the list of analysis to state
    return {"analysts": named_analysts}

def human_feedback(state: GenerateAnalystsState):
    feedback = interrupt({
        "question": "Are these analysts okay?",
        "analysts": [
            analyst.model_dump() if hasattr(analyst, "model_dump") else analyst
            for analyst in state.get("analysts", [])
        ],
        "instructions": "Return feedback to regenerate analysts, or return empty/perfect/continue to approve."
    })

    if feedback is None:
        return {"human_analyst_feedback": None}

    if isinstance(feedback, str):
        feedback = feedback.strip()

        if feedback == "":
            return {"human_analyst_feedback": None}

        if feedback.lower() in {"perfect", "continue", "approved", "yes"}:
            return {"human_analyst_feedback": None}

        return {"human_analyst_feedback": feedback}

    return {"human_analyst_feedback": None}

def dummy(state: GenerateAnalystsState):
    """ No-op node that should be interrupted on """
    return {}

def generate_question(state: InterviewState):
    """ Node to generate a question """

    # Get state
    analyst = state["analyst"]
    if isinstance(analyst, dict):
        analyst = Analyst.model_validate(analyst)
    messages = state["messages"]

    # Generate question
    system_message = question_instructions.format(goals=analyst.persona)
    question = llm.invoke([SystemMessage(content=system_message)]+messages)

    # Write messages to state
    return {"messages": [question]}

def save_interview(state: InterviewState):
    """ Save interviews """

    # Get messages
    messages = state["messages"]

    # Convert interview to a string
    interview = get_buffer_string(messages)

    # Save to interviews key
    return {"interview": interview}

def write_section(state: InterviewState):
    """ Node to answer a question """
    # Get state
    interview = state["interview"]
    context = state["context"]
    analyst = state["analyst"]

    if isinstance(analyst, dict):
            analyst = Analyst.model_validate(analyst)

    # Write section using either the gathered source docs from interview (context) or the interview itself (interview)
    system_message = section_writer_instructions.format(focus=analyst.description)
    section = llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f"Use this source to write your section: {context}")])

    # Append it to state
    return {"sections": [section.content]}

def generate_answer(state: InterviewState):

    """ Node to answer a question """

    # Get state
    analyst = state["analyst"]
    messages = state["messages"]
    context = state["context"]

    if isinstance(analyst, dict):
            analyst = Analyst.model_validate(analyst)

    # Answer question
    system_message = answer_instructions.format(goals=analyst.persona, context=context)
    answer = llm.invoke([SystemMessage(content=system_message)]+messages)

    # Name the message as coming from the expert
    answer.name = "expert"

    # Append it to state
    return {"messages": [answer]}

tavily_search = TavilySearch(max_results=TAVILY_MAX_RESULTS)

search_instructions_system_message = SystemMessage(content=search_instructions)

def _run_tavily_search(state: InterviewState):
    """ Shared web-search implementation used by both parallel search nodes. """

    # Search query
    structured_llm = llm.with_structured_output(SearchQuery)
    search_query = structured_llm.invoke([search_instructions_system_message]+state['messages'])

    # Search
    data = tavily_search.invoke({"query": search_query.search_query})
    if isinstance(data, dict):
        search_docs = data.get("results", [])
    elif isinstance(data, list):
        search_docs = data
    else:
        search_docs = []

     # Format
    formatted_search_docs = "\n\n---\n\n".join(
        [
            f'<Document href="{doc.get("url", "")}"/>\n{doc.get("content", "")}\n</Document>'
            for doc in search_docs
        ]
    )

    return {"context": [formatted_search_docs]}

# nodes (kept as two names so the interview graph can fan out parallel retrieval)
def search_web(state: InterviewState):
    """ Retrieve docs from web search """
    return _run_tavily_search(state)

def search_web2(state: InterviewState):
    """ Retrieve docs from web search (second parallel retrieval branch) """
    return _run_tavily_search(state)

def write_report(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report
    system_message = report_writer_instructions.format(topic=topic, context=formatted_str_sections)
    report = llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content=f"Write a report based upon these memos.")])
    return {"content": report.content}

def write_introduction(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)
    intro = llm.invoke([instructions]+[HumanMessage(content=f"Write the report introduction")])
    return {"introduction": intro.content}

def write_conclusion(state: ResearchGraphState):

    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections = "\n\n".join([f"{section}" for section in sections])

    # Summarize the sections into a final report

    instructions = intro_conclusion_instructions.format(topic=topic, formatted_str_sections=formatted_str_sections)
    conclusion = llm.invoke([instructions]+[HumanMessage(content=f"Write the report conclusion")])
    return {"conclusion": conclusion.content}

def finalize_report(state: ResearchGraphState):
    """ The is the "reduce" step where we gather all the sections, combine them, and reflect on them to write the intro/conclusion """
    # Save full final report
    content = state["content"]
    if content.startswith("## Insights"):
        content = content.strip("## Insights")
    if "## Sources" in content:
        try:
            content, sources = content.split("\n## Sources\n")
        except:
            sources = None
    else:
        sources = None

    final_report = state["introduction"] + "\n\n---\n\n" + content + "\n\n---\n\n" + state["conclusion"]
    if sources is not None:
        final_report += "\n\n## Sources\n" + sources
    return {"final_report": final_report}
