import re
from functools import partial
import time
from html import escape

from src.utils.citations import append_sources, prepare_memos, validate_memo, validate_body
from src.utils.states import GenerateAnalystsState, InterviewState, ResearchGraphState, SearchQuery
from src.utils.objects import Perspectives, Analyst
from src.utils.models import get_llm, get_search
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

    # Match whole names once so "Li" leaves "Linux" intact and "Agent"
    # cannot replace text introduced by a previous substitution.
    if old_name.strip():
        names = sorted(replacements, key=len, reverse=True)
        pattern = r"(?<!\w)(?:" + "|".join(map(re.escape, names)) + r")(?!\w)"
        description = re.sub(pattern, new_name, description)

    return analyst.model_copy(update={"name": new_name, "description": description})


def create_analysts(state: GenerateAnalystsState):

    """ Create analysts """

    topic=state['topic']
    max_analysts=state['max_analysts']
    human_analyst_feedback=state.get('human_analyst_feedback', '')

    # Enforce structured output
    structured_llm = get_llm().with_structured_output(Perspectives)

    # System message
    system_message = analyst_instructions.format(topic=topic,
                                                            human_analyst_feedback=human_analyst_feedback,
                                                            max_analysts=max_analysts)

    # Generate question 
    analysts = structured_llm.invoke([SystemMessage(content=system_message)]+[HumanMessage(content="Generate the set of analysts.")])

    if not analysts or not analysts.analysts:
        raise ValueError("The model returned no analysts. Try again with a more specific topic.")

    # Use generic sequential names instead of LLM-generated ones
    # (descriptions are updated to match, so no stale names leak through)
    named_analysts = [
        _genericize_analyst(analyst, i)
        for i, analyst in enumerate(analysts.analysts[:max_analysts])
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
    question = get_llm().invoke([SystemMessage(content=system_message)]+messages)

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

def _draft(messages, validate):
    """Repair one bad draft before LangGraph checkpoints the node output."""
    for attempt in range(2):
        response = get_llm().invoke(messages)
        try:
            validate(response.content)
            return response.content
        except ValueError as exc:
            if attempt:
                raise ValueError(f"Invalid citations. Resume to retry this step. {exc}") from exc
            messages = [*messages, response, HumanMessage(
                content=f"Rewrite the entire draft and correct this issue. {exc}"
            )]


def write_section(state: InterviewState):
    """ Node to answer a question """
    # Get state
    interview = state["interview"]
    context = "\n\n---\n\n".join(dict.fromkeys(state["context"]))
    analyst = state["analyst"]

    if isinstance(analyst, dict):
            analyst = Analyst.model_validate(analyst)

    system_message = section_writer_instructions.format(focus=analyst.description)
    request = HumanMessage(content=(
        "Use the interview to identify key findings. Cite only the source documents.\n\n"
        f"Interview\n{interview}\n\nSource documents\n{context}"
    ))
    section = _draft(
        [SystemMessage(content=system_message), request],
        partial(validate_memo, documents=state["context"]),
    )
    return {"sections": [section]}


def generate_answer(state: InterviewState):

    """ Node to answer a question """

    # Get state
    analyst = state["analyst"]
    messages = state["messages"]
    context = "\n\n---\n\n".join(dict.fromkeys(state["context"]))

    if isinstance(analyst, dict):
            analyst = Analyst.model_validate(analyst)

    # Answer question
    system_message = answer_instructions.format(goals=analyst.persona, context=context)
    answer = get_llm().invoke([SystemMessage(content=system_message)]+messages)

    # Name the message as coming from the expert
    answer.name = "expert"

    # Append it to state
    return {"messages": [answer]}


search_instructions_system_message = SystemMessage(content=search_instructions)

def _search_results(query: str):
    """Tavily can return provider exceptions in an error field."""
    for attempt in range(3):
        try:
            data = get_search().invoke({"query": query})
            if isinstance(data, dict) and "error" in data:
                error = data["error"]
                raise error if isinstance(error, Exception) else ValueError(str(error))
            results = data.get("results") if isinstance(data, dict) else data
            if not isinstance(results, list):
                raise ValueError("Invalid result format")
            return results
        except Exception as exc:
            status = getattr(getattr(exc, "response", None), "status_code", None)
            match = re.match(r"Error (\d{3}):", str(exc))
            if match:
                status = int(match[1])
            transient = (status in (408, 429) or 500 <= (status or 0) < 600
                         or (status is None and isinstance(exc, OSError)))
            if not transient or attempt == 2:
                detail = f"HTTP {status}" if status else type(exc).__name__
                raise RuntimeError(f"Tavily search failed ({detail}).") from exc
            time.sleep(2 ** attempt)


def search_web(state: InterviewState):
    """Generate one search query per interview turn."""

    # Search query
    structured_llm = get_llm().with_structured_output(SearchQuery)
    search_query = structured_llm.invoke([search_instructions_system_message]+state['messages'])

    if not search_query or not search_query.search_query.strip():
        raise ValueError("The model returned an empty search query.")
    results = _search_results(search_query.search_query.strip())

    documents = []
    for result in results:
        if not isinstance(result, dict) or not result.get("url") or not result.get("content"):
            continue
        url = escape(result["url"])
        content = escape(result["content"], quote=False)
        documents.append(f'<Document href="{url}">\n{content}\n</Document>')
    if not documents and not state.get("context"):
        raise RuntimeError("No usable search evidence. Resume to retry the search.")
    return {"context": documents}


def write_report(state: ResearchGraphState):
    # Full set of sections
    sections = state["sections"]
    topic = state["topic"]

    # Concat all sections together
    formatted_str_sections, sources = prepare_memos(sections)

    # Summarize the sections into a final report
    system_message = report_writer_instructions.format(topic=topic, context=formatted_str_sections)
    report = _draft(
        [SystemMessage(content=system_message), HumanMessage(content="Write a report based upon these memos.")],
        partial(validate_body, sources=sources),
    )
    return {"content": report, "report_sources": sources}


def _write_summary(state, part):
    memos, _ = prepare_memos(state["sections"])
    instructions = intro_conclusion_instructions.format(topic=state["topic"], formatted_str_sections=memos)
    text = _draft(
        [SystemMessage(content=instructions), HumanMessage(content=f"Write the report {part}")],
        partial(validate_body, sources=None),
    )
    return {part: text}


def write_introduction(state: ResearchGraphState):
    return _write_summary(state, "introduction")


def write_conclusion(state: ResearchGraphState):
    return _write_summary(state, "conclusion")


def finalize_report(state: ResearchGraphState):
    """Move the consolidated sources after the conclusion."""
    content = re.sub(r"\A## Insights[ \t]*\r?\n", "", state["content"])
    parts = re.split(r"(?m)^## Sources[ \t]*\r?$", content, maxsplit=1)
    final_report = "\n\n---\n\n".join(
        [state["introduction"], parts[0].strip(), state["conclusion"]]
    )
    if "report_sources" in state:
        final_report = append_sources(final_report, state["report_sources"])
    elif len(parts) == 2 and parts[1].strip():
        final_report += "\n\n## Sources\n" + parts[1].strip()
    return {"final_report": final_report}
