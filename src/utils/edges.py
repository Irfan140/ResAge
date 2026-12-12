from src.utils.config import MAX_NUM_TURNS
from src.utils.states import GenerateAnalystsState, InterviewState, ResearchGraphState
from typing import Literal
from langchain.messages import AIMessage
from langgraph.types import Send
from langchain.messages import HumanMessage

# edges
def should_continue(state: GenerateAnalystsState) -> Literal["create_analysts", "dummy"]:
    """ Return the next node to execute """

    # `human_feedback` normalizes approvals ("perfect", "continue", ...) to None,
    # so any truthy feedback here means "regenerate analysts".
    human_analyst_feedback=state.get('human_analyst_feedback', None)

    if human_analyst_feedback:
        return "create_analysts"

    # Otherwise end
    return "dummy"

def route_messages(state: InterviewState, name: str = "expert"):

    """ Route between question and answer """

    # Get messages
    messages = state["messages"]
    max_num_turns = state.get('max_num_turns', MAX_NUM_TURNS)

    # Check the number of expert answers
    num_responses = len([m for m in messages if isinstance(m, AIMessage) and m.name == name])

    # End if expert has answered more than the max turns
    if num_responses >= max_num_turns:
        return 'save_interview'

    # This router is run after each question - answer pair
    # Get the last question asked to check if it signals the end of discussion
    last_question = messages[-2]

    if "Thank you so much for your help" in last_question.content:
        return 'save_interview'
    return "ask_question"

def initiate_all_interviews(state: ResearchGraphState):
    """ This is the "map" step where we run each interview sub-graph using Send API """

    # Check if human feedback
    human_analyst_feedback=state.get('human_analyst_feedback')
    if human_analyst_feedback:
        # Return to create_analysts
        return "create_analysts"

    # Otherwise kick off interviews in parallel via Send() API
    else:
        topic = state["topic"]
        return [Send("conduct_interview", {"analyst": analyst,
                                           "max_num_turns": state.get("max_num_turns", MAX_NUM_TURNS),
                                           "messages": [HumanMessage(
                                               content=f"So you said you were writing an article on {topic}?"
                                           )
                                                       ]}) for analyst in state["analysts"]]
