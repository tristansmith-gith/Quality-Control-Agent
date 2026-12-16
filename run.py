# debate
from debate import load_config, agent_respond, extract_answer, run_debate, majority_vote, judge_aggregate
from pathlib import Path

specifications = Path(__file__).with_name("specifications.txt").read_text(encoding="utf-8")

def llama_debate(claude_output):
    QUESTION = f"""Compare the vendor's proposed product display against the marketing team's specifications.
    
    MARKETING TEAM SPECIFICATIONS:
    {specifications}
    
    VENDOR'S PROPOSED DISPLAY:
    {claude_output}

    Identify all discrepancies, including missing, extra, or incorrect products and quantities. Explain whether the vendor's proposal satisfies the specifications. Do not invent information that is not present. Explain any uncertainty. Do not question the accuracy of the specifications."""
    
    config = load_config()
    single_response = agent_respond(QUESTION, 0, 1, [], config)
    
    single = extract_answer(single_response, "single", 1)
    final_answers, transcripts, calls = run_debate(QUESTION, config)
    judge_choice, judge_text = judge_aggregate(QUESTION, transcripts, config)
    return f"""FULL SINGLE RESPONSE
    {single_response}
    
    EXTRACTED SINGLE ANSWER
    {single}
    
    DEBATE FINAL ANSWERS
    {final_answers}
    
    MAJORITY VOTE
    {majority_vote(final_answers)}
    
    JUDGE AGENT
    {judge_choice}
    
    JUDGE EXPLANATION
    {judge_text}
    
    DEBATE MODEL CALLS
    {calls + 1}
    """