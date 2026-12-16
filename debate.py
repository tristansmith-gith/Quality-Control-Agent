import requests
import json
import re
import traceback
from collections import Counter

def load_config(path="config.json"):
    with open(path) as f:
        return json.load(f)

def agent_respond(question, agent_id, round_num, peer_answers, config):
    """
    Generate one agent's response for the given round.
    round_num: 1-indexed
    peer_answers: list of (agent_id, full_response) from the previous round (empty for round 1)
    Returns the full response text.
    """
    schedule = config["debate"]["temperature_schedule"]
    temp = schedule[min(round_num - 1, len(schedule) - 1)]
    seed = config["debate"]["seed_base"] + agent_id * 100 + round_num
    if round_num == 1:
        # Independent first round
        user_content = (
            f"Question: {question}\n\n"
            f"Think through this carefully and provide your answer. "
            f"Your response MUST end with a separate line beginning with ANSWER:. "
            f"Include all required numerical results and discrepancies in that line. "
            f"Do not omit this line.\n"
            f"ANSWER: <your complete answer here>"
        )
    else:
        # Peer-informed revision round
        peer_section = "\n\n".join(
            f"Agent {pid} said:\n{ans}" for pid, ans in peer_answers
        )
        user_content = (
            f"Question: {question}\n\n"
            f"Here are the answers from the other agents in the previous round:\n\n"
            f"{peer_section}\n\n"
            f"Review their reasoning. You may revise your answer if you find their arguments convincing, "
            f"or maintain your position with a rebuttal. "
            f"End your response with a line in exactly this format:\n"
            f"ANSWER: <your answer here>"
        )
    messages = [{"role": "user", "content": user_content}]
    payload = {"model": config["model"], "messages": messages, "stream": False,
               "options": {"temperature": temp, "seed": seed}}
    try:
        response = requests.post(config["provider_url"], json=payload, headers=({"Authorization": f"Bearer {config['api_key']}"} if config.get("api_key") else {}), timeout=300)
        response.raise_for_status()
        return response.json()["message"]["content"]
    except Exception as e:
        print(f"[lab4:agent_respond:agent{agent_id}:round{round_num}] {e}")
        traceback.print_exc()
        raise


def extract_answer(response_text, agent_id, round_num):
    """
    Extract an answer from an agent's response.

    Priority:
    1. Explicit ANSWER: line.
    2. Clearly identifiable final-answer paragraph.
    3. None if no reliable answer can be identified.

    Returns the extracted answer string, or None.
    """

    if not response_text or not response_text.strip():
        print(
            f"[lab4:extract_answer] WARNING: Agent {agent_id}, "
            f"round {round_num}: empty response."
        )
        return None

    # First, look for an explicit ANSWER: line.
    answer_match = re.search(
        r"^\s*ANSWER:\s*(.+?)\s*$",
        response_text,
        re.IGNORECASE | re.MULTILINE
    )

    if answer_match:
        answer = answer_match.group(1).strip()

        # Ignore placeholder instructions.
        if answer and not answer.startswith("<your"):
            return answer

    # Second, look for a clearly labeled final answer.
    fallback_patterns = [
        r"(?:Final answer|Final conclusion)\s*:\s*(.+)",
        r"(?:Therefore|Thus),?\s+(.+)",
    ]

    for pattern in fallback_patterns:
        matches = re.findall(
            pattern,
            response_text,
            re.IGNORECASE
        )

        if matches:
            answer = matches[-1].strip()

            if answer:
                print(
                    f"[lab4:extract_answer] RECOVERED: Agent {agent_id}, "
                    f"round {round_num}: answer extracted without ANSWER: label."
                )
                return answer

    # No reliable answer found.
    print(
        f"[lab4:extract_answer] WARNING: Agent {agent_id}, "
        f"round {round_num}: no extractable answer found."
    )

    return None

def run_debate(question, config):
    """
    Run a full multi-agent debate.
    Returns (final_answers_by_agent, all_round_transcripts, total_calls).
    """
    num_agents = config["debate"]["num_agents"]
    num_rounds = config["debate"]["num_rounds"]
    total_calls = 0
    # round_answers[round][agent_id] = (full_response, extracted_answer)
    round_answers = {}
    for round_num in range(1, num_rounds + 1):
        print(f"\n=== Debate Round {round_num} ===")
        round_answers[round_num] = {}
        for agent_id in range(num_agents):
            # Peer responses: all agents from the previous round except self
            if round_num == 1:
                peer_answers = []
            else:
                peer_answers = [
                    (pid, data[0])
                    for pid, data in round_answers[round_num - 1].items()
                    if pid != agent_id
                ]
            response = agent_respond(question, agent_id, round_num, peer_answers, config)
            answer = extract_answer(response, agent_id, round_num)
            round_answers[round_num][agent_id] = (response, answer)
            total_calls += 1
            print(f"  Agent {agent_id}: ANSWER = {answer}")
    # Final answers from last round
    final_answers = {
        agent_id: data[1]
        for agent_id, data in round_answers[num_rounds].items()
        if data[1] is not None
    }
    return final_answers, round_answers, total_calls

def majority_vote(final_answers):
    """
    Return the most common answer among the agents.
    In case of a tie, return the answer that reached the top count first.
    """
    if not final_answers:
        return None
    # Counter.most_common(1) returns the first answer to reach the top count,
    # because ties keep the order in which answers were first inserted.
    return Counter(final_answers.values()).most_common(1)[0][0]

def judge_aggregate(question, round_answers, config):
    """
    Send every agent's final-round response to a separate judge call.
    Returns (chosen_answer, judge_response_text); chosen_answer is None if the judge gave no ANSWER: line.
    """
    num_rounds = config["debate"]["num_rounds"]
    candidates = "\n\n".join(
        f"Agent {agent_id} (ANSWER: {answer or '(no answer)'}):\n{response}"
        for agent_id, (response, answer) in round_answers[num_rounds].items()
    )
    user_content = (
        f"Question: {question}\n\n"
        f"Several agents debated this question. Here is each agent's final response:\n\n"
        f"{candidates}\n\n"
        f"You are the judge. Do not count votes. Choose the answer that is best supported by correct reasoning, "
        f"even if only one agent gave it. Explain your choice in one or two sentences, then end with a line "
        f"in exactly this format:\n"
        f"ANSWER: <the answer you choose>"
    )
    payload = {"model": config["model"], "messages": [{"role": "user", "content": user_content}], "stream": False,
               "options": {"temperature": config["critic_temp"], "seed": config["critic_seed"]}}
    try:
        response = requests.post(config["provider_url"], json=payload, headers=({"Authorization": f"Bearer {config['api_key']}"} if config.get("api_key") else {}), timeout=300)
        response.raise_for_status()
        judge_text = response.json()["message"]["content"]
    except Exception as e:
        print(f"[lab4:judge_aggregate:network] {e}")
        traceback.print_exc()
        raise
    return extract_answer(judge_text, "judge", num_rounds), judge_text