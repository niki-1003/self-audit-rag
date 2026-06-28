from groq import Groq
import json

client = Groq()

JUDGE_PROMPT = """You are evaluating whether retrieved text chunks were useful for answering a question.

Question: {question}

Retrieved chunks:
{chunks}

Generated answer: {answer}

Score the retrieval quality on a scale of 1-5:
1 = Chunks are completely irrelevant, answer is hallucinated
2 = Chunks are mostly irrelevant, answer barely uses them
3 = Chunks are partially relevant, answer uses some of them
4 = Chunks are mostly relevant, answer is well grounded
5 = Chunks are highly relevant, answer is fully supported by them

Respond in JSON only, no preamble, no markdown, no backticks:
{{
  "score": <1-5>,
  "reason": "<one sentence why>",
  "weakest_chunk": "<first 50 chars of the least useful chunk>",
  "used_chunks": <number of chunks actually used in the answer>
}}"""

def audit_retrieval(question, retrieved_chunks, answer):
    chunks_text = "\n\n".join([
        f"Chunk {i+1} (source: {c['source']}):\n{c['text'][:300]}"
        for i, c in enumerate(retrieved_chunks)
    ])

    prompt = JUDGE_PROMPT.format(
        question=question,
        chunks=chunks_text,
        answer=answer
    )

    response = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": prompt}],
        max_tokens=300,
        temperature=0.1
    )

    raw = response.choices[0].message.content.strip()

    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        # Model sometimes wraps in backticks despite instructions
        start = raw.find('{')
        end = raw.rfind('}') + 1
        if start != -1 and end != 0:
            return json.loads(raw[start:end])
        else:
            # Fallback so the app never crashes on a bad audit response
            return {"score": 0, "reason": "audit parse failed", "weakest_chunk": "", "used_chunks": 0}