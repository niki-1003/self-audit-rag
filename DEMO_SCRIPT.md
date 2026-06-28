# Demo script (5 minutes)

## Opening (30 seconds)
"Most AI systems that answer questions from documents have a hidden problem — 
they have no idea when their retrieval fails. They pull chunks, generate an 
answer, and move on — even when what they retrieved was bibliography noise 
that tells the LLM nothing. This system fixes that."

## Query page (1 minute)
- Ask: "What are the limitations of Large Language Models?"
- Point to the 4/5 score in green
- "Every query automatically gets scored by a second LLM call that 
  judges whether the retrieved chunks actually supported the answer."

## Analytics page (1 minute)
- Show the score over time chart
- "You can see early queries scoring 2/5 — that's when citation chunks 
  were contaminating retrieval. The system flagged them."
- Show flagged queries page briefly

## Live demo page (2 minutes)
- Select the limitations question
- Click "Run query" — show the before score
- Click "Improve index" — show what got removed
- Click "Run query again" — show the after score
- Point to the before/after metrics
- "Same question, same pipeline — the score improved because the system 
  automatically detected and removed the chunks that were causing failures."

## Closing (30 seconds)
"The architecture is fully modular — the extractor handles PDFs, 
HTML, and images. The cleaner works on any source. The improvement 
cycle runs automatically every 5 queries or on demand. 
And the entire stack is free and open source."