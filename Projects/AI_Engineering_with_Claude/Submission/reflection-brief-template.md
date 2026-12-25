# Reflection Brief — Harness Engineering Capstone

**Name:** IDRIS ISAH
**Date:** 21/12/2026

**Environment**

- Model(s):
- OS / Python:
- Approx. API spend:

---

## Part 1 — Per-system

### System 1 — Agentic loop

1. **Loop control.** Quote the `stop_reason` sequence from one trace. Name the file and function that decides continue-vs-stop, and how.

`{"turn": 4, "stop_reason": "end_turn", "tool_calls": [], "latency_ms": 1648.2, "input_tokens": 4914, "output_tokens": 53}`
The `stop_reason` sequence from the trace file `runs/20261221_155144/traces/claim_02_stolen_bike.jsonl` shows `"stop_reason": "end_turn"` at turn 4. The function that decides continue-vs-stop is `loop.run()` in `claims_intake/loop.py`, which checks the LLM response `response.stop_reason` and determines whether to continue processing or stop when `stop_reason` is `"end_turn"`.

2. **Anti-pattern.** Name one anti-pattern `test_antipatterns.py` checks for. What would break in your run if the loop used it?

No integer-literal iteration cap as the primary stopping mechanism. If the loop used this anti-pattern, it could lead to infinite loops or premature termination of claim processing, as the loop would not have a reliable way to determine when to stop based on the model's output, potentially causing unprocessed claims and failed test cases. `test_no_integer_literal_iteration_cap_in_loop() `
in `tests/test_antipatterns.py` checks for this anti-pattern by asserting that the loop does not rely on a hard-coded iteration limit.

3. **Tool design.** Pick two tools with overlapping inputs.
Tools: `route_to_adjuster` and `escalate_to_human`

How do the descriptions prevent misrouting?

**Descriptions** are the only text the model read when chosing a tool. They prevent missrouting by saying when each tool should be used. For example, `route_to_adjuster` and `escalate_to_human` clearly specify the conditions under which it should be used .`escalate_to_human` is for claims that require human intervention due to complexity or special circumstances - "escalate this claim to a human reviewer when classification confidence is below 0.6 after classification or when the claim cannot be routed safely". 
while `route_to_adjuster` is intended for claims that can be handled by an adjuster, for any classification confidence above 0.6 and that can be routed safely - "Route this claim to the matching adjuster queue."Call this exactly once when classification confidence is at least 0.6 and severity has been assessed.".
These decriptions helps the model prevents misrouting by ensuring that the agent selects the appropriate tool.

What did a structured tool error let the agent do that a generic string would not?
```python
def _err(category: str, retryable: bool, message: str) -> str:
    return json.dumps(
        {
            "is_error": True,
            "error_category": category,
            "is_retryable": retryable,
            "message": message,
        }
    )
```

A structured tool error, such as `_err`,` is a JSON object indicating the specific reason for failure (error message, retryability, category). This well-defined structure provides the agent with detailed information needed to make informed decisions about next steps, whereas a generic string error would not provide enough context for the agent to determine whether to retry, escalate, or route differently.

4. **Your numbers.** Quote the turn count and cost for one claim. How does it differ from the README sample, and why?
Turn count: 4, Cost: $0.0022 for claim_02_stolen_bike.

In the README sample, there is no turn count and cost for claim_02_stolen_bike or any other claims respectively. However, I ran the system two times, the turn count and cost are the same but vary in elapsed time, 8.6 vs 8.4 is how much time the model processes each claim.

### System 2 — Context strategy

5. **The reduction.** From `budget.json`: baseline tokens, assembled tokens, reduction %. Which section dominates the assembled context, and why keep it verbatim?
The **active issue** (Payment-method Update) dominates, as the figures (21374) in budget.json for run 20261222-091824 show:
| Section | Tokens | Share of 22,776 tokens |
|---------|--------|------------------------|
| active | 21374 | **93.8%** |
| resolved_subscription | 592 | 2.6% |
| resolved_refund | 561 | 2.5% |
| case_facts | 270 | 1.2% |

It is kept verbatim because it contains critical information about the customer's payment method update, which is essential for accurately resolving the support request. Preserving this section ensures that the model has access to all relevant details without losing context or introducing errors through summarization.

6. **Summarize vs preserve.** State the rule for what gets summarized vs kept byte-exact, citing your per-section token numbers.
The rule for summarization vs preservation is based on the issue state - Only resovled issues get compressed, the active issue is preserved verbatim.

If an issue is resolved, its decision-relevant facts have settled (amounts, IDs, statuses, dates), so I summarize its narrative and copy those facts into a structured case-facts block. If an issue is still active, I keep it byte-exact, because the resolution is still being worked out and any turn could matter. In run 20261222-091824 the assembled context is 22,776 tokens, 56.49% below the 52,347-token baseline. The verbatim active section is 21,374 tokens (93.8% of the total). The two resolved issues went from 16,357 and 15,836 input tokens to summaries of 561 and 592. The case-facts block is 270 tokens. So nearly all the savings come from resolved narrative, and the one section left uncompressed is the one that is still changing.

7. **Facts block.** Compare `eval.jsonl` to `eval_control.jsonl`. Which question regressed, and what does that prove?
Question 6 regressed.
With case facts, the model answered **payment_update_status**: `in_progress`. In the control `eval_control.jsonl`, with the block stripped, it said the status was "unknown" and cited the wrong token "cancelled_with_prorated_refund". in_progress appears only in the `case-facts` block, since the active issue describes its state in prose and the summaries omit it. This shows the block holds facts that neither the summaries nor the verbatim section provide, at a cost of about 270 tokens (Q1's prompt was 22,871 tokens with the block and 22,608 without). Q1 passed in both runs because the refund summary kept $22.14, so the block is redundant for some facts but essential for others.

### System 3 — Claude Code config

8. **Path-scoped rules.** Quote the glob frontmatter from one rule file. Why is it better than a directory-level CLAUDE.md for cross-cutting conventions?
```
---
description: Conventions for test files (co-located *.test.ts and *.test.tsx)
paths:
  - "**/*.test.tsx"
  - "**/*.test.ts"
---
```
The glob frontmatter in the rule file allows for more granular control over which files the rules apply to, regardless of their directory structure. This is better than a directory-level CLAUDE.md because it can enforce conventions across multiple directories and file types (.tsx and .ts), ensuring that all test files, no matter where they are located in the project, adhere to the same standards. This cross-cutting approach helps maintain consistency and reduces the risk of rule violations in different parts of the codebase.


9. **Forked skill.** Quote the `context: fork` and `allowed-tools` lines. What does running forked + read-only buy you? What breaks without it?
`---
name: deploy-check
description: Run read-only pre-deployment validation in a forked sub-agent and report a single pass/fail summary back to the main session
context: fork
argument-hint: "[target-branch] (defaults to main)"
allowed-tools:
  - Read
  - Grep
  - Glob
  - Bash(git status:*)
  - Bash(git diff:*)
  - Bash(git log:*)
  - Bash(git rev-parse:*)
  - Bash(git ls-files:*)
  - Bash(gh pr view:*)
  - Bash(gh pr checks:*)
---`
`context: fork` and `allowed-tools` lines indicate that the skill runs in a forked context with read-only access to the repository. Running forked + read-only allows the skill to perform pre-deployment validation without modifying the main session or the repository state. It ensures that any intermediate outputs, such as file lists or diffs, do not clutter the main session, and only the final pass/fail summary is returned. Without this setup, running the checks directly in the main session could lead to unintended side effects, such as accidental file modifications or exposure of sensitive information, and would make it harder to isolate and interpret the results of the validation process.

10. **Scope.** From the validator output: project-level vs user-level scope. Give one example of each from this config.
**Project-level scope**: The validator checks for the presence and correctness of the `.claude/rules/` directory, which contains path-scoped rules that apply to the entire project. For example, it verifies that the `tests.md` rule file is correctly formatted and applies to all test files across the project.
**User-level scope**: The validator checks for the correct configuration of the `~/.claude/skills/deploy-check-for-me` skill, ensuring that it has the appropriate `allowed-tools` and `context: fork` settings. This is specific to the user's environment (local or virtual sandbox) and ensures that the skill can be executed correctly without affecting the main session or other users' workflows. For example, it verifies that the skill can run `git status` and `git diff` commands without requiring write access to the repository, which is a user-level concern. Thus, these files are not version-controlled.

### System 4 — Orchestration

11. **Push work down.** Defects the SQL query returned vs warm-tier total. Name the indexed query. Why does the model never see the full history?
The indexed query is WarmStore.defects_since in warm.py: SELECT * FROM defects WHERE ts > ? ORDER BY ts DESC LIMIT ?. EXPLAIN QUERY PLAN shows SEARCH defects USING INDEX idx_defects_ts (ts>?), so SQLite jumps to the cutoff instead of scanning the table. The warm tier holds 40 defects in total. A normal shift's --since (default 8 hours ago) returns only the new rows, capped at LIMIT 50, and the model sees just those plus the small hot state. The database does the time filtering, so no Python-side filtering of the history is needed, and the full history stays in SQLite. Prompt size then follows the shift's new defects, not the lifetime total, and the history can grow without making each run more expensive.


12. **Crash recovery.** The resume-vs-fresh decision and its staleness threshold (`recovery.py`). Why is a fresh start with an injected summary sometimes more reliable than resuming?
`recovery.decide()` returns:
 - fresh if the manifest has no steps
 - fresh if the run is already complete
 - resume if the last manifest step is at most 30 minutes old (STALE_RESUME_THRESHOLD_MINUTES)
 - fresh otherwise
The 30 minutes is about 1/16 of an 8-hour shift, so a resume stays inside the same working set. A fresh start with an injected summary is sometimes more reliable because a stale partial run is built on outdated assumptions. New defects have arrived, thresholds may have changed, and any in-flight intermediate results may no longer be valid. A fresh run rebuilds from the current hot state plus the findings the manifest already captured, passed in as a short summary. That keeps the verified conclusions and drops the stale working context.

13. **Small state.** Byte size of your `hot_state.json`. Why does the budget matter for a system run once per shift, indefinitely?
`data/hot_state.json` is 1,022 bytes, about 20% of the 5,120-byte budget (HOT_STATE_BYTE_BUDGET in `state.py`). The budget matters because the system runs once per shift and never stops. The hot state is read into every shift's prompt (build_rich_prompt), so any growth per run is paid on every later run. The budget is enforced when the state is saved, which rejects an oversized state. The pipeline also trims alerts before it saves (_trim_to_budget), and recent_defect_hashes is capped at 20 entries. The cost of every run therefore stays flat no matter how many shifts have passed

---

## Part 2 — Synthesis

*Graded on connecting two or more systems. Cite a named file/artifact from each.*

14. **Three layers.** Point to a file/artifact for each layer and justify.
    → Model:
    → Harness:
    → Orchestration:

15. **Deterministic vs prompt.** Cite one behavior guaranteed in code (terminal tool, read-only allowlist, atomic write, byte budget) and one guided by prompt. When is each right?
    → 

16. **Context, two faces.** Compare context management in System 2 (intra-session) and System 4 (cross-session) with cited numbers from both. Same principle, different mechanism — how?
    → 

17. **Reliability you can't see in one run.** Name one behavior a test guarantees that a single successful run would not reveal. Why does it matter before shipping?
    → 

18. **Blast radius.** Pick one system. What's the blast radius if it misbehaves, and what's the kill switch? Ground it in that system's tools, enforcement points, and state.
    → 

---

## Part 3 — Honest assessment

19. **What broke.** One thing that failed first try in your environment, and how you fixed it. (If nothing, what you checked to be sure.)
    → 

20. **What you'd change.** One architectural decision you'd make differently, grounded in what you observed.
    → 
