---
name: deerflow-issue-investigation
description: Use when a user asks to investigate a DeerFlow repository bug, runtime failure, configuration problem, or technical design question that needs evidence from project docs or source code.
---

# DeerFlow Issue Investigation

Investigate the repository before recommending a fix. Keep the work read-only until the user approves a command that can execute tests or change files.

## Workflow

1. **Classify the request.** Separate documentation questions from code-path diagnosis and test requests. For an issue that needs both independent tracks, delegate once to `docs_researcher` and once to `code_researcher`; for a narrow question, keep the work in the Lead Agent. Never repeat a completed delegation unless its result identifies one specific unresolved question.
2. **Gather evidence.** When `knowledge_search` is configured, treat it as the repository access path: the indexed corpus may not be mounted in the sandbox workspace. Search with the exact error text, configuration key, or source symbol; do not probe `/` or search generic workspace paths to locate an already indexed repository. Record exact repository-relative paths and relevant symbols. Treat subagent reports as leads until the Lead Agent checks the cited claims with a focused search.
3. **Delegate narrowly.** If the configured `docs_researcher` and `code_researcher` subagents are available, give each a distinct read-only question and request findings with file paths, symbols, and uncertainty. Do not delegate overlapping searches or shell execution. If either specialist is unavailable, continue with the tools available to the Lead Agent.
4. **Decide whether evidence is sufficient.** Reconcile docs and implementation. If retrieval is empty or the sources do not support the claim, refine the query once and search again. State what remains unknown instead of filling gaps from assumptions.
5. **Escalate an uncertain answer.** The grounding middleware submits the question, draft, reviewer concern, and retrieved excerpts through `request_answer_review` when it cannot verify the answer. The Gateway must require approval for this tool. In the native DeerFlow approval card, the engineer can edit, approve, or reject the draft. Let the card pause the thread; do not replace the draft with an unsupported answer or a generic refusal.
6. **Continue from the engineer's decision.** After approval or edit, return the exact approved draft. If rejected, state that it remains unverified and continue evidence gathering only when the engineer or user asks.
7. **Present a proposed verification command when relevant.** Explain which tests it exercises and what they can establish. Ask before execution when approval is not enforced by the host.
8. **Run only after command approval.** With HITL enabled, invoke the appropriate command tool and let DeerFlow pause for approval. Do not route the command through another tool or subagent to bypass that gate. After approval, run the smallest relevant test command and retain its recorded output.
9. **Report the result.** Reuse completed investigation results; do not restart the whole search. Distinguish the engineer-reviewed answer from a command-verified diagnosis, and state any gap between a passing test and the original user issue.

10. **Prepare a customer reply only when requested.** After reconciling the evidence, write a concise, cited customer-facing draft. Call `prepare_customer_reply` only when the support engineer asks to prepare a customer response. This is separate from answer review; the tool does not send email, chat, or any other external message.
11. **Keep deliverables in chat.** Do not write investigation reports, customer replies, or other files unless the user explicitly requests a file. Do not call `write_file`, `str_replace`, or `present_files` for an ordinary investigation or reply draft.

## Investigation boundaries

- Use at most two subagents for one investigation, and only for independent read-only work.
- Keep test commands scoped to the affected package or behavior.
- A checkpoint proves that execution state was saved; it does not prove that an interrupted tool completed. Verify tool receipts and outputs before reporting side effects.
- Subagents are conditional investigators, not a mandatory two-agent chain. The Lead Agent owns synthesis and verifies their source-backed reports.
- Customer reply approval is a separate checkpoint boundary from command approval. Approval applies to the displayed draft, and the extension only returns the approved text for a support engineer to send.
- Uncertain answer review is a user-facing checkpoint in the answer path. It presents the draft and evidence in DeerFlow's native approval card; it does not send the answer externally.
- A subagent checkpoint is historical evidence, not automatic recovery. The Lead Agent's thread checkpoint is the resume boundary for approval pauses.
- Do not claim that an issue is fixed from retrieval evidence alone. A proposed fix and a verified fix are different outcomes.

## Final response

Structure the report as:

1. **Finding** — confirmed cause or the narrowest supported conclusion.
2. **Evidence** — exact source paths and what each establishes.
3. **Verification** — approved command, actual outcome, or “not run”.
4. **Next step** — one bounded follow-up if evidence remains incomplete.
