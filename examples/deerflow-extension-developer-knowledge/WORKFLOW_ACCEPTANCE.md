# DeerFlow developer investigation workflow

This example composes the knowledge extension with DeerFlow's existing Lead
Agent, conditional native `task` delegation, HITL tool approval, and persistent thread checkpoint.
It adds no second agent runtime and does not modify the core `lead_agent` graph.

## Enable the workflow

1. Install the `developer-knowledge` extension and configure the existing
   `knowledge_search` tool as described in [README.md](README.md).
2. Add the skill at `skills/public/deerflow-issue-investigation/SKILL.md` to the
   skill path used by the Gateway. A source checkout using its default skills
   path already discovers this repository folder; restart Gateway after skill
   or extension changes.
3. Merge [workflow-config.example.yaml](workflow-config.example.yaml) into
   `config.yaml`. Preserve the configured database path, model profiles,
   installed extension, and existing tools. The configuration enables approval
   for every `bash` call and for the extension's `prepare_customer_reply` tool,
   and records subagent checkpoint history.
4. Confirm the root thread checkpointer uses file-backed SQLite or PostgreSQL
   before testing persistence across a Gateway restart. DeerFlow's optional
   *subagent checkpoint history* setting currently requires file-backed SQLite.
   Keep the database on persistent storage. Restart Gateway after changing
   startup-only settings.

## Acceptance walkthrough

Use a new thread, enable subagents for the run, and use a real repository
question whose evidence is present in the configured corpus. The primary
acceptance is that an uncertain RAG answer is routed to the engineer in
DeerFlow's native approval card. Command execution is a separate optional path.

1. **Conditional orchestration:** ask a simple, directly answered question and
   verify the Lead Agent answers without calling `task`. Then ask a problem with
   independent documentation and code-path questions; verify it delegates only
   those distinct tracks, reads their results, and checks their source paths.
2. **Uncertain answer review:** use a question whose retrieved evidence is
   incomplete, only provides related information, or does not support the
   generated draft. Verify that the native
   approval card shows the question, answer draft, reviewer concern, and
   retrieved evidence. Edit the answer, approve it, and verify that the resumed
   thread returns the edited answer exactly. Reject in a separate thread and
   verify that the draft is never represented as verified.
3. **Customer reply review:** ask for a customer-facing response. Verify the
   approval card shows the complete draft and citations before the tool runs.
   Edit the draft in the card, approve it, and verify the resumed thread returns
   the edited text as approved for the engineer to send. Reject in a separate
   thread and verify the tool does not return an approved result. No external
   message should be sent by this workflow.
4. **Optional command approval pause:** request a targeted test run. Verify the run pauses
   with a bash approval request before the command executes. The thread should
   be interrupted, with a pending approval visible in the UI.
5. **Optional command resume path:** approve in the same thread. Verify the investigation
   continues, the command runs once, and the final response reports its actual
   output. Checkpoint state alone is not proof that the command completed; use
   the tool receipt/result.
6. **Optional restart check:** pause at approval, restart Gateway, then inspect
   whether the pending approval and run can be resumed from the configured
   durable backend. Record this separately from ordinary pause/resume. If the
   approval or run state is unavailable, report that limitation rather than
   treating the saved checkpoint row as a successful recovery.

## What this demonstrates

- Retrieval metrics on TechQA remain the evidence for retrieval quality.
- Answer-review escalation, tool selection, delegation, approval enforcement,
  resume correctness, and grounded reporting are evaluated separately as
  workflow properties.
- The customer reply gate demonstrates a reviewable, editable approval checkpoint;
  it is not an outbound messaging integration.
- A `pytest` pass demonstrates the command's tested behavior, not by itself the
  correctness of the Agent's diagnosis.
- Subagent checkpoint history is retained for inspection. It is not an automatic
  child-agent retry/recovery mechanism.

The walkthrough is a local integration protocol, not a public benchmark score.
It avoids inventing a second QA dataset while checking DeerFlow-specific runtime
behavior that TechQA does not measure.
