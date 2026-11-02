# System Architecture & Multi-Agent Design

## Tiered Memory System
1. Immutable Memory: Static identity graph defining Karim's academic standing, hardware constraints, and core persona.
2. Episodic Memory: Stored in ChromaDB running as a local persistent client. Collections include 'knowledge' for documents and 'episodes' for past dialogues and preference examples.
3. Volatile Memory: Short-term in-memory scratchpad for transient sub-tasks, cleared immediately upon task resolution.

## Specialized Agent Crew
The system decomposes complex instructions across four defined roles:
- Researcher: Discovers information across local memory, vector collections, and files.
- Planner: Formulates structured, validated step-by-step execution plans in JSON format.
- Executor: Executes whitelisted tools in sandboxed environments with strict timeouts.
- Critic: Evaluates tool outputs against the original goal, identifying flaws or triggering replanning.

## User Interface & Telemetry
A dual-window Streamlit interface provides clear operational separation: the left window displays real-time agent reasoning, typed event logs, and retrieval telemetry; the right window provides a distraction-free chat with citation grounding and feedback recording (stored in local SQLite database at data/twin.db).
All events flow through a typed EventBus emitting USER_INPUT, ROUTING, INGESTION, RETRIEVAL, AGENT_THOUGHT, PLAN, TOOL_CALL, and ERROR events.
