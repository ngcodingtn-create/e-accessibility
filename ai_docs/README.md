# ai_docs

Instructions for the AI coding agents working on this repository. Humans can read them too; they are the shared source of truth for scope, interfaces and conventions.

**Helping a member of team T06 install the app or prepare their videos?** Follow [team/GUIDE.md](team/GUIDE.md); you do not need the rest.

To work on the code, read in this order:

1. [00_project_overview.md](00_project_overview.md): what the whole system is, who owns what, and the rules every agent follows.
2. [01_end_to_end.md](01_end_to_end.md): the plan from the project site next to what is actually built and running (the `services/web` chat app, its data pipeline, Vercel, Neon and Vertex AI setup), one question traced through the code, and every place where docs and reality disagree.
3. The folder for your workstream:
   - [rag/](rag/): knowledge base and retrieval (owner: **Belhaj**)
     - [AGENT_PROMPT.md](rag/AGENT_PROMPT.md): the prompt to start the agent with
     - [PLAN.md](rag/PLAN.md): goal, documents, design and parallel work plan for the minimal prototype
     - [API.md](rag/API.md): the HTTP interface the Derja LLM calls (do not change it without asking)
     - [background_research.md](rag/background_research.md): optional; sources and reasoning for later milestones

   - [tts/](tts/): Derja speech synthesis (owner: **Ayhem**)
     - [README.md](tts/README.md): everything done so far — the VoxCPM2 fine-tune, the Tn-TTS dataset, measured statistics, gaps and next steps
     - [API.md](tts/API.md): the proposed HTTP interface for synthesis

   - [sign/](sign/): Tunisian Sign Language (owner: **Ayhem**)
     - [README.md](sign/README.md): the real-time isolated-sign recognizer (209 SooSL signs), the datasets, and the "synthetic signers" research with its held-out results

Med Amine's workstreams (LLM / ASR / UI / MLOps) will get their own folders here.
