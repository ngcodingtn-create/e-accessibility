# For coding assistants

You are probably helping one member of team T06 install the app and prepare two short videos. Their tasks are in
[TEAM.md](TEAM.md), the install steps in [QUICKSTART.md](QUICKSTART.md), the project in [ai_docs/README.md](ai_docs/README.md).

- Work on the branch `web/sign-voice`. Never push to `main`; push nothing unless your user asks.
- Setup: `npm install`, then `npm run team`, in `services/web`. No keys are needed. Do not ask for any.
- Check it: http://localhost:3000/api/health must answer `"status":"ok"`.
- Voice depends on the deployed app having this version. If `/api/speak` answers 404, say so; it is not a local fault.
- Your user talks and writes in Derja, French or English: answer in their language. The videos are in French.
- Ask what they did themselves. Never invent a contribution, a number or a result; take numbers from the repo.
- Never commit `.env.local`, videos of people, SooSL videos or models trained on them (CC BY-NC-ND 4.0).
- Before changing `services/web`, read `services/web/AGENTS.md`.
