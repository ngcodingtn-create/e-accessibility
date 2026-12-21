# Derja e-Access

Ask about a Tunisian administrative procedure in **Derja**, Arabizi, Arabic or French, by **typing**, **signing** or
**speaking**. The app searches copies of official pages and answers in the same language, with its sources.

**Try it: https://derja-e-access.vercel.app** (Chrome or Edge)

![Home page: choose text, sign or voice, then ask](docs/images/home.jpg)

| Text | Sign | Voice |
|---|---|---|
| ![An answer with its official sources](docs/images/text.jpg) | ![Three signs recognised by the webcam](docs/images/sign.jpg) | ![The spoken question, to confirm](docs/images/voice.jpg) |
| Every answer cites its sources | You record your own signs, then sign your question. A drawing replaces the camera image here | It reads your question back, then speaks the answer |

## Run it on your computer

You need [Git](https://git-scm.com), [Node.js 24](https://nodejs.org) and Chrome or Edge.

```
git clone -b web/sign-voice https://github.com/ngcodingtn-create/e-accessibility.git
cd e-accessibility/services/web
npm install
npm run team
```

Open http://localhost:3000. Details and common problems: [QUICKSTART.md](QUICKSTART.md).

**Do I need a `.env` file or a key?** No. `npm run team` writes `.env.local` for you with one line, the address of our
deployed app, which does the searching and answering. Never share or commit real keys: this repository is public.

## Team T06: start here

**[Illustrated guide, in French](https://claude.ai/artifact/CHJdQFEx1L5s5EPL1o71PM)**: every step with screenshots.

| You want to | Open |
|---|---|
| Let an assistant do it with you, from install to finished videos | [ai_docs/team/GUIDE.md](ai_docs/team/GUIDE.md) |
| See the video rules and your part | [TEAM.md](TEAM.md) |

Paste this into Claude Code, or another coding assistant, in an empty folder:

```text
Je suis [PRÉNOM], de l'équipe T06.
Clone la branche web/sign-voice de https://github.com/ngcodingtn-create/e-accessibility
puis lis ai_docs/team/GUIDE.md et suis-le avec moi, étape par étape.
```

| Who | Part |
|---|---|
| Ayhem, Yassin | Sign language and voice |
| Ahmed Yassine (Belhaj) | Search in the documents (RAG) |
| Hamouda | Collecting the official documents |
| Youssef, Med Amine | Web application |
| Abdallah | Slides and report |

## How it works

```mermaid
flowchart LR
  T[Text] --> Q[Question]
  V[Voice] -->|speech to text| Q
  S[Sign] -->|hands to words, in the browser| Q
  Q --> R[Search by words<br>and by meaning]
  D[(902 official passages)] --> R
  R --> A[Answer in Derja<br>with its sources]
  A --> O1[Read it]
  A --> O2[Listen to it]
```

1. **Question.** Typed, spoken (Gemini writes it down) or signed (MediaPipe reads the hands, in the browser).
2. **Search.** 902 passages from 4 official sources, searched by words and by meaning, then merged.
3. **Answer.** Gemini answers only from the passages found, cites them, and says when it does not know.

On 19 test questions, the right procedure came first 84.2 % of the time and in the top three 94.7 %
([evaluation](services/web/reports/eval.md)).

**Limits.** It is a student project, not an official service. Sign mode recognises the signs you recorded, not the whole
language, and has not been measured with real users. The voice is Google's: the team's own
[VoxCPM Derja voice](https://huggingface.co/Code-Quasar/voxcpm-tn) is not connected yet.

## What is in the repository

| Folder | What |
|---|---|
| [services/web](services/web) | The app: pages, search, answers, voice, sign ([README](services/web/README.md)) |
| [services/sign](services/sign) | The Python sign recognizer and the research on generated signers |
| [ai_docs](ai_docs/README.md) | Documentation for people and coding assistants |
| [site](site) | The [project site](https://ngcodingtn-create.github.io/e-accessibility/), a review from October 2026 |

## Working rules

- `main` only receives reviewed pull requests. Work on your own branch.
- Never commit keys, `.env.local`, videos of people, or SooSL videos and models trained on them
  ([licence](https://www.soosl.net/help/en/index.html?Termsofuse.html)).
