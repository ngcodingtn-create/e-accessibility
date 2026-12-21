# Run Derja e-Access on your computer

You need [Git](https://git-scm.com), [Node.js 24](https://nodejs.org) and Chrome or Edge.
No keys, no Python, no database. Your tasks and the video rules are in [TEAM.md](TEAM.md).

## Start

```
git clone -b web/sign-voice https://github.com/ngcodingtn-create/e-accessibility.git
cd e-accessibility/services/web
npm install
npm run team
```

Then open http://localhost:3000 and keep the terminal open. Next time, only `npm run team` is needed.

The work is on the branch `web/sign-voice`; `main` is not changed. `npm run team` creates `.env.local`, which makes the
answers come from our deployed app, so you need the internet.

**Voice needs the deployed app to have this version.** If Voice shows an error, it has not been updated yet: tell
Med Amine. Text and Sign work either way.

## Try the three modes

**Text (كتابة):** type `chnowa lazemni bech na3mel passeport?`

**Voice (صوت):** click the microphone, allow it, ask in Derja, then stop talking. Check the text and press «إي، ابعث».
The answer is read aloud.

**Sign (إشارة):**

1. Click «شعّل الكاميرا» and allow the camera. Stay far enough for your shoulders and hands to be visible.
2. Click a word (for example «أنا»), make its sign, then put your hands down. Do it twice, until ✓ appears.
3. Record at least «أنا», «جواز السفر» and «شنوا».
4. Sign them one by one, hands down between signs. When the app is not sure, it offers words to choose from.
5. Click «كمّلت، أكتب السؤال», check the question, then send it.

Your camera images never leave your browser, and your recorded signs stay in it.

## If something fails

| Problem | Fix |
|---|---|
| `npm.ps1 cannot be loaded` (Windows PowerShell) | Use the Command Prompt (`cmd`) instead, or type `npm.cmd` in place of `npm` |
| `git` or `npm` is not recognized | Install it, then open a **new** terminal |
| `Missing script: team` | You are on `main`: run `git switch web/sign-voice` |
| Camera or microphone blocked | Click the icon left of the address and allow it. Close Zoom, Meet or OBS if they hold the camera |
| The camera does not start | Check the internet: the first start downloads about 25 MB |
| A sign is not picked up | More light, step back, raise your hands clearly, then lower them |
| Port 3000 is taken | `npm run team -- -p 3001` |
| The page opens but gives no answers | Check the internet, delete `.env.local`, then run `npm run team` again |

## Run it fully on your own (with keys)

See [services/web/README.md](services/web/README.md): you need your own Google Cloud project, and a database or a local
index. Never commit `.env.local`.
