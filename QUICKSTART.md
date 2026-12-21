# Run Derja e-Access on your computer

You need [Node.js 24](https://nodejs.org) and Chrome or Edge. No Python, no database.

## Start (no keys needed)

1. Unzip the project and open a terminal in `services/web`.
2. Install (once):

   ```
   npm install
   ```

3. Create a file named `.env.local` in `services/web` with this single line (already there if you got the zip):

   ```
   API_BASE=https://derja-e-access.vercel.app
   ```

4. Start, then open http://localhost:3000

   ```
   npm run dev
   ```

The pages run on your computer and the answers come from our live site, so you need the internet.
**Voice needs the live site to have this version.** Until it is deployed, Text and Sign work and Voice shows an error.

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

Your recorded signs stay in your browser. To use Ayhem's 209-sign model, open «الإشارات متاعي» and choose the file
`tounes-sign-209.json`. Never publish or commit that file (SooSL licence).

## If something fails

| Problem | Fix |
|---|---|
| Camera or microphone blocked | Click the icon left of the address and allow it. Close Zoom, Meet or OBS if they hold the camera |
| The camera does not start | Check the internet: the first start downloads about 25 MB |
| A sign is not picked up | More light, step back, raise your hands clearly, then lower them |
| Port 3000 is taken | `npm run dev -- -p 3001` |
| The page opens but gives no answers | Check that `.env.local` is in `services/web`, then restart `npm run dev` |

## Run it fully on your own (with keys)

See [services/web/README.md](services/web/README.md): you need your own Google Cloud project, and a database or a local
index. Never commit `.env.local`.
