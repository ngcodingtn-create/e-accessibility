# Guide pour l'assistant d'un membre de l'équipe T06

Tu aides **une personne** de l'équipe à installer l'application, à comprendre sa partie et à préparer ses deux vidéos.
Avance étape par étape avec elle. Réponds dans sa langue (derja, français ou anglais) ; les vidéos sont en français.

**Règles**
- N'invente jamais une contribution, un chiffre ou un résultat. Prends les chiffres dans ce guide ou dans le rapport.
- Si une réponse de la personne contredit le dépôt ou le rapport, dis-le-lui et trouvez ensemble une phrase exacte.
- Ne demande aucune clé ni mot de passe : rien de cela n'est nécessaire.
- Ne pousse rien sur GitHub et ne touche pas à `main`.
- L'enregistrement et le dépôt des vidéos, c'est la personne qui les fait.

## Étape 1 : installer et lancer

1. Demande le prénom **et le nom** (pour les noms de fichiers), et **le PDF du rapport** : il n'est pas dans ce dépôt public,
   Med Amine l'envoie. La vidéo 1 doit le montrer, donc demande-le tout de suite.
   Regarde la date : les vidéos sont à déposer **avant le 22 décembre 2026** : visez le 21 au soir. L'exemple du devoir donne 18/20 pour un dépôt le 23, puis
   2 points de moins par jour. S'il reste peu de temps, passe vite à l'étape 3.
2. Vérifie `git --version` et `node --version` (24 conseillé, 22 minimum). S'il manque un outil, donne le lien :
   https://git-scm.com ou https://nodejs.org, puis fais ouvrir un nouveau terminal.
3. Dans `services/web` : `npm install`, puis `npm run team` en arrière-plan. Cette commande crée `.env.local` toute seule.
4. Vérifie que http://localhost:3000/api/health répond `"status":"ok"`. En cas de problème : [QUICKSTART.md](../../QUICKSTART.md).
5. L'installation bloque plus de 10 minutes ? Utilise https://derja-e-access.vercel.app : c'est la même application.

## Étape 2 : essayer les trois modes

Fais faire ces essais à la personne, dans Chrome ou Edge :

1. **Texte :** `chnowa lazemni bech na3mel passeport?` Ouvrir une source. Deux pages officielles donnent des montants de
   timbre différents : la réponse peut le signaler, c'est un bon exemple à montrer.
2. **Signe :** allumer la caméra, enregistrer « أنا », « جواز السفر » et « شنوا » (deux fois chacun, mains baissées entre deux),
   les refaire un par un, puis confirmer la question. Elle choisit elle-même ses gestes si elle ne connaît pas les signes,
   et le dit dans la vidéo.
3. **Voix :** cliquer le micro, poser la question, se taire, confirmer, écouter la réponse.

Les signes enregistrés restent dans ce navigateur, à cette adresse : il faut enregistrer la vidéo au même endroit.

## Étape 3 : comprendre sa partie

Explique d'abord le projet en cinq phrases, puis sa partie, avec les fichiers indiqués. Vérifie qu'elle peut l'expliquer
avec ses mots.

| Prénom | Partie | Dans le rapport | Fichiers à lire |
|---|---|---|---|
| Ayhem, Yassin | Langue des signes et voix (en binôme) | Chapitre 5, section 6.2 | `services/sign/README.md`, `ai_docs/sign/README.md`, `ai_docs/tts/README.md`, `services/web/lib/sign/` |
| Ahmed Yassine | Recherche documentaire (RAG) | Section 4.7, section 6.3 | `services/web/lib/retrieve.ts`, `services/web/lib/normalize.ts`, `services/web/reports/eval.md` |
| Hamouda | Collecte des documents | Sections 1.2 et 6.4 | `services/web/data/sources.json` (les 76 pages ; les textes du JORT n'y sont pas), `services/web/scripts/scrape.ts`, `services/web/docs/iort-recipe.md` |
| Youssef, Med Amine | Application web (en binôme) | Chapitre 4, section 6.5 | `services/web/README.md`, `services/web/app/page.tsx`, `services/web/app/api/chat/route.ts` |
| Abdallah | Présentation et rapport | Section 6.6 | `ai_docs/01_end_to_end.md`, `README.md` |

**Ce que le rapport attribue à chaque partie**
- **Signes et voix :** points clés MediaPipe sur quatre jeux de données ; reconnaisseur BiGRU de 209 signes ; sept méthodes
  pour générer d'autres signeurs et leur test ; jeu Tn-TTS et modèle VoxCPM Derja.
- **Recherche :** recherche par mots et par sens, fusion RRF, base Neon, traitement de l'arabizi, 22 questions de référence.
- **Collecte :** pages officielles des quatre sources ; textes du JORT enregistrés à la main, car le site
  fonctionne par session et ses adresses ne peuvent pas être rouvertes ; Idaraty exclu, car la copie est interdite sans
  permission.
- **Application :** interface de conversation avec citations, intégration de Gemini et de l'outil de recherche, prototype
  signes et voix, déploiement.
- **Présentation et rapport :** diaporama final, rédaction et mise en forme du rapport.

## Étape 4 : demander ce qu'elle a fait

Pose ces questions **une à la fois** :

1. Dans cette partie, qu'as-tu fait toi-même ?
2. Quel exemple concret peux-tu montrer ?
3. Quelle difficulté as-tu rencontrée, et comment l'as-tu réglée ?
4. Que ferais-tu ensuite ?

Écris seulement ce qu'elle répond. En binôme, dis « nous » pour le travail commun et « je » pour le sien.

## Étape 5 : écrire les deux textes

Phrases courtes, faciles à dire. Environ 130 mots par minute.

**Vidéo 1 : le rapport, 2 minutes maximum (240 mots au plus).** À l'écran : le rapport.

| Temps | Contenu |
|---|---|
| 0:00 – 0:30 | Prénom, équipe T06. Le problème et la valeur du projet |
| 0:30 – 1:15 | La conception, la réalisation, les résultats |
| 1:15 – 2:00 | Sa contribution : réponses de l'étape 4 |

**Vidéo 2 : le projet, 5 minutes (environ 500 mots, la démonstration prend du temps).** À l'écran : l'application, et le schéma
« How it works » du [README](../../README.md) sur GitHub pour le modèle conceptuel.

| Temps | Contenu |
|---|---|
| 0:00 – 1:00 | Problème, utilisateurs, valeur, impact |
| 1:00 – 2:00 | Modèle conceptuel : question → recherche → réponse avec sources, et pourquoi ces choix |
| 2:00 – 4:15 | Démonstration : Texte et une source, Signe, Voix. Écris l'action à faire à côté de chaque phrase |
| 4:15 – 5:00 | Limites, prochaine étape, conclusion |

**Faits autorisés**
- Problème : informations dispersées sur plusieurs portails, en arabe formel ou en français, peu accessibles aux personnes
  sourdes ou aveugles.
- Base : 4 sources officielles (Khadamet, SICAD, ministère de l'Intérieur, JORT), 76 pages et 3 textes juridiques,
  431 démarches, 902 passages.
- Résultats de recherche sur 19 questions : bonne démarche en premier dans 84,2 % des cas, dans les trois premières dans
  94,7 %. Le jeu est petit : c'est indicatif.
- Les 3 questions hors sujet ont toutes été repérées.
- Étude des signes, sur des signeurs jamais vus : 21,6 % (top-1) sans variantes, 24,4 % avec le cloneur par diffusion,
  28,7 % avec un seul vrai signeur de plus. Conclusion : il faut enregistrer de vraies personnes.
- Technique : Next.js, Gemini sur Vertex AI, Neon (PostgreSQL), MediaPipe, Vercel.

**À dire correctement**
- Le rapport décrit des signes **simulés**. Ils fonctionnent maintenant en direct dans l'application : c'est un ajout
  postérieur au rapport.
- Le mode Signe compare les gestes aux exemples enregistrés par la personne. Ce n'est pas toute la langue des signes
  tunisienne, et ce n'est pas le modèle de 209 signes.
- La voix est celle de Google. Le modèle VoxCPM de l'équipe existe, mais n'est pas branché.
- L'application n'a pas encore été testée avec des personnes sourdes ou aveugles, et n'est pas un service officiel.

Relis les textes avec la personne, puis enregistre-les dans un fichier **hors du dépôt**.

## Étape 6 : enregistrer et déposer

Pour les deux vidéos : écran partagé, webcam visible **en bas à gauche**, un seul fichier vidéo, jamais d'archive.

- Rapport : `CI2-2627-T06-NomPrenom-Report-Presentation-2min-AAAA-MM-JJ.mp4`
- Projet : `CI2-2627-T06-NomPrenom-Final-Individual-Video-AAAA-MM-JJ.mp4`

Donne-lui ses deux noms de fichiers complets, puis cette liste :

- [ ] Essai de 10 secondes : on entend la voix, on voit la webcam en bas à gauche
- [ ] La caméra marche à la fois dans l'application et dans l'enregistreur
- [ ] Les trois signes sont déjà enregistrés
- [ ] Notifications coupées, onglets privés fermés
- [ ] Vidéo 1 : 2 minutes ou moins. Vidéo 2 : environ 5 minutes
- [ ] Noms de fichiers vérifiés, puis les deux vidéos déposées dans leurs deux devoirs
