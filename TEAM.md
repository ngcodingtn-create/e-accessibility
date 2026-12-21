# Équipe T06 : ce que chacun doit faire

1. Installer l'application : [QUICKSTART.md](QUICKSTART.md).
2. L'essayer : une question en Texte, une en Signe, une en Voix.
3. Enregistrer **deux vidéos individuelles** et les déposer.

Le rapport et le diaporama ne sont pas ici : le dépôt est public et ils contiennent des images du dictionnaire SooSL.
Demandez-les à Med Amine.

## Les deux vidéos

À déposer **avant le 22 décembre 2026**. Chaque jour de retard retire 2 points sur 20.
Pour les deux : écran partagé, webcam visible **en bas à gauche**, une seule vidéo, pas d'archive.

| | Rapport | Projet (pré-capstone) |
|---|---|---|
| Durée | 2 minutes maximum | 5 minutes |
| À montrer | Le rapport d'équipe | L'application en marche |
| Contenu | Problème et valeur · conception et réalisation · **votre contribution** | Problème, utilisateurs, valeur · modèle conceptuel et choix · **démonstration** et suite |
| Nom du fichier | `CI2-2627-T06-NomPrenom-Report-Presentation-2min-AAAA-MM-JJ.mp4` | `CI2-2627-T06-NomPrenom-Final-Individual-Video-AAAA-MM-JJ.mp4` |

### Plan pour 2 minutes

| Temps | À l'écran | À dire |
|---|---|---|
| 0:00 – 0:30 | Couverture, introduction | Les démarches sont en arabe formel ou en français, dispersées, peu accessibles aux personnes sourdes ou aveugles |
| 0:30 – 1:15 | Architecture, résultats | 902 passages officiels, recherche hybride, réponse en derja avec ses sources. Bonne démarche première dans 84,2 % des cas, dans les trois premières dans 94,7 % (19 questions) |
| 1:15 – 2:00 | Votre partie du chapitre 6 | Ce que **vous** avez fait, un exemple précis, une difficulté |

### Plan pour 5 minutes

| Temps | À l'écran | À dire ou à faire |
|---|---|---|
| 0:00 – 1:00 | Page d'accueil | Le problème, à qui l'application sert, ce qu'elle change |
| 1:00 – 2:00 | Schéma d'architecture | Question → recherche dans les pages officielles → réponse en derja qui cite ses sources |
| 2:00 – 4:15 | Application | Texte : `chnowa lazemni bech na3mel passeport?`, puis ouvrir une source. Signe : trois signes, confirmer la question. Voix : poser une question, écouter la réponse |
| 4:15 – 5:00 | Application ou schéma | Les limites et la suite |

### À dire correctement

- Le rapport décrit une reconnaissance des signes **simulée**. Depuis, elle fonctionne en direct dans l'application, avec les
  signes que chacun a enregistrés lui-même. Dites que c'est un ajout postérieur au rapport.
- L'application compare vos signes à **vos** exemples. Elle ne comprend pas toute la langue des signes tunisienne.
- La voix de l'application est une voix de synthèse de Google. Le modèle VoxCPM de l'équipe existe, mais n'y est pas branché.
- Ne présentez comme votre travail que ce que vous avez fait.

### Avant d'enregistrer

- [ ] L'application répond, et vos trois signes sont déjà enregistrés (deux fois chacun)
- [ ] La webcam reste visible en bas à gauche pendant toute la vidéo
- [ ] Notifications coupées, onglets privés fermés
- [ ] La webcam peut servir à la fois à l'application et à l'enregistreur (essayez avant ; sinon, ouvrez l'enregistreur en premier)
- [ ] Durée et nom du fichier vérifiés

## Votre partie

| Membre | Axe | À montrer | Dans le dépôt | Reste à faire |
|---|---|---|---|---|
| Ayhem, Yassin | Langue des signes et voix | Le mode Signe ; le reconnaisseur de 209 signes ; l'étude des générateurs de variantes ; le modèle VoxCPM Derja | [services/sign](services/sign), [ai_docs/sign](ai_docs/sign/README.md), [ai_docs/tts](ai_docs/tts/README.md) | Enregistrer de vrais signeurs, évaluer la voix par des auditeurs |
| Ahmed Yassine | Recherche (RAG) | Une réponse et ses sources ; la mesure des trois modes de recherche | [lib/retrieve.ts](services/web/lib/retrieve.ts), [lib/normalize.ts](services/web/lib/normalize.ts), [reports/eval.md](services/web/reports/eval.md) | Élargir et faire relire les questions de référence |
| Hamouda | Collecte des documents | La page « المصادر » ; les quatre sources ; pourquoi Idaraty est exclu | [data/sources.json](services/web/data/sources.json), [scripts/scrape.ts](services/web/scripts/scrape.ts), [docs/iort-recipe.md](services/web/docs/iort-recipe.md) | Mise à jour périodique, dates de validité |
| Youssef, Med Amine | Application web | Les trois modes ; le téléphone ; le déploiement | [app](services/web/app), [README](services/web/README.md) | Limiter les appels, tests automatiques |
| Abdallah | Présentation et rapport | La structure du rapport ; comment les résultats ont été vérifiés | [ai_docs/01_end_to_end.md](ai_docs/01_end_to_end.md) | Mettre à jour les documents après les nouveautés |

## Le faire avec un assistant de code

Ouvrez Claude Code (ou un autre assistant) dans un dossier vide et collez ceci, avec votre prénom :

```text
Je suis [PRÉNOM], de l'équipe T06.
Clone la branche web/sign-voice de https://github.com/ngcodingtn-create/e-accessibility
Lis AGENTS.md, QUICKSTART.md et TEAM.md.
1. Installe et lance l'application (npm install puis npm run team dans services/web), puis vérifie qu'elle répond.
2. Explique-moi simplement le projet, puis ma partie avec les fichiers qui la concernent.
3. Demande-moi ce que j'ai fait moi-même, une question à la fois. N'invente rien.
4. Écris mes deux textes en français, à lire à voix haute : 2 minutes (rapport) et 5 minutes (projet).
5. Donne-moi les noms exacts de mes deux fichiers et la liste à vérifier avant d'enregistrer.
Ne pousse rien sur GitHub et ne modifie pas main.
```
