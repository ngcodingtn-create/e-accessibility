# IORT gazette search: what worked on 2026-11-20

Site: `http://www.iort.gov.tn/WD120AWP/WD120Awp.exe/CONNECT/SITEIORT` (WebDev 12 app, Arabic UI).
Every page lives in a server session: URLs look like `.../WD120Awp.exe/CTX_<session>/<PageName>/SYNC_<n>`.
Almost every link is `javascript:{_JSL(_PAGE_,'<control>','<target>','','')}`, which posts the page form
with `WD_BUTTON_CLICK_=<control>`. You have to click through; URLs are not bookmarkable.

About 17 server requests were made in this run. No PDF or download link was clicked.

## Click path that worked

1. Home page > «البحث في الرائد الرسمي» > page `RechercheJORT` (tabs across the top).
2. Tab «بحث معمق» (link control `A31`) > page `RechercheTexte`.
3. Fill the structured fields (ids = names):
   - `A9` select «الصنف»: value 1 = empty, 2 = قانون, 3 = مرسوم, 4 = أمر, 5 = قرار, 6 = رإي.
     Organic laws (قانون أساسي) are filed under قانون.
   - `A8` select «السنة»: options are labelled with the year (2026 down to 1956). Select by label;
     the option value is an index (2026 = 2, 2015 = 13, 1975 = 53).
   - `A6` text «العدد» (text number). Leave empty to list every text of that type and year.
   - `A3` text «تاريخ النص» (not used).
   - `A11` select «سنة الرائد», `A13` text «عدد الرائد», `A7` text «تاريخ الرائد» (not used).
   - `A27` select «الوزارة», `A29` select «المجلات القانونية ومجموعات نصوص» (not used; `A14`/`A26` and
     `A28`/`A17` are hidden copies of the same lists for the other languages).
4. Click «بحث» = link control `A40` (an image link, `a[name=A40]`). `A39` is «إلغاء» (reset).
5. Results page: URL `.../PageRechercheAvance/SYNC_<n>`. 20 rows per page, sorted by number, descending.
   Per row `i` (1..20 on each page):
   - `div#_<i>_A10`: type label.
   - `a[name=A2]`: the title, tooltip «استشارة كامل النص». Its href is
     `javascript:_PAGE_.A1.value=<i>;javascript:{_JSL(_PAGE_,'A2','_blank','','')}`: it opens the text in a NEW window.
   - `a[name=A16]`: full-text flag. «ليس هنالك نص كامل» = no HTML text; «لغتان» = two languages;
     «ثلاث لغات» = three languages.
   - `a[name=A15]` «التنقيحات» (amendments list, `_blank`; not tested).
   - `a[name=A18]` «PDF-نص» (PDF, `_self`; NOT clicked).
   - Hidden inputs: `A1` (selected row), `A1_DEB`, `_A1_OCC` (rows on the page).
   - Pagination: plain GET links labelled `2`, `3`, `>`, `>>`:
     `.../PAGERechercheMulticriteresResultat/SYNC_<n>?WD_ACTION_=SCROLLTABLE&ZR_RechercheArijMulti=<offset>` (offset 20, 40, ...).
     Clicking them works. Row indexes restart at 1 on each page.
6. Text page: URL `.../PAGERechercheMulticriteresResultat/SYNC_<n>`, plain HTML (no PDF, no image).
   - Metadata inputs (by name): `A14` text year, `A12` type, `A9` number, `A13` text date (dd/mm/yyyy),
     `A15` ministry, `A11` first page, `A16` last page, `A4` gazette year, `A5` gazette number, `A6` gazette date.
   - Body: `td#tzA21` (class `Texte`). `innerText` gives the whole law.
   - Buttons: `A22` «التنقيحات» (not tested), `A7` «تحميل عن بعد» (download; NOT clicked).
   - Browser "back" returns to the results page, and again to the search form (pages are served from cache).

## How the text page was actually opened in this run

The title link targets `_blank`, and the Claude Browser pane blocks windows opened by automation, so the click did nothing.
The site's own function was called with the target changed to the same tab, through the page's JS console:

```js
_PAGE_.A1.value = <row>; _JSL(_PAGE_, 'A2', '_self', '', '');
```

That is the same form post as the link, only without the new window. In Playwright the plain click should work:
`const [popup] = await Promise.all([page.waitForEvent('popup'), page.click('a[name=A2] >> nth=<row-1>')])`, then read
`popup.locator('#tzA21').innerText()`.

## Text availability

- Texts from 2015 and 2024: full Arabic text as HTML on the text page (3 captured).
- Law 75-40 (1975): row flagged «ليس هنالك نص كامل». Only the «PDF-نص» link is offered. Not fetched.
- The hidden option list of `A25` reads «النص الكامل للرائد الرسمي ابتداء من سنة 2000», so expect HTML text from 2000 on only.
  Not verified for years between 2000 and 2014.
- The first gazette page's footnote («الأعمال التحضيرية») sits in the middle of the body where the page break was. Left as is.
- `loi-organique-2024-22-cin-modif-ar.txt` has one paragraph per line; the two other files keep the blank lines between paragraphs. Same wording as the page.

## What did NOT work

- Keyword search: the keyword box `A22`, its operator `A23` (يحتوى / يساوي) and its scope `A25`
  (فهرس الرائد الرسمي / النص الكامل ابتداء من سنة 2000) exist in the «بحث معمق» page but are `visibility:hidden`.
  They were left alone. Only the structured search (type, year, number) was used.
- Clicking the title link normally (new window blocked by the browser pane, see above).
- `GET .../PageRechercheAvance/SYNC_<n>?A2`: returns the search form, not the text.
- «Français» link (`M32`) on the text page: the click changed nothing, the text stayed Arabic. No French text was captured.
  Switching language probably has to be done on the home page before searching (not tested).
- Not tested: home-page «استشارة كامل النص» and «المجلات القانونية ومجموعات نصوص», tab «البحث عن النص», the «التنقيحات» lists.

## Not done (run stopped at the time limit)

Not looked up at all: Law 93-27 of 22 March 1993 (CIN) and Law 99-18 of 1 March 1999 amending it, Law 57-3 of 1 August 1957
(civil status), Law 98-77, Organic Law 2004-6, Organic Law 2017-45 of 7 June 2017 (cited by 2024-23 as the latest earlier
passport amendment), and anything on the criminal record extract (بطاقة عدد 3). The pre-2000 ones will most likely be PDF only.

The browser tab was shared with another session (a local dev app was loaded into it mid-run), so history-based "back"
navigation is unreliable in the shared pane. A scripted run should use its own browser context.
