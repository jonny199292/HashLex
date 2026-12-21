# Plan: experiment „Hierarchical Logical Tables” în ai-model-test

## Context
Proprietarul vrea să testeze practic ideile din `ai-model.md`: tabele logice pe nivele (`1` → `11` → `111`) cu chei hash deterministe, context (unități, precedență, intenție), fallback și flux rezidual; poză → dots RGBA cuantizate; module 3D snap + addons + out_rules. Scopul NU e un „înlocuitor de LLM”, ci o bancă de probă care arată cu teste unde ideea ține și unde crapă. Folderul `ai-model-test` există și e gol. Node v26 și cargo 1.100 sunt instalate.

Decizii: **toate cele 3 direcții, pe etape**; **JS acum (Node + o pagină HTML), Rust mai târziu**. Zero dependențe (fără npm install). Fiecare etapă: cod + teste care trec + README actualizat, apoi aștept „OK” înainte de etapa următoare.

## Structură
```
ai-model-test\
  README.md            # idee, cum rulezi, rezultate pe etape, limite găsite
  PLAN.md              # copia acestui plan + bifare pe etape
  src\core.js          # nucleu comun
  src\mathctx.js       # etapa 1: expresii cu context
  src\dots.js          # etapa 2: logica dots (fără DOM, testabilă în Node)
  src\modules3d.js     # etapa 3: snap + addons + out
  web\dots.html        # vizualizare poză → dots (încarcă src/dots.js)
  tests\run.mjs        # runner minimal propriu (node:assert), fără framework
  tests\cases\*.json   # cazuri: valid, unit-mismatch, precedence, conflict, fallback, expected-fail
  bench\*.mjs          # coliziuni hash, viteză lookup
```

## Etapa 0: nucleu comun (`src/core.js`)
- `fnv1a32` + hash 64-bit (două FNV cu seed diferit sau FNV-1a 64 pe BigInt) → cheie `(mask, hash)`; masca ca număr de nivele (+ string `"111"` doar pentru afișare).
- `LogicalTable`: `train(tokens, action, {priority, ctx})`, `lookup` cu **cel mai lung match + fallback explicit** `111 → 11 → 1`, rezultat `{value, level, trace[]}` (de ce a ales: lanțul de chei).
- **Verificare coliziuni**: fiecare intrare păstrează și contextul brut; la lookup se compară (interning exact), coliziunea se numără, nu se ignoră.
- **Conflicte**: două reguli pe aceeași cheie → prioritate, apoi specificitate (mască mai lungă), altfel `AMBIGUOUS`.
- **Flux rezidual**: `runChain(state, tables[])` unde fiecare tabelă întoarce `{delta, confidence}` și starea devine `state + delta`; tabelă fără match → delta 0. Buget de eroare: oprire dacă încrederea cumulată scade sub prag.
- Teste: determinism (același input → aceeași cheie/rezultat de 1000 ori), fallback, conflict, coliziune forțată (hash trunchiat la 8 biți ca să apară), reziduu cu tabelă necunoscută = no-op.

## Etapa 1: tabele logice pe matematică cu context (`src/mathctx.js`)
- Tokenizer → normalizare (`12` → `NUM`, `12 lei` → `QTY:RON`, `30 min` → `QTY:TIME_MIN`).
- Reguli în tabelă pe forma normalizată (`NUM + NUM`, `QTY:X + QTY:X`), acțiunea aplicată pe valorile reale.
- **Shift-reduce** fără `eval()`: `2 + 3 * 4` → reduce `3*4` întâi (precedență ca regulă în tabelă, nivel `111` verifică `next_op`), paranteze cu stivă.
- Unități: `12 lei + 30 MB` → `REJECT unit_mismatch`; `1 h + 30 min` → conversie prin regula de conversie, sau `NEEDS_CONVERSION` dacă lipsește.
- Intenție: `a * b` în `geometry` → `arie (m²)`, în `budget` → `cost`; schimbă unitatea de ieșire.
- Cazuri `tests/cases/math.json`: ~20, inclusiv **expected-fail** (expresie nouă neacoperită → `NO_RULE`, nu un număr fals).

## Etapa 2: poză → dots RGBA → chei logice (`src/dots.js` + `web/dots.html`)
- Logică pură pe `Uint8ClampedArray` (testabilă în Node cu imagini sintetice generate în cod): grid `step`, cuantizare RGB pe `levels`, A = importanță din gradient (80/160/255), prag.
- Separare ca în document: `ShaderDotBuffer` (Float32Array poziție/normală + Uint32 rgba) ≠ cheie logică (bucket normală, bucket culoare, mască, hash). Poziția nu intră în cheie.
- L1 = un dot (`layer|rgb_bucket`), L2 = pereche vecină (diferență cuantizată, aceeași culoare/tranziție), L3 = tipar (colț, muchie dreaptă, contur închis).
- Teste: imagine sintetică pătrat/cerc; **aceeași formă mutată sau cu luminozitate +5% → aceleași chei L1/L3** (stabilitate); zgomot mic nu schimbă hash-ul; un colț e recunoscut ca L3 `corner`.
- `web/dots.html`: pagina din document (încărcare poză, slidere step/levels/prag) + listă de chei L1–L3 și numărul de tipare găsite. Se deschide direct din disc (fără server).

## Etapa 3: module 3D snap + addons + out (`src/modules3d.js`)
- Schema JSON din document (id, mask, hash, anchor, ports, out_rules, addons).
- Evaluator: out_rules → snap pe port compatibil (rol opus, axă, accepts, clearance) → addons la nevoie (LOD taie addons, păstrează `bounds`).
- Adăugări cerute în document: **detecție bucle de snap** (A→B→A), **prioritate de ancoră** (exact un `anchor:true`, prune nu poate tăia ancora sau ce atârnă de ea), **hash de stare** al ansamblului (determinist, independent de ordinea inserării).
- out_rules ca regulă parsată (`câmp op valoare`), nu `if` pe string fix.
- Teste: ansamblu colț+perete+ușă, port ocupat, clearance depășit, buclă respinsă, prune care ar orfana → refuzat, același ansamblu construit în altă ordine → același hash.

## Etapa 4 (mai târziu, după OK): port Rust
- `ai-model-test\rust\` crate std-only: `core` (u64 mask + u64 hash, fără string), aceleași cazuri JSON citite de un parser propriu, comparație ieșiri JS vs Rust identice + bench.

## Documentare (în fiecare etapă, același tur)
- `README.md`: secțiune „Etapa N” cu ce face, cum rulezi, rezultate (teste trecute/picate, coliziuni, timp), limite găsite. Fără date personale.
- Memorie: o notă nouă `ai-model-test.md` în memorie + linie în `MEMORY.md`.
- aihub: `job_start` cu cele 5 etape, `job_step` la fiecare.

## Verificare
- `node ai-model-test\tests\run.mjs` → toate testele etapei curente trec; expected-fail-urile pică cum trebuie; raport cu numărul de cazuri.
- `node ai-model-test\bench\collisions.mjs` → număr coliziuni la 32 vs 64 biți pe 1M chei.
- Etapa 2: deschid `web/dots.html` și compar vizual pe o poză; testele de stabilitate rulează în Node.
- Etapa 3: testul de hash independent de ordine.
- După fiecare etapă: raport cu căi absolute și aștept „OK”.

## Stadiu actual (după etapele 0–4 din plan)
Planul inițial s-a încheiat cu etapele 0–4. Ce s-a adăugat apoi (detalii și rezultate în README.md, secțiunile Stage 5–20, scrise în engleză pentru repo-ul public):
- Stage 5–12: model tabelar pe litere, buclă de gândire, model pe cuvinte, morfologie, index de șabloane, buclă interioară cu carantină; porturi Rust cu 0 diferențe față de JS.
- Stage 13–15: chat, harta de neuroni (pomul de Crăciun), TTL + buget 15 % pentru carantină, curriculă (litere → silabe → cuvinte → propoziții), snapshot-uri.
- Stage 16: port Rust pentru morfologie și curriculă.
- Stage 17: snapshot static + replay pentru GitHub Pages; server Node cu serviciu systemd pe mașina de test (acces doar prin tunel SSH).
- Stage 18: vocea interioară decide prin **trei voturi** (formă, tabele, context); portat în Rust (`cast_votes`, `tally`, `vote_candidate` în `rust/src/morphology.rs`), `node bench/compare_rust_school.mjs` → 306 linii, 0 diferențe.
- Stage 19–20: RAG pe documente locale; rezultatele căutării pe web ca sursă RAG temporară (nu intră în memorie decât prin butonul „Remember this”, în carantină).
- Teste: 142 trecute, 0 picate (`node tests/run.mjs`).
- Rămas neportat în Rust: `innerLoop`, `template_index`, `morph`. Rămas neîncercat: surse DuckDuckGo/Reddit, expunere publică a serverului (necesită HTTPS, CORS, limitare pe IP real, moderare).
