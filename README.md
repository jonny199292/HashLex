# HashLex

HashLex is a browser- and Node-friendly playground exploring Hierarchical Logical Tables as an alternative to dense neural generation. Instead of matrix multiplication, it stores sparse transition counts keyed by hashed context masks, computes weighted multi-order scores, converts them into temperature-scaled probabilities, and logs every decision step (MATCH, FALLBACK, AMBIGUOUS, NO_RULE). It is built to expose where table-based models break down—not to replace general LLMs.

## Experiment: Hierarchical Logical Tables

Banca de probă pentru ideile din `ai-model.md`: tabele logice pe nivele (`1` -> `11` -> `111`) cu chei hash deterministe, context, fallback și flux rezidual. Nu înlocuiește un LLM; arată cu teste unde ideea ține și unde crapă.
Zero dependențe. Rulare: `node tests/run.mjs` (din acest folder).

## Etape
- [x] Etapa 0: nucleu comun (`src/core.js`)
- [x] Etapa 1: matematică cu context (`src/mathctx.js`)
- [x] Etapa 2: poză -> dots RGBA (`src/dots.js`, `web/dots.html`)
- [x] Etapa 3: module 3D snap + addons (`src/modules3d.js`)
- [x] Etapa 4: port Rust (`rust/`)

## Etapa 0: nucleu
- `LogicalTable.train(tokens, action, {priority, ctx, name})`: fiecare prefix devine nod (nivel 1..n, mască `1`, `11`, `111`).
- `lookup`: cel mai lung match cu regulă, altfel fallback la nivel mai mic; conflict: prioritate, apoi `AMBIGUOUS`; fără regulă: `NO_RULE` (niciodată un răspuns inventat). `trace` arată lanțul de chei.
- Interning exact: fiecare nod păstrează textul brut, deci o coliziune de hash se numără (`stats.collisions`) și nu amestecă regulile.
- `runChain`: flux rezidual `stare + delta`, tabelă fără match = delta 0, oprire la încredere sub prag.

Rezultate: 7/7 teste (determinism 1000x, fallback, NO_RULE, conflict, coliziune forțată la 4 biți, reziduu).
Bench `node bench/collisions.mjs`, 1M chei `seq-N`: 32 biți = 30 coliziuni, 64 biți = 0. Cheile secvențiale dau mai puține coliziuni decât ar da hash-ul aleator (~116), deci cifra nu se generalizează; concluzia utilă: 32 biți nu e sigur la scară, de aceea există verificarea pe text brut.

## Etapa 1: matematică cu context
`src/mathctx.js`: tokenizer, normalizare (`12` -> `NUM`, `30 min` -> `QTY:time`), shift-reduce fără `eval()`. Precedența, conversiile de unități și regulile `NUM + NUM`, `QTY:d + QTY:d` etc. sunt reguli în `LogicalTable`, nu `if`-uri în parser.
- Unități: `12 lei + 30 MB` = REJECT unit_mismatch; `1 h + 30 min` = 1.5 h prin regula de conversie; `1 luni + 3 zile` = NEEDS_CONVERSION (luna nu are conversie definită).
- Intenție: `3 * 5 lei` fără context = 15 lei; în `budget` = 15 lei cu eticheta `cost`; `4 m * 250 cm` merge doar în `geometry` (10 m2, `arie`), altfel NO_RULE.
- Expected-fail: unitate necunoscută, `%`, `lei * lei`, `5/0`, paranteze nepotrivite dau status explicit, nu un număr.
Rezultate: 33/33 teste (24 cazuri din `tests/cases/math.json` + core). Rulare: `node tests/run.mjs`.

## Etapa 2: poză -> dots RGBA -> chei L1/L2/L3
`src/dots.js` (script clasic, fără import, ca să meargă și din `web/dots.html` deschis direct de pe disc; are propriul hash 2xFNV32) și pagina `web/dots.html` (poză sau buton "Demo sintetic", slidere pas/trepte/prag, tipare numărate, dots cu contur verde la colțuri).
- `ShaderDotBuffer` (poziție, normală, rgba împachetat) e separat de cheia logică: pozițiile nu intră în chei.
- Canalul A = importanță (muchie puternică 255 / medie 160 / plată 80). Normala se folosește doar dacă gradientul e clar, altfel bucket "diagonal" (altfel zgomotul schimba cheia).
- L1 = atom (strat, normală, culoare cuantizată). L2 = L1 + relațiile cu vecinii. L3 = L2 + tipar (corner, line_h/v/d, bend, junction, end, isolated). Diagonalele se ignoră dacă vecinul de pe axă există (muchie de 1 dot lățime).
- Teste (9 noi, 42/42 total): imagine plată = 0 dots; pătrat = exact 4 corner, clasificat rect; aceeași formă mutată cu multiplu de pas, luminozitate +5% sau zgomot ±2 = aceleași chei L1/L2/L3; cerc diferit de pătrat; determinism.
- Verificat vizual: captură headless a paginii, pătratul iese ca inel cu 4 colțuri, cercul ca contur.

## Etapa 3: module 3D snap + addons + out
`src/modules3d.js` (importă `hashKey` din core.js). Niveluri: `1` porturi, `11` out_rules, `111` addons; fiecare modul are `hash` și `lookupKey` `mask:hash`.
- `out_rules` sunt parsate (`camp op valoare`, ops > < >= <= == !=, număr/bool/text), nu `if` pe string fix; câmp lipsă din context = regula nu se declanșează; sintaxă greșită = eroare.
- `Assembly.snap(părinte, port, copil, port, {gap, ctx})`: verifică, în ordine, buclă (`loop_detected` dacă copilul e strămoș, `already_attached` la închidere de inel), părinte atașat, port existent/liber, roluri opuse, axe opuse (`z+`/`z-`), tip acceptat de ambele porturi, clearance (limita e inclusivă), apoi `reject_snap` din out_rules. Fiecare respingere are `reason`.
- Ancoră: una singură (`second_anchor` respins); fără ancoră nu se prinde nimic; `prune` refuză ancora (`anchor_protected`) și un modul cu descendenți (`orphan_risk`) dacă nu e `cascade`; porturile se eliberează la prune.
- `tick(ctxOf)`: aplică `drop_addons` (LOD, păstrează `keep`) și `prune`.
- `stateHash()`: sortat pe id și pe legături, deci același ansamblu construit în altă ordine dă același hash; se schimbă la un addon oprit sau un modul tăiat.
- Teste: 9 noi, 51/51 total.

## Etapa 4: port Rust (`rust/`, doar std, fără crate-uri)
- `rust/src/core.rs`: `LogicalTable` cu cheie `(mask u64, hash u64)`, mască unară (`1`, `11`, `111`), tokeni `u32` (fără string-uri în cheie), aceeași regulă de lookup (cel mai lung match, fallback, prioritate, `Ambiguous`) și același interning exact (calea de tokeni se compară, coliziunile se numără).
- `rust/src/mathctx.rs`: portul lui `mathctx.js` cu aceleași reguli; acțiunile sunt un `enum` în loc de closure-uri. `rust/src/json.rs`: parser JSON propriu, doar pentru `tests/cases/math.json`.
- Rulare: `node bench/compare_rust.mjs` (compilează cu `cargo build --release`, rulează cele 24 de cazuri în ambele limbaje și compară status, valoare, unitate, etichetă, motiv).
- Rezultat: **24 cazuri, 0 diferențe JS vs Rust**. Hash-urile diferă între limbaje (JS hash-uiește texte, Rust tokeni), deci se compară ieșirile, nu cheile.
- Viteză (o singură rulare pe această mașină, doar orientativ): lookup `NUM + NUM` JS 1988 ns, Rust 113 ns (~17x); `evaluate("2 + 3 * 4")` JS 7405 ns, Rust 1009 ns (~7x). Rust-ul nu e optimizat (alocă un `Vec` la fiecare lookup), iar JS-ul face hash pe string cu BigInt, deci raportul e al acestor implementări, nu al limbajelor.
- Etapele 2 și 3 sunt portate separat (vezi mai jos).

### Port Rust pentru dots și module 3D
- `rust/src/dots.rs` și `rust/src/modules3d.rs`, scenarii în `rust/src/scenario.rs` (`aimodel dots`, `aimodel scenario`). Aici hash-ul e identic cu cel din JS (2xFNV32 pe text pentru dots, FNV-1a 64 pe text pentru module), deci se compară chei și hash-uri exact, nu doar ieșiri.
- Rulare: `node bench/compare_rust_all.mjs`. Rezultat: **dots 164 linii, 0 diferențe; modules3d 26 linii, 0 diferențe** (patru imagini sintetice: pătrat, pătrat mutat, luminozitate +5%, cerc; un scenariu de ansamblu cu snap, bucle, prune, tick și hash de stare, inclusiv același ansamblu construit în altă ordine).
- Diferențe de design: în Rust, `out_rules` și contextul au tipuri (`Val::Num/Bool/Str`), `addons` e un `BTreeMap` (ordine sortată), iar ordinea de inserare a modulelor și a legăturilor se păstrează cu `Vec`, ca să dea aceeași ordine de parcurgere ca `Map` din JS.
- Neportat: `web/dots.html` (vizualizare) și testele unitare JS (`tests/*.test.mjs`); în Rust verificarea e doar prin comparația cu JS. Imaginile reale nu se citesc în Rust (nu există decodor), doar cele sintetice.

## Limite găsite până acum
- Port Rust: comparația acoperă scenarii fixe, nu intrări aleatorii; o diferență în afara lor (de ex. valori exact la jumătate la rotunjirea luminozității) ar putea trece neobservată.
- Etapa 4: mesajele `detail` din JS nu sunt portate (se compară doar `reason`); rotunjirea `Math.round` (jumătăți în sus) diferă de `round` din Rust (departe de zero) doar pe jumătăți negative exacte, neacoperite de cazuri.
- Etapa 3: într-un singur `tick`, ordinea de parcurgere contează: un nod cu copii e refuzat dacă și copilul e tăiat în același tick, dar după tăierea copilului al doilea tick îl poate tăia. Nu e ordonat frunze-întâi.
- Inelele (cameră închisă) sunt respinse ca `already_attached`; modelul e arbore de atașare, nu graf.
- Axa se verifică doar ca literă + semn opus; nu există geometrie reală (poziții, rotații), deci `clearance` vine din `gap` dat de apelant.
- Etapa 2: un cerc rasterizat pe grila de pas 8 produce multe "corner" (26 în demo), deci numărul de colțuri singur nu separă pătrat de cerc; clasificarea cerc rămâne "unknown". Pătratul se clasifică bine doar pentru muchii aliniate la axe.
- Stabilitatea la mutare e garantată doar pentru deplasări multiple de pas; la alte deplasări dots-urile cad pe alte puncte de grilă. La luminozitate, o culoare aproape de granița unui bucket poate schimba cheia.
- Etapa 1: regulile sunt scrise de mână per dimensiune (5 dimensiuni x operatori); o dimensiune nouă cere reguli noi. Fără generalizare la expresii formulate altfel (cuvinte, "plus").
- Ordinea reducerii în `trace` e vizibilă, dar minusul unar e tratat simplu (`-(2+3)` dă SYNTAX).
- Hash-ul dă identitate exactă, nu asemănare (`abc` vs `abd`).
- Fără verificarea pe text brut, o coliziune ar fi tăcută.

## Etapa 5: LLM tabelar (`src/tabular.js`)
Model de limbaj la nivel de simbol, doar din tabele de context: ferestre de 1, 2 și 3 simboluri -> următorul simbol, cu 5 variante per simbol (varianta = poziția simbolului în cuvânt, 0..4+). Scor per candidat = suma peste tabele a `prior_k * lambda_k * P_k(simbol | fereastră, variantă)`; `lambda` = încrederea în context (`n/(n+c0)`); context necunoscut = tabela adaugă 0. Tie-break: id de simbol mai mic. `generate(prefix)` întoarce textul și trace-ul fiecărui pas (ordin, cheie întreagă, variantă, p, lambda, prior, contribuție, scor, locul doi).
- Test de acceptare: din `he`, `hell`, `hello w` iese `hello world`, din `wor` iese `world`, doar prin tabele. Teste anti-hardcoding: sursa nu conține cuvintele, același cod cu alt corpus dă alt rezultat (`hexagon`), model gol nu inventează nimic, simbol necunoscut = eroare, ablație (doar ordinul 1 nu dă `hello world`), independență de ordinea corpusului. 61/61 teste.
- Corpus demo: 18 rânduri (`DEMO_CORPUS`); celulele nenule pe ordine: 58 / 65 / 69, față de 2000 / 40000 / 800000 dense.
- Limite: ferestrele pot include spațiul (granița de cuvânt), deci traversează cuvinte; modelul memorează statistici din corpus, nu generalizează la secvențe nevăzute.

### Procente și temperatură (`probs`, `sample`)
`probs(ids, pos, T)`: scorul se normalizează la [0,1] (împărțit la suma priorităților), apoi softmax cu temperatura `T`; suma procentelor = 100%. Fără normalizare, scorurile (până la ~7) făceau softmax-ul ~100% pe primul loc indiferent de `T`. `sample(prefix, {T, seed})`: eșantionare reproductibilă (PRNG cu seed); `T` mic = greedy. Demo: `node bench/tabular_demo.mjs he 0.15` (la `T=0.15`: `he` -> `l` 97.1%; la `T=1.2`: `l` 31.6%, spațiu 17.8%, `r` 17.1%). Teste: 64/64.

## Etapa 6: bucla de gândire (`src/thinking.js`)
`think(lm, prefix, {rules, T, K, minProb, maxExpansions, retryT})`: la fiecare pas propune până la `K` continuări cu probabilitate >= `minProb`, le verifică pe reguli, taie ramurile respinse, face backtrack dacă o ramură nu mai are ieșire, iar dacă nu iese nimic reia cu `T` mai mare (`retryT` = multiplicatori) ca să intre și alternativele mai puțin probabile. Rezultat: `OK` / `FAILED` (text = prefixul, nimic inventat) / `BUDGET`, plus trace (propuneri cu verdict și regula care a respins, backtrack, retry, accept_eos).
- Regulile sunt date, nu `if`-uri în model: `max_run`, `no_cycle`, `forbid`, `max_word_len`, `min_len` (tip necunoscut = eroare). `verify(rules, text)` le re-verifică independent pe un text final.
- Demo (`node bench/think_demo.mjs`): fără reguli modelul din `ha ha ha ...` repetă până la `max_len`; cu `no_cycle` iese `ha ha ha` (la `T=0.15` EOS are sub 5%, deci prima încercare eșuează, retry la `T=0.3` reușește).
- Teste: 7 noi, 71/71 total (buclă tăiată, backtrack, retry cu T, reguli imposibile = FAILED, buget, min_len, determinism).
- Limite: regulile verifică forma (repetiții, litere, lungimi), nu sensul; nu fac legătura cu `mathctx`/`modules3d` (fiecare are verificatorul lui). Căutarea e DFS cu buget, nu beam search.

## Etapa 7: bucla de gândire legată de mathctx + modelul pe cuvinte
**Regula `math_expr`** (`src/thinking.js`, folosește `evaluate` și `UNITS` din `mathctx.js`): un prefix rămâne viabil dacă `evaluate` dă `OK` sau `SYNTAX` doar „incomplet"; `unit_mismatch`, `division_by_zero`, `no_rule` taie ramura; la EOS expresia trebuie să evalueze `OK`. Un număr de la final poate încă primi o unitate, iar o literă de la final trebuie să poată deveni o unitate care completează valid expresia (`30 M` nu trece după `lei`, fiindcă `MB` dă `unit_mismatch`).
- Modelul singur din `12 lei + 30 ` scoate `12 lei + 30 MB` (respins de mathctx); cu bucla iese `12 lei + 30 lei` = 42 lei. `5 / ` cu corpus plin de `5 / 0` iese `5 / 2` = 2.5 (retry cu T mai mare). Fără nicio expresie validă posibilă: `FAILED`, textul rămâne prefixul.
- Constatare: mathctx taie expresiile greșite, dar nu și pe cele fără sfârșit (`12 lei + 30 lei + 30 lei + ...` e valid matematic); trebuie combinată cu `no_cycle`.
- Prefixele parțiale de unitate sunt tratate explicit (altfel `M` din `MB` sau `m` din `min` ar fi tăiate greșit).

**Modelul pe cuvinte** (`src/word_tabular.js`, `corpus/defs.json`, 12 definiții scurte): ferestre de 1-3 cuvinte + o tabelă de context `(subiect, cuvântul anterior)`, aceeași formulă de scor, 5 variante după poziția în propoziție, guard minim (fără cuvânt repetat, EOS doar după `.`). Textul din corpus nu conține subiectul; subiectul vine doar prin `ctx` (`definitie:ram`).
- Din prefixul `este` + ctx se generează cele 12 definiții exacte; același prefix cu ctx diferit dă răspunsuri diferite; orice fereastră de 3 cuvinte din rezultat există în corpus.
- Test A vs B pe aceleași 12 propoziții: modelul pe litere, fără context, din `es` / `este ` / `este pr` dă mereu `este programele .` (frază care nu e în corpus; nu are cum să aleagă subiectul), din `este m`: `este memoria care programele .`. Modelul pe cuvinte cu ctx reproduce corect 4 din 4 subiecte testate (și 12 din 12 în primul test).
- Limite: variantele sunt poziții absolute în propoziție, deci un prefix care nu începe de la poziția 0 (de ex. `ram este` când corpusul nu are subiectul în text) nu găsește context; modelul recombină bucăți din corpus, nu generalizează; fără subiect necunoscut / cuvânt necunoscut dă eroare.
Teste: 81/81.

## Etapa 8: atenție moale, clasament în trepte, port Rust al modelului pe cuvinte
- **Atenție moale** (`WordLM({soft})`): dacă tabela de context are un rând pentru contextul curent și candidatul nu apare în el, scorul se înmulțește cu `soft` (`null` = oprit, `0` = tăiere dură, `0.1` = penalizare); candidații cu scor final 0 dispar. Test pe corpusul `x x .` / `x y .` (guard-ul respinge cuvântul repetat): tăierea dură dă `no_context` (fundătură), penalizarea `0.1` ajunge la `x y .` cu EOS. Pe corpusul de definiții rezultatele sunt neschimbate.
- **Clasament în trepte**: scor final (toleranță 1e-9), rezonanță (câte tabele susțin candidatul), specificitate (cel mai lung nivel), frecvență globală în corpus, id. Trace-ul fiecărui pas are `a`, `ordersMatched`, `maxLevel`.
- **Port Rust**: `rust/src/word_tabular.rs` (aceeași formulă, atenție moale, clasament). Rulare: `node bench/compare_rust_words.mjs`. Rezultat: 5 configurații (definiții cu atenție oprită / 0.1, corpusul-capcană cu oprită / 0.1 / 0), **0 diferențe** la text, motiv de oprire și scorurile fiecărui pas (9 zecimale).
- **Nemăsurat**: viteza cu mască pe biți față de fără ea (pe corpusul de 12 definiții scorarea e deja neglijabilă), deci afirmația „excluderea grăbește" rămâne neverificată aici; măsurat e doar riscul de fundătură al tăierii dure față de penalizare. Mască pe biți și filtru de vocabular/trie nu sunt implementate.
Teste: 84/84 JS.

## Etapa 9: port Rust pentru `tabular.js` și `thinking.js`
`rust/src/tabular.rs` (train, score, probs cu softmax și temperatură, sample cu același PRNG pe 32 de biți, generate) și `rust/src/thinking.rs` (DFS cu backtrack și retry cu T, regulile `max_run`, `no_cycle`, `forbid`, `max_word_len`, `min_len` și `math_expr` care apelează `evaluate` din `rust/src/mathctx.rs`). Scenarii în `rust/src/tt_cases.rs` (`aimodel tt`). Rulare: `node bench/compare_rust_tt.mjs`.
- Rezultat: **170 linii, 0 diferențe**: generare pe `he`/`hell`/`hello w`/`wor` (text, oprire, scor, poziție, variantă per pas), procente la T=0.05/0.15/1.2 (9 zecimale), 7 eșantioane cu seed, 11 scenarii de gândire cu tot trace-ul (propuneri cu verdict și regulă, backtrack, retry, accept_eos, status, T final, număr de expansiuni).
- Limite: comparația e pe scenarii fixe; `exp` din Rust și `Math.exp` din JS pot diferi în ultima zecimală, deci scorurile se compară la 9 zecimale, nu bit cu bit; regulile din Rust sunt un `enum` (nu se încarcă din JSON ca în JS).

## Etapa 10: învățare din feedback (`src/morph.js`) și demo live (`index.html`)
**Morfologie din feedback uman**: `MorphLM` compune rădăcină + sufix; logit = pondere pe (ultima literă a rădăcinii) + pondere pe (rădăcină); `accept` / `reject` = gradient de politică cu recompensă +1/-1, `fix` = gradient de entropie încrucișată spre sufixul corect; fiecare feedback întoarce lista de actualizări (tabelă, cheie, sufix, delta). Modelul nu conține nicio formă validă; „profesorul" e o funcție în afara lui (în teste: `abil` nu merge la rădăcini terminate în `b`/`m`, o regulă de jucărie, nu morfologie reală a limbii).
- Experiment (5 rădăcini, 3 sufixe, 20 pași de feedback, seed 5): masa de probabilitate pe forme valide la rădăcinile învățate 0.867 -> 0.991; la 4 rădăcini noi (nevăzute) 0.833 -> 0.948. Pe 8 seed-uri: 0.971-0.988 / 0.913-0.949, iar nicio rădăcină învățată nu pierde mai mult de 0.01 la un pas, deci nu uită.
- Atenție: la pasul 3 masa e identică cu pasul 0 (primele 3 rădăcini erau deja valide pentru toate sufixele), deci „retenția de la pasul 3" e trivială; testul verifică în schimb că nicio etapă nu scade masa cu mai mult de 0.01.
- `reject` lovește doar ramura vinovată: o rădăcină cu altă literă finală rămâne neschimbată, una nouă cu aceeași literă finală moștenește penalizarea (transferul). Export/import de stare pentru `localStorage`.
**Demo live** (`index.html`, fără build, doar module ES și `fetch` relativ; trebuie servit prin http, nu deschis ca `file://`): model pe litere cu procente și temperatură, model pe cuvinte cu subiect și atenție moale, laborator de feedback (`👍` / `👎` / `✏️`, stare în `localStorage`, export/import JSON) și inspector cu trace-ul ultimului pas. `.nojekyll` inclus. Verificat local cu un server static și captură headless. Nepublicat nicăieri.
Teste: 91/91.

## Etapa 11: sabloane cu masca (`src/template_index.js`, `corpus/words.json`)
`TemplateIndex`: `far%%%%%` / `Fr%%%%` (fara diferenta de majuscule, lungimea conta) filtreaza lexiconul pe schelet, cu masca de biti pentru litere obligatorii (`has`) si interzise (`forbid`). Pe sabloane fara potrivire sau cu masti care nu au cuvinte cunoscute, formeaza cuvinte noi prin beam search constrans: litera fixa e fortata, `%` ia litere din alfabet cu scorul modelului pe litere, rescorat si inapoi (`tabular.js` antrenat pe cuvinte inversate); atentia moale (probabilitate minima) face ca sablonul sa nu duca niciodata la fundatura. Rezultatele se ordoneaza: lexicon inainte de generat, frecventa, scor inainte+inapoi, alfabetic.
- Invata si forme gresite (`learn("farewel")` intra in lexicon si in model fara validare, iar scorul ei creste). Tabelul de corectii (`correct(gresit, corect)`): forma gresita nu mai antreneaza modelul (scorul scade), cea corecta e intarita, iar corectia se aplica si pe cuvintele generate; export/import de stare.
- Metrica pe lexiconul de 55 de cuvinte (prefix de 2 litere + literele din interior ca masca): top-1 = cuvantul corect in 54/55 cazuri, 1.05 candidati ramasi dupa masca in medie. Nemasurat: lexicon de 500-2000 de cuvinte, viteza.
- Limite: lexicon mic si cu cuvinte engleze/romanesti amestecate; doar litere a-z; formele noi sunt plauzibile ca litere, nu verificate ca sens.

## Etapa 12: voce interioară cu carantină (`src/inner_loop.js`)
Ciclu `propose -> parse -> score -> critique -> promote / quarantine / prune`, cu ponderi provizorii care nu ating modelul principal. `NeuronStore`: fiecare cuvânt nou din input intră în carantină (`w_eff = w_base * trust * decay^dt`, trust: carantină 0.20, provizoriu 0.50, verificat 1.0, auto-generat 0.15 la creare). `fitness = 0.45*parse_ok + 0.30*resonance + 0.25*novelty - 0.60*loop_penalty`; `innerLoop` verifică cel mult 3 noduri pe mesaj (cele cu cele mai puține probe), promovează la provizoriu doar la `fitness >= 0.7` și cel puțin 2 probe, șterge după 3 eșecuri; `accept` (omul) e singurul drum spre 1.0; `reject` înjumătățește factorul. Noduri auto-generate (variante pe șablon) apar doar din părinți care rezonează și, dacă repetă o cheie existentă, primesc `loop_penalty`. `graph(N)` dă top-N noduri și muchiile de co-activare pentru desen; export/import de stare.
- Constatare de calibrare: prima definiție a rezonanței (medie geometrică a probabilităților) dădea 0.156 pentru un cuvânt plauzibil (`farmer`) și ~0 pentru gunoi, iar bonusul de noutate (scade la a doua probă) făcea cuvântul bun să cadă. Rezonanța e acum `1 - |log-prob medie pe literă| / |log(1e-6)|`: `farmer` 0.865, `xqzvj` ~0; `farmer` e promovat la proba 2 (0.835), `xqzvj` e eliminat după 3 eșecuri.
- Constatare: fără condiția „doar părinții cu rezonanță >= 0.3 produc variante", gunoiul își genera singur un lanț de variante (`xqzvj -> xqcon -> xqfic`), exact riscul de „dialect" din discuție.
- Nu e în UI: harta de neuroni pe Canvas și jurnalul vocii interioare nu sunt încă în `index.html`; nu e portat în Rust. Teste: 107/107.

## Stage 13: chat, neuron map, TTL and quarantine budget (English UI)

`index.html` is now fully in English. Section 4 is a chat: the word model answers from its tables (`what is cpu` gives a definition, other input continues from the last known word). Everything you type is learned as a sentence; unknown words enter quarantine (trust 0.20). Section 5 is the Canvas neuron map: click a node, then Accept or Reject; a chart shows base-lexicon share vs. dialect weight per turn. `CFG.ttl = 12` turns removes unverified nodes (and the sentences that contain them are forgotten); `CFG.budget = 0.15` blocks new quarantine words once dialect weight reaches 15%. Open `index.html#map-demo` for a scripted run. Tests: 109 passing. Limits: tiny corpus, so free-form replies are often generic or off-topic.

## Stage 14: inner-voice judge and the "Christmas tree" map

`src/morphology.js`: `validateMorphology` (CV skeleton, allowed clusters, affixes) and `scoreCandidate` (`0.35 form + 0.35 resonance + 0.15 ctx - penalties`; reject < 0.3, promote >= 0.6 after 2 trials; only a human Accept gives `verified`). `src/treemap.js`: `drawChristmasTreeMap`, colour = computation state (cyan verified, green parse OK + resonance, amber quarantine, magenta just promoted, red parse FAIL / loop / voice reject, gray near TTL). Labels only on lit nodes and never overlapping; pulses travel along active edges with their contribution (`+0.97`, `pen:-0.60`); the Tree Glow checkbox switches to a flat diagnostic view with state names. Tests: 112 passing.

## Stage 15: curriculum (letters, syllables, words, sentences) and snapshots

`src/curriculum.js`: `Curriculum` with four stages. A stage unlocks when the one below has enough items (26 letters, 20 syllables, 15 words). An item is accepted only if its parts were learned first: a syllable needs known letters and one vowel group, a word needs known syllables (`syllabify`: one consonant goes to the next syllable, valid onset clusters stay together), a sentence needs known words. Refusals say what is missing. `lesson()` teaches the next batch from the base pools and falls back to a lower stage when nothing is eligible. The page has a School panel (Teach, Next lesson, Skip school, Reset) and snapshot buttons (Save, Compare, Restore) to isolate what the model knew before a public session from what it learned after. Chat learns new words only once stage 3 is open. Tests: 115 passing.

## Stage 16: Rust port of morphology and curriculum

`rust/src/morphology.rs` and `rust/src/curriculum.rs` (std only) port `src/morphology.js` and `src/curriculum.js` with the same arithmetic order and the same refusal texts. `aimodel school` prints a 210-line scenario (shape/affix verdicts, syllabification, 120 `scoreCandidate` cases over 5 contexts and 2 trial counts, gated teaching, lessons, skip, stage unlocks). `node bench/compare_rust_school.mjs` runs the same scenario in JS and compares line by line: 0 differences. Resonance in the scenario is a deterministic stand-in (sum of char codes), because `TemplateIndex` is not ported to Rust yet.

## Stage 17: static snapshot and replay for GitHub Pages

`corpus/replay_en.json` is a recorded session (16 steps: chat, idle inner-voice ticks, a teacher Accept) with a full map snapshot per step (nodes, edges, trace info, coherence history, journal). The page plays it at the top ("Watch a recorded session"): Play/Pause, Step, Restart, speed 0.5x-2x; `index.html#replay` starts it automatically. The replay reads one static JSON file and does nothing else: nothing is learned, stored or sent, so Pages needs no server, token or secret. `bench/make_replay.mjs` regenerates the file by running the real engines in the page (`#record`) on a fixed script in headless Edge (its temporary local server lives inside the Node process and is closed on exit). The replies are the real, randomly varied chat replies of that one recording. Map drawing was refactored into `renderMap` so live map and replay share the same code.

## Stage 18: the inner voice decides by three votes

`castVotes`, `tally`, `voteCandidate` in `src/morphology.js`; `innerLoop` uses them when `CFG.voting` is true. Three independent voters: **form** (alphabet/morphology shape score >= 0.6), **tables** (letter-table resonance >= 0.45), **context** (the word appeared next to at least one known word). Each votes yes/no, and the context voter abstains for a lone word (no context to judge). Two yes: accept (promotion to provisional still needs 2 trials, and only a human Accept makes a word verified). Two no: reject (fail, prune after 3 fails). Otherwise (an abstention) there is no majority and the old weighted fitness breaks the tie, which keeps the earlier calibration (rare real words such as zebra stay in quarantine, garbage such as qwrty is pruned). Context alone can never save garbage, and a good word without context still passes 2/3. The journal shows the votes (`form+ tables+ context-`), and the server returns them in `/api/say`. Tests: 127 passing. The votes are ported to Rust too (`cast_votes`, `tally`, `votes_text`, `vote_candidate` in `rust/src/morphology.rs`); the `school` scenario now has 96 extra `vote` lines (12 tokens x 4 contexts x 2 trial counts), 306 lines in total, and `node bench/compare_rust_school.mjs` reports 0 differences. `innerLoop` itself is not ported yet. The replay was re-recorded with the new journal format.

## Stage 19: RAG over local documents

`corpus/docs_en.json` (42 short passages) + `src/rag.js`. **Retrieval:** `DocIndex` is an inverted index (stem -> postings), score = sum of idf x (1 + ln tf) over the question's content stems, plus a bonus for adjacent word pairs, with a length normalisation; unseen words get the largest idf so they lower *coverage* (idf of matched stems / idf of all question stems); passages below `minCoverage` 0.5 are dropped, and no passage means `no_answer` (no invented text). **Generation:** `answer()` picks the best sentence (plus the next one) of each of the top 3 passages, trains a `WordLM` only on those sentences and lets it write from them; every 3-word window of the output must exist in the retrieved text, otherwise the best sentence is returned verbatim (`extractive_fallback`). The answer cites the sources it used (`[1][2]`). In the page a checkbox "use documents (RAG)" enables it; what people taught the model (topic recall) wins over documents, and questions are no longer learned as facts. Not done yet: web retrieval as a RAG source (a separate step, opt-in), indexing user-taught sentences, synonyms (retrieval is keyword based). Tests: 139 passing (6 RAG tests: ranking, no_answer, grounding windows, ablation without the cpu passage, no hardcoded phrases, runtime `add()`).

## Stage 20: web results as a temporary RAG source

`answerFromWeb(query, results)` in `src/rag.js` turns search results (title, url, snippet) into temporary documents: `cleanSnippet` keeps only complete sentences (a snippet cut mid-sentence is dropped, never quoted), then the same retrieve-and-write pipeline answers from them with the same 3-word grounding check. The answer is labelled "web sources (not verified, temporary)" with links and match percentages; the web documents are never merged into the local index, and nothing is learned unless you press "Remember this (to quarantine)" (words go to quarantine, the sentence becomes a taught sentence). The server no longer learns from web facts by default (`/api/search` learns only with `learn: true`). Typing `search web ...`, `wiki ...` or `reddit ...` (or the buttons) uses it; the opt-in checkbox "ask the web when no document answers" sends a question to Wikipedia through the server when no local passage covers it. Tests: 142 passing (3 new web tests on a fixture shaped like a real answer, no network in tests).

## Stage 21: Rust port of the inner loop and the template index

`rust/src/template_index.rs` ports `src/template_index.js` (skeleton mask filtering, forward + backward letter model, beam-search completion constrained by the pattern, `learn`, `correct`, `wordScore`) and `rust/src/inner_loop.rs` ports `src/inner_loop.js` (`NeuronStore`: quarantine, TTL 12 turns, 15 % budget, `accept`/`reject`/`prune`, edges; `innerLoop`: parse, three votes, fitness tie-break, promote/fail/prune, one auto variant per parent). Nodes are kept in a `Vec` so insertion order matches the JS `Map` (it decides ties in the pending sort and the float sum of the dialect share). `aimodel inner corpus/words.json` prints a 115-line scenario: word scores, 6 pattern completions (including `has`/`forbid` masks), learn + correct, 7 chat messages with 2 inner-loop rounds each, accept/reject, 16 idle rounds (TTL expiry), the final node and edge dump, and a budget-block case. `node bench/compare_rust_inner.mjs` runs the same scenario in JS and compares line by line: **0 differences** (the scenario hits promote 12x, fail 18x, prune 9x, keep 12x, 5 auto variants). Not ported yet: `graph()`/`exportState`/`importState`, `morph.js` (MorphLM), the server and the chat.

## Stage 22: LFM3-1.7B-HashLex hybrid, FTS5 KB, BLT-lite entropy & binary-table ablation

Full technical log: `LFM3_HASHLEX_LOG.md`. Adapted copy at `G:\ai-models\LFM3-1.7B-HashLex` (original `LFM3-1.7B` untouched):
- **Permanently pruned layers:** original `[18, 20]` (`24 -> 22` layers, `-115.4M` params, `3297.5 MB -> 3077.3 MB`), LoRA micro-healed on renumbered `16..21` (`150` steps, loss `1.7356 -> 0.1368`). Runs with `use_cache=False`, `dtype=torch.bfloat16`, `attn_implementation="eager"`.
- **Tier 0 Pre-GPU lookup + 3-vote gate** (`hashlex_voice.py`, `modeling_lfm3.py`): safe recursive-descent `mathctx` (word ops + Unicode hygiene), subject-position `defs_en.json`, exact-match `lookup_cache.json` (grounded `ACCEPT` only), `json.loads()` block check, `B3` abstain + `anti_double_down` retry (`0.03–0.11 ms`, `0` GPU).
- **Local SQLite FTS5 KB** (`hashlex_kb.py`): pure-stdlib `Porter + Trigram + BM25 + RRF` in front of CH1 (`max_chars=480`), technical synonyms, source-aware whole-word relevance guard (`cache` excluded from FTS5).
- **BLT-lite entropy stopping + Byte-Patch prototype** (`byte_patch_hashlex.py`): real per-token Shannon entropy stopping (`gpu`: `2.8/2.55`, `kb+gpu`: `3.2/2.9`, early `ABSTAIN` only when `mean_p < 0.65`) and a zero-tokenizer UTF-8 byte patcher (`8.00` vs `2.95 bytes/patch`, typo-lookup `9/10` in `0.54–0.91 ms`).
- **Soak benchmarks:** 30m baseline (`1,664` turns, `0` errors, stable `3153 MB` VRAM, `100%` math/trap/defs/cache, `63/554` adv KB FP) -> 3m tuned (`41.22 tok/s`, `max 2.62 s`, `kb_grounded ABSTAIN 17 -> 0`, `factual ACCEPT 67% -> 77%`, `1/118` on-topic KB hit, `0` errors/loops/empty).
- **In-memory binary-table ablation** (`exp_lfm_binary_table_ablation.py`): scanned all 22 remaining layers (`L16` `sliding_attention` highest `cos=0.86615`, none at `0.98–0.99`) and **temporarily replaced `L16` (`sliding_attention`)** with a 10-bit SimHash binary residual table (`267/1024` active buckets). Stop Rule triggered (`delta_ABSTAIN = +4 / +20.0%`, `H_mean: 1.528 -> 1.898`, `ACCEPT 8 -> 4` at `alpha=1.0`, `"Water is a liquid, not water."` hallucination). Wave 2 (`L17`) skipped; original `L16` restored; disk weights untouched. Binary/hash tables remain in Tier 0.



## Citation & Attribution

If you use **HashLex**, its Hierarchical Logical Tables architecture, benchmarks, Rust parity tests, or ablation findings (including where table-based models break down) in a video, article, research note, or derivative project, please credit the original repository:

```bibtex
@software{stelian_2026_hashlex,
  author = {Ionuț-Constantin Stelian (jonny199292)},
  title  = {HashLex: Hierarchical Logical Tables & Hybrid Neuro-Symbolic Playground},
  year   = {2026},
  url    = {[https://github.com/jonny199292/HashLex](https://github.com/jonny199292/HashLex)}
}

# HashLex

HashLex is a browser- and Node-friendly playground exploring Hierarchical Logical Tables as an alternative to dense neural generation. Instead of matrix multiplication, it stores sparse transition counts keyed by hashed context masks, computes weighted multi-order scores, converts them into temperature-scaled probabilities, and logs every decision step (MATCH, FALLBACK, AMBIGUOUS, NO_RULE). It is built to expose where table-based models break down—not to replace general LLMs.

## Experiment: Hierarchical Logical Tables

Banca de probă pentru ideile din `ai-model.md`: tabele logice pe nivele (`1` -> `11` -> `111`) cu chei hash deterministe, context, fallback și flux rezidual. Nu înlocuiește un LLM; arată cu teste unde ideea ține și unde crapă.
Zero dependențe. Rulare: `node tests/run.mjs` (din acest folder).

## Etape
- [x] Etapa 0: nucleu comun (`src/core.js`)
- [x] Etapa 1: matematică cu context (`src/mathctx.js`)
- [x] Etapa 2: poză -> dots RGBA (`src/dots.js`, `web/dots.html`)
- [x] Etapa 3: module 3D snap + addons (`src/modules3d.js`)
- [x] Etapa 4: port Rust (`rust/`)

## Etapa 0: nucleu
- `LogicalTable.train(tokens, action, {priority, ctx, name})`: fiecare prefix devine nod (nivel 1..n, mască `1`, `11`, `111`).
- `lookup`: cel mai lung match cu regulă, altfel fallback la nivel mai mic; conflict: prioritate, apoi `AMBIGUOUS`; fără regulă: `NO_RULE` (niciodată un răspuns inventat). `trace` arată lanțul de chei.
- Interning exact: fiecare nod păstrează textul brut, deci o coliziune de hash se numără (`stats.collisions`) și nu amestecă regulile.
- `runChain`: flux rezidual `stare + delta`, tabelă fără match = delta 0, oprire la încredere sub prag.

Rezultate: 7/7 teste (determinism 1000x, fallback, NO_RULE, conflict, coliziune forțată la 4 biți, reziduu).
Bench `node bench/collisions.mjs`, 1M chei `seq-N`: 32 biți = 30 coliziuni, 64 biți = 0. Cheile secvențiale dau mai puține coliziuni decât ar da hash-ul aleator (~116), deci cifra nu se generalizează; concluzia utilă: 32 biți nu e sigur la scară, de aceea există verificarea pe text brut.

## Etapa 1: matematică cu context
`src/mathctx.js`: tokenizer, normalizare (`12` -> `NUM`, `30 min` -> `QTY:time`), shift-reduce fără `eval()`. Precedența, conversiile de unități și regulile `NUM + NUM`, `QTY:d + QTY:d` etc. sunt reguli în `LogicalTable`, nu `if`-uri în parser.
- Unități: `12 lei + 30 MB` = REJECT unit_mismatch; `1 h + 30 min` = 1.5 h prin regula de conversie; `1 luni + 3 zile` = NEEDS_CONVERSION (luna nu are conversie definită).
- Intenție: `3 * 5 lei` fără context = 15 lei; în `budget` = 15 lei cu eticheta `cost`; `4 m * 250 cm` merge doar în `geometry` (10 m2, `arie`), altfel NO_RULE.
- Expected-fail: unitate necunoscută, `%`, `lei * lei`, `5/0`, paranteze nepotrivite dau status explicit, nu un număr.
Rezultate: 33/33 teste (24 cazuri din `tests/cases/math.json` + core). Rulare: `node tests/run.mjs`.

## Etapa 2: poză -> dots RGBA -> chei L1/L2/L3
`src/dots.js` (script clasic, fără import, ca să meargă și din `web/dots.html` deschis direct de pe disc; are propriul hash 2xFNV32) și pagina `web/dots.html` (poză sau buton "Demo sintetic", slidere pas/trepte/prag, tipare numărate, dots cu contur verde la colțuri).
- `ShaderDotBuffer` (poziție, normală, rgba împachetat) e separat de cheia logică: pozițiile nu intră în chei.
- Canalul A = importanță (muchie puternică 255 / medie 160 / plată 80). Normala se folosește doar dacă gradientul e clar, altfel bucket "diagonal" (altfel zgomotul schimba cheia).
- L1 = atom (strat, normală, culoare cuantizată). L2 = L1 + relațiile cu vecinii. L3 = L2 + tipar (corner, line_h/v/d, bend, junction, end, isolated). Diagonalele se ignoră dacă vecinul de pe axă există (muchie de 1 dot lățime).
- Teste (9 noi, 42/42 total): imagine plată = 0 dots; pătrat = exact 4 corner, clasificat rect; aceeași formă mutată cu multiplu de pas, luminozitate +5% sau zgomot ±2 = aceleași chei L1/L2/L3; cerc diferit de pătrat; determinism.
- Verificat vizual: captură headless a paginii, pătratul iese ca inel cu 4 colțuri, cercul ca contur.

## Etapa 3: module 3D snap + addons + out
`src/modules3d.js` (importă `hashKey` din core.js). Niveluri: `1` porturi, `11` out_rules, `111` addons; fiecare modul are `hash` și `lookupKey` `mask:hash`.
- `out_rules` sunt parsate (`camp op valoare`, ops > < >= <= == !=, număr/bool/text), nu `if` pe string fix; câmp lipsă din context = regula nu se declanșează; sintaxă greșită = eroare.
- `Assembly.snap(părinte, port, copil, port, {gap, ctx})`: verifică, în ordine, buclă (`loop_detected` dacă copilul e strămoș, `already_attached` la închidere de inel), părinte atașat, port existent/liber, roluri opuse, axe opuse (`z+`/`z-`), tip acceptat de ambele porturi, clearance (limita e inclusivă), apoi `reject_snap` din out_rules. Fiecare respingere are `reason`.
- Ancoră: una singură (`second_anchor` respins); fără ancoră nu se prinde nimic; `prune` refuză ancora (`anchor_protected`) și un modul cu descendenți (`orphan_risk`) dacă nu e `cascade`; porturile se eliberează la prune.
- `tick(ctxOf)`: aplică `drop_addons` (LOD, păstrează `keep`) și `prune`.
- `stateHash()`: sortat pe id și pe legături, deci același ansamblu construit în altă ordine dă același hash; se schimbă la un addon oprit sau un modul tăiat.
- Teste: 9 noi, 51/51 total.

## Etapa 4: port Rust (`rust/`, doar std, fără crate-uri)
- `rust/src/core.rs`: `LogicalTable` cu cheie `(mask u64, hash u64)`, mască unară (`1`, `11`, `111`), tokeni `u32` (fără string-uri în cheie), aceeași regulă de lookup (cel mai lung match, fallback, prioritate, `Ambiguous`) și același interning exact (calea de tokeni se compară, coliziunile se numără).
- `rust/src/mathctx.rs`: portul lui `mathctx.js` cu aceleași reguli; acțiunile sunt un `enum` în loc de closure-uri. `rust/src/json.rs`: parser JSON propriu, doar pentru `tests/cases/math.json`.
- Rulare: `node bench/compare_rust.mjs` (compilează cu `cargo build --release`, rulează cele 24 de cazuri în ambele limbaje și compară status, valoare, unitate, etichetă, motiv).
- Rezultat: **24 cazuri, 0 diferențe JS vs Rust**. Hash-urile diferă între limbaje (JS hash-uiește texte, Rust tokeni), deci se compară ieșirile, nu cheile.
- Viteză (o singură rulare pe această mașină, doar orientativ): lookup `NUM + NUM` JS 1988 ns, Rust 113 ns (~17x); `evaluate("2 + 3 * 4")` JS 7405 ns, Rust 1009 ns (~7x). Rust-ul nu e optimizat (alocă un `Vec` la fiecare lookup), iar JS-ul face hash pe string cu BigInt, deci raportul e al acestor implementări, nu al limbajelor.
- Etapele 2 și 3 sunt portate separat (vezi mai jos).

### Port Rust pentru dots și module 3D
- `rust/src/dots.rs` și `rust/src/modules3d.rs`, scenarii în `rust/src/scenario.rs` (`aimodel dots`, `aimodel scenario`). Aici hash-ul e identic cu cel din JS (2xFNV32 pe text pentru dots, FNV-1a 64 pe text pentru module), deci se compară chei și hash-uri exact, nu doar ieșiri.
- Rulare: `node bench/compare_rust_all.mjs`. Rezultat: **dots 164 linii, 0 diferențe; modules3d 26 linii, 0 diferențe** (patru imagini sintetice: pătrat, pătrat mutat, luminozitate +5%, cerc; un scenariu de ansamblu cu snap, bucle, prune, tick și hash de stare, inclusiv același ansamblu construit în altă ordine).
- Diferențe de design: în Rust, `out_rules` și contextul au tipuri (`Val::Num/Bool/Str`), `addons` e un `BTreeMap` (ordine sortată), iar ordinea de inserare a modulelor și a legăturilor se păstrează cu `Vec`, ca să dea aceeași ordine de parcurgere ca `Map` din JS.
- Neportat: `web/dots.html` (vizualizare) și testele unitare JS (`tests/*.test.mjs`); în Rust verificarea e doar prin comparația cu JS. Imaginile reale nu se citesc în Rust (nu există decodor), doar cele sintetice.

## Limite găsite până acum
- Port Rust: comparația acoperă scenarii fixe, nu intrări aleatorii; o diferență în afara lor (de ex. valori exact la jumătate la rotunjirea luminozității) ar putea trece neobservată.
- Etapa 4: mesajele `detail` din JS nu sunt portate (se compară doar `reason`); rotunjirea `Math.round` (jumătăți în sus) diferă de `round` din Rust (departe de zero) doar pe jumătăți negative exacte, neacoperite de cazuri.
- Etapa 3: într-un singur `tick`, ordinea de parcurgere contează: un nod cu copii e refuzat dacă și copilul e tăiat în același tick, dar după tăierea copilului al doilea tick îl poate tăia. Nu e ordonat frunze-întâi.
- Inelele (cameră închisă) sunt respinse ca `already_attached`; modelul e arbore de atașare, nu graf.
- Axa se verifică doar ca literă + semn opus; nu există geometrie reală (poziții, rotații), deci `clearance` vine din `gap` dat de apelant.
- Etapa 2: un cerc rasterizat pe grila de pas 8 produce multe "corner" (26 în demo), deci numărul de colțuri singur nu separă pătrat de cerc; clasificarea cerc rămâne "unknown". Pătratul se clasifică bine doar pentru muchii aliniate la axe.
- Stabilitatea la mutare e garantată doar pentru deplasări multiple de pas; la alte deplasări dots-urile cad pe alte puncte de grilă. La luminozitate, o culoare aproape de granița unui bucket poate schimba cheia.
- Etapa 1: regulile sunt scrise de mână per dimensiune (5 dimensiuni x operatori); o dimensiune nouă cere reguli noi. Fără generalizare la expresii formulate altfel (cuvinte, "plus").
- Ordinea reducerii în `trace` e vizibilă, dar minusul unar e tratat simplu (`-(2+3)` dă SYNTAX).
- Hash-ul dă identitate exactă, nu asemănare (`abc` vs `abd`).
- Fără verificarea pe text brut, o coliziune ar fi tăcută.

## Etapa 5: LLM tabelar (`src/tabular.js`)
Model de limbaj la nivel de simbol, doar din tabele de context: ferestre de 1, 2 și 3 simboluri -> următorul simbol, cu 5 variante per simbol (varianta = poziția simbolului în cuvânt, 0..4+). Scor per candidat = suma peste tabele a `prior_k * lambda_k * P_k(simbol | fereastră, variantă)`; `lambda` = încrederea în context (`n/(n+c0)`); context necunoscut = tabela adaugă 0. Tie-break: id de simbol mai mic. `generate(prefix)` întoarce textul și trace-ul fiecărui pas (ordin, cheie întreagă, variantă, p, lambda, prior, contribuție, scor, locul doi).
- Test de acceptare: din `he`, `hell`, `hello w` iese `hello world`, din `wor` iese `world`, doar prin tabele. Teste anti-hardcoding: sursa nu conține cuvintele, același cod cu alt corpus dă alt rezultat (`hexagon`), model gol nu inventează nimic, simbol necunoscut = eroare, ablație (doar ordinul 1 nu dă `hello world`), independență de ordinea corpusului. 61/61 teste.
- Corpus demo: 18 rânduri (`DEMO_CORPUS`); celulele nenule pe ordine: 58 / 65 / 69, față de 2000 / 40000 / 800000 dense.
- Limite: ferestrele pot include spațiul (granița de cuvânt), deci traversează cuvinte; modelul memorează statistici din corpus, nu generalizează la secvențe nevăzute.

### Procente și temperatură (`probs`, `sample`)
`probs(ids, pos, T)`: scorul se normalizează la [0,1] (împărțit la suma priorităților), apoi softmax cu temperatura `T`; suma procentelor = 100%. Fără normalizare, scorurile (până la ~7) făceau softmax-ul ~100% pe primul loc indiferent de `T`. `sample(prefix, {T, seed})`: eșantionare reproductibilă (PRNG cu seed); `T` mic = greedy. Demo: `node bench/tabular_demo.mjs he 0.15` (la `T=0.15`: `he` -> `l` 97.1%; la `T=1.2`: `l` 31.6%, spațiu 17.8%, `r` 17.1%). Teste: 64/64.

## Etapa 6: bucla de gândire (`src/thinking.js`)
`think(lm, prefix, {rules, T, K, minProb, maxExpansions, retryT})`: la fiecare pas propune până la `K` continuări cu probabilitate >= `minProb`, le verifică pe reguli, taie ramurile respinse, face backtrack dacă o ramură nu mai are ieșire, iar dacă nu iese nimic reia cu `T` mai mare (`retryT` = multiplicatori) ca să intre și alternativele mai puțin probabile. Rezultat: `OK` / `FAILED` (text = prefixul, nimic inventat) / `BUDGET`, plus trace (propuneri cu verdict și regula care a respins, backtrack, retry, accept_eos).
- Regulile sunt date, nu `if`-uri în model: `max_run`, `no_cycle`, `forbid`, `max_word_len`, `min_len` (tip necunoscut = eroare). `verify(rules, text)` le re-verifică independent pe un text final.
- Demo (`node bench/think_demo.mjs`): fără reguli modelul din `ha ha ha ...` repetă până la `max_len`; cu `no_cycle` iese `ha ha ha` (la `T=0.15` EOS are sub 5%, deci prima încercare eșuează, retry la `T=0.3` reușește).
- Teste: 7 noi, 71/71 total (buclă tăiată, backtrack, retry cu T, reguli imposibile = FAILED, buget, min_len, determinism).
- Limite: regulile verifică forma (repetiții, litere, lungimi), nu sensul; nu fac legătura cu `mathctx`/`modules3d` (fiecare are verificatorul lui). Căutarea e DFS cu buget, nu beam search.

## Etapa 7: bucla de gândire legată de mathctx + modelul pe cuvinte
**Regula `math_expr`** (`src/thinking.js`, folosește `evaluate` și `UNITS` din `mathctx.js`): un prefix rămâne viabil dacă `evaluate` dă `OK` sau `SYNTAX` doar „incomplet"; `unit_mismatch`, `division_by_zero`, `no_rule` taie ramura; la EOS expresia trebuie să evalueze `OK`. Un număr de la final poate încă primi o unitate, iar o literă de la final trebuie să poată deveni o unitate care completează valid expresia (`30 M` nu trece după `lei`, fiindcă `MB` dă `unit_mismatch`).
- Modelul singur din `12 lei + 30 ` scoate `12 lei + 30 MB` (respins de mathctx); cu bucla iese `12 lei + 30 lei` = 42 lei. `5 / ` cu corpus plin de `5 / 0` iese `5 / 2` = 2.5 (retry cu T mai mare). Fără nicio expresie validă posibilă: `FAILED`, textul rămâne prefixul.
- Constatare: mathctx taie expresiile greșite, dar nu și pe cele fără sfârșit (`12 lei + 30 lei + 30 lei + ...` e valid matematic); trebuie combinată cu `no_cycle`.
- Prefixele parțiale de unitate sunt tratate explicit (altfel `M` din `MB` sau `m` din `min` ar fi tăiate greșit).

**Modelul pe cuvinte** (`src/word_tabular.js`, `corpus/defs.json`, 12 definiții scurte): ferestre de 1-3 cuvinte + o tabelă de context `(subiect, cuvântul anterior)`, aceeași formulă de scor, 5 variante după poziția în propoziție, guard minim (fără cuvânt repetat, EOS doar după `.`). Textul din corpus nu conține subiectul; subiectul vine doar prin `ctx` (`definitie:ram`).
- Din prefixul `este` + ctx se generează cele 12 definiții exacte; același prefix cu ctx diferit dă răspunsuri diferite; orice fereastră de 3 cuvinte din rezultat există în corpus.
- Test A vs B pe aceleași 12 propoziții: modelul pe litere, fără context, din `es` / `este ` / `este pr` dă mereu `este programele .` (frază care nu e în corpus; nu are cum să aleagă subiectul), din `este m`: `este memoria care programele .`. Modelul pe cuvinte cu ctx reproduce corect 4 din 4 subiecte testate (și 12 din 12 în primul test).
- Limite: variantele sunt poziții absolute în propoziție, deci un prefix care nu începe de la poziția 0 (de ex. `ram este` când corpusul nu are subiectul în text) nu găsește context; modelul recombină bucăți din corpus, nu generalizează; fără subiect necunoscut / cuvânt necunoscut dă eroare.
Teste: 81/81.

## Etapa 8: atenție moale, clasament în trepte, port Rust al modelului pe cuvinte
- **Atenție moale** (`WordLM({soft})`): dacă tabela de context are un rând pentru contextul curent și candidatul nu apare în el, scorul se înmulțește cu `soft` (`null` = oprit, `0` = tăiere dură, `0.1` = penalizare); candidații cu scor final 0 dispar. Test pe corpusul `x x .` / `x y .` (guard-ul respinge cuvântul repetat): tăierea dură dă `no_context` (fundătură), penalizarea `0.1` ajunge la `x y .` cu EOS. Pe corpusul de definiții rezultatele sunt neschimbate.
- **Clasament în trepte**: scor final (toleranță 1e-9), rezonanță (câte tabele susțin candidatul), specificitate (cel mai lung nivel), frecvență globală în corpus, id. Trace-ul fiecărui pas are `a`, `ordersMatched`, `maxLevel`.
- **Port Rust**: `rust/src/word_tabular.rs` (aceeași formulă, atenție moale, clasament). Rulare: `node bench/compare_rust_words.mjs`. Rezultat: 5 configurații (definiții cu atenție oprită / 0.1, corpusul-capcană cu oprită / 0.1 / 0), **0 diferențe** la text, motiv de oprire și scorurile fiecărui pas (9 zecimale).
- **Nemăsurat**: viteza cu mască pe biți față de fără ea (pe corpusul de 12 definiții scorarea e deja neglijabilă), deci afirmația „excluderea grăbește" rămâne neverificată aici; măsurat e doar riscul de fundătură al tăierii dure față de penalizare. Mască pe biți și filtru de vocabular/trie nu sunt implementate.
Teste: 84/84 JS.

## Etapa 9: port Rust pentru `tabular.js` și `thinking.js`
`rust/src/tabular.rs` (train, score, probs cu softmax și temperatură, sample cu același PRNG pe 32 de biți, generate) și `rust/src/thinking.rs` (DFS cu backtrack și retry cu T, regulile `max_run`, `no_cycle`, `forbid`, `max_word_len`, `min_len` și `math_expr` care apelează `evaluate` din `rust/src/mathctx.rs`). Scenarii în `rust/src/tt_cases.rs` (`aimodel tt`). Rulare: `node bench/compare_rust_tt.mjs`.
- Rezultat: **170 linii, 0 diferențe**: generare pe `he`/`hell`/`hello w`/`wor` (text, oprire, scor, poziție, variantă per pas), procente la T=0.05/0.15/1.2 (9 zecimale), 7 eșantioane cu seed, 11 scenarii de gândire cu tot trace-ul (propuneri cu verdict și regulă, backtrack, retry, accept_eos, status, T final, număr de expansiuni).
- Limite: comparația e pe scenarii fixe; `exp` din Rust și `Math.exp` din JS pot diferi în ultima zecimală, deci scorurile se compară la 9 zecimale, nu bit cu bit; regulile din Rust sunt un `enum` (nu se încarcă din JSON ca în JS).

## Etapa 10: învățare din feedback (`src/morph.js`) și demo live (`index.html`)
**Morfologie din feedback uman**: `MorphLM` compune rădăcină + sufix; logit = pondere pe (ultima literă a rădăcinii) + pondere pe (rădăcină); `accept` / `reject` = gradient de politică cu recompensă +1/-1, `fix` = gradient de entropie încrucișată spre sufixul corect; fiecare feedback întoarce lista de actualizări (tabelă, cheie, sufix, delta). Modelul nu conține nicio formă validă; „profesorul" e o funcție în afara lui (în teste: `abil` nu merge la rădăcini terminate în `b`/`m`, o regulă de jucărie, nu morfologie reală a limbii).
- Experiment (5 rădăcini, 3 sufixe, 20 pași de feedback, seed 5): masa de probabilitate pe forme valide la rădăcinile învățate 0.867 -> 0.991; la 4 rădăcini noi (nevăzute) 0.833 -> 0.948. Pe 8 seed-uri: 0.971-0.988 / 0.913-0.949, iar nicio rădăcină învățată nu pierde mai mult de 0.01 la un pas, deci nu uită.
- Atenție: la pasul 3 masa e identică cu pasul 0 (primele 3 rădăcini erau deja valide pentru toate sufixele), deci „retenția de la pasul 3" e trivială; testul verifică în schimb că nicio etapă nu scade masa cu mai mult de 0.01.
- `reject` lovește doar ramura vinovată: o rădăcină cu altă literă finală rămâne neschimbată, una nouă cu aceeași literă finală moștenește penalizarea (transferul). Export/import de stare pentru `localStorage`.
**Demo live** (`index.html`, fără build, doar module ES și `fetch` relativ; trebuie servit prin http, nu deschis ca `file://`): model pe litere cu procente și temperatură, model pe cuvinte cu subiect și atenție moale, laborator de feedback (`👍` / `👎` / `✏️`, stare în `localStorage`, export/import JSON) și inspector cu trace-ul ultimului pas. `.nojekyll` inclus. Verificat local cu un server static și captură headless. Nepublicat nicăieri.
Teste: 91/91.

## Etapa 11: sabloane cu masca (`src/template_index.js`, `corpus/words.json`)
`TemplateIndex`: `far%%%%%` / `Fr%%%%` (fara diferenta de majuscule, lungimea conta) filtreaza lexiconul pe schelet, cu masca de biti pentru litere obligatorii (`has`) si interzise (`forbid`). Pe sabloane fara potrivire sau cu masti care nu au cuvinte cunoscute, formeaza cuvinte noi prin beam search constrans: litera fixa e fortata, `%` ia litere din alfabet cu scorul modelului pe litere, rescorat si inapoi (`tabular.js` antrenat pe cuvinte inversate); atentia moale (probabilitate minima) face ca sablonul sa nu duca niciodata la fundatura. Rezultatele se ordoneaza: lexicon inainte de generat, frecventa, scor inainte+inapoi, alfabetic.
- Invata si forme gresite (`learn("farewel")` intra in lexicon si in model fara validare, iar scorul ei creste). Tabelul de corectii (`correct(gresit, corect)`): forma gresita nu mai antreneaza modelul (scorul scade), cea corecta e intarita, iar corectia se aplica si pe cuvintele generate; export/import de stare.
- Metrica pe lexiconul de 55 de cuvinte (prefix de 2 litere + literele din interior ca masca): top-1 = cuvantul corect in 54/55 cazuri, 1.05 candidati ramasi dupa masca in medie. Nemasurat: lexicon de 500-2000 de cuvinte, viteza.
- Limite: lexicon mic si cu cuvinte engleze/romanesti amestecate; doar litere a-z; formele noi sunt plauzibile ca litere, nu verificate ca sens.

## Etapa 12: voce interioară cu carantină (`src/inner_loop.js`)
Ciclu `propose -> parse -> score -> critique -> promote / quarantine / prune`, cu ponderi provizorii care nu ating modelul principal. `NeuronStore`: fiecare cuvânt nou din input intră în carantină (`w_eff = w_base * trust * decay^dt`, trust: carantină 0.20, provizoriu 0.50, verificat 1.0, auto-generat 0.15 la creare). `fitness = 0.45*parse_ok + 0.30*resonance + 0.25*novelty - 0.60*loop_penalty`; `innerLoop` verifică cel mult 3 noduri pe mesaj (cele cu cele mai puține probe), promovează la provizoriu doar la `fitness >= 0.7` și cel puțin 2 probe, șterge după 3 eșecuri; `accept` (omul) e singurul drum spre 1.0; `reject` înjumătățește factorul. Noduri auto-generate (variante pe șablon) apar doar din părinți care rezonează și, dacă repetă o cheie existentă, primesc `loop_penalty`. `graph(N)` dă top-N noduri și muchiile de co-activare pentru desen; export/import de stare.
- Constatare de calibrare: prima definiție a rezonanței (medie geometrică a probabilităților) dădea 0.156 pentru un cuvânt plauzibil (`farmer`) și ~0 pentru gunoi, iar bonusul de noutate (scade la a doua probă) făcea cuvântul bun să cadă. Rezonanța e acum `1 - |log-prob medie pe literă| / |log(1e-6)|`: `farmer` 0.865, `xqzvj` ~0; `farmer` e promovat la proba 2 (0.835), `xqzvj` e eliminat după 3 eșecuri.
- Constatare: fără condiția „doar părinții cu rezonanță >= 0.3 produc variante", gunoiul își genera singur un lanț de variante (`xqzvj -> xqcon -> xqfic`), exact riscul de „dialect" din discuție.
- Nu e în UI: harta de neuroni pe Canvas și jurnalul vocii interioare nu sunt încă în `index.html`; nu e portat în Rust. Teste: 107/107.

## Stage 13: chat, neuron map, TTL and quarantine budget (English UI)

`index.html` is now fully in English. Section 4 is a chat: the word model answers from its tables (`what is cpu` gives a definition, other input continues from the last known word). Everything you type is learned as a sentence; unknown words enter quarantine (trust 0.20). Section 5 is the Canvas neuron map: click a node, then Accept or Reject; a chart shows base-lexicon share vs. dialect weight per turn. `CFG.ttl = 12` turns removes unverified nodes (and the sentences that contain them are forgotten); `CFG.budget = 0.15` blocks new quarantine words once dialect weight reaches 15%. Open `index.html#map-demo` for a scripted run. Tests: 109 passing. Limits: tiny corpus, so free-form replies are often generic or off-topic.

## Stage 14: inner-voice judge and the "Christmas tree" map

`src/morphology.js`: `validateMorphology` (CV skeleton, allowed clusters, affixes) and `scoreCandidate` (`0.35 form + 0.35 resonance + 0.15 ctx - penalties`; reject < 0.3, promote >= 0.6 after 2 trials; only a human Accept gives `verified`). `src/treemap.js`: `drawChristmasTreeMap`, colour = computation state (cyan verified, green parse OK + resonance, amber quarantine, magenta just promoted, red parse FAIL / loop / voice reject, gray near TTL). Labels only on lit nodes and never overlapping; pulses travel along active edges with their contribution (`+0.97`, `pen:-0.60`); the Tree Glow checkbox switches to a flat diagnostic view with state names. Tests: 112 passing.

## Stage 15: curriculum (letters, syllables, words, sentences) and snapshots

`src/curriculum.js`: `Curriculum` with four stages. A stage unlocks when the one below has enough items (26 letters, 20 syllables, 15 words). An item is accepted only if its parts were learned first: a syllable needs known letters and one vowel group, a word needs known syllables (`syllabify`: one consonant goes to the next syllable, valid onset clusters stay together), a sentence needs known words. Refusals say what is missing. `lesson()` teaches the next batch from the base pools and falls back to a lower stage when nothing is eligible. The page has a School panel (Teach, Next lesson, Skip school, Reset) and snapshot buttons (Save, Compare, Restore) to isolate what the model knew before a public session from what it learned after. Chat learns new words only once stage 3 is open. Tests: 115 passing.

## Stage 16: Rust port of morphology and curriculum

`rust/src/morphology.rs` and `rust/src/curriculum.rs` (std only) port `src/morphology.js` and `src/curriculum.js` with the same arithmetic order and the same refusal texts. `aimodel school` prints a 210-line scenario (shape/affix verdicts, syllabification, 120 `scoreCandidate` cases over 5 contexts and 2 trial counts, gated teaching, lessons, skip, stage unlocks). `node bench/compare_rust_school.mjs` runs the same scenario in JS and compares line by line: 0 differences. Resonance in the scenario is a deterministic stand-in (sum of char codes), because `TemplateIndex` is not ported to Rust yet.

## Stage 17: static snapshot and replay for GitHub Pages

`corpus/replay_en.json` is a recorded session (16 steps: chat, idle inner-voice ticks, a teacher Accept) with a full map snapshot per step (nodes, edges, trace info, coherence history, journal). The page plays it at the top ("Watch a recorded session"): Play/Pause, Step, Restart, speed 0.5x-2x; `index.html#replay` starts it automatically. The replay reads one static JSON file and does nothing else: nothing is learned, stored or sent, so Pages needs no server, token or secret. `bench/make_replay.mjs` regenerates the file by running the real engines in the page (`#record`) on a fixed script in headless Edge (its temporary local server lives inside the Node process and is closed on exit). The replies are the real, randomly varied chat replies of that one recording. Map drawing was refactored into `renderMap` so live map and replay share the same code.

## Stage 18: the inner voice decides by three votes

`castVotes`, `tally`, `voteCandidate` in `src/morphology.js`; `innerLoop` uses them when `CFG.voting` is true. Three independent voters: **form** (alphabet/morphology shape score >= 0.6), **tables** (letter-table resonance >= 0.45), **context** (the word appeared next to at least one known word). Each votes yes/no, and the context voter abstains for a lone word (no context to judge). Two yes: accept (promotion to provisional still needs 2 trials, and only a human Accept makes a word verified). Two no: reject (fail, prune after 3 fails). Otherwise (an abstention) there is no majority and the old weighted fitness breaks the tie, which keeps the earlier calibration (rare real words such as zebra stay in quarantine, garbage such as qwrty is pruned). Context alone can never save garbage, and a good word without context still passes 2/3. The journal shows the votes (`form+ tables+ context-`), and the server returns them in `/api/say`. Tests: 127 passing. The votes are ported to Rust too (`cast_votes`, `tally`, `votes_text`, `vote_candidate` in `rust/src/morphology.rs`); the `school` scenario now has 96 extra `vote` lines (12 tokens x 4 contexts x 2 trial counts), 306 lines in total, and `node bench/compare_rust_school.mjs` reports 0 differences. `innerLoop` itself is not ported yet. The replay was re-recorded with the new journal format.

## Stage 19: RAG over local documents

`corpus/docs_en.json` (42 short passages) + `src/rag.js`. **Retrieval:** `DocIndex` is an inverted index (stem -> postings), score = sum of idf x (1 + ln tf) over the question's content stems, plus a bonus for adjacent word pairs, with a length normalisation; unseen words get the largest idf so they lower *coverage* (idf of matched stems / idf of all question stems); passages below `minCoverage` 0.5 are dropped, and no passage means `no_answer` (no invented text). **Generation:** `answer()` picks the best sentence (plus the next one) of each of the top 3 passages, trains a `WordLM` only on those sentences and lets it write from them; every 3-word window of the output must exist in the retrieved text, otherwise the best sentence is returned verbatim (`extractive_fallback`). The answer cites the sources it used (`[1][2]`). In the page a checkbox "use documents (RAG)" enables it; what people taught the model (topic recall) wins over documents, and questions are no longer learned as facts. Not done yet: web retrieval as a RAG source (a separate step, opt-in), indexing user-taught sentences, synonyms (retrieval is keyword based). Tests: 139 passing (6 RAG tests: ranking, no_answer, grounding windows, ablation without the cpu passage, no hardcoded phrases, runtime `add()`).

## Stage 20: web results as a temporary RAG source

`answerFromWeb(query, results)` in `src/rag.js` turns search results (title, url, snippet) into temporary documents: `cleanSnippet` keeps only complete sentences (a snippet cut mid-sentence is dropped, never quoted), then the same retrieve-and-write pipeline answers from them with the same 3-word grounding check. The answer is labelled "web sources (not verified, temporary)" with links and match percentages; the web documents are never merged into the local index, and nothing is learned unless you press "Remember this (to quarantine)" (words go to quarantine, the sentence becomes a taught sentence). The server no longer learns from web facts by default (`/api/search` learns only with `learn: true`). Typing `search web ...`, `wiki ...` or `reddit ...` (or the buttons) uses it; the opt-in checkbox "ask the web when no document answers" sends a question to Wikipedia through the server when no local passage covers it. Tests: 142 passing (3 new web tests on a fixture shaped like a real answer, no network in tests).

## Stage 21: Rust port of the inner loop and the template index

`rust/src/template_index.rs` ports `src/template_index.js` (skeleton mask filtering, forward + backward letter model, beam-search completion constrained by the pattern, `learn`, `correct`, `wordScore`) and `rust/src/inner_loop.rs` ports `src/inner_loop.js` (`NeuronStore`: quarantine, TTL 12 turns, 15 % budget, `accept`/`reject`/`prune`, edges; `innerLoop`: parse, three votes, fitness tie-break, promote/fail/prune, one auto variant per parent). Nodes are kept in a `Vec` so insertion order matches the JS `Map` (it decides ties in the pending sort and the float sum of the dialect share). `aimodel inner corpus/words.json` prints a 115-line scenario: word scores, 6 pattern completions (including `has`/`forbid` masks), learn + correct, 7 chat messages with 2 inner-loop rounds each, accept/reject, 16 idle rounds (TTL expiry), the final node and edge dump, and a budget-block case. `node bench/compare_rust_inner.mjs` runs the same scenario in JS and compares line by line: **0 differences** (the scenario hits promote 12x, fail 18x, prune 9x, keep 12x, 5 auto variants). Not ported yet: `graph()`/`exportState`/`importState`, `morph.js` (MorphLM), the server and the chat.

## Stage 22: LFM3-1.7B-HashLex hybrid, FTS5 KB, BLT-lite entropy & binary-table ablation

Full technical log: `LFM3_HASHLEX_LOG.md`. Adapted copy at `G:\ai-models\LFM3-1.7B-HashLex` (original `LFM3-1.7B` untouched):
- **Permanently pruned layers:** original `[18, 20]` (`24 -> 22` layers, `-115.4M` params, `3297.5 MB -> 3077.3 MB`), LoRA micro-healed on renumbered `16..21` (`150` steps, loss `1.7356 -> 0.1368`). Runs with `use_cache=False`, `dtype=torch.bfloat16`, `attn_implementation="eager"`.
- **Tier 0 Pre-GPU lookup + 3-vote gate** (`hashlex_voice.py`, `modeling_lfm3.py`): safe recursive-descent `mathctx` (word ops + Unicode hygiene), subject-position `defs_en.json`, exact-match `lookup_cache.json` (grounded `ACCEPT` only), `json.loads()` block check, `B3` abstain + `anti_double_down` retry (`0.03–0.11 ms`, `0` GPU).
- **Local SQLite FTS5 KB** (`hashlex_kb.py`): pure-stdlib `Porter + Trigram + BM25 + RRF` in front of CH1 (`max_chars=480`), technical synonyms, source-aware whole-word relevance guard (`cache` excluded from FTS5).
- **BLT-lite entropy stopping + Byte-Patch prototype** (`byte_patch_hashlex.py`): real per-token Shannon entropy stopping (`gpu`: `2.8/2.55`, `kb+gpu`: `3.2/2.9`, early `ABSTAIN` only when `mean_p < 0.65`) and a zero-tokenizer UTF-8 byte patcher (`8.00` vs `2.95 bytes/patch`, typo-lookup `9/10` in `0.54–0.91 ms`).
- **Soak benchmarks:** 30m baseline (`1,664` turns, `0` errors, stable `3153 MB` VRAM, `100%` math/trap/defs/cache, `63/554` adv KB FP) -> 3m tuned (`41.22 tok/s`, `max 2.62 s`, `kb_grounded ABSTAIN 17 -> 0`, `factual ACCEPT 67% -> 77%`, `1/118` on-topic KB hit, `0` errors/loops/empty).
- **In-memory binary-table ablation** (`exp_lfm_binary_table_ablation.py`): scanned all 22 remaining layers (`L16` `sliding_attention` highest `cos=0.86615`, none at `0.98–0.99`) and **temporarily replaced `L16` (`sliding_attention`)** with a 10-bit SimHash binary residual table (`267/1024` active buckets). Stop Rule triggered (`delta_ABSTAIN = +4 / +20.0%`, `H_mean: 1.528 -> 1.898`, `ACCEPT 8 -> 4` at `alpha=1.0`, `"Water is a liquid, not water."` hallucination). Wave 2 (`L17`) skipped; original `L16` restored; disk weights untouched. Binary/hash tables remain in Tier 0.
