# agente/26 — Sección 2: consumer integration (issues #25, #20, #7)

Estado al 2026-12-15 (~09:00 UTC). Agente de la casa, sección 2 del issue índice #26.
Repo HiGHS-dse: clone real `<work>/highs-dse-pub` (the build host), worktree del
dueño `~/tmp/wt-highs-gtlu` (feat/gtlu-factor @ ae75b0ee2, NO empujado, bundle en
contabo `~/tmp/gtlu-hi-contabo-w4/highs-gtlu-factor-ae75b0ee2.bundle`).

## Rama del agente (HiGHS-dse)
- `agente/26-20-density-hint` @ **773b42bc1** (worktree `<work>/wt-hi-agen26`,
  commit local; NO empujado — el fork gtopt-community/HiGHS-dse es público y la
  compuerta de publicación sigue cerrada).
  - Wiring de 8be7c1f: `GtluFactor::{ftran,btran}` toman `expected_density` (default -1)
    y lo pasan a `BasisLu::{ftran,btran}`. `HSimplexNla::{ftran,btran}{,InScaledSpace}`
    threadean `gtlu_density` (default -1): solo col_aq_density (FTRAN a_q),
    row_ep_density (BTRAN e_p), row_DSE_density (DSE FTRAN); -1 en el resto
    (BFRT, dual_col, primal, PSE, cond-est, …). HFactor inalterado.
  - Nueva opción `simplex_gtlu_density_hint` (default on); `simplex_gtlu_save_row`
    ahora default **on** (requiere gtlu >= f11c5a6, el fix klein1; la rama apunta a
    gtlu feat/simplex-lu 277761d).
  - Build contabo: `~/tmp/agen26/build-hi` (g++-15, FAST_BUILD, GTLU_SOURCE_DIR=
    gtlu-src@277761d, ALL_TESTS=ON). OJO: en contabo/the GPU host cmake elige clang++
    si `~/.local/bin` o `/usr/local/bin` están primero en PATH — hay que fijar
    `-DCMAKE_CXX_COMPILER=/usr/bin/g++-15` o el link de highs-bin falla con refs std.

## Validación de la rama (contabo, 2026-12-15)
- ctest -j8 build-hi: **199/199 pasados** (save_row ON + hint ON). La cifra 566 del
  issue es doctest-cases; ctest agrupa en 199 tests.
- Corpus 132 LP mirror w=4 (update_limit=1000, clock_weight=4) con save_row+hint:
  corr_new_w4sr (validate2.sh), en curso. Ojo: el primer corr_new_sr fue inválido
  (rc=127 — driver/gtlu_ab.cpp no estaba en ~/tmp/agen26/driver/; el dir se creó
  vacío). Siempre smoke-testear el driver antes de un corr.
- A/B hint callgrind (maros-r7/fit2p/pilot87 × on/off): relanzado en cg-hint/.
- ex10: par lanzado directo (corr_ex10).
- irish adapter: hfactor SIGKILL-ed (OOM host) tras 54 min al 80% CPU; **w4 ~7-8 h al
  98.7% CPU y sigue** (pid 1147626, RSS ~235 MB) — no colgado, solve larguísimo;
  coherente con los "stuck" de the build host (lentitud extrema, no loop).

## #25 irish-electricity (standalone, the GPU host ~/tmp/agen26)
Builds gtlu (bench, KLU ref de ~/gtlu-data/ss): master 47a3584, origin/master 66b1678,
feat/simplex-lu 277761d, feat/consumer-lu-fixes b4d6a0b — los 4 rc=0.
- `gtlu_bench --real data/irish/{simplex,pdlp_crossover}` (master/omaster/consumer;
  277761d tiene bench viejo sin --real): **static_order FALLA en todas las bases B_i**
  no triviales ("zero diagonal the static order cannot pivot past", rango estructural
  completo). threshold/threshold+max/KLU factorean OK.
- Fill (scaled, threshold vs KLU): B_1 0.75x, B_5 6.9x, B_8 8.3x, B_10 6.8x, B_11 4.7x.
  consumer (threshold_fallback_growth) = idéntico a master en fill/tiempos (no dispara
  fallback en estas matrices).
- `gtlu_simplex_bench --replay` (19 replays = 12 simplex + 7 pdlp_crossover): **los 4
  rc=0 en las 4 versiones, sin colgues**. "zero pivot (singular basis next)" en
  pdlp_crossover es artefacto del path grabado (idéntico paso en las 4 versiones).
- Backward error (--check 50/100): max berrF master=1.6e-13, omaster=1.6e-13,
  consumer=1.6e-13, simplex=1.4e-13; simplex tiene 1 update inestable extra
  (refactor, benigno).
- ADAPTER (contabo, driver gtlu_ab7e = gtlu 7e13d7d, w=4): hfactor de
  irish-electricity corrió 54 min al 80% CPU y fue **SIGKILL-ed (rc=137, OOM del
  host, no del solver)** en presión de memoria del build -j8 + callgrind + producción.
  w4 en curso al corte. ex10 encadenado detrás.

## #20 segundo set w=4 (contabo cg2, completo: 18 .ann)
Inclusivo Ir (G=1e9): LP | total hf→w4 (ratio) | iters hf→w4
- maros-r7 17.06→35.24 (2.07) | 4487→5083
- pilot87 41.91→45.65 (1.09) | 11056→9839
- fit2p 10.22→9.52 (0.93) | 4907→4845
- cen14 50.53→44.19 (0.87) | 30764→30681
- guatemala p18 12.00→11.53 (0.96) | 23633→23541
- pet27 p12 51.69→42.56 (0.82) | 24258→24446
- plp2y p1 37.78→33.11 (0.88) | 18207→18555
- plp2y p26 14.18→11.74 (0.83) | 10359→10441
- min899 103.09→89.19 (0.86) | 38468→36445
**Geomean 9 LP: 0.989; ex-maros-r7: 0.902.** maros-r7 y pilot87 los únicos >1.
Detalle ratios ftran/btran/update/build: maros-r7 2.48/2.43/10.8/1.38; pilot87
1.02/1.58/2.81/0.94; fit2p 0.88/1.15/1.07/1.26; cen14 0.84/0.72/4.63/0.77;
guatemala 0.96/1.19/3.63/0.88; pet27 0.72/0.74/5.51/1.04; plp2y p1 0.74/0.86/5.93/1.05;
plp2y p26 0.71/0.78/5.87/1.06; min899 0.77/0.93/5.07/1.19.
Perfil maros-r7 (w4): update 2.28G ≈ update_ft 2.20G con ftran_l/ftran_r/btran_l del
eta (heap stl_heap 235M, build_ur_list 353M) — lo que ataca save_row (f11c5a6+).

## #20 wall timings (the GPU host, g++-15, taskset -c5, 3 rondas intercaladas)
Medianas por LP (hf vs gtlu w4, segundos): maros-r7 2.25/3.67 (1.63x);
fit2p 0.786/0.741 (0.94); pilot87 3.62/3.59 (0.99); pilot 0.91/1.08 (1.18);
25fv47 0.143/0.157 (1.10); d2q06c 0.872/0.898 (1.03); degen3 0.147/0.151 (1.03);
greenbeb 0.899/0.688 (**0.77**); perold 0.0507/0.0471 (0.93). Todos Optimal, obj
coinciden (pilot diff 9.5e-12 rel, dentro de 1e-6).

## #7 (bench simplex, the GPU host, logs/bench7-{simplex,master}.txt — ALLDONE)
Pendiente: extraer tabla (harvest). Veredicto preliminar con datos de arriba:
end-to-end = iters × costo/paso; a w=4 gtlu ya gana o empata en 6/9 LP (Ir total
0.93–1.09 ex-maros-r7); maros-r7 sigue siendo el outlier (update 10x).

## #4 repins (sin ejecutar, solo lectura)
- gtopt-dynamics (gtopt-dynamics-wt-gtlu @ feat/gtopt-lu-naming, docs renombrando a
  "gtopt-lu"): usa `gtlu::amd_order(pattern)` (dae_problem.cpp:313) y queda bloqueado
  en la API pública threshold_fallback/amd_order (commit 05c5322).
- gtlu::amd_order: público en master 47a3584 (sparse_lu.hpp:948) y en consumer
  b4d6a0b (:986); **ausente en feat/simplex-lu 277761d** (rama bench-only).
- `Options::threshold_fallback_growth`: **solo en feat/consumer-lu-fixes b4d6a0b**
  (sparse_lu.hpp:600); no está en master 47a3584/66b1678.
- Falta en gtlu para el repin gtopt→gtlu-2: el merge de la tanda gtlu-2 a master
  (cola #18: consumer-lu-fixes incluido). Hasta que master no lo absorba, gtopt y
  gtopt-dynamics no pueden repinnear a un master estable.

## Infra
- the GPU host ~/tmp/agen26: clone gtlu, w/{master,omaster,simplex,consumer}, data/irish,
  data/bench (9 lp_*), driver/gtlu_ab_{aw,gcc}, logs/*. NO tocar ~/gtopt-lu-dev
  (agente #21) ni ~/gtlu-data (rsync en curso de otra sesión; ss/ es de Solo lectura).
- contabo ~/tmp/agen26: highs-src (rama), gtlu-src@277761d, build-hi, validate.sh,
  cg2.sh (cola callgrind), annsum.py, ex10wait.sh. ~/tmp/gtlu-hi: datos vivos del
  dueño (corr_w4*, cg/, driver/gtlu_ab7e, irish/).
- Todo proceso largo va bajo nohup en el host remoto; los ssh-launcher mueren a los
  660 s pero los nohup sobreviven.

## Checkpoint 3 (15-dic ~12:30 UTC)
- corr_new_w4sr: 128/132 pares completos, 0 mismatches (rc=0 todos). Faltan las 4
  últimas entradas de inst_b3.txt (ex10, hang_q2, min899, vad_atd1_f1 — los LP más
  largos), en curso. Ojo: "corr rc=0" en logs-corr.status era del intento inválido.
- Wall new-branch (the GPU host, misma sesión, medianas): maros-r7 2.54s (1.64x hf),
  fit2p 0.69 (0.93), pilot87 3.99 (1.13), pilot 0.97 (1.06), 25fv47 0.16 (1.12),
  d2q06c 0.85 (0.98), degen3 0.17 (1.18), greenbeb 0.96 (1.09), perold 0.05 (0.92).
  Geomean ~1.10. Ojo: las x hay que calcularlas dentro de cada sesión (el hfactor
  referencia varía entre sesiones: 2.25s vs 1.54s en maros-r7).
- Iters new vs old branch: greenbeb 6764→8252 y pilot87 9839→11511 empeoran el path
  (con los 10 commits de 277761d + save_row + hint); maros-r7 estable ~5060-5080.
- bench7 con maros_r7: simplex step 92.5 µs (upd 8.2) vs master 127.3 (upd 21.8).
- gdb attach en contabo bloqueado por yama ptrace_scope (sin root): no backtrace
  posible; el w4 irish se diagnosticó vía /proc (state R, 98.7% CPU, wchan 0).
- Unit tests doctest: gtlu-factor 96 assertions/3 casos OK; Rays-klein1 17 assertions
  OK (save_row ON).
- ex10 (par, driver viejo 7e13d7d): corr_ex10 corriendo (hfactor hace ~2h, LP largo).

## Checkpoint 4 (15-dic ~13:15 UTC)
- ex10 par CERRADO (driver viejo gtlu_ab7e = 7e13d7d, w=4): hfactor Optimal obj=1e2
  iters=46395 inv=207; gtlu Optimal obj=1e2 iters=48862 inv=180; 0 mismatch.
  (wall 590s vs 831s en caja cargada — no comparable).
- corr_new_w4sr 260/264: ex10 y hang_q2 pares completos (0 mismatches acumulados),
  min899 hfactor en curso, luego min899-gtlu y vad_atd1 par.
- Wall-newbranch y bench7-maros_r7 ya en checkpoint 3.

## Checkpoint 5 (15-dic ~14:00 UTC)
- corr_new_w4sr FINAL: 132/132 pares, 0 mismatches, INVERTs gtlu 2866 vs hf 3427
  (0.836), update_limit=1000 + clock_weight=4, save_row ON + hint ON, gtlu 277761d.
- A/B hint (callgrind Ir/iter, new branch): maros-r7 ON 6.24M vs OFF 5.78M (+8%);
  pilot87 ON 4.48M vs OFF 4.27M (+5%); fit2p 1.906M vs 1.912M (neutro). Iteraciones
  divergen con el hint (cambia elecciones de modo de solve): maros-r7 5061/5167,
  pilot87 11511/10369, fit2p 4865/4910.
  -> simplex_gtlu_density_hint queda default OFF (commit 1b72ae4d7 en la rama; wiring
  permanece). New branch vs old 7e13d7d por iter: maros-r7 0.83x, fit2p 0.97x,
  pilot87 0.92x (Ir/iter, hint off ambos lados nuevos).
- ex10 (driver viejo): par completo, ambos Optimal obj=1e2.
- irish: w4 7h45m al 98.8% CPU (vivo); hfactor2 reiniciado 10:07 CET, 1h07m al 99%.
- Pendiente: ctest tras el flip del hint default (rebuild en curso).

## Cierre (15-dic ~15:00 UTC) — estado para retomar
- irish adapter (contabo ~/tmp/gtlu-hi/irish/): w4 gtlu pid 1147626 vivo ~8h22m al
  98.8% CPU (sin colgar; w4.out aún vacío); hfactor2 pid 2131023 vivo ~1h44m al 99%.
  Comando para retomar la comparación: tail w4.out hfactor2.out (RESULT al final);
  logs: run.log / hfactor2.log.
- Todo lo demás CERRADO: corpus 132/132 (0 mismatches), A/B hint (default OFF,
  commit 1b72ae4d7), ex10 par completo, 2do set w=4 completo, wall old+new,
  bench7 ×2 versiones, ctest 199/199 tras el flip.
- Evidencia cruda: the build host ~/tmp/agen26-notes/data/ (logs the GPU host + cg-hint +
  corr jsonl).
