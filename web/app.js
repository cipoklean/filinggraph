/* FilingGraph workbench: hydrates presets, query, timeline and benchmark
   when the FastAPI app is live on :8050; static content stands otherwise. */
(function () {
  "use strict";

  const params = new URLSearchParams(location.search);

  /* ?api= accepts only same-origin relatives or trusted demo hosts */
  function safeApiBase(raw) {
    if (!raw) return "";
    try {
      const u = new URL(raw, location.origin);
      if (u.origin === location.origin) return u.href.replace(/\/+$/, "");
      if (u.protocol !== "https:" && u.protocol !== "http:") return "";
      const h = u.hostname;
      if (h === "localhost" || h === "127.0.0.1" || /\.vercel\.app$/.test(h) || /\.sslip\.io$/.test(h)) {
        return u.href.replace(/\/+$/, "");
      }
    } catch (_) { /* malformed -> ignore */ }
    return "";
  }
  const API = safeApiBase(params.get("api") || window.FILINGGRAPH_API_BASE || "");
  const isLocalStaticPreview =
    (location.hostname === "127.0.0.1" || location.hostname === "localhost") &&
    location.port !== "8050" &&
    !params.has("api") &&
    !window.FILINGGRAPH_API_BASE;
  const LIVE = !isLocalStaticPreview && location.protocol !== "file:";
  const LOCAL_HOST =
    location.hostname === "127.0.0.1" || location.hostname === "localhost" || location.protocol === "file:";

  async function api(path, opts) {
    if (!LIVE) throw new Error("static page");
    const r = await fetch(API + path, opts);
    if (!r.ok) {
      if (r.status === 503) {
        try {
          const body = await r.json();
          if (body && (body.degraded || body.sources)) { body.__status = 503; return body; }
        } catch (_) { /* fall through */ }
      }
      const err = new Error(path + " -> " + r.status);
      err.status = r.status;
      try {
        const body = await r.json();
        if (body && body.detail) err.detail = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail);
      } catch (_) { /* non-JSON error body */ }
      throw err;
    }
    return r.json();
  }

  /* ---- question list selection & topology filter ---- */
  const qlist = document.getElementById("qlist");
  const qfilters = document.getElementById("qfilters");
  const qscroll = qlist ? (qlist.closest(".app__pane--list") || qlist.closest(".ui-win__body")) : null;
  const qinput = document.getElementById("qinput");
  const qasof = document.getElementById("qasof");
  const qvec = document.getElementById("qvec");
  let activeTopo = "all";

  function applyTopoFilter(topo) {
    activeTopo = topo || "all";
    if (qfilters) {
      qfilters.querySelectorAll(".qfilter").forEach((btn) => {
        const on = btn.getAttribute("data-topo") === activeTopo;
        btn.classList.toggle("is-on", on);
        btn.setAttribute("aria-pressed", on ? "true" : "false");
      });
    }
    if (qlist) {
      qlist.querySelectorAll(".ui-win__row").forEach((row) => {
        const rTopo = row.getAttribute("data-topo") || "";
        row.hidden = activeTopo !== "all" && rTopo !== activeTopo;
      });
    }
    if (qscroll) qscroll.scrollTop = 0;
  }

  function updateFilterCounts() {
    if (!qfilters || !qlist) return;
    const rows = [...qlist.querySelectorAll(".ui-win__row")];
    const counts = { all: rows.length };
    rows.forEach((r) => {
      const t = r.getAttribute("data-topo") || "";
      if (t) counts[t] = (counts[t] || 0) + 1;
    });
    qfilters.querySelectorAll(".qfilter").forEach((btn) => {
      const n = btn.querySelector(".qfilter__n");
      const t = btn.getAttribute("data-topo") || "all";
      if (n) n.textContent = String(counts[t] || 0);
    });
  }

  function selectRow(row) {
    if (!row) return;
    qlist.querySelectorAll(".ui-win__row").forEach((r) => r.classList.remove("is-sel"));
    row.classList.add("is-sel");
    const q = row.getAttribute("data-q");
    if (q) { qinput.value = q; runQuery(q, qasof.value || null); }
  }

  if (qfilters) {
    qfilters.addEventListener("click", (e) => {
      const btn = e.target.closest(".qfilter");
      if (btn) applyTopoFilter(btn.getAttribute("data-topo") || "all");
    });
  }

  if (qlist) {
    qlist.addEventListener("click", (e) => selectRow(e.target.closest(".ui-win__row")));
    qlist.addEventListener("keydown", (e) => {
      const row = e.target.closest(".ui-win__row");
      if (!row) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        selectRow(row);
        return;
      }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        const visible = [...qlist.querySelectorAll(".ui-win__row")].filter((r) => !r.hidden);
        const idx = visible.indexOf(row);
        const next = visible[idx + (e.key === "ArrowDown" ? 1 : -1)];
        if (next) {
          next.focus();
          next.scrollIntoView({ block: "nearest" });
        }
      }
    });
  }

  document.getElementById("qform").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = qinput.value.trim();
    if (q) runQuery(q, qasof.value || null);
  });

  /* ---- query -> dossier ---- */
  const dQ = document.getElementById("d-q");
  const dAnswer = document.getElementById("d-answer");
  const dBanner = document.getElementById("d-banner");
  const dSupplied = document.getElementById("d-supplied");
  const dPaths = document.getElementById("d-paths");
  const dTimeline = document.getElementById("d-timeline");
  const dVector = document.getElementById("d-vector");
  const dvAnswer = document.getElementById("dv-answer");
  const dvSources = document.getElementById("dv-sources");

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  function srcChipLabel(uid) {
    const m = /^([A-Za-z]+)_10k_(\d{4})\.pdf::(page_\d+)::(chunk_\d+)$/.exec(uid || "");
    if (!m) return uid;
    return `${m[1]} FY${m[2].slice(2)} ${m[3].replace("page_", "p.")}`;
  }

  let querySeq = 0;

  function edgePills(e, uidToRank) {
    return (e.source_uids || [])
      .map((u) => uidToRank[u] != null
        ? `<a class="src-pill" href="#src-${uidToRank[u]}" title="${esc(u)}">${uidToRank[u]}</a>`
        : `<button class="src-chip" type="button" data-chunk-uid="${esc(u)}" title="${esc(u)}">${esc(srcChipLabel(u))}</button>`)
      .join("");
  }

  function edgeRow(e, uidToRank) {
    const chip = e.is_current === false || e.invalidated_at
      ? '<span class="chip chip--sup">SUPERSEDED</span>'
      : '<span class="chip chip--cur">CURRENT</span>';
    const when = e.event_time ? `<span class="rel">· ${esc(e.event_time)}</span>` : "";
    return `<div class="path-row"><b>${esc(e.from_name || e.from_id)}</b>` +
      ` → <span class="rel rel-pill">${esc(e.relation_type)}</span> → ` +
      `<b>${esc(e.to_name || e.to_id)}</b>${when}${edgePills(e, uidToRank)}${chip}</div>`;
  }

  function chainRow(chain, uidToRank) {
    const edges = chain || [];
    const tag = edges.length >= 2 ? "Multi-hop" : "Direct";
    const segs = edges.map((e) =>
      `<b>${esc(e.from_name || e.from_id)}</b> → <span class="rel rel-pill">${esc(e.relation_type)}</span> → <b>${esc(e.to_name || e.to_id)}</b>` +
      edgePills(e, uidToRank));
    return `<div class="path-row"><span class="path-tag">${tag}</span> ${segs.join(' <span class="rel">·</span> ')}</div>`;
  }

  function fyRow(e, old, uidToRank) {
    const right = old ? `invalidated ${esc(e.invalidated_at || "earlier")}` : esc(e.event_time || "");
    return `<div class="fy-row${old ? " fy-row--old" : ""}"><span><b>${esc(e.from_name || e.from_id)}</b> → ` +
      `<span class="rel-pill">${esc(e.relation_type)}</span> → ${esc(e.to_name || e.to_id)}</span>` +
      `<span>${right}${edgePills(e, uidToRank)}</span></div>`;
  }

  function renderEvidence(res) {
    const uidToRank = {};
    (res.sources || []).forEach((s) => { uidToRank[s.chunk_uid] = s.rank; });

    /* Model-supplied graph evidence: the exact triples injected into the QA prompt */
    const supplied = res.supplied_graph_edges || [];
    dSupplied.innerHTML = supplied.length
      ? supplied.map((e) => edgeRow(e, uidToRank)).join("")
      : '<div class="path-row"><span class="rel">No graph edges were supplied to the model for this question.</span></div>';

    /* Walked HydraDB connecting paths + remaining walked edges */
    let pathsHtml = "";
    (res.connecting_paths || []).forEach((chain) => { pathsHtml += chainRow(chain, uidToRank); });
    const edges = [...(res.graph_edges || []), ...(res.superseded_edges || [])];
    const seen = new Set();
    const dedup = edges.filter((e) => {
      const k = (e.relation_id || "") + "|" + (e.from_name || e.from_id) + "|" + e.relation_type + "|" + (e.to_name || e.to_id) + "|" + (e.event_time || "");
      if (seen.has(k)) return false;
      seen.add(k);
      return true;
    });
    pathsHtml += dedup.map((e) => edgeRow(e, uidToRank)).join("");
    if (res.degraded === true && !res.llm_error) {
      const errs = (res.graph_errors || []).map(esc).join(" · ") || "graph retrieval degraded";
      pathsHtml += `<div class="path-row"><span class="rel" style="color:var(--p-muted)">Graph degraded: ${errs}</span></div>`;
    }
    dPaths.innerHTML = pathsHtml ||
      '<div class="path-row"><span class="rel">No graph paths for this question.</span></div>';

    const rows = [];
    for (const e of res.superseded_edges || []) rows.push(fyRow(e, true, uidToRank));
    for (const e of res.graph_edges || []) {
      if (e.event_time) rows.push(fyRow(e, false, uidToRank));
    }
    dTimeline.innerHTML = rows.length
      ? rows.join("")
      : '<div class="fy-row"><span class="rel" style="color:var(--p-muted)">No superseded relations detected for this query.</span></div>';

    const parent = document.getElementById("dossier-body");
    parent.querySelectorAll(".excerpt").forEach((n) => n.remove());
    (res.sources || []).slice(0, 6).forEach((s) => {
      const det = document.createElement("details");
      det.className = "excerpt";
      det.id = "src-" + s.rank;
      if (s.rank === 1) det.open = true;
      det.innerHTML =
        `<summary>${esc(s.source_file)} · ${esc(s.page_id)} · ${esc(s.chunk_id)}</summary>` +
        `<p class="excerpt__src">${esc(s.company_name)} · FY${s.fiscal_year} 10-K · ${esc(s.ticker)}</p>` +
        `<div>${esc(s.excerpt)}</div>` +
        `<button class="view-full" type="button" data-chunk-uid="${esc(s.chunk_uid)}">View full excerpt</button>`;
      parent.appendChild(det);
    });
  }

  async function runQuery(question, asOf) {
    const mySeq = ++querySeq;
    dQ.textContent = question;
    dBanner.classList.remove("is-on");
    dAnswer.innerHTML = '<span style="color:var(--p-muted)">Running retrieval…</span>';
    try {
      const body = { question, compare_vector: !!(qvec && qvec.checked) };
      if (asOf) body.as_of = asOf;
      const res = await api("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (mySeq !== querySeq) return;

      const uidToRank = {};
      (res.sources || []).forEach((s) => { uidToRank[s.chunk_uid] = s.rank; });

      if (res.llm_error || res.answer == null) {
        /* 503 degraded: the QA LLM is down, but every retrieved artifact is intact */
        dBanner.classList.add("is-on");
        dAnswer.innerHTML = `<span style="color:var(--p-muted)">${esc(res.detail || "QA LLM unavailable")}${res.llm_error ? " · " + esc(res.llm_error) : ""}</span>`;
      } else {
        const pills = (res.sources || [])
          .map((s) => `<a class="src-pill" href="#src-${s.rank}" title="${esc(s.chunk_uid)}">${s.rank}</a>`)
          .join("");
        let answerHtml = esc(res.answer) + (pills ? " " + pills : "");
        if (res.abstained === true) {
          answerHtml += ' <span class="rel-pill" style="color:var(--p-muted);background:color-mix(in srgb,var(--p-muted) 12%,transparent)">Abstained · insufficient verified evidence</span>';
        }
        dAnswer.innerHTML = answerHtml;
      }

      if (res.vector_comparison) {
        dVector.classList.add("is-on");
        dvAnswer.textContent = res.vector_comparison.answer || "(no answer)";
        dvSources.innerHTML = (res.vector_comparison.sources || [])
          .map((s) => `<div class="path-row"><span class="rel">[${s.rank}]</span> <b>${esc(s.source_file)}</b>` +
            ` <span class="rel">· ${esc(s.page_id)} · ${esc(s.chunk_id)}</span>` +
            `<button class="src-chip" type="button" data-chunk-uid="${esc(s.chunk_uid)}">${esc(srcChipLabel(s.chunk_uid))}</button></div>`)
          .join("");
      } else {
        dVector.classList.remove("is-on");
      }

      renderEvidence(res);
    } catch (err) {
      if (mySeq !== querySeq) return;
      /* keep every piece of dossier evidence already on screen */
      if (err.status === 429) {
        dAnswer.innerHTML = `<span style="color:var(--p-muted)">${esc(err.detail || "Rate limit exceeded — please wait a moment.")}</span>`;
      } else {
        const hint = LOCAL_HOST
          ? 'API offline — start the backend with <code>make serve</code>. '
          : "The live API is unreachable right now. ";
        dAnswer.innerHTML = `<span style="color:var(--p-muted)">${hint}${esc(err.message)}</span>`;
      }
    }
  }

  /* ---- inline citation jump + full chunk modal ---- */
  const dossierBody = document.getElementById("dossier-body");
  const cm = document.getElementById("chunk-modal");

  dossierBody.addEventListener("click", (e) => {
    const pill = e.target.closest(".src-pill");
    if (pill && pill.getAttribute("href")) {
      e.preventDefault();
      const det = document.getElementById(pill.getAttribute("href").slice(1));
      if (det) { det.open = true; det.scrollIntoView({ behavior: "smooth", block: "center" }); }
      return;
    }
    const chip = e.target.closest("[data-chunk-uid]");
    if (chip) {
      e.preventDefault();
      openChunkModal(chip.getAttribute("data-chunk-uid"));
    }
  });

  async function openChunkModal(uid) {
    if (!cm) return;
    document.getElementById("cm-loc").textContent = uid;
    document.getElementById("cm-meta").textContent = "Loading filing chunk…";
    document.getElementById("cm-text").textContent = "";
    cm.showModal();
    try {
      const c = await api("/api/chunk/" + encodeURIComponent(uid));
      document.getElementById("cm-loc").textContent = `${c.source_file} · ${c.page_id} · ${c.chunk_id}`;
      document.getElementById("cm-meta").textContent = `${c.company_name} · FY${c.fiscal_year} 10-K · ${c.ticker}`;
      document.getElementById("cm-text").textContent = c.text;
    } catch (err) {
      document.getElementById("cm-meta").textContent = "Chunk unavailable: " + err.message;
    }
  }
  document.getElementById("cm-close").addEventListener("click", () => cm.close());
  cm.addEventListener("click", (e) => { if (e.target === cm) cm.close(); });

  /* ---- entity timeline chips ---- */
  async function loadTimeline(entity) {
    const asOf = qasof.value || "";
    dTimeline.innerHTML = `<div class="fy-row"><span class="rel" style="color:var(--p-muted)">Loading ${esc(entity)} timeline${asOf ? " as of " + esc(asOf) : ""}…</span></div>`;
    try {
      const res = await api("/api/timeline?entity=" + encodeURIComponent(entity) + (asOf ? "&as_of=" + encodeURIComponent(asOf) : ""));
      const rows = [];
      for (const ch of res.timeline || []) {
        for (const v of ch.versions || []) {
          rows.push(fyRow(
            {
              from_name: ch.from_name, relation_type: ch.relation_type,
              to_name: v.to_name, event_time: v.event_time,
              invalidated_at: v.invalidated_at, source_uids: v.source_uids,
            },
            !v.is_current && !!v.invalidated_at,
            {},
          ));
        }
      }
      const head = `<div class="fy-row"><span class="rel" style="color:var(--p-muted)">${esc(entity)} · ` +
        `${res.changed_target_chains} changed-target chains · ${res.superseded_chains} superseded` +
        `${res.as_of ? " · as of " + esc(res.as_of) : " · latest"}</span></div>`;
      dTimeline.innerHTML = head + (rows.join("") ||
        '<div class="fy-row"><span class="rel" style="color:var(--p-muted)">No temporal relations for this entity.</span></div>');
    } catch (err) {
      dTimeline.innerHTML = `<div class="fy-row"><span class="rel" style="color:var(--p-muted)">Timeline unavailable: ${esc(err.detail || err.message)}</span></div>`;
    }
  }
  document.getElementById("tl-amt").addEventListener("click", () => loadTimeline("AMT"));
  document.getElementById("tl-spg").addEventListener("click", () => loadTimeline("SPG"));

  /* ---- presets hydration ---- */
  (async () => {
    try {
      const data = await api("/api/presets");
      if (!data.presets || !data.presets.length || !qlist) return;
      qlist.innerHTML = "";
      const topoTone = { cross_company: "4", cross_year: "3", intra_doc: "1" };
      data.presets.forEach((p, i) => {
        const li = document.createElement("li");
        const topo = p.topology || "other";
        li.className = "ui-win__row" + (i === 0 ? " is-sel" : "");
        li.setAttribute("data-row", "");
        li.setAttribute("data-topo", topo);
        li.setAttribute("data-q", p.question);
        li.setAttribute("tabindex", "0");
        const tk = (p.tickers || []).length > 1
          ? p.tickers.join(" vs ")
          : ((p.tickers || [])[0] || topo);
        const num = String(i + 1).padStart(2, "0");
        const safeTopoCls = /^[a-z_]+$/.test(topo) ? ` q-tag--${topo}` : "";
        li.innerHTML =
          `<span class="ui-avatar" data-tone="${topoTone[topo] || ((i % 5) + 1)}">${num}</span>` +
          `<span class="q-row__head">` +
            `<span class="ui-win__who">${esc(tk)}</span>` +
            `<span class="q-row__meta">` +
              `<span class="q-tag${safeTopoCls}">${esc(topo)}</span>` +
              `<span class="q-tag q-tag--hops">${p.hop_count} hops</span>` +
            `</span>` +
          `</span>` +
          `<span class="ui-win__sub">${esc(p.question)}</span>`;
        qlist.appendChild(li);
      });
      updateFilterCounts();
      applyTopoFilter(activeTopo);
    } catch (_) { /* static list stands */ }
  })();

  /* ---- benchmark hydration ---- */
  const STATIC_PAIRS = [
    {
      vector_rag: {
        question_id: "qualitative_3hop_cross_company_type1-00059",
        topology: "cross_company",
        question: "How does AMT's use of subsidiary equity interests as collateral for the $525.0 million Series 2015-2 Notes compare with SPG's strategy of monetizing equity interests through disposals, particularly in light of SPG's $18.8 million gain from such transactions?",
        answer: "The provided context does not contain the $525.0 million Series 2015-2 Notes figure, nor does it describe AMT pledging subsidiary equity interests as collateral for those notes. …",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2022.pdf::page_117::chunk_1", "SPG_10k_2022.pdf::page_63::chunk_1"],
        retrieved_label: "6 chunks retrieved, all FY2023/FY2024 — both FY2022 gold filings missed",
      },
      filinggraph: {
        answer: "AMT's Series 2015-2 Notes ($525.0 million, issued May 2015 by wholly owned subsidiary GTP Acquisition Partners) are secured by mortgages on substantially all of the 2015 Secured Sites and their operating cash flows…",
        verdict: "correct",
        connecting_paths: [[
          { from_name: "Series 2015-2 Notes", relation_type: "SUBJECT_TO", to_name: "Financial Covenants" },
          { from_name: "SPG", relation_type: "SUBJECT_TO", to_name: "Financial Covenants" },
        ]],
        edges_label: "Series 2015-2 Notes → SUBJECT_TO → Financial Covenants ← SUBJECT_TO ← SPG · 3 connecting paths",
      },
    },
    {
      vector_rag: {
        question_id: "quantitative_2hop_cross_year-00111",
        topology: "cross_year",
        question: "How did the net value of SPG's acquired above market lease intangibles evolve from 2022 to 2023, and what does this indicate about the company's lease portfolio during that period?",
        answer: "The provided context does not contain the 2023 figures for acquired above market lease intangibles, so the 2022-to-2023 evolution of that specific line item cannot be determined. …",
        verdict: "wrong",
        gold_chunk_uids: ["SPG_10k_2022.pdf::page_107::chunk_8", "SPG_10k_2023.pdf::page_103::chunk_4"],
        retrieved_label: "FY2022 gold page_107::chunk_8 recalled; FY2023 gold missed — Vector pulled non-gold SPG_10k_2023.pdf::page_153::chunk_5",
      },
      filinggraph: {
        answer: "SPG's acquired above market lease intangibles, net, declined from $10,696 thousand at year-end 2022 to $5,629 thousand at year-end 2023, a decrease of $5,067 thousand (about 47%)…",
        verdict: "correct",
        connecting_paths: [],
        edges_label: "paths: 0 — answered from 8 supplied graph edges: SPG → DISCLOSES / Accumulated Amortization → IMPACTS → Acquired Above Market Lease Intangibles",
      },
    },
    {
      vector_rag: {
        question_id: "quantitative_2hop_intra_doc-00572",
        topology: "intra_doc",
        question: "What is the total amount of perpetual land easement payments reported by AMT in the cash flows from financing activities for both periods mentioned in the provided excerpts, and how does this impact the company's deferred financing costs?",
        answer: "The provided 10-K context does not contain any figure for perpetual land easement payments reported by AMT in cash flows from financing activities, nor any disclosure of how such payments would impact deferred financing costs. …",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2024.pdf::page_136::chunk_5", "AMT_10k_2024.pdf::page_136::chunk_3"],
        retrieved_label: "both gold AMT_10k_2024 page_136 chunks missed",
      },
      filinggraph: {
        answer: "Perpetual land easement payments (within Deferred financing costs and other financing activities): FY2024 $32.7 million, FY2023 $38.7 million — $71.4 million total…",
        verdict: "correct",
        connecting_paths: [[
          { from_name: "AMT", relation_type: "REPORTS_METRIC", to_name: "Perpetual Land Easement" },
          { from_name: "AMT", relation_type: "REPORTS_METRIC", to_name: "Deferred Financing Costs" },
        ]],
        edges_label: "AMT → REPORTS_METRIC → Perpetual Land Easement · AMT → DISCLOSES → Cash Flows from Financing · 6 connecting paths",
      },
    },
  ];

  let pairData = STATIC_PAIRS;
  const pairTabs = document.getElementById("pair-tabs");
  function showPair(i) {
    const p = pairData[i];
    if (!p || !p.vector_rag) return;
    const v = p.vector_rag;
    const vc = (verdict) => "v-chip v-chip--" + (verdict === "correct" ? "correct" : verdict === "partial" ? "partial" : "wrong");
    const clip = (s, n) => { s = String(s || ""); return s.length > n ? s.slice(0, n - 1).replace(/\s+\S*$/, "") + "…" : s; };
    document.getElementById("pv-q").textContent = clip(v.question, 160);
    document.getElementById("pv-a").textContent = clip(v.answer, 240);
    document.getElementById("pv-verdict").textContent = v.verdict;
    document.getElementById("pv-verdict").className = vc(v.verdict);
    document.getElementById("pv-hops").textContent = clip(
      "gold: " + (v.gold_chunk_uids || []).join(" + ") + " · retrieved: " +
      (v.retrieved_label || (v.retrieved_chunk_uids || []).join(", ")), 120);
    if (p.filinggraph) {
      document.getElementById("pf-q").textContent = clip(p.filinggraph.answer || "", 240);
      document.getElementById("pf-verdict").textContent = p.filinggraph.verdict;
      document.getElementById("pf-verdict").className = vc(p.filinggraph.verdict);
      const chains = (p.filinggraph.connecting_paths || [])
        .map((chain) => (chain || [])
          .map((e) => `${e.from_name || "?"} → ${e.relation_type || "?"} → ${e.to_name || "?"}`)
          .join(" · "));
      const edges = p.filinggraph.edges_label ||
        chains.join(" · ") ||
        (p.filinggraph.graph_edges || []).slice(0, 4)
          .map((e) => `${e.from_name || "?"} → ${e.relation_type || "?"} → ${e.to_name || "?"}`).join(" · ");
      document.getElementById("pf-hops").textContent = clip(edges || "graph paths recorded in eval_results.json", 120);
    }
  }
  if (pairTabs) {
    pairTabs.addEventListener("click", (e) => {
      const b = e.target.closest(".pair-tab");
      if (!b) return;
      pairTabs.querySelectorAll(".pair-tab").forEach((t) => t.classList.remove("is-on"));
      b.classList.add("is-on");
      showPair(parseInt(b.getAttribute("data-pair"), 10));
    });
  }

  (async () => {
    try {
      const data = await api("/api/benchmark");
      const sums = data.summaries || {};
      const pct = (x) => (x == null ? "—" : (x * 100).toFixed(1) + "%");
      const put = (key, val) => {
        const el = document.querySelector(`[data-bench="${key}"]`);
        if (el && val != null) el.textContent = val;
      };
      for (const arm of ["vector_rag", "hybrid_rag", "matched_nograph", "filinggraph"]) {
        const s = sums[arm];
        if (!s) continue;
        put(arm + ".strict_accuracy", pct(s.strict_accuracy));
        put(arm + ".mean_score", pct(s.mean_score));
        put(arm + ".all_hops_recall", pct(s.all_hops_recall));
        const bt = s.by_topology || {};
        put(arm + ".cc_strict", pct(bt.cross_company && bt.cross_company.strict_accuracy));
        put(arm + ".cy_strict", pct(bt.cross_year && bt.cross_year.strict_accuracy));
        put(arm + ".mean_cost_usd", "$" + (s.mean_cost_usd || 0).toFixed(5));
      }
      const paired = data.paired || {};
      const pv = paired.filinggraph_vs_vector_rag;
      if (pv) put("filinggraph.paired_vec", pv.better + "W · " + pv.worse + "L");
      const pairs = data.paired_examples || [];
      if (pairs.length && pairTabs) {
        pairData = pairs;
        pairTabs.innerHTML = "";
        pairs.slice(0, 6).forEach((p, i) => {
          const b = document.createElement("button");
          b.className = "pair-tab" + (i === 0 ? " is-on" : "");
          b.type = "button";
          b.setAttribute("data-pair", String(i));
          b.textContent = "Q" + (i + 1) + " · " + (p.vector_rag ? p.vector_rag.topology : "pair");
          pairTabs.appendChild(b);
        });
        showPair(0);
      }
    } catch (_) { /* static table stands */ }
  })();
})();
