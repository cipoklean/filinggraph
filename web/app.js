/* FilingGraph workbench: hydrates presets, query, timeline and benchmark
   when the FastAPI app is live on :8050; static content stands otherwise. */
(function () {
  "use strict";

  const params = new URLSearchParams(location.search);
  const API = (params.get("api") || window.FILINGGRAPH_API_BASE || "").replace(/\/+$/, "");
  const isLocalStaticPreview =
    (location.hostname === "127.0.0.1" || location.hostname === "localhost") &&
    location.port !== "8050" &&
    !params.has("api") &&
    !window.FILINGGRAPH_API_BASE;
  const LIVE = !isLocalStaticPreview && location.protocol !== "file:";

  async function api(path, opts) {
    if (!LIVE) throw new Error("static page");
    const r = await fetch(API + path, opts);
    if (!r.ok) {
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

  /* ---- question list selection ---- */
  const qlist = document.getElementById("qlist");
  const qinput = document.getElementById("qinput");
  const qasof = document.getElementById("qasof");

  function selectRow(row) {
    if (!row) return;
    qlist.querySelectorAll(".ui-win__row").forEach((r) => r.classList.remove("is-sel"));
    row.classList.add("is-sel");
    const q = row.getAttribute("data-q");
    if (q) { qinput.value = q; runQuery(q, qasof.value || null); }
  }

  if (qlist) {
    qlist.addEventListener("click", (e) => selectRow(e.target.closest(".ui-win__row")));
  }

  document.getElementById("qform").addEventListener("submit", (e) => {
    e.preventDefault();
    const q = qinput.value.trim();
    if (q) runQuery(q, qasof.value || null);
  });

  /* ---- query -> dossier ---- */
  const dQ = document.getElementById("d-q");
  const dAnswer = document.getElementById("d-answer");
  const dPaths = document.getElementById("d-paths");
  const dTimeline = document.getElementById("d-timeline");

  function esc(s) {
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;").replace(/'/g, "&#39;");
  }

  let querySeq = 0;

  function edgePills(e, uidToRank) {
    return (e.source_uids || [])
      .filter((u) => uidToRank[u] != null)
      .map((u) => `<a class="src-pill" href="#src-${uidToRank[u]}" title="${esc(u)}">${uidToRank[u]}</a>`)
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
    const segs = (chain || []).map((e) =>
      `<b>${esc(e.from_name || e.from_id)}</b> → <span class="rel rel-pill">${esc(e.relation_type)}</span> → <b>${esc(e.to_name || e.to_id)}</b>` +
      edgePills(e, uidToRank));
    return `<div class="path-row"><span class="rel">Multi-hop path:</span> ${segs.join(' <span class="rel">·</span> ')}</div>`;
  }

  function fyRow(e, old, uidToRank) {
    const right = old ? `invalidated ${esc(e.invalidated_at || "earlier")}` : esc(e.event_time || "");
    return `<div class="fy-row${old ? " fy-row--old" : ""}"><span><b>${esc(e.from_name || e.from_id)}</b> → ` +
      `<span class="rel-pill">${esc(e.relation_type)}</span> → ${esc(e.to_name || e.to_id)}</span>` +
      `<span>${right}${edgePills(e, uidToRank)}</span></div>`;
  }

  async function runQuery(question, asOf) {
    const mySeq = ++querySeq;
    dQ.textContent = question;
    dAnswer.innerHTML = '<span style="color:var(--p-muted)">Running retrieval…</span>';
    dPaths.innerHTML = '<div class="path-row"><span class="rel">Walking graph…</span></div>';
    dTimeline.innerHTML = '<div class="fy-row"><span class="rel">Checking temporal versions…</span></div>';
    const parent = document.getElementById("dossier-body");
    try {
      const body = { question, compare_vector: false };
      if (asOf) body.as_of = asOf;
      const res = await api("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      if (mySeq !== querySeq) return;

      const uidToRank = {};
      (res.sources || []).forEach((s) => { uidToRank[s.chunk_uid] = s.rank; });

      const pills = (res.sources || [])
        .map((s) => `<a class="src-pill" href="#src-${s.rank}" title="${esc(s.chunk_uid)}">${s.rank}</a>`)
        .join("");
      let answerHtml = esc(res.answer) + (pills ? " " + pills : "");
      if (res.abstained === true) {
        answerHtml += ' <span class="rel-pill" style="color:var(--p-muted);background:color-mix(in srgb,var(--p-muted) 12%,transparent)">Abstained · insufficient verified evidence</span>';
      }
      dAnswer.innerHTML = answerHtml;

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
      if (res.degraded === true) {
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

      parent.querySelectorAll(".excerpt").forEach((n) => n.remove());
      (res.sources || []).slice(0, 6).forEach((s) => {
        const det = document.createElement("details");
        det.className = "excerpt";
        det.id = "src-" + s.rank;
        if (s.rank === 1) det.open = true;
        det.innerHTML =
          `<summary>${esc(s.source_file)} · ${esc(s.page_id)} · ${esc(s.chunk_id)}</summary>` +
          `<p class="excerpt__src">${esc(s.company_name)} · FY${s.fiscal_year} 10-K · ${esc(s.ticker)}</p>` +
          `<div>${esc(s.excerpt)}</div>`;
        parent.appendChild(det);
      });
    } catch (err) {
      if (mySeq !== querySeq) return;
      if (err.status === 429) {
        dAnswer.innerHTML = `<span style="color:var(--p-muted)">${esc(err.detail || "Rate limit exceeded — please wait a moment.")}</span>`;
      } else {
        dAnswer.innerHTML = `<span style="color:var(--p-muted)">API offline — start the backend with <code>make serve</code> (static dossier shown above). ${esc(err.message)}</span>`;
      }
      dPaths.innerHTML = '<div class="path-row"><span class="rel">No graph paths — query did not run.</span></div>';
      dTimeline.innerHTML = '<div class="fy-row"><span class="rel" style="color:var(--p-muted)">No superseded relations detected for this query.</span></div>';
      parent.querySelectorAll(".excerpt").forEach((n) => n.remove());
    }
  }

  /* ---- presets hydration ---- */
  (async () => {
    try {
      const data = await api("/api/presets");
      if (!data.presets || !data.presets.length || !qlist) return;
      qlist.innerHTML = "";
      data.presets.forEach((p, i) => {
        const li = document.createElement("li");
        li.className = "ui-win__row" + (i === 0 ? " is-sel" : "");
        li.setAttribute("data-row", "");
        li.setAttribute("data-q", p.question);
        const tk = (p.tickers || []).join("/") || p.topology;
        li.innerHTML =
          `<span class="ui-avatar" data-tone="${(i % 5) + 1}">${esc(tk.slice(0, 2).toUpperCase())}</span>` +
          `<span class="ui-win__who">${esc(tk)}</span>` +
          `<span class="ui-win__sub">${esc(p.question)}</span>` +
          `<span class="q-row__meta"><span class="q-tag">${esc(p.topology)}</span><span class="q-tag">${p.hop_count} hops</span></span>`;
        qlist.appendChild(li);
      });
    } catch (_) { /* static list stands */ }
  })();

  /* ---- benchmark hydration ---- */
  const STATIC_PAIRS = [
    {
      vector_rag: {
        question_id: "qualitative_3hop_cross_company_type1-00059",
        topology: "cross_company",
        question: "How does AMT's use of subsidiary equity interests as collateral for the $525.0 million Series 2015-2 Notes compare with SPG's strategy of monetizing equity interests through disposals, particularly in light of SPG's $18.8 million gain from such transactions?",
        answer: "The provided context does not contain the $525.0 million Series 2015-2 Notes figure, nor does it describe AMT pledging subsidiary equity interests as collateral for those notes. … The specific $18.8 million gain referenced in the question does not appear in the provided context, so that figure cannot be verified here.",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2022.pdf::page_117::chunk_1", "SPG_10k_2022.pdf::page_63::chunk_1"],
        retrieved_label: "6 chunks retrieved, both gold filings missed",
      },
      filinggraph: {
        answer: "AMT's Series 2015-2 Notes ($525.0 million) are secured by mortgages on the 2015 Secured Sites and a security interest in substantially all personal property of the GTP Entities — including GTP Acquisition Partners' equity interests in its subsidiaries. SPG instead monetizes equity interests through disposals and exchanges: in 2021 it recorded a $18.8 million gain on the sale of equity interests.",
        verdict: "correct",
        connecting_paths: [[
          { from_name: "Series 2015-2 Notes", relation_type: "SUBJECT_TO", to_name: "Financial Covenants" },
          { from_name: "SPG", relation_type: "SUBJECT_TO", to_name: "Financial Covenants" },
          { from_name: "SPG", relation_type: "REPORTS_METRIC", to_name: "Disposals and Deconsolidations" },
        ]],
      },
    },
    {
      vector_rag: {
        question_id: "quantitative_2hop_cross_year-00111",
        topology: "cross_year",
        question: "How did the net value of SPG's acquired above market lease intangibles evolve from 2022 to 2023, and what does this indicate about the company's lease portfolio during that period?",
        answer: "The provided context does not contain the 2023 figures for acquired above market lease intangibles, so the 2022-to-2023 evolution of that specific line item cannot be determined. … A definitive conclusion about above market lease intangibles in 2023 requires the missing 2023 disclosure.",
        verdict: "wrong",
        gold_chunk_uids: ["SPG_10k_2022.pdf::page_107::chunk_8", "SPG_10k_2023.pdf::page_103::chunk_4"],
        retrieved_label: "FY2022 gold chunk recalled, FY2023 gold chunk missed",
      },
      filinggraph: {
        answer: "SPG's acquired above market lease intangibles, net, declined from $10,696 thousand at year-end 2022 to $5,629 thousand at year-end 2023 — about 47% — as amortization outpaced new acquisitions, consistent with an aging lease portfolio.",
        verdict: "correct",
        connecting_paths: [[
          { from_name: "SPG", relation_type: "REPORTS_METRIC", to_name: "Acquired Above Market Lease Intangibles" },
          { from_name: "Accumulated Amortization", relation_type: "IMPACTS", to_name: "Acquired Above Market Lease Intangibles" },
        ]],
      },
    },
    {
      vector_rag: {
        question_id: "quantitative_2hop_intra_doc-00572",
        topology: "intra_doc",
        question: "What is the total amount of perpetual land easement payments reported by AMT in the cash flows from financing activities for both periods mentioned in the provided excerpts, and how does this impact the company's deferred financing costs?",
        answer: "The provided 10-K context does not contain any figure for perpetual land easement payments reported by AMT in cash flows from financing activities, nor any disclosure of how such payments would impact the company's deferred financing costs. … The specific figures and the deferred financing cost impact are therefore missing from the provided context and cannot be quantified.",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2024.pdf::page_136::chunk_5", "AMT_10k_2024.pdf::page_136::chunk_3"],
        retrieved_label: "both gold page_136 chunks missed",
      },
      filinggraph: {
        answer: "Perpetual land easement payments, reported inside 'Deferred financing costs and other financing activities': $32.7 million in FY2024 plus $38.7 million in FY2023 — $71.4 million total; the $38.7 million was roughly 27% of that combined FY2023 line ($144.5 million).",
        verdict: "correct",
        connecting_paths: [[
          { from_name: "AMT", relation_type: "DISCLOSES", to_name: "Cash Flows from Financing" },
          { from_name: "AMT", relation_type: "REPORTS_METRIC", to_name: "Perpetual Land Easement" },
        ]],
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
    document.getElementById("pv-q").textContent = v.question;
    document.getElementById("pv-a").textContent = v.answer;
    document.getElementById("pv-verdict").textContent = v.verdict;
    document.getElementById("pv-verdict").className = vc(v.verdict);
    document.getElementById("pv-hops").textContent =
      "gold: " + (v.gold_chunk_uids || []).join(" + ") + " · retrieved: " +
      (v.retrieved_label || (v.retrieved_chunk_uids || []).join(", "));
    if (p.filinggraph) {
      document.getElementById("pf-q").textContent = p.filinggraph.answer || "";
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
      document.getElementById("pf-hops").textContent = edges || "graph paths recorded in eval_results.json";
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
