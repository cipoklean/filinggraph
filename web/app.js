/* FilingGraph workbench: hydrates presets, query, timeline and benchmark
   when the FastAPI app is live on :8050; static content stands otherwise. */
(function () {
  "use strict";

  const API = "";

  const LIVE = location.port === "8050" || new URLSearchParams(location.search).has("api");

  async function api(path, opts) {
    if (!LIVE) throw new Error("static page");
    const r = await fetch(API + path, opts);
    if (!r.ok) throw new Error(path + " -> " + r.status);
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
    return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
  }

  function edgeRow(e) {
    const chip = e.is_current === false || e.invalidated_at
      ? '<span class="chip chip--sup">SUPERSEDED</span>'
      : '<span class="chip chip--cur">CURRENT</span>';
    const when = e.event_time ? `<span class="rel">· ${esc(e.event_time)}</span>` : "";
    return `<div class="path-row"><b>${esc(e.from_name || e.from_id)}</b>` +
      ` → <span class="rel rel-pill">${esc(e.relation_type)}</span> → ` +
      `<b>${esc(e.to_name || e.to_id)}</b>${when}${chip}</div>`;
  }

  async function runQuery(question, asOf) {
    dQ.textContent = question;
    dAnswer.innerHTML = '<span style="color:var(--p-muted)">Running retrieval…</span>';
    try {
      const body = { question, compare_vector: false };
      if (asOf) body.as_of = asOf;
      const res = await api("/api/query", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });

      const pills = (res.sources || [])
        .map((s) => `<a class="src-pill" href="#src-${s.rank}" title="${esc(s.chunk_uid)}">${s.rank}</a>`)
        .join("");
      dAnswer.innerHTML = esc(res.answer) + (pills ? " " + pills : "");

      const edges = [...(res.graph_edges || []), ...(res.superseded_edges || [])];
      dPaths.innerHTML = edges.length
        ? edges.map(edgeRow).join("")
        : '<div class="path-row"><span class="rel">No graph paths for this question.</span></div>';

      // timeline: superseded + current versions from superseded edges' relations
      const rows = [];
      for (const e of res.superseded_edges || []) {
        rows.push(
          `<div class="fy-row fy-row--old"><span><b>${esc(e.from_name || e.from_id)}</b> → <span class="rel-pill">${esc(e.relation_type)}</span> → ${esc(e.to_name || e.to_id)}</span><span>invalidated ${esc(e.invalidated_at || "earlier")}</span></div>`
        );
      }
      for (const e of res.graph_edges || []) {
        if (e.event_time) {
          rows.push(
            `<div class="fy-row"><span><b>${esc(e.from_name || e.from_id)}</b> → <span class="rel-pill">${esc(e.relation_type)}</span> → ${esc(e.to_name || e.to_id)}</span><span>${esc(e.event_time)}</span></div>`
          );
        }
      }
      if (rows.length) dTimeline.innerHTML = rows.join("");

      // excerpt panels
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
          `<div>${esc(s.excerpt)}</div>`;
        parent.appendChild(det);
      });
    } catch (err) {
      dAnswer.innerHTML = `<span style="color:var(--p-muted)">API offline — start the backend with <code>make serve</code> (static dossier shown above). ${esc(err.message)}</span>`;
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
        question: "What is the combined total NRSF (in thousands) of data centers in Denver, CO, operated by AMT, and the total GLA of Cherry Creek Shopping Center in Denver, CO, in which SPG holds a 44.0% ownership interest?",
        answer: "The AMT data center NRSF for Denver, CO is 38 thousand square feet (2 data centers). However, the provided context does not contain any figure for the total GLA of Cherry Creek Shopping Center in Denver, CO, nor any reference to SPG's 44.0% ownership interest in that property. That figure is missing from the context, so the combined total cannot be calculated.",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2024.pdf::page_32::chunk_4", "SPG_10k_2024.pdf::page_41::chunk_2"],
        retrieved_label: "AMT page 32 plus 5 distractors, SPG page 41 missed",
      },
      filinggraph: {
        answer: "The combined total is 1,282 thousand square feet: AMT operates 2 Denver data centers totaling 38 thousand NRSF, and SPG's Cherry Creek Shopping Center in Denver contributes 1,244,146 GLA at a 44.0% ownership interest. 38 + 1,244 = 1,282 thousand.",
        verdict: "correct",
        edges_label: "paths: AMT → HAS_SEGMENT → Data Centers → OPERATES_IN → Denver · SPG → DISCLOSES → Cherry Creek GLA · both gold chunks cited",
      },
    },
    {
      vector_rag: {
        question: "How did the net book value of AMT's acquired licenses and other intangibles change from 2022 to 2024, and what does this indicate about the company's investment or amortization activity in this category over the period?",
        answer: "The provided context does not contain the net book value of American Tower Corporation's acquired licenses and other intangible assets for 2022 or 2024, so the change in this balance cannot be quantified from the available excerpts.",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2022.pdf::page_103::chunk_2", "AMT_10k_2024.pdf::page_106::chunk_4"],
        retrieved_label: "both gold filings missed, answer refused",
      },
      filinggraph: {
        answer: "Net book value declined from $1,758.7M (FY2022, accumulated amortization $49.2M) to $1,119.0M (FY2023) to $926.4M (FY2024, accumulated amortization $480.4M) — roughly a 47% decline as amortization outpaced additions.",
        verdict: "correct",
        edges_label: "paths: AMT → DISCLOSES → Acquired Licenses and Other Intangibles · net_book_value $926.4M FY2024 · both gold chunks cited",
      },
    },
    {
      vector_rag: {
        question: "How did AMT's 'Other miscellaneous current assets' evolve from 2022 ($80.6M) to 2023 ($347.6M), and then to 2024 ($126.0M), and what does this volatility suggest about the company's short-term asset composition and financial strategy?",
        answer: "The provided 10-K context does not contain the 'Other miscellaneous current assets' line items or the specific balances cited ($80.6M in 2022, $347.6M in 2023, $126.0M in 2024), so I cannot verify or explain the year-over-year movements from these excerpts.",
        verdict: "wrong",
        gold_chunk_uids: ["AMT_10k_2022.pdf::page_98::chunk_2", "AMT_10k_2023.pdf::page_98::chunk_2", "AMT_10k_2024.pdf::page_101::chunk_2"],
        retrieved_label: "0 of 3 gold footnotes recalled, answer refused",
      },
      filinggraph: {
        answer: "Other miscellaneous current assets were $80.6M (FY2022), spiked to $347.6M (FY2023, ~200% increase), then fell to $126.0M (FY2024) — all three fiscal-year gold footnotes recalled.",
        verdict: "correct",
        edges_label: "paths: AMT → REPORTS_METRIC → Other Current Assets · $126.0M FY2024 vs $140.4M prior · 3 of 3 gold chunks cited",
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
      const edges = p.filinggraph.edges_label ||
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
      if (sums.filinggraph) {
        put("filinggraph.strict_accuracy", pct(sums.filinggraph.strict_accuracy));
        put("filinggraph.mean_score", pct(sums.filinggraph.mean_score));
        put("filinggraph.all_hops_recall", pct(sums.filinggraph.all_hops_recall));
        const bt = sums.filinggraph.by_topology || {};
        put("filinggraph.cc_strict", pct(bt.cross_company && bt.cross_company.strict_accuracy));
        put("filinggraph.cy_strict", pct(bt.cross_year && bt.cross_year.strict_accuracy));
        const bh = sums.filinggraph.by_hops || {};
        put("filinggraph.hop3_strict", pct(bh["3_hop"] && bh["3_hop"].strict_accuracy));
        put("filinggraph.mean_cost_usd", "$" + (sums.filinggraph.mean_cost_usd || 0).toFixed(5));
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
