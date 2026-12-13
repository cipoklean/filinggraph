from __future__ import annotations

from selfgraph import Schema

FINANCIAL_SCHEMA_DICT: dict = {
    "entities": [
        {
            "name": "Company",
            "aliases": ["org", "comp", "issuer", "corporation"],
            "synonyms": ["firm", "reit", "peer", "tenant", "counterparty", "borrower", "parent", "competitor"],
        },
        {
            "name": "Subsidiary",
            "parent": "Company",
            "aliases": ["jv", "affiliate", "partnership"],
            "synonyms": ["operating partnership", "joint venture", "unconsolidated entity", "wholly owned"],
        },
        {
            "name": "FinancialInstrument",
            "aliases": ["fin_inst", "instrument", "facility", "debt"],
            "synonyms": [
                "credit facility",
                "revolver",
                "term loan",
                "senior notes",
                "preferred units",
                "ltip",
                "bond",
                "mortgage",
                "commitment",
                "financing",
            ],
        },
        {
            "name": "FinancialMetric",
            "aliases": ["fin_metric", "metric", "kpi"],
            "synonyms": [
                "ffo",
                "affo",
                "ebitda",
                "revenue",
                "net income",
                "lease income",
                "leverage",
                "redemption price",
                "carrying value",
                "fair value",
                "impairment",
                "loss",
                "operating expenses",
                "pro forma",
                "integration costs",
                "distribution",
            ],
        },
        {
            "name": "Regulation",
            "aliases": ["regulatory_requirement", "accounting_policy", "policy", "law"],
            "synonyms": [
                "reit qualification",
                "tax law",
                "covenant",
                "distribution requirement",
                "gaap",
                "sec rule",
                "internal control",
            ],
        },
        {
            "name": "RiskFactor",
            "aliases": ["risk", "exposure"],
            "synonyms": [
                "discontinued operations",
                "litigation",
                "headwind",
                "default",
                "refinancing risk",
                "tax risk",
                "foreign currency",
            ],
        },
        {
            "name": "Geography",
            "aliases": ["gpe", "location", "jurisdiction"],
            "synonyms": ["country", "state", "region", "market", "international", "domestic"],
        },
        {
            "name": "Segment",
            "aliases": ["division", "business_unit"],
            "synonyms": ["portfolio", "property", "operations", "platform", "retail"],
        },
        {
            "name": "Transaction",
            "aliases": ["deal", "event"],
            "synonyms": ["acquisition", "divestiture", "sale", "restructuring", "merger", "redemption", "rebranding"],
        },
        {
            "name": "TermValue",
            "aliases": ["term", "date_term"],
            "synonyms": ["maturity date", "borrowing capacity", "interest rate", "distribution rate"],
        },
    ],
    "relations": [
        {"type": "DISCLOSES", "from": {"types": ["Company"]}, "to": {"types": ["FinancialMetric", "FinancialInstrument", "Regulation", "RiskFactor", "Segment", "Transaction", "Company"]}},
        {"type": "REPORTS_METRIC", "from": {"types": ["Company", "Segment"]}, "to": {"types": ["FinancialMetric"]}},
        {"type": "ISSUES_INSTRUMENT", "from": {"types": ["Company"]}, "to": {"types": ["FinancialInstrument"]}},
        {"type": "MODIFIES", "from": {"types": ["Company", "Transaction"]}, "to": {"types": ["FinancialInstrument", "Regulation", "FinancialMetric"]}},
        {"type": "SUBJECT_TO", "from": {"types": ["Company", "FinancialInstrument"]}, "to": {"types": ["Regulation", "RiskFactor"]}},
        {"type": "EXPOSED_TO", "from": {"types": ["Company", "Segment"]}, "to": {"types": ["RiskFactor", "Geography"]}},
        {"type": "OPERATES_IN", "from": {"types": ["Company", "Segment"]}, "to": {"types": ["Geography", "Segment"]}},
        {"type": "INVESTS_IN", "from": {"types": ["Company"]}, "to": {"types": ["Company", "Segment", "FinancialInstrument", "Transaction"]}},
        {"type": "ACQUIRES", "from": {"types": ["Company", "Transaction"]}, "to": {"types": ["Company", "Segment", "Transaction"]}},
        {"type": "DIVESTS", "from": {"types": ["Company", "Transaction"]}, "to": {"types": ["Company", "Segment", "Transaction"]}},
        {"type": "PARTNERS_WITH", "from": {"types": ["Company"]}, "to": {"types": ["Company", "Transaction"]}},
        {"type": "DEPENDS_ON", "from": {"types": ["Company", "Segment", "FinancialMetric"]}, "to": {"types": ["Company", "Segment", "FinancialInstrument", "FinancialMetric", "Regulation"]}},
        {"type": "IMPACTS", "from": {"types": ["Company", "Transaction", "FinancialMetric", "FinancialInstrument", "Regulation", "RiskFactor"]}, "to": {"types": ["FinancialMetric", "Company", "FinancialInstrument", "Segment"]}},
        {"type": "EXCLUDES", "from": {"types": ["FinancialMetric", "Regulation", "Company"]}, "to": {"types": ["FinancialMetric", "Company", "Segment"]}},
        {"type": "HAS_SEGMENT", "from": {"types": ["Company"]}, "to": {"types": ["Segment"]}},
        # Temporal max_count=1 relations so SelfGraph contradiction="supersede" retires prior-FY terms cleanly
        {"type": "MATURES_ON", "from": {"types": ["FinancialInstrument"], "max_count": 1}, "to": {"types": ["TermValue"]}},
        {"type": "HAS_CAPACITY", "from": {"types": ["FinancialInstrument"], "max_count": 1}, "to": {"types": ["TermValue", "FinancialMetric"]}},
        {"type": "RENAMED_TO", "from": {"types": ["Company"], "max_count": 1}, "to": {"types": ["Company"]}},
        {"type": "HAS_REDEMPTION_TERM", "from": {"types": ["FinancialInstrument"], "max_count": 1}, "to": {"types": ["TermValue"]}},
    ],
}

FINANCIAL_SCHEMA = Schema.model_validate(FINANCIAL_SCHEMA_DICT)

EXTRACTION_INSTRUCTIONS: dict[str, str] = {
    "entities": (
        "You are extracting a high-precision financial knowledge graph from an SEC Form 10-K excerpt. "
        "CRITICAL RULES:\n"
        "1. Extract ONLY the 6 to 12 MOST IMPORTANT financial entities from this excerpt (quality over quantity!).\n"
        "2. Always include the filing company from the header using its ticker as canonical name (e.g. type='Company', name='AMT', aliases=['American Tower', 'American Tower Corporation'] or name='SPG', aliases=['Simon Property Group']).\n"
        "3. Keep EVERY entity name concise: STRICTLY 1 to 5 words (never 6+ words!). Put longer official titles in aliases.\n"
        "4. Assign each entity ONLY ONE of these schema types: Company, Subsidiary, FinancialInstrument, FinancialMetric, Regulation, RiskFactor, Geography, Segment, Transaction, TermValue.\n"
        "5. Prioritize anchors that bridge across pages, fiscal years, and peers: "
        "named counterparties/JVs/subsidiaries (SPARC Group, J.C. Penney, Catalyst Brands, Operating Partnership, ATC TIPL, DIT, CoreSite, Telxius), "
        "named instruments (2021 Multicurrency Credit Facility, 7.50% Preferred Units, 2023 LTI Program, Senior Notes), "
        "key metrics (FFO, Nareit FFO, AFFO, Lease Income, Net Income, Debt Extinguishment Loss, Integration Costs, Leverage Ratio, Redemption Price, Carrying Value), "
        "regulations (REIT Qualification, 90% Distribution Requirement), transactions, segments, risks, and key maturity/capacity TermValues.\n"
        "6. Skip boilerplate ('Table of Contents', 'Note 3', 'Company', 'December 31', bare numbers)."
    ),
    "relations": (
        "Extract ONLY the 6 to 14 MOST IMPORTANT factual financial relations between the key entities in this excerpt. "
        "CRITICAL RULES:\n"
        "1. Always refer to any filing company by its EXACT ticker (`AMT`, `SPG`, `CAT`, `EXC`, `GILD`, `HON`, `MET`, `NFLX`, `TXN`) — NEVER by full name or 'Name (TICKER)'.\n"
        "2. Put key dollar amounts, percentages, dates, and fiscal year in `properties` (compact, 1-3 keys, e.g. {\"amount\": \"$6.0B\", \"maturity\": \"July 1, 2026\", \"year\": \"2023\"}).\n"
        "3. Use `MATURES_ON`, `HAS_CAPACITY`, `HAS_REDEMPTION_TERM`, and `RENAMED_TO` whenever maturity dates, capacities, redemption terms, or renamings appear so temporal supersession tracks FY changes.\n"
        "4. Link the filing company ticker to its key instruments, metrics, counterparties, regulations, and transactions, AND link related entities directly.\n"
        "5. Keep `from_entity` and `to_entity` concise (1-5 words). Never use reserved relation types."
    ),
}
