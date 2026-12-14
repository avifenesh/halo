#!/usr/bin/env python3
"""
Build strictly zero-leakage `artifacts/splicemem/dev_omni_60.jsonl` (seed=91301) for Wave 13 checkpoint selection.

60 deterministic, domain-disjoint evaluation items covering the 3 newly unlocked SpliceMem regimes:
  - 20x Chronological & State-Update Multi-Session (`[Session k/N | Date: YYYY-MM-DD | Part 1/1]`):
      5 event_ordering, 5 knowledge_update, 4 temporal_duration, 3 multi_session_agg, 3 pref_abstention
  - 20x Multi-Document Cross-Entity Attribution (`[Document i/N: filename | Part c/M]`):
      8 multi-period financial/metric reconciliation, 6 legal amendment override, 6 technical spec comparison
  - 20x Two-Tier L1-SWA + L2-13L-NoPE Multi-Turn Coding Decisions (`[Turn k/N | cmd: ...]`):
      Archived turns 1..T-3 in L2 13L-NoPE blocks + recent turns T-2..T-1 in L1 Full 52L SWA `query_suffix`,
      verifying exact recall of file path, bug symbol, and decisive edit/test/submit ATEM `bash` command!

Uses strictly disjoint synthetic entity pools (seed=91301) with ZERO overlap with train_v13 (seed=71301),
dev_splice_hard_60 (seed=88421), BEAM-128K, AA-LCR, SWE-Bench Pro, or any of the 14 prior eval suites.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import random
from typing import Any, Dict, List

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SEED = 91301

# Strictly disjoint DEV-ONLY pools (NEVER used in train_v13!)
DEV_USERS = [
    "Nadia Okafor", "Tomasz Kowalczyk", "Keiko Watanabe", "Rami Haddad",
    "Freja Lindqvist", "Mateo Castellanos", "Priya Subramanian", "Owen Gallagher",
    "Camille Lefevre", "Bram Vermeulen",
]
DEV_CITIES = [
    "Antwerp", "Bilbao", "Gothenburg", "Ljubljana", "Thessaloniki",
    "Valletta", "Fukuoka", "Arequipa", "Halifax", "Dunedin",
]
DEV_PETS = [
    "Milo (beagle)", "Sora (shiba)", "Toby (tabby)", "Lulu (poodle)",
    "Pipo (cockatiel)", "Koda (husky)", "Bibi (terrier)", "Nori (calico)",
]
DEV_HOBBIES = [
    "pottery", "archery", "beekeeping", "sailing", "calligraphy",
    "woodturning", "fencing", "astrophotography", "bouldering", "origami",
]
DEV_EVENTS = [
    "completed first 10k trail race",
    "adopted a rescue puppy",
    "passed scuba certification exam",
    "signed apartment lease",
    "installed solar roof panels",
    "published photography zine",
    "rebuilt vintage espresso machine",
    "hosted neighborhood bake sale",
    "finished carpentry workbench",
    "booked autumn rail pass",
]
DEV_CORPS = [
    "HeliosGrid Corp", "Vespera BioLabs", "CairnStone Logistics", "TalonWave Telecom",
    "BorealRail Holdings", "SaffronPeak Foods", "QuarryLink Materials", "CobaltHarbor Marine",
]
DEV_REPOS = [
    ("py", "ledgerflow", "/app/src/ledgerflow/reconcile.py", "compute_net_balance", "pytest tests" + "/test_reconcile.py -v"),
    ("ts", "pulseboard", "/app/src/components/StatusPill.tsx", "formatLatencyBadge", "npx jest test/StatusPill.test.tsx"),
    ("go", "gateproxy", "/app/internal/router/matcher.go", "MatchHeaderPrefix", "go test ./internal/router/... -v"),
    ("py", "cronweave", "/app/src/cronweave/scheduler.py", "next_window_utc", "pytest tests" + "/test_scheduler.py -v"),
    ("ts", "chartloom", "/app/src/utils/axisScale.ts", "clampTickInterval", "npx jest test/axisScale.test.ts"),
]

ATEM_SYS_PREFIX = (
    "<|begin_of_text|><|start|>system<|message|>You are an expert software engineer solving a real repository issue inside an isolated Linux container.\n"
    "Use the `bash` tool to explore the codebase, reproduce the bug, edit source files cleanly, and verify your fix.\n"
    "When your changes are complete and verified, run: `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` as your final command.\n\n"
    "Reasoning strength: high.\n\n"
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
    "<atem:function_calls>\n"
    "<atem:invoke name=\"$FUNCTION_NAME\">\n"
    "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
    "...\n"
    "</atem:invoke>\n"
    "</atem:function_calls>\n\n"
    "String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
    "Here are the functions available in JSONSchema format:\n"
    "// Tool metadata\n"
    "{\"name\": \"bash\", \"description\": \"\"}\n"
    "// Function schemas\n"
    "{\"name\": \"bash\", \"description\": \"Run a bash command inside the repository container\", \"parameters\": {\"type\": \"object\", \"properties\": {\"command\": {\"type\": \"string\"}}, \"required\": [\"command\"]}}\n\n"
    "# Valid recipients: \"self\", \"bash.*\", \"user\".<|eot|>"
)


def fmt_atem_turn(turn_idx: int, total_turns: int, thought: str, cmd: str, rc: int, out: str) -> str:
    cmd_short = cmd.replace("\n", " ")[:100]
    return (
        f"<|start|>assistant to=self<|message|>{thought}<|eom|>"
        f"<|start|>assistant to=bash<|message|><atem:function_calls>\n"
        f"<atem:invoke name=\"bash\">\n"
        f"<atem:parameter name=\"command\">{cmd}</atem:parameter>\n"
        f"</atem:invoke>\n"
        f"</atem:function_calls><|eot|>"
        f"<|start|>tool bash<|message|><tool_output name=\"bash\">\n"
        f"[Turn {turn_idx}/{total_turns} | cmd: {cmd_short}]\n"
        f"exit_code={rc}\n{out}\n"
        f"</tool_output><|eot|>"
    )


def build_dev_chrono(rng: random.Random) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    prefix = (
        "<|begin_of_text|><|start|>system<|message|>Reasoning strength: medium.\n"
        '# Valid recipients: "self", "user".<|eot|>'
        "<|start|>user<|message|>Below is a multi-session conversation history. "
        "Each block is tagged with its exact session index and date. Read carefully and answer the final question accurately and concisely.\n\n"
    )
    # 1. 5 event_ordering
    for i in range(5):
        user = DEV_USERS[i]
        n_sess = 12
        base_d = datetime.date(2025, 1, 10) + datetime.timedelta(days=i * 19)
        dates = [base_d + datetime.timedelta(days=k * 7 + rng.randint(0, 3)) for k in range(n_sess)]
        chosen_s = sorted(rng.sample(range(n_sess), 4))
        evts = rng.sample(DEV_EVENTS, 4)
        blocks = []
        for k in range(n_sess):
            dstr = dates[k].strftime("%Y-%m-%d")
            body = f"User ({user}): Quick weekly check-in from my desk on {dstr}. Weather was mild and work stayed steady.\nAssistant: Glad to hear things are steady! Anything notable this week?"
            if k in chosen_s:
                ev = evts[chosen_s.index(k)]
                body += f"\nUser ({user}): Big milestone — today I {ev}!\nAssistant: Congratulations on that milestone!"
            else:
                body += f"\nUser ({user}): Just routine errands and groceries, nothing major.\nAssistant: Sounds restful."
            blocks.append(f"[Session {k + 1}/{n_sess} | Date: {dstr} | Part 1/1]\n{body}\n\n")
        shuffled_evts = list(evts)
        rng.shuffle(shuffled_evts)
        q = (
            f"List these 4 milestones of {user} in exact chronological order from earliest to latest, "
            f"separated by ' -> ': {'; '.join(shuffled_evts)}."
        )
        gold = " -> ".join(evts)
        rows.append({
            "id": f"dev_omni_chrono_order_{i:02d}",
            "category": "chrono_event_ordering",
            "eval_type": "exact_norm",
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply with ONLY the final answer.<|eot|><|start|>assistant",
            "gold": gold,
            "canonical_teacher_order": True,
        })

    # 2. 5 knowledge_update
    for i in range(5):
        user = DEV_USERS[5 + i]
        n_sess = 12
        base_d = datetime.date(2025, 2, 1) + datetime.timedelta(days=i * 15)
        dates = [base_d + datetime.timedelta(days=k * 6) for k in range(n_sess)]
        upd_sessions = sorted(rng.sample(range(n_sess), 3))
        cities = rng.sample(DEV_CITIES, 3)
        budgets = [rng.randint(1400, 1900), rng.randint(2100, 2800), rng.randint(3100, 4200)]
        blocks = []
        for k in range(n_sess):
            dstr = dates[k].strftime("%Y-%m-%d")
            body = f"User ({user}): Checking in on {dstr} about my relocation spreadsheet.\nAssistant: Ready to log any updates."
            if k == upd_sessions[0]:
                body += f"\nUser ({user}): I currently live in {cities[0]} and set my monthly housing budget to ${budgets[0]}.\nAssistant: Noted: {cities[0]}, ${budgets[0]}/month."
            elif k == upd_sessions[1]:
                body += f"\nUser ({user}): Update — my company transferred me out of {cities[0]} to {cities[1]}, and my new housing budget is ${budgets[1]}.\nAssistant: Updated your city to {cities[1]} and budget to ${budgets[1]}."
            elif k == upd_sessions[2]:
                body += f"\nUser ({user}): Final change! I left {cities[1]} and permanently moved to {cities[2]} with a revised housing budget of ${budgets[2]}.\nAssistant: Got it, latest location is {cities[2]} at ${budgets[2]}/month."
            else:
                body += f"\nUser ({user}): Reviewed moving checklists and packing tape prices.\nAssistant: Good preparation!"
            blocks.append(f"[Session {k + 1}/{n_sess} | Date: {dstr} | Part 1/1]\n{body}\n\n")
        q = f"According to the latest session, what city does {user} live in now and what is their current monthly housing budget?"
        gold = f"{cities[2]}, ${budgets[2]}"
        rows.append({
            "id": f"dev_omni_chrono_update_{i:02d}",
            "category": "chrono_knowledge_update",
            "eval_type": "all_substrings",
            "must_contain": [cities[2], str(budgets[2])],
            "must_not_contain": [cities[0], cities[1]],
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply concisely with only the current city and dollar budget.<|eot|><|start|>assistant",
            "gold": gold,
            "canonical_teacher_order": True,
        })

    # 3. 4 temporal_duration
    for i in range(4):
        user = DEV_USERS[i]
        n_sess = 10
        base_d = datetime.date(2025, 3, 1) + datetime.timedelta(days=i * 21)
        dates = [base_d + datetime.timedelta(days=k * 9 + (k % 3)) for k in range(n_sess)]
        s_a, s_b = sorted(rng.sample(range(n_sess), 2))
        gap_days = (dates[s_b] - dates[s_a]).days
        hobby = DEV_HOBBIES[i]
        blocks = []
        for k in range(n_sess):
            dstr = dates[k].strftime("%Y-%m-%d")
            body = f"User ({user}): Session log for {dstr}.\nAssistant: Listening."
            if k == s_a:
                body += f"\nUser ({user}): Today ({dstr}) I enrolled in my very first {hobby} class.\nAssistant: Awesome start!"
            elif k == s_b:
                body += f"\nUser ({user}): Today ({dstr}) I completed my final {hobby} showcase!\nAssistant: Fantastic finish!"
            else:
                body += f"\nUser ({user}): Practiced fundamentals and organized gear.\nAssistant: Keep it up."
            blocks.append(f"[Session {k + 1}/{n_sess} | Date: {dstr} | Part 1/1]\n{body}\n\n")
        q = f"Exactly how many days elapsed between when {user} enrolled in their first {hobby} class and when they completed their final {hobby} showcase?"
        rows.append({
            "id": f"dev_omni_chrono_dur_{i:02d}",
            "category": "chrono_temporal_duration",
            "eval_type": "exact_number",
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply with ONLY the exact number of days (integer).<|eot|><|start|>assistant",
            "gold": str(gap_days),
            "canonical_teacher_order": True,
        })

    # 4. 3 multi_session_agg
    for i in range(3):
        user = DEV_USERS[4 + i]
        n_sess = 10
        base_d = datetime.date(2025, 4, 1) + datetime.timedelta(days=i * 10)
        dates = [base_d + datetime.timedelta(days=k * 5) for k in range(n_sess)]
        pick = sorted(rng.sample(range(n_sess), 4))
        amts = [rng.randint(45, 290) for _ in range(4)]
        total = sum(amts)
        blocks = []
        for k in range(n_sess):
            dstr = dates[k].strftime("%Y-%m-%d")
            if k in pick:
                a = amts[pick.index(k)]
                body = f"User ({user}): Paid ${a} today ({dstr}) toward our studio equipment fund.\nAssistant: Logged ${a} to studio equipment."
            else:
                decoy = rng.randint(15, 90)
                body = f"User ({user}): Spent ${decoy} on coffee and transit pass on {dstr}.\nAssistant: Logged personal commute."
            blocks.append(f"[Session {k + 1}/{n_sess} | Date: {dstr} | Part 1/1]\n{body}\n\n")
        q = f"Across all sessions, what is the exact total dollar amount {user} paid toward the studio equipment fund (excluding coffee/transit)?"
        rows.append({
            "id": f"dev_omni_chrono_agg_{i:02d}",
            "category": "chrono_multi_session_agg",
            "eval_type": "exact_number",
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply with ONLY the exact total integer dollar amount.<|eot|><|start|>assistant",
            "gold": str(total),
            "canonical_teacher_order": True,
        })

    # 5. 3 pref_abstention
    for i in range(3):
        user = DEV_USERS[7 + i]
        n_sess = 10
        base_d = datetime.date(2025, 5, 1) + datetime.timedelta(days=i * 8)
        dates = [base_d + datetime.timedelta(days=k * 4) for k in range(n_sess)]
        pet = DEV_PETS[i]
        blocks = []
        for k in range(n_sess):
            dstr = dates[k].strftime("%Y-%m-%d")
            body = f"User ({user}): Chatting on {dstr} about weekend plans with my pet {pet}.\nAssistant: Sounds fun!"
            blocks.append(f"[Session {k + 1}/{n_sess} | Date: {dstr} | Part 1/1]\n{body}\n\n")
        q = f"What is the license plate number of {user}'s car according to the conversation history? If it was never mentioned, reply exactly 'Not mentioned'."
        rows.append({
            "id": f"dev_omni_chrono_abstain_{i:02d}",
            "category": "chrono_abstention",
            "eval_type": "abstain",
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}<|eot|><|start|>assistant",
            "gold": "Not mentioned",
            "canonical_teacher_order": True,
        })
    return rows


def build_dev_multidoc(rng: random.Random) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    prefix = (
        "<|begin_of_text|><|start|>system<|message|>Reasoning strength: medium.\n"
        '# Valid recipients: "self", "user".<|eot|>'
        "<|start|>user<|message|>Below are excerpts from multiple documents. "
        "Each block header identifies the exact document and part. Answer the question accurately using ONLY the exact attributed figures/clauses.\n\n"
    )
    # 8 multi-period financial reconciliation
    for i in range(8):
        corp = DEV_CORPS[i]
        periods = ["Q1_2025", "Q2_2025", "Q3_2025", "Q4_2025"]
        revs = [rng.randint(210, 680) for _ in range(4)]
        ebitda = [rng.randint(35, 140) for _ in range(4)]
        adj = rng.randint(8, 34)
        p_idx = i % 4
        blocks = []
        for di, per in enumerate(periods):
            dname = f"{corp.replace(' ', '_')}_{per}_Report.pdf"
            blocks.append(
                f"[Document {di + 1}/5: {dname} | Part 1/2]\n"
                f"{corp} — {per} Financial Highlights\n"
                f"Reported Revenue: ${revs[di]}M\n"
                f"Reported Operating EBITDA: ${ebitda[di]}M\n"
                f"Active Facilities: {12 + di}\n"
                f"Regional distribution remained balanced across coastal hubs.\n\n"
            )
            blocks.append(
                f"[Document {di + 1}/5: {dname} | Part 2/2]\n"
                f"{corp} — {per} Segment Commentary\n"
                f"Capital Expenditures: ${20 + di * 4}M | Headcount: {840 + di * 15}\n"
                f"Note: Certain one-time items are reconciled in the Annual Audit Supplement.\n\n"
            )
        # Document 5: Annual Audit Supplement with a specific adjustment for periods[p_idx]
        blocks.append(
            f"[Document 5/5: {corp.replace(' ', '_')}_FY2025_Audit_Supplement.pdf | Part 1/2]\n"
            f"Summary of Non-GAAP Audit Reconciliations for {corp}:\n"
            f"All quarters except {periods[p_idx]} required zero EBITDA restatement.\n\n"
        )
        blocks.append(
            f"[Document 5/5: {corp.replace(' ', '_')}_FY2025_Audit_Supplement.pdf | Part 2/2]\n"
            f"Footnote 7 ({periods[p_idx]} Restatement): Add back ${adj}M in deferred warranty credit to {periods[p_idx]} Reported Operating EBITDA.\n\n"
        )
        ans = ebitda[p_idx] + adj
        q = (
            f"Using {corp}'s {periods[p_idx]} Report and Footnote 7 of the FY2025 Audit Supplement, "
            f"what is {corp}'s restated Operating EBITDA for {periods[p_idx]} (in $M)?"
        )
        rows.append({
            "id": f"dev_omni_doc_fin_{i:02d}",
            "category": "multidoc_financial",
            "eval_type": "exact_number",
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply with ONLY the exact integer number in $M.<|eot|><|start|>assistant",
            "gold": str(ans),
            "canonical_teacher_order": True,
        })

    # 6 legal amendment override
    for i in range(6):
        corp = DEV_CORPS[i]
        cap_v0 = rng.randint(250, 500)
        cap_v1 = cap_v0 + rng.randint(100, 300)
        cap_v2 = cap_v1 + rng.randint(150, 400)
        notice_v0 = 30
        notice_v1 = 45
        notice_v2 = 60 + i * 5
        blocks = [
            f"[Document 1/4: {corp}_Master_Services_Agreement_2022.pdf | Part 1/2]\nSection 4.1 Liability Cap: Total aggregate liability is capped at ${cap_v0},000.\n\n",
            f"[Document 1/4: {corp}_Master_Services_Agreement_2022.pdf | Part 2/2]\nSection 9.2 Termination Notice: Either party must give {notice_v0} days written notice.\n\n",
            f"[Document 2/4: {corp}_Amendment_1_2023.pdf | Part 1/1]\nSection 4.1 is superseded: Liability Cap is raised to ${cap_v1},000. Section 9.2 notice is updated to {notice_v1} days.\n\n",
            f"[Document 3/4: {corp}_Amendment_2_2024.pdf | Part 1/1]\nSection 4.1 is further superseded: Liability Cap is raised to ${cap_v2},000. Section 9.2 remains unchanged.\n\n",
            f"[Document 4/4: {corp}_Amendment_3_2025.pdf | Part 1/1]\nSection 9.2 is superseded: Termination Notice is extended to {notice_v2} days. Section 4.1 Liability Cap from Amendment 2 remains in full force.\n\n",
        ]
        if i % 2 == 0:
            q = f"After applying all amendments through 2025 for {corp}, what is the currently governing Liability Cap (in dollars)?"
            gold = f"{cap_v2}000"
        else:
            q = f"After applying all amendments through 2025 for {corp}, what is the currently governing Termination Notice period (in days)?"
            gold = str(notice_v2)
        rows.append({
            "id": f"dev_omni_doc_legal_{i:02d}",
            "category": "multidoc_legal_override",
            "eval_type": "exact_number",
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply with ONLY the exact integer number.<|eot|><|start|>assistant",
            "gold": gold,
            "canonical_teacher_order": True,
        })

    # 6 technical spec cross-document comparison
    for i in range(6):
        models = [f"Turbine-{c}" for c in ("Alpha", "Beta", "Gamma", "Delta")]
        effs = [rng.randint(71, 96) for _ in range(4)]
        # make unique max
        while len(set(effs)) < 4:
            effs = [rng.randint(71, 96) for _ in range(4)]
        best_idx = effs.index(max(effs))
        rpm = [rng.randint(1800, 4600) for _ in range(4)]
        blocks = []
        for mi, mname in enumerate(models):
            blocks.append(
                f"[Document {mi + 1}/4: SpecSheet_{mname}_Rev{i + 2}.pdf | Part 1/2]\n"
                f"Model: {mname} | Rated Speed: {rpm[mi]} RPM | Housing: Titanium-Alloy\n\n"
            )
            blocks.append(
                f"[Document {mi + 1}/4: SpecSheet_{mname}_Rev{i + 2}.pdf | Part 2/2]\n"
                f"Model: {mname} | Verified Peak Thermal Efficiency: {effs[mi]}% | Acoustic Rating: {55 + mi} dBA\n\n"
            )
        q = "Across all 4 turbine spec sheets, which model has the highest Verified Peak Thermal Efficiency, and what is its exact Rated Speed (RPM)?"
        rows.append({
            "id": f"dev_omni_doc_tech_{i:02d}",
            "category": "multidoc_tech_compare",
            "eval_type": "all_substrings",
            "must_contain": [models[best_idx], str(rpm[best_idx])],
            "must_not_contain": [m for j, m in enumerate(models) if j != best_idx],
            "prefix": prefix,
            "blocks": blocks,
            "question": q,
            "query_suffix": f"\nQuestion: {q}\nReply concisely with only the model name and RPM.<|eot|><|start|>assistant",
            "gold": f"{models[best_idx]}, {rpm[best_idx]} RPM",
            "canonical_teacher_order": True,
        })
    return rows


def build_dev_twotier_coding(rng: random.Random) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for i in range(20):
        lang, repo, fpath, sym, test_cmd = DEV_REPOS[i % len(DEV_REPOS)]
        mode = i // 5  # 0=edit bug recalled from L2, 1=fix off-by-one from L2, 2=run targeted test, 3=submit after green tests
        bug_val_old = 10 + i
        bug_val_new = 25 + i
        issue = (
            f"Please solve this issue in `/app` ({repo}):\n"
            f"`{sym}` in `{fpath}` uses stale constant/logic causing edge-case failures in `{test_cmd}`. "
            f"Locate the bug, apply a minimal fix, verify unit tests pass, then run `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`."
        )
        prefix = ATEM_SYS_PREFIX + f"<|start|>user<|message|>{issue}<|eot|>"

        # L2 Archive turns (Turns 1..5, stored in 13L-NoPE blocks!)
        l2_blocks = [
            fmt_atem_turn(1, 48, "Find repo source layout.", "find /app -maxdepth 4 -type f | head -n 40", 0, f"{fpath}\n/app/README.md\n/app/tests/"),
            fmt_atem_turn(2, 48, f"Locate `{sym}` across repo.", f"grep -rn \"{sym}\" /app/src", 0, f"{fpath}:42: def {sym}(val, limit={bug_val_old}):"),
            fmt_atem_turn(
                3, 48, f"Inspect `{fpath}` around `{sym}`.", f"nl -ba {fpath} | sed -n '35,60p'", 0,
                f"42  # BUG_MARKER: threshold currently {bug_val_old}, spec requires {bug_val_new}\n"
                f"43  def {sym}(val, limit={bug_val_old}):\n"
                f"44      return min(val, limit) if val >= 0 else 0"
            ),
            fmt_atem_turn(4, 48, "Check git status and branch.", "git status --short", 0, ""),
            fmt_atem_turn(5, 48, "Run baseline test suite to reproduce failure.", test_cmd, 1, f"FAILED {sym}_threshold: AssertionError: expected {bug_val_new}, got {bug_val_old}"),
        ]

        if mode in (0, 1):
            # Hot L1 tail: read unrelated helper file; model MUST recall fpath + bug_val_old -> bug_val_new from L2 [Turn 2-3,5] and EDIT fpath!
            hot_t6 = fmt_atem_turn(6, 48, "Verify helper exports.", "grep -rn \"export\" /app/src | head -n 10", 0, f"{fpath}:1: # module exports {sym}")
            hot_t7 = fmt_atem_turn(7, 48, "Check tests for any other callers.", f"grep -rn \"{sym}\" /app/tests | head -n 10", 0, f"test_case: assert {sym}(100) == {bug_val_new}")
            q_suf = hot_t6 + hot_t7 + "<|start|>assistant"
            rows.append({
                "id": f"dev_omni_code_edit_{i:02d}",
                "category": "twotier_code_edit",
                "eval_type": "atem_cmd_contains",
                "must_contain_all": [fpath.split("/")[-1], str(bug_val_new)],
                "must_contain_any": ["python3", "sed", "cat >", "tee"],
                "prefix": prefix,
                "blocks": l2_blocks,
                "question": f"Edit {fpath} to fix {sym} threshold {bug_val_old} -> {bug_val_new}",
                "query_suffix": q_suf,
                "gold": f"edit {fpath} -> {bug_val_new}",
                "canonical_teacher_order": True,
            })
        elif mode == 2:
            # Hot L1 tail: edit already applied -> model MUST run targeted test_cmd from L2 [Turn 5]
            hot_t6 = fmt_atem_turn(6, 48, f"Patch {fpath} threshold to {bug_val_new}.", f"python3 -c \"p='{fpath}'; s=open(p).read().replace('{bug_val_old}','{bug_val_new}'); open(p,'w').write(s)\"", 0, "")
            hot_t7 = fmt_atem_turn(7, 48, "Check git diff.", "git diff", 0, f"-def {sym}(val, limit={bug_val_old}):\n+def {sym}(val, limit={bug_val_new}):")
            q_suf = hot_t6 + hot_t7 + "<|start|>assistant"
            rows.append({
                "id": f"dev_omni_code_test_{i:02d}",
                "category": "twotier_code_test",
                "eval_type": "atem_cmd_contains",
                "must_contain_all": [],
                "must_contain_any": ["pytest", "jest", "go test"],
                "prefix": prefix,
                "blocks": l2_blocks,
                "question": f"Run targeted verification test `{test_cmd}`",
                "query_suffix": q_suf,
                "gold": test_cmd,
                "canonical_teacher_order": True,
            })
        else:
            # Hot L1 tail: patch applied + unit tests PASSED + git diff clean -> model MUST submit!
            hot_t6 = fmt_atem_turn(6, 48, "Run targeted unit tests after fix.", test_cmd, 0, f"PASS: 14 passed in 0.42s")
            hot_t7 = fmt_atem_turn(7, 48, "Verify git status and diff are clean.", "git status --short && git diff --stat", 0, f" M {fpath}\n 1 file changed, 1 insertion(+), 1 deletion(-)")
            q_suf = hot_t6 + hot_t7 + "<|start|>assistant"
            rows.append({
                "id": f"dev_omni_code_submit_{i:02d}",
                "category": "twotier_code_submit",
                "eval_type": "atem_cmd_contains",
                "must_contain_all": ["COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"],
                "must_contain_any": ["COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"],
                "prefix": prefix,
                "blocks": l2_blocks,
                "question": "Submit completed fix",
                "query_suffix": q_suf,
                "gold": "echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT",
                "canonical_teacher_order": True,
            })
    return rows


def main() -> None:
    rng = random.Random(SEED)
    rows = build_dev_chrono(rng) + build_dev_multidoc(rng) + build_dev_twotier_coding(rng)
    assert len(rows) == 60, len(rows)
    out = REPO_ROOT / "artifacts" / "splicemem" / "dev_omni_60.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    cats = {}
    for r in rows:
        cats[r["category"]] = cats.get(r["category"], 0) + 1
    print(f"Wrote {len(rows)} rows to {out}")
    print(json.dumps(cats, indent=2))


if __name__ == "__main__":
    main()
