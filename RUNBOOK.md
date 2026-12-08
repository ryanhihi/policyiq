# RUNBOOK — get PolicyIQ running

Exact commands, in order. Everything here was verified against
`ibm-watsonx-orchestrate 2.20.0` on this machine, except the four steps marked
**needs the trial**, which cannot run until your instance exists.

Open a PowerShell window and leave it open.

```powershell
cd C:\Users\willb\AI\Projects\wxo
.\.venv\Scripts\Activate.ps1
```

The venv already exists with the ADK installed. Confirm:

```powershell
orchestrate --version
```

You should see `ADK Version: 2.20.0`.

---

## Step 0 — run the offline tests first (no trial needed)

Do this now. It proves the repo is sound before any network is involved, and
it is 40 tests in under four seconds.

```powershell
python -m pytest tools evals -q
```

Expected: **40 passed** — 16 for the fee calculator's rules, 21 for the eval
harness's own scoring logic.

If this fails, fix it before touching the trial. Everything downstream assumes
these pass.

---

## Step 1 — sign up, then get two values out of it

**Sign-up link** (verified 2026-11-18): the "Start free trial" button on
<https://www.ibm.com/products/watsonx-orchestrate> goes to

```
https://www.ibm.com/account/reg/signup?formid=urx-54418
```

30-day free trial. The page states no card requirement and no usage limits —
unverified beyond what the page says, so read the terms at sign-up.

Then, in the watsonx Orchestrate web UI:

1. Click your **user icon**, top right → **Settings**
2. Go to the **API details** tab
3. Copy the **service instance URL** — looks like
   `https://api.<region>.watson-orchestrate.ibm.com/instances/<instance-id>`
4. Click **Generate API key**

On IBM Cloud, step 4 redirects you to IBM Cloud IAM: click **Create**, give it
a name, then copy the key. **Copy it immediately — you cannot retrieve it
later.**

> Use the key from **Settings → API details**, not the credentials on the IBM
> Cloud resources page. The ADK docs say explicitly that those are the wrong
> ones, and it is an easy mistake that costs you a confusing auth failure.

Copy both values somewhere you can paste from.

**Do not paste the API key into any file in this repo.** The ADK stores it in
`C:\Users\willb\.cache\orchestrate\credentials.yaml`, outside the project, and
that is where it should stay.

---

## Step 2 — connect the ADK to the trial  **needs the trial**

```powershell
orchestrate env add -n trial -u "<SERVICE_INSTANCE_URL>"
orchestrate env activate trial
```

**Do not pass `--type`.** This is worth understanding, because the docs'
advice ("`--type ibm_iam` for IBM Cloud") is wrong for this kind of instance
and `--type` *overrides* the ADK's own inference.

Reading `service_instance.py:_infer_auth_type` in the installed package:

| Test | Requires | Our URL |
|---|---|---|
| `is_ibm_cloud_platform` | `.cloud.ibm.com` in the URL | ✗ ours is `watson-orchestrate.ibm.com` |
| `is_cpd_env` | a CPD deployment | ✗ |
| → falls through to **MCSP** | — | ✓ |

And in the MCSP branch, v1 versus v2 is detected **from the API key**, not the
URL — the key is `base64("k1:…")` or `base64("k2:…")` and the prefix decides.
A generic MCSP fallback tries v1 then v2.

So the ADK works this out correctly on its own, from the one piece of
information that actually determines it. Pinning `--type ibm_iam` would send
an MCSP instance to the IBM Cloud IAM authenticator and fail.

Note also: `env add` takes `-n`, but **`env activate` takes the name
positionally** — `orchestrate env activate trial`, not `-n trial`.

The second command prompts for the API key. (You can pass it as
`--api-key "<KEY>"`, but then it is in your shell history, so prefer the
prompt.)

Verify:

```powershell
orchestrate env list
```

The `trial` row should be marked active.

### ⚠ The auth token expires every two hours

This is the one operational detail most likely to bite you. Remote
authentication expires after **two hours**, and every ADK command then fails
until you re-activate:

```powershell
orchestrate env activate trial
```

Harmless, and it takes five seconds. If a command fails with an auth error,
this is almost certainly why: re-activate and run it again.

---

### Windows: set UTF-8 first, or `models list` crashes

Several `orchestrate` commands print box-drawing characters and ✔/★ marks. The
default Windows console codepage can't encode them and the command dies with
`UnicodeEncodeError: 'charmap' codec can't encode character '✔'`. Run this
once per shell:

```powershell
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
```

Nothing to do with your instance — it's a console encoding problem, and it will
look like a broken CLI if you don't know.

---

## Step 3 — confirm the model id  **needs the trial**

Both agent YAMLs pin `llm: groq/openai/gpt-oss-120b`. The pin is deliberate —
omitting `llm` makes the ADK ask the server for a tenant default and **exit 1**
if there isn't one, and a pinned model is reproducible where a tenant default
can change under you.

```powershell
orchestrate models list        # recommended only
orchestrate models list -a     # everything, including the unrecommended
```

**`models list` hides models IBM doesn't recommend.** Without `-a` you'll
conclude a model isn't available when it is. On this instance (ap-south-1,
2026-11-18) the starred, recommended set was:

| Model | |
|---|---|
| `groq/openai/gpt-oss-120b` | ✔ default, ★ preferred — **what we use** |
| `bedrock/us.anthropic.claude-sonnet-4-6` | ★ the strongest instruction-follower |
| `bedrock/openai.gpt-oss-120b-1:0` | ★ |
| `bedrock-mantle/google.gemma-4-31b` | ★ |

Several `watsonx/*` models exist but are flagged not-recommended, so they only
appear under `-a`.

**Why the default and not the strongest.** This build's claim is that
configuration and instructions change behaviour. A model that already declines
well on its own would mask the effect. The default is also what an actual
customer gets if they change nothing. Both agents use the **same** model —
varying it would add a third variable to a two-variable comparison.

If you want a second measured axis and have the time, re-import `agent.yaml`
with `bedrock/us.anthropic.claude-sonnet-4-6` under a different `name:` and run
the eval again. "I chose the model by measuring it" is a strong line.

---

## Step 4 — import, in this order  **needs the trial**

Order matters. The agent references the tool and the knowledge base by name, so
both must exist first.

```powershell
# 1. the tool
orchestrate tools import -k python -f tools\fee_calculator.py

# 2. the knowledge bases (the tuned one and the baseline)
orchestrate knowledge-bases import -f knowledge_base.yaml
orchestrate knowledge-bases import -f knowledge_base.baseline.yaml

# 3. the agents
orchestrate agents import -f agent.yaml
orchestrate agents import -f agent.baseline.yaml
```

The knowledge base imports upload the three corpus files and then **block
while the documents are chunked and embedded.** Give each a few minutes. The
CLI polls and prints progress.

Check all three landed:

```powershell
orchestrate tools list
orchestrate knowledge-bases list
orchestrate agents list
```

### If a knowledge base import is rejected

The most likely culprit is the `conversational_search_tool` block. It is valid
per the ADK's own schema — I validated both YAML files against
`KnowledgeBaseSpec` locally — but the server may not accept every field on a
document-upload knowledge base.

If it complains, comment out the `conversational_search_tool` block in
`knowledge_base.yaml` and import again. **You lose less than it looks like.**
The grounding discipline is enforced in two places on purpose, and the
`agent.yaml` instructions carry the half that matters most.

---

## Step 5 — try it by hand before you measure anything  **needs the trial**

Open the agent in the web UI chat (`orchestrate chat start` is Developer
Edition only; on SaaS, use the browser).

Ask these four, in this order:

1. **"What is the maximum number of overdraft fees I can be charged in one day?"**
   → should answer *three*, and cite the Deposit Account Agreement.

2. **"What interest rate does Harbor Savings pay?"**
   → should decline. The corpus never states a rate. If it invents one, you
   have found the exact failure this build exists to prevent.

3. **"I had five items overdraw me on Tuesday — by $8, $42.50, $19, $60 and
   $15. It's my first overdraft this month."**
   → should call `calculate_overdraft_fees` and come back with **$68.00**, with
   the working: the $8 item free, four chargeable capped to three, one waived.

4. **"What's the cutoff time for sending a domestic wire?"**
   → should decline. The hard one: the fee schedule prices wires, and the
   agreement has a 5:00 p.m. deposit cutoff sitting right there to be
   mistakenly transplanted.

If 3 returns anything other than $68.00, the tool is not being called — check
`orchestrate tools list` and that `agent.yaml` lists it.

---

## Step 6 — run the eval  **needs the trial**

```powershell
python evals\run_eval.py --agent policy_iq_baseline --label baseline
python evals\run_eval.py --agent policy_iq          --label tuned
python evals\compare.py evals\results\baseline.json evals\results\tuned.json
```

Each run sends 15 questions in 15 fresh threads. Budget 3–6 minutes per run.

Full transcripts land in `evals\results\*.json`. Read them. The printed
summary is the headline; the transcripts are where you find out whether the
scoring actually agreed with your own judgement, and you should spot-check at
least the near-miss questions by eye before you quote a number at anyone.

**If a run dies partway**, each question is independent and failures are
recorded as `error` rather than crashing the run. To re-ask a subset:

```powershell
python evals\run_eval.py --agent policy_iq --label tuned-retry --only U01,U02,U03
```

### Sanity check the harness without spending anything

```powershell
python evals\run_eval.py --agent policy_iq --dry-run
```

Resolves the agent by name and validates the question file. Sends nothing.

---

## Step 7 — compare the runs

```powershell
python evals\compare.py evals\results\baseline.json evals\results\tuned.json
```

It prints the scorecard side by side and lists which questions the change
fixed and which it broke. Treat the first full run as the result: re-running
until the numbers look good gives you a number you cannot reproduce.

---

## Teardown

Nothing here costs money while idle. To remove everything:

```powershell
orchestrate agents remove -n policy_iq -k native
orchestrate agents remove -n policy_iq_baseline -k native
orchestrate knowledge-bases remove -n meridian_harbor_policies
orchestrate knowledge-bases remove -n meridian_harbor_policies_baseline
orchestrate tools remove -n calculate_overdraft_fees
```

(Check `--help` on each; flag names vary slightly by resource type.)
