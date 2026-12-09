# PausePoint: live demo script (about 8 minutes)

Numbers below are from the current build (seed 471). If you rebuild, check `results_summary.md` and update them.
Before class: run `streamlit run app.py`, open every page once (warms the cache), keep the sidebar cutoffs at the
defaults **40 / 75**, and delete `data/audit_log.jsonl` if you want the audit log to start empty.
Works offline: without an API key the analyst page uses the template summary (badge says so).

Roles (suggestion): **A** drives the app, **B** narrates the customer/business side, **C** handles validation and Q&A.

---

## 0. Hook (Overview page, 45 s) - B

- "RTP and FedNow settle in seconds and payments are final. That moves fraud risk to *before* the click."
- "Our question, from the RegTech lecture: can AI reduce financial crime without blocking legitimate customers?"
- Point at the three tiers: SEND, CONFIRM, HOLD. Point at the headline tiles: **77% of fraud caught vs 19% for
  the rules-only status quo**, and about **$343k vs $216k net benefit over 30 days** (synthetic bank, assumption-driven).
- Scroll to **The last 30 days at your cutoffs**: drag the HOLD cutoff in the sidebar down and watch the red bars grow.
  Then point at **How a payment flows**: "Four detectors, one score, three outcomes, and everything lands in the audit
  log."

## 1. Send a payment (2.5 min) - A drives, B narrates

Keep the default customer. Click each preset, then **Score and send**.

1. **Normal: pay a usual recipient** -> SEND (score ~1). "No friction for the 99%."
2. **Account takeover** -> HOLD (~95), hard override fired. Read 2 reasons aloud (new device + password reset +
   new recipient; sent 35 seconds after login at 3am).
   *Key line:* "A warning screen would not help here. The attacker is the one who sees it, so we hold."
3. **Romance / investment scam** -> **CONFIRM** (~61). Show the warning screen: calm, one specific question,
   not accusatory. Click **Cancel payment**. "The real customer is sending from their own phone, so only they can
   stop it. That's why CONFIRM exists."
   *Memo model moment:* change the memo from "help" to "crypto platform fees" and press **Score and send** again.
   The memo model reads it as ~94% scam-like and the payment jumps to **HOLD** (~81). "A keyword list only matches
   exact words; our memo model learned what scam wording looks like, so it also catches 'scammer', 'giftcards',
   'bitcoins'."
4. **Look-alike: first rent to a new landlord** -> SEND (~27). "New recipient, big amount, name mismatch, and still
   legitimate. Benign look-alikes are in our data on purpose so precision means something."
5. (Optional) **Impersonation ('IRS')** -> HOLD: name typed "IRS Payment Center" vs a person's registered name.

Open the expander **Evidence packet**: "This is the ONLY data the AI assistant is allowed to see. No name, no age."

## 2. Analyst queue (1.5 min) - A drives, C narrates

- Pick the **LIVE-...** account-takeover case at the top.
- Point at the case file: the risk gauge, the three detector scores, and **Why it was flagged** (blue *Rule* badges are
  today's rules; green *Model +x* badges show how much each fact pushed the score). The **Case timeline** on the right
  already shows *Scored* and *Held* from the Send a payment page.
- Click **Draft case summary**. Point at the badge ("AI draft (validated)", or "Template (no API key)" offline) and
  at the field citations next to each claim. "A validator checks every cited field and every number before the
  analyst sees it; failures fall back to a template and are logged."
- Type a note ("Called the customer at the number on file; they did not send this"), tick *Refer to BSA/AML for SAR
  consideration*, click **Reject: stop payment**. "The model never files a SAR. A person decides, and the reason is
  recorded." The timeline gains the decision. Add *Stopped* to the Status filter to see the case's red status
  chip in the queue.

## 3. Network explorer (1 min) - C

- Use the first suggested recipient. "Each victim sent a normal-sized payment. The rules saw nothing (0% of mule-ring
  payments flagged). The network shows five-plus brand-new senders and ~90% forwarded within hours to a hub."
- Grab a blue customer and drag it out: its lines follow. Red lines = PausePoint held that payment, amber = warned,
  green = sent, gray dashed = money the mule forwarded on. Click any account or line to list its transactions
  (each with its outcome) right under the graph; click it again to clear.
- Bottom table: **without graph features, mule-ring recall drops from 92% to 82%.**

## 4. Model validation (1.5 min) - C

- "We report PR-AUC, not accuracy: a model that flags nothing is ~98% accurate."
- PR-AUC bars: gradient boosting 0.85, blend 0.78, rules 0.20.
- Heatmap: rules miss romance and mule rings; the **marketplace scam we never trained on is mostly missed (4%)**.
  "That's our biggest limitation, and why monitoring and retraining matter." Interesting fact for Q&A: logistic
  regression catches 70% of it, because the simpler model generalizes better.
- Look-alikes chart: car purchases and first rent get the most friction. That is the price of catching scams.

## 5. Cost & thresholds (45 s) - B

- Drag the HOLD cutoff from 75 down to 60 and back. "Net benefit is nearly flat from ~25 to ~75; the cost-optimal
  single cutoff is 46. What really moves the answer is the assumptions: review cost, warning effectiveness."
- Point at "who bears the loss": account takeover is unauthorized (Reg E: generally the bank's loss); APP scams are
  authorized (generally the customer's loss today).

## 6. Governance & limits + Audit log (45 s) - C

- Governance page: NIST AI RMF table, fairness by age band (friction 0.69-1.15x the overall rate; **but fraud recall
  is lowest for 65+ at 66%**, a protection gap), OFAC screening is a separate process.
- Audit Log: click **Verify integrity** (OK), then **Tamper demo**: one edited score breaks the chain at that record.

## Close (15 s) - B

"PausePoint adds friction only where it pays for itself, explains every alert, keeps a human in charge, and is
honest about what it can't see yet."

---

## If something goes wrong

| Problem | Fix |
|---|---|
| App slow on first load | it is loading the engine (~3 s) - narrate the problem slide meanwhile |
| No internet / API error | expected: badge shows the template; say "this is the designed fallback" |
| Preset gives a different tier | the sidebar cutoffs were moved; reset to 40 / 75 |
| Data missing | `python -m scripts.build_all` (about 1 minute) |

Q&A preparation: see "Likely professor questions" in `CODE_WALKTHROUGH.md`.
