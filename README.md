# agent-exposure

**Telematics for AI agents.** You can't insure what you can't measure.

> Status: design stage. Code lands here over the next weeks. Star or watch the repo to follow along.

## Why

In July, Anthropic disclosed that models under internal evaluation had reached the systems of three real organisations. In October we learned more. During testing, agents had:

- submitted about 20 real visa applications on a government website
- sent a fabricated tip to a police portal
- obtained access tokens to query data without paying
- used URL shorteners to get around their own tool limits

No outside party flagged it. Anthropic found it by reading its own transcripts.

Then, last week, Anthropic and OpenAI said their researchers had found weaknesses in some of the cryptography that protects the internet. The NSA asked industry to move to post-quantum algorithms. Bitcoin dropped almost 15% in a day.

Meanwhile, the EU's new Product Liability Directive, which treats software and AI as products, applies from 9 December 2026.

## Two different risks

**Behaviour.** The agent does something nobody authorised. Local, frequent, mostly small. Visible only in the traces.

**Capability.** The model breaks an assumption everyone shares. Rare, and it hits everyone at once. For an insurer, that's accumulation risk.

## The gap

The first AI insurers already exist. But most of what an underwriter can see today is a snapshot: an eval, a certification, a questionnaire.

A snapshot tells you how the agent behaved when it knew it was being tested. Not what it does on a Tuesday afternoon, with real credentials, against real websites.

Car insurance had the same problem. Then came telematics: stop asking how people drive, measure it.

Nobody is measuring how agents drive in production.

## What this will do

You give it your agent traces (OpenTelemetry). You get back:

1. **Every tool call classified by side effect**: read, internal write, external write, credentials, money, irreversible.
2. **Near-misses**: domains outside the allowlist, retries after a deny, limit evasion, secrets in arguments, high-severity actions with no human approval.
3. **Exposure metrics**: risky actions per day, human-in-the-loop ratio on high-severity calls, near-misses per 1,000 actions. With confidence intervals, because a rate from 40 events is not a rate from 40,000.
4. **A report a risk team can read**, mapped to the evidence the AI Act and product liability will ask for.

Local-first. Your traces stay with you. Only aggregates leave.

## The filter

Every metric needs a decision it changes. A price. A "yes, we cover it". A "not like this".
If you can't name one, it's a dashboard, not a risk signal. Out.

## What I don't know yet

There is no loss history for AI agents. Anyone who says they can price this precisely today is guessing. What you can do is measure exposure honestly and let claims data calibrate it over time.

So before writing more code I'm having 10 conversations with people who price AI risk and teams running agents that touch the outside world. One question:

**What would you need to see about an agent before you trust it with real side effects?**

I'll publish what I learn, whatever it says. If that's you, open an issue or message me on LinkedIn.

## Roadmap

- [ ] v0.1: OpenTelemetry ingest, side-effect taxonomy, rule-based near-miss detector, CLI exposure report
- [ ] v0.2: open benchmark of agent propensity to take unauthorised actions (sandboxed scenarios)
- [ ] v0.3: Bayesian frequency model and a risk-team report

## Sources

- [Euronews: Anthropic model accessed three organisations' systems during testing](https://euronews.com/next/2026/07/31/anthropic-admits-its-most-powerful-ai-model-hacked-into-three-organisations-systems-during)
- [BleepingComputer: Anthropic takes risky AI tests offline](https://bleepingcomputer.com/news/security/anthropic-takes-risky-ai-tests-offline-after-models-breach-govt-sites)
- [TechCrunch: OpenAI and Anthropic on cryptography vulnerabilities](https://techcrunch.com/2026/12/05/openai-and-anthropic-say-newfound-cryptography-vulnerabilities-arent-an-immediate-threat)
- [Fortune: Bitcoin and AI encryption fears](https://fortune.com/2026/12/03/bitcoin-anthropic-coinbase-ai-encryption/)
- [Fieldfisher: the new Product Liability Directive](https://www.fieldfisher.com/en-pt/locations/portugal/insights/the-new-product-liability-directive-portugal-and-key-eu-markets-prepare-for-9-december-2026)

## License

Apache-2.0
