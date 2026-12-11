# ScamShield UK

**Paste a suspicious text or email and find out whether it is a scam, why, and where to report it.**

A scam classifier trained for this project scores the message. An AI agent then checks the links and domain, explains the red flags in plain English and points to the right UK reporting route.

Built by Pooja Kannan as a portfolio project.

**Status:** in development. The classifier, API, agent tools and agent are built (Steps 1 to 7 of 10). The frontend and deployment are next. See [ROADMAP.md](./ROADMAP.md).

## How it works

```
Message pasted in the browser
      |
      v
FastAPI endpoint (Vercel Python function)
      |
      +--> Classifier (TF-IDF + logistic regression, exported to JSON) -> risk score
      |
      +--> Agent (LLM with tool calling)
             - extract and unshorten links
             - domain age lookup (RDAP)
             - lookalike domain check against UK brands
             - known malicious URL check (URLhaus)
             - UK reporting routes (7726, report@phishing.gov.uk, Report Fraud)
      |
      v
Result: risk score, red flags, what to do next
```

Pasted messages are not stored.

Two design rules:

- **The AI never supplies contact details.** The verdict, summary and red flags come from the agent. The "what to do next" steps come from a fixed table in the code, so a phone number or email address cannot be made up.
- **The app works without the AI.** If there is no API key, or the provider is down or rate limited, the result falls back to the classifier plus the checks that need no network.

## Stack

| Layer | Choice |
|---|---|
| Model | Python, scikit-learn for training, exported to JSON and scored in plain Python |
| Data | UCI SMS Spam Collection plus hand-written UK-style examples |
| API | FastAPI and Pydantic on Vercel Python functions |
| Agent | Groq or Gemini free tier with tool calling |
| Frontend | Next.js, TypeScript, Tailwind CSS |
| Tooling | pytest, ruff, uv, GitHub Actions |

## Project structure

```
api/          FastAPI app (Vercel Python functions)
model/        Exported model (model.json) and evaluation results (metrics.json)
scamshield/   Text clean-up, training, export, the plain-Python predictor and the agent tools
notebooks/    Training and evaluation notebook
data/         Dataset notes and UK-style examples
scripts/      Dataset download script
tests/        pytest tests and the evaluation set
web/          Next.js frontend
docs/         Screenshots
```

## Model results

Trained on 4,136 UCI messages plus 155 UK-style examples. Scores are for the scam class.

| Model | Tested on | Precision | Recall | F1 | Scams missed | False alarms |
|---|---|---|---|---|---|---|
| Baseline (UCI only) | UCI test set (1,035) | 0.953 | 0.939 | 0.946 | 8 | 6 |
| Baseline (UCI only) | UK examples (155) | 0.640 | 0.733 | 0.683 | 20 of 75 | 31 of 80 |
| Final (UCI + UK) | UCI test set (1,035) | 0.945 | 0.916 | 0.930 | 11 | 7 |
| Final (UCI + UK) | UK examples (155, 5-fold) | 0.855 | 0.947 | 0.899 | 4 of 75 | 12 of 80 |

What this shows:

- A model trained only on the old public dataset does poorly on modern UK messages. Adding UK examples cuts missed UK scams from 20 to 4 and false alarms from 31 to 12.
- The UK set is small (155 messages, written for this project), so those figures are indicative, not a benchmark.
- Wording alone cannot always separate a genuine bank text from a fake one. That is the job of the agent's link and domain checks.

The trained model is exported to `model/model.json` and scored by `scamshield/predict.py` using only the Python standard library. The export step checks every message against scikit-learn and fails if the two ever disagree.

Reproduce:

```bash
uv run python scripts/download_data.py
uv run --group train python -m scamshield.train
uv run --group train python -m scamshield.export
uv run --group dev pytest
```

## Disclaimer

Educational project. A low risk score does not guarantee a message is safe. If in doubt, contact the organisation using details from its official website.

## Licence

[MIT](./LICENSE)
