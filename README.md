# ScamShield UK

**Paste a suspicious text or email and find out whether it is a scam, why, and where to report it.**

A scam classifier trained for this project scores the message. An AI agent then checks the links and domain, explains the red flags in plain English and points to the right UK reporting route.

Built by Pooja Kannan as a portfolio project.

**Status:** in development. See [ROADMAP.md](./ROADMAP.md).

## How it works

```
Message pasted in the browser
      |
      v
FastAPI endpoint (Vercel Python function)
      |
      +--> Classifier (TF-IDF + logistic regression, exported to ONNX) -> risk score
      |
      +--> Agent (LLM with tool calling)
             - extract and unshorten links
             - domain age lookup (RDAP)
             - lookalike domain check against UK brands
             - known malicious URL check (URLhaus)
             - UK reporting routes (7726, report@phishing.gov.uk, Action Fraud)
      |
      v
Result: risk score, red flags, what to do next
```

Pasted messages are not stored.

## Stack

| Layer | Choice |
|---|---|
| Model | Python, pandas, scikit-learn, exported to ONNX |
| Data | UCI SMS Spam Collection plus hand-written UK-style examples |
| API | FastAPI and Pydantic on Vercel Python functions |
| Agent | Groq or Gemini free tier with tool calling |
| Frontend | Next.js, TypeScript, Tailwind CSS |
| Tooling | pytest, ruff, uv, GitHub Actions |

## Project structure

```
api/          FastAPI app (Vercel Python functions)
model/        Exported ONNX model and vocabulary
notebooks/    Training and evaluation notebook
data/         Dataset notes and UK-style examples
scripts/      Dataset download script
tests/        pytest tests and the evaluation set
web/          Next.js frontend
docs/         Screenshots
```

## Disclaimer

Educational project. A low risk score does not guarantee a message is safe. If in doubt, contact the organisation using details from its official website.

## Licence

[MIT](./LICENSE)
