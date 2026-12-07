# ScamShield UK

Scam text and email checker: a scikit-learn classifier (exported to `model/model.json` and scored in plain Python) scores the message, then an LLM agent with tools checks links and domains and explains the red flags. Portfolio project built from public knowledge and public datasets only.

## Stack

Python (FastAPI, Pydantic) on Vercel Python functions, with no ML libraries at runtime; scikit-learn for training in `scamshield/train.py`; Groq or Gemini free tier for the agent; Next.js, TypeScript and Tailwind in `web/`.

## Conventions

- British English in all copy and docs. No em dashes.
- Conventional commit messages (`feat:`, `fix:`, `docs:`, `chore:`).
- Git author: Pooja Kannan <poojakannanv98@gmail.com>.
- One issue per roadmap step, one branch per issue, merged by pull request. No direct commits to `main` after the initial scaffold.
- Never store pasted messages. Never commit `.env` values or anything in `data/raw/`.
- See `ROADMAP.md` for the plan.

## Two-laptop workflow

Repo lives on a work laptop (feature work and commits) and a personal laptop (running and testing). GitHub is the sync point. Always `git pull` before editing and `git push` at the end of every session, even WIP.
