# ScamShield UK: Roadmap

**Start:** 30 November 2026.
**Way of working:** one GitHub issue per step, one branch per issue, merged through a pull request. No direct commits to `main` after the initial scaffold.

## Step 1: Repository setup
- [x] Scaffold folders, README, ROADMAP, CLAUDE.md, licence and .gitignore
- [x] Create the GitHub repository and push the scaffold
- [ ] Open one issue for each step below

## Step 2: Data
- [x] Download the UCI SMS Spam Collection into `data/raw/`
- [x] Explore it in a notebook: class balance, message lengths, common words
- [x] Write the first batch of UK-style examples into `data/uk_examples/`

## Step 3: Train the classifier
- [x] TF-IDF features and logistic regression baseline
- [x] Train/test split, precision, recall, F1 and confusion counts
- [x] Record the results in the README

## Step 4: Export the model
- [x] Export to `model/model.json` with a plain-Python predictor (chosen over ONNX: no runtime dependencies, and it can report which terms raised the score)
- [x] Check the exported model matches scikit-learn on every message

## Step 5: API
- [ ] FastAPI app with `/api/health` and `/api/classify`
- [ ] Pydantic request and response models, input length limits
- [ ] pytest tests

## Step 6: Agent tools
- [ ] Link extraction and unshortening
- [ ] Domain age lookup (RDAP)
- [ ] Lookalike domain check against a UK brand list
- [ ] URLhaus check
- [ ] Reporting routes table
- [ ] Unit tests for each tool

## Step 7: Agent
- [ ] Tool-calling loop with a swappable provider (Groq or Gemini)
- [ ] `/api/analyse` combining the classifier score and the agent's findings
- [ ] Fallback to classifier-only output when the LLM is unavailable

## Step 8: Frontend
- [ ] Paste box, risk score, red flags and "what to do next" panel
- [ ] Sample messages to try
- [ ] Mobile layout

## Step 9: Deploy
- [ ] Deploy to Vercel (Python functions plus Next.js)
- [ ] Rate limiting
- [ ] GitHub Actions: ruff, pytest and the evaluation set on every pull request

## Step 10: Polish
- [ ] Screenshots and live demo link in the README
- [ ] WALKTHROUGH.md with design decisions and interview notes
- [ ] Add the project to the portfolio site and My_Projects.docx
