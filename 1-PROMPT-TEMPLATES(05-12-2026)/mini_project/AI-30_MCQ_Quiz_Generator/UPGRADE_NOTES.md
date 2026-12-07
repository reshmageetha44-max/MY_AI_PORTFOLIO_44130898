# QuizForge AI - UI upgrade notes

## What changed
- Replaced the earlier teal interface with a dark navy professional theme.
- Added a dedicated dashboard with dataset KPIs, subject chart, difficulty chart,
  recent quiz sessions and generation quality summary.
- Added a searchable/filterable question bank.
- Reorganized the app into five clear workspaces.
- Added practice results with topic and difficulty accuracy charts.
- Added exports for generated MCQs, a student question sheet, attempt log,
  performance history, filtered question bank and full dataset.
- Kept the original Groq backend, prompts, dataset, validation logic and tests.

## Verification performed for this package
- Python syntax compilation: passed.
- Offline unit tests: 22 passed, 0 failed.
- The live Groq API workflow has not been run because it requires the user's API key.
- Streamlit is not installed in the packaging environment, so a browser-based UI
  launch test was not possible here. Install requirements and run `streamlit run app.py`
  locally to verify the interface in your environment.

## Remaining user actions
- Add a valid Groq API key.
- Run the live test cases and complete Part B in `test-log.md`.
- Have a subject expert review 10 questions.
- Push to GitHub and deploy to Streamlit Community Cloud if required.
