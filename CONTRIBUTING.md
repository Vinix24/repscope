# Contributing

Reports from real sets help most right now. Open an issue with the exercise, the camera angle, what
you expected and what repscope measured. Leave videos of yourself or others out. `analyse.json` is enough.

## Code

```sh
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[test]"
python -m pytest
```

- Tests use drawn poses with a known answer. Add one for every behaviour you change.
- A new limit needs a source in the exercise file. Your own choice is fine if you say so.
- If something can't be seen, the result is `not_measured` with a reason. Never fill in a value.
- No network calls outside `download-model`, and no personal data in the repo.
- If the overlay changes, run `python examples/demo.py docs/media`.

repscope is available under AGPL-3.0 and a commercial license. That only works if contributions may be used
under both, so contributors agree to the [CLA](CLA.md). You keep the copyright to your work.
