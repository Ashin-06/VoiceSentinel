# For AI coding agents

## Find code with the map first

[graphify](https://github.com/Graphify-Labs/graphify) builds a map of this repository's code on your machine in seconds, with no AI model or API key. Asking it costs far fewer tokens than searching and reading whole files. It needs [uv](https://docs.astral.sh/uv/).

```sh
uvx --from graphifyy==0.9.64 graphify update .     # build or refresh; run again after changing code
uvx --from graphifyy==0.9.64 graphify query "how is a replayed recording detected" --budget 600
uvx --from graphifyy==0.9.64 graphify explain "VoiceActionGuard"     # what it is and what it connects to
uvx --from graphifyy==0.9.64 graphify affected "VoiceActionGuard"    # what a change to it could break
```

- Answers give `file` and line (`loc`). Open only those lines.
- If the answer isn't there, retry with words the code would use, then fall back to a normal search.
- Never read `graphify-out/graph.json` directly; it is very large.
- Tests, docs and data are left out of the map (`.graphifyignore`), so search `tests/` yourself.

## Check your change

```sh
uv sync --frozen
uv run pytest -q
uv run ruff check .
uv run mypy --ignore-missing-imports src
```
