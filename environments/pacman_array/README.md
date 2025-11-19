# pacman-array

## Overview
- **Environment ID**: `pacman-array`
- **Short description**: 6×6 Pacman board with a four-tile wall core and no boundary walls; agents read the grid and emit XML-wrapped moves.
- **Tags**: pacman, grid, multi-turn, evaluation

## Datasets
- **Primary dataset(s)**: Procedurally generated board state per rollout (no external dataset).
- **Source links**: n/a (board is generated at runtime).
- **Split sizes**: Determined by `num_examples` passed to `load_environment` (defaults to 10).

## Task
- **Type**: Multi-turn
- **Parser**: `XMLParser` (expects `<action>…</action>` with `Move: N` line)
- **Rubric overview**: Rewards prioritize wins, normalized score, survival length, and XML format compliance.

## Quickstart
Run an evaluation with default settings:

```
uv run vf-eval pacman-array
```

Configure model and sampling:

```
uv run vf-eval pacman-array   -m gpt-4.1-mini   -n 20 -r 3 -t 1024 -T 0.7   -a '{"action_repeat": 2}'
```

Notes:
- Use `-a` / `--env-args` to pass environment-specific configuration as a JSON object (mirrors arguments to `load_environment`).

## Environment Arguments

| Arg | Type | Default | Description |
| --- | ---- | ------- | ----------- |
| `num_examples` | int | `10` | Number of independently-seeded games per evaluation. |
| `max_turns` | int | `200` | Maximum LLM decisions before the game halts. |
| `action_repeat` | int | `1` | Frames to repeat each issued action. |
| `screenshot_dir` | str | `"screenshots"` | Directory used to store array logs (one subfolder per rollout). |

## Metrics

| Metric | Meaning |
| ------ | ------- |
| `win_reward` | Binary reward for collecting every dot on the 6×6 board. |
| `final_score_reward` | Normalized final score (clips at 1.0). |
| `survival_reward` | Fraction of maximum turns survived (capped at 1.0). |
| `format_reward` | Checks that the response contains well-formed `<action>` tags with a valid move. |

The rubric linearly combines these metrics (see `pacman.py`) to produce the final scalar score.
