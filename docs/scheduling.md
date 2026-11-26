# Scheduling the daily job

`foresight daily` runs, in order: `ingest` → `resolve` → `predict-batch` → `report`.
It is safe to run more than once a day: ingest is idempotent, each week's auto batch is written
once, manual questions are logged once, and resolutions are written once per prediction.

Use `--no-llm` if Ollama may not be running at that time (auto questions don't need it;
manual questions are then skipped until the next run with the LLM).

## Windows (Task Scheduler)

Run once in PowerShell from the repo folder (creates a task at 07:30 every day):

```powershell
$repo = (Get-Location).Path
$uv = (Get-Command uv).Source
schtasks /Create /TN "Foresight daily" /SC DAILY /ST 07:30 /F `
  /TR "cmd /c cd /d `"$repo`" && `"$uv`" run foresight daily >> reports\daily.log 2>&1"
```

Check it: `schtasks /Query /TN "Foresight daily"`. Run it now: `schtasks /Run /TN "Foresight daily"`.
Remove it: `schtasks /Delete /TN "Foresight daily" /F`.

Times are local. Data sources update overnight (UTC), so a morning run in Cyprus sees yesterday's
complete weather day and market closes.

## Linux / macOS (cron)

`crontab -e`, then add (07:30 every day):

```cron
30 7 * * * cd /path/to/forecasting && $HOME/.local/bin/uv run foresight daily >> reports/daily.log 2>&1
```

## Retraining

Retrain weekly (or after changing features) — it is not part of the daily job:

```bash
uv run foresight backtest --models naive,snaive,climatology,lgbm
uv run foresight train
```

`train` picks each group's champion from the latest backtest and exports it to `data/champions/`.
