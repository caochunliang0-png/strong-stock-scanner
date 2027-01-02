# 强势股 Scanner

```bash
cd "/Users/alex/Cowork OS/Trading/strong-stock-scanner" && python3 server.py
```
Then open http://localhost:8765. If the last scan is more than 12 hours old, the server rescans automatically on start. You can also click "重新扫描" (1–3 minutes).

- `scanner.py`: stock universe (S&P 500/400/600 from Wikipedia + every US-listed stock ≥ $2B from the Yahoo screener + a short list of growth stocks), the 6 trend filters, the 3-part RS ranking and watchlist maintenance. Run it on its own with `python3 scanner.py` (add `--cached` to skip re-downloading data).
- `stages.py`: the four stages (daily and weekly), the 1→2 transition, VCP and low-volume pullbacks. The rules and every threshold are at the top of the file; lines marked `[补]` are values the written rules do not give. Nothing here changes the 6 filters or the RS ranking.
- `test_stages.py`: checks `stages.py` against dated public examples and synthetic edge cases. Run it after any change to `stages.py`, `chartdata.py` or `scanner.py`.
- `backtest_stages.py`: the 5-year study of the stage signals (the numbers quoted on the page).
- `themes.py`: theme tags (cyber security, AI, …). `python3 themes.py` refreshes `data/themes.json` from Moomoo OpenD (Mac only, OpenD must be running); other tags come from keywords in the company description at scan time. Run it every month or two, then commit the file so the cloud version gets it.
- `chartdata.py`: bars, stages and annotations for the charts, shared by the local server and the cloud build.
- `server.py`: local API (scan results, daily/weekly/intraday data, quotes, earnings dates).
- `dashboard.html`: the page (sector RS, watchlist, K-line chart drawer).
- `data/`: caches; `watchlist_state.json` = watchlist membership and removal history. The copies tracked in git belong to the cloud run. Local runs write to `data/local/` (not in git), and the newer of the two is used.
- `backtest_signals.py`: the 5-year study behind the highlighted signals (run `backtest_crosses.py` first to download the prices).

Data source: Yahoo Finance. The scan only uses completed trading days: if it runs while the market is open, today's unfinished bar is dropped, because the 50-day rule is based on closes. Charts and quotes do include the live bar (roughly 15 minutes delayed).

If a source fails, the last good data is kept and a red notice appears at the top of the page. If too many prices are missing (under 85%), the scan stops and the watchlist is left unchanged.

## Cloud version (for iPad)

- URL: https://caochunliang0-png.github.io/strong-stock-scanner/
- GitHub Actions (`.github/workflows/scan.yml`) runs `build_static.py` Monday to Friday after the US close (queued for 21:43 UTC; GitHub usually starts it a few hours late, so expect results around midday to afternoon Melbourne time) and publishes the static site to GitHub Pages.
- To rescan manually: GitHub repo → Actions → scan → Run workflow.
- The cloud version has no live quotes or Moomoo sync (those need OpenD on the Mac). It is view only.
- Watchlist state (`data/watchlist_state.json`) is saved back to the repo after each cloud run. Before using it on the Mac again, run `git pull` to get the cloud records (local runs never touch those files, so it will not conflict).
