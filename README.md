# 强势股 Scanner

```bash
cd "/Users/alex/Cowork OS/Trading/strong-stock-scanner" && python3 server.py
```
Then open http://localhost:8765. If the last scan is more than 12 hours old, the server rescans automatically on start. You can also click "重新扫描" (1–3 minutes).

- `scanner.py`: stock universe (S&P 500/400/600 + a list of growth stocks), the 6 trend filters, the 3-part RS ranking and watchlist maintenance. Run it on its own with `python3 scanner.py` (add `--cached` to skip re-downloading data).
- `server.py`: local API (scan results, daily/weekly/intraday data, quotes, earnings dates).
- `dashboard.html`: the page (sector RS, watchlist, K-line chart drawer).
- `data/`: caches; `watchlist_state.json` = watchlist membership and removal history.

Data source: Yahoo Finance (daily data includes the live bar during market hours, roughly 15 minutes delayed).

## Cloud version (for iPad)

- URL: https://caochunliang0-png.github.io/strong-stock-scanner/
- GitHub Actions (`.github/workflows/scan.yml`) runs `build_static.py` Monday to Friday at 22:30 UTC (around 9:30am Melbourne the next day) and publishes the static site to GitHub Pages.
- To rescan manually: GitHub repo → Actions → scan → Run workflow.
- The cloud version has no live quotes or Moomoo sync (those need OpenD on the Mac). It is view only.
- Watchlist state (`data/watchlist_state.json`) is saved back to the repo after each cloud run. Before using it on the Mac again, run `git pull` to get the cloud records.
