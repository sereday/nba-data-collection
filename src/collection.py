"""NBA data collection module.

This module handles fetching data from the NBA API and saving it to disk.
"""

from __future__ import annotations

import random
import subprocess
import threading
import time

import requests
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from nba_api.stats.endpoints import (
    HustleStatsBoxScore,
    BoxScoreMatchupsV3,
    BoxScoreMiscV3,
    BoxScorePlayerTrackV3,
    BoxScoreTraditionalV3,
    GameRotation,
    LeagueDashPlayerBioStats,
    LeagueDashPlayerStats,
    LeagueDashTeamStats,
    LeagueLeaders,
    PlayByPlayV3,
    CommonTeamRoster,
    PlayerIndex,
    leaguegamelog,
)

from config import (
    build_season_plan,
    get_output_directory,
    get_output_format,
    get_requested_stages,
    load_job_request,
)
from cleaning import run_clean_stage

_NBA_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "en-US,en;q=0.9",
    "Connection": "keep-alive",
    "Host": "stats.nba.com",
    "Origin": "https://www.nba.com",
    "Referer": "https://www.nba.com/",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    ),
    "x-nba-stats-origin": "stats",
    "x-nba-stats-token": "true",
}

VALID_SEASON_TYPES = {
    "Regular": "Regular Season",
    "Regular Season": "Regular Season",
    "Playoffs": "Playoffs",
    "Preseason": "Pre Season",
    "Pre Season": "Pre Season",
    "All-Star": "All Star",
    "All Star": "All Star",
    "AllStar": "All Star",
    "PlayIn": "PlayIn",
    "Play-In": "PlayIn",
    "IST": "IST",
    "NBA Cup": "IST",
}

PLAYER_OR_TEAM_MAP = {
    "players": "P",
    "teams": "T",
}

# Earliest season start year each season type is available
SEASON_TYPE_MIN_YEAR: dict[str, int] = {
    "Preseason": 2003,
    "PlayIn":    2020,
    "IST":       2023,
}

ALL_PIPELINE_STAGES = ["import", "patch", "import_validate", "clean", "impute", "features", "gpm"]

# Game-level data types: name → (endpoint_class, min_season_year_or_None)
# min_season_year: earliest season start year supported (None = no restriction)
GAME_LEVEL_DATA_TYPES: dict[str, tuple] = {
    "boxscore_quarters":    (BoxScoreTraditionalV3, 1996),
    "boxscore_matchups":    (BoxScoreMatchupsV3, 2013),
    "boxscore_playertrack": (BoxScorePlayerTrackV3, 2013),
    "boxscore_misc":        (BoxScoreMiscV3, 2013),
    "boxscore_hustle":      (HustleStatsBoxScore, 2013),
    "game_rotation":        (GameRotation, 2005),
    "playbyplay":           (PlayByPlayV3, 2019),
}

# Game-level data types excluded from certain season types entirely.
GAME_LEVEL_EXCLUDED_SEASON_TYPES: dict[str, set] = {
    "boxscore_matchups":    {"Preseason"},
    "boxscore_playertrack": {"Preseason"},
    "boxscore_hustle":      {"Preseason"},
    "game_rotation":        {"Preseason"},
}

# Season-level data types only available from a certain year.
# Types not listed here are attempted for all seasons.
SEASON_DATA_TYPE_MIN_YEAR: dict[str, int] = {
    "players":             1996,  # LeagueGameLog (players); pre-97 covered by patch stage
    "teams":               1996,  # LeagueGameLog (teams); pre-97 covered by patch stage
    "player_season_stats": 1996,  # LeagueDashPlayerStats; pre-97 covered by patch stage
    "team_season_stats":   1996,  # LeagueDashTeamStats; pre-97 covered by patch stage
    "player_bios":         1996,  # LeagueDashPlayerBioStats; PBP era only
}


# ---------------------------------------------------------------------------
# Adaptive rate-limit delay
# ---------------------------------------------------------------------------

class _AbortError(Exception):
    """Raised to stop a worker immediately — abort takes priority over all other handling."""


class _VpnSwitcher:
    """Activate/deactivate Mullvad via CLI. Assumes 'mullvad' is on PATH.

    Starts assuming own IP (VPN inactive). On switch(): connects to VPN (or changes
    server if already active). On disconnect(): drops back to own IP.
    max_switches counts VPN activations only, not switch-backs.
    """

    def __init__(self, max_switches: int = 5):
        self._lock = threading.Lock()
        self._count = 0
        self.max_switches = max_switches
        self._active = False  # assume starting on own IP

    @property
    def active(self) -> bool:
        return self._active

    @property
    def exhausted(self) -> bool:
        return self._count >= self.max_switches

    def switch(self) -> bool:
        """Activate VPN (or switch to a new server if already active). Returns True on success."""
        with self._lock:
            if self._count >= self.max_switches:
                print(f"  VPN: max switches ({self.max_switches}) exhausted")
                return False
            self._count += 1
            n = self._count
            already_active = self._active

        try:
            if already_active:
                print(f"  VPN switch #{n}/{self.max_switches}: switching to new server...")
                subprocess.run(["mullvad", "disconnect"], timeout=15, capture_output=True, check=False)
                time.sleep(2)
            else:
                print(f"  VPN switch #{n}/{self.max_switches}: activating VPN...")
            subprocess.run(["mullvad", "connect"], timeout=30, capture_output=True, check=False)
            time.sleep(5)
            with self._lock:
                self._active = True
            print(f"  VPN switch #{n}/{self.max_switches}: connected")
            return True
        except FileNotFoundError:
            print("  VPN switch failed: 'mullvad' not found — is Mullvad installed and on PATH?")
            return False
        except subprocess.TimeoutExpired:
            print(f"  VPN switch #{n}: timed out")
            return False
        except Exception as exc:
            print(f"  VPN switch #{n}: {exc}")
            return False

    def disconnect(self) -> None:
        """Drop back to own IP."""
        try:
            subprocess.run(["mullvad", "disconnect"], timeout=15, capture_output=True, check=False)
            with self._lock:
                self._active = False
            print("  VPN: switched back to own IP")
        except Exception as exc:
            print(f"  VPN disconnect failed: {exc}")


class _SharedRateState:
    """Shared across all workers — owns failure counting and backoff timing.

    Failure path: exp(cons_failures**1.25 * (1+rand)) backoff, raised as
                  _AbortError after max_failures consecutive failures.
    Pile-up guard: if a backoff is already in effect when a new failure arrives,
                   cons_failures is not incremented (same rate-limit event).
    VPN switch: at vpn_switch_threshold consecutive failures, disconnect/reconnect
                NordVPN and reset all counters (fresh IP = fresh slate).
    Global abort: if cumulative failures exceed successes and no VPN switcher is
                  configured, all workers are stopped immediately via os._exit(1).
    """

    def __init__(self, max_failures: int = 5, vpn_switch_threshold: int = 3,
                 vpn_switcher: Optional[_VpnSwitcher] = None, base_pause: float = 1.0,
                 vpn_cooldown: int = 0, pause_failure_cap: float = 0.0,
                 cumulative_abort: bool = True):
        self._lock = threading.Lock()
        self.cons_failures = 0.0
        self.max_failures = max_failures
        self._pause_until = 0.0
        self._total_successes = 0
        self._total_failures = 0
        self._total_pause = 0.0
        self._aborted = False
        self._vpn_switch_threshold = vpn_switch_threshold
        self._vpn_switcher = vpn_switcher
        self._base_pause = base_pause
        self._vpn_cooldown = vpn_cooldown  # successes on VPN before dropping back to own IP (0 = never)
        self._pause_failure_cap = pause_failure_cap  # cap cons_failures in exponent (0 = no cap)
        self._vpn_successes = 0
        self._home_successes = 0
        self._cumulative_abort = cumulative_abort  # False disables total_failures > total_successes guard

    def sleep(self, seconds: float) -> None:
        """Success-path sleep, interruptible if a backoff fires or abort triggers."""
        deadline = time.time() + seconds
        while time.time() < deadline:
            if self._aborted:
                raise _AbortError("Aborted: cumulative failures exceed successes")
            if self._pause_until > time.time():
                self._wait_backoff()
                return
            time.sleep(min(0.25, deadline - time.time()))

    def check_pause(self) -> None:
        """Block at the top of each fetch loop iteration if backing off; raise if aborted."""
        if self._aborted:
            raise _AbortError("Aborted: cumulative failures exceed successes")
        if self._pause_until > time.time():
            self._wait_backoff()

    def _wait_backoff(self) -> None:
        while self._pause_until > time.time():
            if self._aborted:
                raise _AbortError("Aborted: cumulative failures exceed successes")
            time.sleep(0.25)

    def report_success(self, pause: float = 0.0, reset_failures: bool = True) -> None:
        do_disconnect = False
        with self._lock:
            self._total_successes += 1
            self._total_pause += pause
            if reset_failures and time.time() >= self._pause_until:
                self.cons_failures = 0.0
            if self._vpn_switcher is not None and self._vpn_switcher.active:
                self._vpn_successes += 1
                if self._vpn_cooldown > 0 and self._vpn_successes >= self._vpn_cooldown:
                    self._vpn_successes = 0
                    self._home_successes = 0
                    self.cons_failures = 0.0
                    self._pause_until = 0.0
                    do_disconnect = True
            elif self._vpn_switcher is not None:
                self._home_successes += 1
        if do_disconnect:
            self._vpn_switcher.disconnect()  # type: ignore[union-attr]

    @property
    def vpn_status(self) -> str:
        if self._vpn_switcher is None:
            return ""
        if self._vpn_switcher.active:
            return f"vpn:{self._vpn_successes}/{self._vpn_cooldown}"
        return f"own:{self._home_successes}"

    def report_slow_fetch(self) -> None:
        with self._lock:
            if time.time() < self._pause_until:
                return
            self.cons_failures += 0.5
            rand = random.uniform(0, 1)
            rand2 = (0.0572 + random.uniform(0, 0.1) + random.uniform(0, 0.85)) * self._base_pause
            _exp_failures = min(self.cons_failures, self._pause_failure_cap) if self._pause_failure_cap > 0 else self.cons_failures
            pause = np.exp(_exp_failures ** 1.25 * (1 + rand)) * self._base_pause + rand2
            self._pause_until = time.time() + pause

    @property
    def avg_pause(self) -> float:
        return self._total_pause / self._total_successes if self._total_successes else 0.0

    def report_failure(self) -> tuple[float, bool]:
        """Returns (pause, is_new) — is_new=False means already in backoff (pile-up).
        Raises _AbortError at max_failures or when VPN switches are exhausted.
        At vpn_switch_threshold consecutive failures, triggers a VPN server switch."""
        _try_vpn = False

        with self._lock:
            self._total_failures += 1
            if self._cumulative_abort and self._total_failures > self._total_successes and self._vpn_switcher is None:
                self._aborted = True
                print(
                    f"\nABORT: {self._total_failures} cumulative failures exceed "
                    f"{self._total_successes} successes — stopping all workers"
                )
                raise _AbortError(
                    f"{self._total_failures} cumulative failures exceed {self._total_successes} successes"
                )
            if time.time() < self._pause_until:
                return self._pause_until - time.time(), False
            self.cons_failures += 1
            if self._vpn_switcher is not None and self.cons_failures >= self._vpn_switch_threshold:
                _try_vpn = True
            elif self.cons_failures >= self.max_failures:
                raise _AbortError(f"{self.cons_failures} consecutive failures")
            else:
                rand = random.uniform(0, 1)
                rand2 = (0.0572 + random.uniform(0, 0.1) + random.uniform(0, 0.85)) * self._base_pause
                _exp_failures = min(self.cons_failures, self._pause_failure_cap) if self._pause_failure_cap > 0 else self.cons_failures
                pause = np.exp(_exp_failures ** 1.25 * (1 + rand)) * self._base_pause + rand2
                self._pause_until = time.time() + pause
                return pause, True

        # VPN switch outside the lock — takes several seconds
        switched = self._vpn_switcher.switch()  # type: ignore[union-attr]
        with self._lock:
            if switched:
                self._total_failures = 0
                self._total_successes = 0
                self.cons_failures = 0
                self._pause_until = 0.0
                self._vpn_successes = 0
                self._home_successes = 0
                return 0.0, True
            # Switch failed — fall back to backoff or abort
            if self.cons_failures >= self.max_failures or self._vpn_switcher.exhausted:
                raise _AbortError(
                    f"VPN switch failed after {self.cons_failures} consecutive failures"
                )
            rand = random.uniform(0, 1)
            rand2 = 0.0572 + random.uniform(0, 0.1) + random.uniform(0, 0.85)
            _exp_failures = min(self.cons_failures, self._pause_failure_cap) if self._pause_failure_cap > 0 else self.cons_failures
            pause = np.exp(_exp_failures ** 1.25 * (1 + rand)) + rand2
            self._pause_until = time.time() + pause
            return pause, True


class _WorkerDelay:
    """Per-worker success-path delay, self-tuning toward fastest proven-safe pace."""

    def __init__(self, base_pause: float = 1.0):
        self.last_pause = 1.36
        self._recent: deque = deque(maxlen=3)
        self._base_pause = base_pause

    def current_timeout(self, min_timeout: float) -> float:
        if not self._recent:
            return 120.0
        return max(min_timeout, min(120.0, self.last_pause))

    def next_pause(self) -> float:
        rand = random.uniform(0, 1)
        rand2 = 0.0572 + random.uniform(0, 0.1) + random.uniform(0, 0.85)
        base = self.last_pause / (1 + rand)
        if self._recent:
            base = max(base, rand2 * min(self._recent))
        pause = max(base, 0.1 + rand2 / 10)
        self.last_pause = pause
        self._recent.append(pause)
        return pause * self._base_pause



# ---------------------------------------------------------------------------
# Ping log
# ---------------------------------------------------------------------------

class _PingLog:
    """Thread-safe buffer of per-request (duration, success) entries, flushed to CSV."""

    _HEADER = ["timestamp", "season", "season_type", "data_type", "duration_s", "success"]

    def __init__(self, path: Path, flush_every: int = 50):
        self._lock = threading.Lock()
        self._path = path
        self._flush_every = flush_every
        self._buffer: list = []
        self._header_written = path.exists()

    def record(self, season: str, season_type: str, data_type: str, duration_s: float, success: bool) -> None:
        from datetime import datetime
        entry = [datetime.now().isoformat(), season, season_type, data_type, f"{duration_s:.3f}", int(success)]
        with self._lock:
            self._buffer.append(entry)
            if len(self._buffer) >= self._flush_every:
                self._flush_locked()

    def flush(self) -> None:
        with self._lock:
            self._flush_locked()

    def _flush_locked(self) -> None:
        if not self._buffer:
            return
        import csv
        write_header = not self._header_written
        with open(self._path, "a", newline="") as f:
            writer = csv.writer(f)
            if write_header:
                writer.writerow(self._HEADER)
                self._header_written = True
            writer.writerows(self._buffer)
        self._buffer.clear()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _valid_file(path: Path, min_bytes: int = 1536) -> bool:
    """True if the file exists and is at least min_bytes (not an empty/error save)."""
    return path.exists() and path.stat().st_size >= min_bytes


def _fetch_with_retry(fetch_fn, label: str, max_retries: int = 2) -> Optional[pd.DataFrame]:
    """Retry fetch_fn() until it returns a non-empty DataFrame.
    Both None (API error) and empty DataFrame are treated as failures.
    Returns the DataFrame on success, None after all retries are exhausted."""
    for attempt in range(max_retries):
        try:
            result = fetch_fn()
        except Exception as e:
            result = None
            reason = f"exception: {e}"
        else:
            if result is not None and len(result) > 0:
                return result
            reason = "empty response" if result is not None else "error"
        if attempt < max_retries - 1:
            delay = 5 * (2 ** attempt) + random.uniform(0, 3)
            print(f"  {label}: {reason}, retrying in {delay:.1f}s ({attempt + 1}/{max_retries})")
            time.sleep(delay)
        else:
            print(f"  {label}: failed after {max_retries} attempts ({reason})")
    return None


def _log_missing(log_path: Path, season: str, season_type: str, data_type: str) -> None:
    """Append an unexpected missing-data entry to the review log."""
    import csv
    from datetime import datetime
    write_header = not log_path.exists()
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(["timestamp", "season", "season_type", "data_type"])
        writer.writerow([datetime.now().isoformat(), season, season_type, data_type])


# ---------------------------------------------------------------------------
# Season-level fetch functions
# ---------------------------------------------------------------------------

def fetch_league_game_log(season: str, season_type: str, player_or_team: str) -> Optional[pd.DataFrame]:
    """Fetch NBA league game log data from the API."""
    api_season_type = VALID_SEASON_TYPES.get(season_type, season_type)
    print(f"Fetching {player_or_team} game logs for {season} ({season_type})...")

    try:
        log = leaguegamelog.LeagueGameLog(
            season=season,
            season_type_all_star=api_season_type,
            player_or_team_abbreviation=player_or_team,
            timeout=60,
            headers=_NBA_HEADERS,
        )
        df = log.get_data_frames()[0]
        print(f"  Retrieved {len(df):,} records")
        return df
    except Exception as error:
        print(f"  Error fetching {season_type} for {season}: {error}")
        return None


def fetch_player_bio_data(season: str, season_type: str) -> Optional[pd.DataFrame]:
    """Fetch NBA player bio stats data from the API."""
    api_season_type = VALID_SEASON_TYPES.get(season_type, season_type)
    print(f"Fetching player bios for {season} ({season_type})...")

    try:
        log = LeagueDashPlayerBioStats(
            season=season,
            season_type_all_star=api_season_type,
            per_mode_simple="Totals",
            timeout=60,
            headers=_NBA_HEADERS,
        )
        df = log.get_data_frames()[0]
        print(f"  Retrieved {len(df):,} records")
        return df
    except Exception as error:
        print(f"  Error fetching player bios for {season} ({season_type}): {error}")
        return None


def fetch_roster_data(season: str, output_dir: Optional[Path] = None, base_pause: float = 6.0,
                      shared: Optional[_SharedRateState] = None,
                      max_retry_passes: int = 2) -> Optional[pd.DataFrame]:
    """Fetch roster data with position for every team in the season via CommonTeamRoster.

    Team IDs are sourced from already-saved team game files in output_dir.
    Each team's result is cached to roster_cache/{season}/{team_id}.csv so restarts
    skip already-fetched teams regardless of overwrite. Failed teams are retried
    up to max_retry_passes additional times with a longer initial wait.
    Falls back to PlayerIndex if no team files are available (no position data).
    """
    print(f"Fetching rosters for {season}...")

    # Collect team IDs from any saved team game files for this season
    team_ids = []
    if output_dir is not None:
        import glob
        team_files = glob.glob(str(output_dir / f"{season}_*_teams.*"))
        for f in team_files:
            try:
                df_t = pd.read_csv(f) if f.endswith(".csv") else pd.read_parquet(f)
                if "TEAM_ID" in df_t.columns:
                    team_ids.extend(df_t["TEAM_ID"].dropna().astype(int).unique().tolist())
            except Exception:
                pass
        team_ids = sorted(set(team_ids))

    if team_ids:
        cache_dir = (output_dir / "roster_cache" / season) if output_dir is not None else None
        print(f"  Fetching CommonTeamRoster for {len(team_ids)} teams...")

        def _fetch_team_pass(ids_to_fetch: list, pass_label: str, pre_wait: float = 0.0) -> tuple[list, list, bool]:
            """Fetch one pass over ids_to_fetch. Returns (frames, failed, aborted)."""
            frames_out: list[pd.DataFrame] = []
            failed_out: list[int] = []
            aborted_out = False
            if pre_wait > 0:
                print(f"  {pass_label}: waiting {pre_wait:.0f}s before retry pass...")
                time.sleep(pre_wait)
            for i, team_id in enumerate(ids_to_fetch):
                # Per-team cache: skip if already fetched
                if cache_dir is not None:
                    cache_file = cache_dir / f"{team_id}.csv"
                    if cache_file.exists():
                        try:
                            df_cached = pd.read_csv(cache_file)
                            if len(df_cached) > 0:
                                frames_out.append(df_cached)
                                print(f"  {pass_label} team {team_id} ({i+1}/{len(ids_to_fetch)}): cached ({len(df_cached)} players)")
                                continue
                        except Exception:
                            pass  # corrupt cache — re-fetch

                if shared is not None:
                    try:
                        shared.check_pause()
                    except _AbortError as e:
                        print(f"  Roster fetch aborted: {e}")
                        aborted_out = True
                        failed_out.extend(ids_to_fetch[i:])
                        break
                try:
                    print(f"  {pass_label} team {team_id} ({i+1}/{len(ids_to_fetch)}): fetching...")
                    df_r = CommonTeamRoster(team_id=team_id, season=season, timeout=60, headers=_NBA_HEADERS).get_data_frames()[0]
                    if df_r is not None and len(df_r) > 0:
                        if cache_dir is not None:
                            cache_dir.mkdir(parents=True, exist_ok=True)
                            df_r.to_csv(cache_dir / f"{team_id}.csv", index=False)
                        frames_out.append(df_r)
                        print(f"  {pass_label} team {team_id} ({i+1}/{len(ids_to_fetch)}): ok ({len(df_r)} players)")
                        if shared is not None:
                            shared.report_success(pause=base_pause)
                    else:
                        print(f"  {pass_label} team {team_id} ({i+1}/{len(ids_to_fetch)}): empty response")
                        failed_out.append(team_id)
                        if shared is not None:
                            try:
                                pause, is_new = shared.report_failure()
                                if is_new and pause > 0:
                                    print(f"    Backing off {pause:.1f}s ({shared.cons_failures} consecutive)")
                            except _AbortError as e:
                                print(f"  Roster fetch aborted: {e}")
                                aborted_out = True
                                failed_out.extend(ids_to_fetch[i+1:])
                                break
                except _AbortError as e:
                    print(f"  Roster fetch aborted: {e}")
                    aborted_out = True
                    failed_out.extend(ids_to_fetch[i:])
                    break
                except Exception as exc:
                    print(f"  {pass_label} team {team_id} ({i+1}/{len(ids_to_fetch)}): exception: {exc}")
                    failed_out.append(team_id)
                    if shared is not None:
                        try:
                            pause, is_new = shared.report_failure()
                            if is_new and pause > 0:
                                print(f"    Backing off {pause:.1f}s ({shared.cons_failures} consecutive)")
                        except _AbortError as e:
                            print(f"  Roster fetch aborted: {e}")
                            aborted_out = True
                            failed_out.extend(ids_to_fetch[i+1:])
                            break
                if not aborted_out and i < len(ids_to_fetch) - 1:
                    if shared is not None:
                        shared.sleep(base_pause)
                    else:
                        time.sleep(base_pause)
            return frames_out, failed_out, aborted_out

        all_frames, failed, aborted = _fetch_team_pass(team_ids, "roster")

        for retry_num in range(1, max_retry_passes + 1):
            if not failed or aborted:
                break
            print(f"  Retrying {len(failed)} failed team(s) (pass {retry_num}/{max_retry_passes})...")
            retry_frames, failed, aborted = _fetch_team_pass(failed, f"retry{retry_num}", pre_wait=base_pause * 3)
            all_frames.extend(retry_frames)

        if failed:
            print(f"  Warning: {len(failed)} team(s) failed after all retry passes: {failed}")

        if all_frames:
            df = pd.concat(all_frames, ignore_index=True)
            print(f"  Retrieved {len(df):,} roster records ({df['PLAYER_ID'].nunique()} unique players)")
            return df
        if aborted:
            return None

    # Fallback: PlayerIndex (incomplete for historical seasons — no POSITION)
    print(f"  No team files found, falling back to PlayerIndex (may be incomplete for historical seasons)")
    try:
        result = PlayerIndex(season=season, timeout=60, headers=_NBA_HEADERS)
        df = result.get_data_frames()[0]
        df = df.rename(columns={"PERSON_ID": "PLAYER_ID"})
        print(f"  Retrieved {len(df):,} roster records")
        return df
    except Exception as error:
        print(f"  Error fetching rosters for {season}: {error}")
        return None


def fetch_player_season_stats(season: str, season_type: str) -> Optional[pd.DataFrame]:
    """Fetch NBA player season stats data from the API."""
    api_season_type = VALID_SEASON_TYPES.get(season_type, season_type)
    print(f"Fetching player season stats for {season} ({season_type})...")

    # LeagueDashPlayerStats only has data from 1996-97 onward (PBP era).
    # LeagueLeaders covers earlier seasons.
    use_leaders = int(season[:4]) < 1996

    try:
        if use_leaders:
            stats = LeagueLeaders(
                season=season,
                season_type_all_star=api_season_type,
                per_mode48="Totals",
                stat_category_abbreviation="PTS",
                timeout=60,
                headers=_NBA_HEADERS,
            )
        else:
            stats = LeagueDashPlayerStats(
                season=season,
                season_type_all_star=api_season_type,
                per_mode_detailed="Totals",
                timeout=60,
                headers=_NBA_HEADERS,
            )
        df = stats.get_data_frames()[0]
        if use_leaders:
            df = df.rename(columns={"PLAYER": "PLAYER_NAME"})
        print(f"  Retrieved {len(df):,} player season records")
        return df
    except Exception as error:
        print(f"  Error fetching player season stats for {season} ({season_type}): {error}")
        return None


def fetch_team_season_stats(season: str, season_type: str) -> Optional[pd.DataFrame]:
    """Fetch NBA team season stats data from the API."""
    api_season_type = VALID_SEASON_TYPES.get(season_type, season_type)
    print(f"Fetching team season stats for {season} ({season_type})...")

    try:
        stats = LeagueDashTeamStats(
            season=season,
            season_type_all_star=api_season_type,
            per_mode_detailed="Totals",
            timeout=60,
            headers=_NBA_HEADERS,
        )
        df = stats.get_data_frames()[0]
        print(f"  Retrieved {len(df):,} team season records")
        return df
    except Exception as error:
        print(f"  Error fetching team season stats for {season} ({season_type}): {error}")
        return None


# ---------------------------------------------------------------------------
# Game-level fetch functions
# ---------------------------------------------------------------------------

def get_game_ids_for_season(data_dir: Path, season: str, season_type: str, output_format: str) -> list[str]:
    """Read game IDs from an already-collected player game log file."""
    filepath = data_dir / f"{season}_{season_type}_players.{output_format}"
    if not _valid_file(filepath):
        return []
    if output_format == "csv":
        df = pd.read_csv(filepath, usecols=["GAME_ID"])
    else:
        df = pd.read_parquet(filepath, columns=["GAME_ID"])
    return sorted(df["GAME_ID"].astype(str).str.zfill(10).unique().tolist())


def fetch_boxscore_quarters(game_id: str, timeout: int = 15) -> Optional[pd.DataFrame]:
    """Fetch per-quarter player stats for a game, including OT periods.

    range_type='1' activates period filtering; without it the API ignores
    start_period/end_period and returns full-game totals for every period.
    A non-existent period (e.g. OT on a regulation game) raises an error,
    which is the natural loop terminator.
    """
    periods = []
    for period in range(1, 15):
        try:
            result = BoxScoreTraditionalV3(
                game_id=game_id,
                range_type="1",
                start_period=str(period),
                end_period=str(period),
                timeout=timeout,
                headers=_NBA_HEADERS,
            )
            df = result.get_data_frames()[0]
            if df.empty:
                break
            df = df.copy()
            df["period"] = period
            periods.append(df)
        except Exception:
            if not periods:
                raise  # Period 1 failed — propagate so worker triggers backoff
            break      # Period N+1 error — natural end, return what we have
    if not periods:
        raise RuntimeError(f"No period data returned for game {game_id}")
    return pd.concat(periods, ignore_index=True)


def fetch_game_level_data(game_id: str, data_type: str, timeout: int = 15) -> Optional[pd.DataFrame]:
    """Fetch a single game's data for the given data type."""
    if data_type == "boxscore_quarters":
        return fetch_boxscore_quarters(game_id, timeout=timeout)

    endpoint_class, _ = GAME_LEVEL_DATA_TYPES[data_type]
    try:
        result = endpoint_class(game_id=game_id, timeout=timeout, headers=_NBA_HEADERS)
        if data_type == "game_rotation":
            tables = [df for df in result.get_data_frames() if not df.empty]
            return pd.concat(tables, ignore_index=True) if tables else None
        if data_type == "boxscore_hustle":
            df = result.get_data_frames()[1]  # [0] is status row, [1] is player stats
            return df if not df.empty else None
        df = result.get_data_frames()[0]
        return df if not df.empty else None
    except (KeyError, IndexError):
        return None


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------

def save_data(df: pd.DataFrame, output_dir: Path, filename: str, output_format: str) -> None:
    """Persist a DataFrame to disk in CSV or Parquet format."""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{filename}.{output_format}"

    if output_format == "csv":
        df.to_csv(filepath, index=False)
    elif output_format == "parquet":
        df.to_parquet(filepath, index=False)
    else:
        raise ValueError(f"Unsupported output format: {output_format}")

    print(f"  Saved to {filepath}")


# ---------------------------------------------------------------------------
# Pipeline stages
# ---------------------------------------------------------------------------

def get_enabled_stages(job: Dict[str, Any]) -> list[str]:
    """Determine which pipeline stages are enabled based on job config."""
    enabled = [s for s in get_requested_stages(job) if s in ALL_PIPELINE_STAGES]
    unknown = [s for s in get_requested_stages(job) if s not in ALL_PIPELINE_STAGES]
    for s in unknown:
        print(f"Ignoring unknown stage: {s}")
    if not enabled:
        raise ValueError("No pipeline stages enabled. Check 'stages' in job_request.json.")
    return enabled


def _run_season_game_level(
    season: str,
    season_type: str,
    data_type: str,
    output_dir: Path,
    output_format: str,
    overwrite: bool,
    shared: _SharedRateState,
    ping_log: _PingLog,
    base_pause: float = 1.0,
    min_timeout: float = 3.0,
    slow_fetch_threshold: float = 5.0,
) -> None:
    """Worker: fetch one data_type for all games in one (season, season_type) batch."""
    local = _WorkerDelay(base_pause=base_pause)

    game_ids = get_game_ids_for_season(output_dir, season, season_type, output_format)
    if not game_ids:
        return

    random.shuffle(game_ids)
    print(f"{season} {season_type} [{data_type}]: {len(game_ids)} games")

    game_dir = output_dir / "game_level" / season / season_type / data_type
    for game_id in game_ids:
        filepath = game_dir / f"{game_id}.{output_format}"
        if _valid_file(filepath) and not overwrite:
            continue

        if data_type == "boxscore_quarters":
            # Each period is one request — full rate-limit cycle per period, save once per game.
            periods: list[pd.DataFrame] = []
            aborted = False
            for period in range(1, 15):
                t0 = 0.0
                try:
                    t_pre = time.time()
                    shared.check_pause()
                    pre_wait = time.time() - t_pre
                    t0 = time.time()
                    result = BoxScoreTraditionalV3(
                        game_id=game_id,
                        range_type="1",
                        start_period=str(period),
                        end_period=str(period),
                        timeout=local.current_timeout(min_timeout),
                        headers=_NBA_HEADERS,
                    )
                    df = result.get_data_frames()[0]
                    duration = time.time() - t0
                    if df.empty:
                        break
                    df = df.copy()
                    df["period"] = period
                    periods.append(df)
                    ping_log.record(season, season_type, data_type, duration, True)
                    pause = local.next_pause()
                    is_slow = duration > slow_fetch_threshold
                    if is_slow:
                        shared.report_slow_fetch()
                    backoff_remaining = max(0.0, shared._pause_until - time.time())
                    effective_wait = max(pause, backoff_remaining) + pre_wait
                    shared.report_success(effective_wait, reset_failures=not is_slow)
                    slow_tag = " [slow]" if is_slow else ""
                    vpn_tag = f" | {shared.vpn_status}" if shared.vpn_status else ""
                    print(f"  {game_id} p{period} fetch={duration:.2f}s wait={effective_wait:.2f}s cons={shared.cons_failures:.1f}{slow_tag} | ok={shared._total_successes} fail={shared._total_failures} avg_pause={shared.avg_pause:.2f}s{vpn_tag}")
                    shared.sleep(pause)
                except _AbortError as fatal:
                    print(f"    {fatal} — aborting {season} {season_type} [{data_type}]")
                    aborted = True
                    break
                except Exception as exc:
                    if not periods:
                        # Period 1 failure — real failure, trigger backoff
                        ping_log.record(season, season_type, data_type, time.time() - t0, False)
                        err_label = "Timeout" if isinstance(exc, requests.exceptions.Timeout) else "Error"
                        print(f"    {err_label} {data_type} {game_id} p{period}: {exc}")
                        try:
                            pause, is_new = shared.report_failure()
                            if is_new and pause > 0:
                                print(f"    Backing off {pause:.1f}s ({shared.cons_failures} consecutive)")
                        except _AbortError as fatal:
                            print(f"    {fatal} — aborting {season} {season_type} [{data_type}]")
                            aborted = True
                    break  # period N+1 exception = natural end of game
            if aborted:
                return
            if periods:
                combined = pd.concat(periods, ignore_index=True)
                game_dir.mkdir(parents=True, exist_ok=True)
                if output_format == "csv":
                    combined.to_csv(filepath, index=False)
                else:
                    combined.to_parquet(filepath, index=False)
        else:
            t0 = 0.0
            try:
                t_pre = time.time()
                shared.check_pause()
                pre_wait = time.time() - t_pre
                t0 = time.time()
                df = fetch_game_level_data(game_id, data_type, timeout=local.current_timeout(min_timeout))
                duration = time.time() - t0
                if df is not None and len(df) > 0:
                    game_dir.mkdir(parents=True, exist_ok=True)
                    if output_format == "csv":
                        df.to_csv(filepath, index=False)
                    else:
                        df.to_parquet(filepath, index=False)
                ping_log.record(season, season_type, data_type, duration, True)
                pause = local.next_pause()
                is_slow = duration > slow_fetch_threshold
                if is_slow:
                    shared.report_slow_fetch()
                backoff_remaining = max(0.0, shared._pause_until - time.time())
                effective_wait = max(pause, backoff_remaining) + pre_wait
                shared.report_success(effective_wait, reset_failures=not is_slow)
                slow_tag = " [slow]" if is_slow else ""
                vpn_tag = f" | {shared.vpn_status}" if shared.vpn_status else ""
                print(f"  {game_id} fetch={duration:.2f}s wait={effective_wait:.2f}s cons={shared.cons_failures:.1f}{slow_tag} | ok={shared._total_successes} fail={shared._total_failures} avg_pause={shared.avg_pause:.2f}s{vpn_tag}")
                shared.sleep(pause)
            except _AbortError as fatal:
                print(f"    {fatal} — aborting {season} {season_type} [{data_type}]")
                return
            except Exception as exc:
                ping_log.record(season, season_type, data_type, time.time() - t0, False)
                label = "Timeout" if isinstance(exc, requests.exceptions.Timeout) else "Error"
                print(f"    {label} {data_type} {game_id}: {exc}")
                try:
                    pause, is_new = shared.report_failure()
                    if is_new and pause > 0:
                        print(f"    Backing off {pause:.1f}s ({shared.cons_failures} consecutive)")
                except _AbortError as fatal:
                    print(f"    {fatal} — aborting {season} {season_type} [{data_type}]")
                    return


def run_import_stage(job: Dict[str, Any], overwrite: bool = False) -> None:
    """Run season-level and game-level data collection in one pass.

    Season-level types (players, teams, rosters, player_season_stats,
    team_season_stats) are fetched per-season / per-season-type.
    Game-level types (boxscore_matchups, game_rotation, playbyplay) are
    fetched per-game-id. Existing files are skipped unless overwrite=True.
    """
    output_dir = get_output_directory(job)
    output_format = get_output_format(job)
    seasons = build_season_plan(job)
    season_types = list(job["season_types"])
    data_types = list(job["data_types"])

    game_data_types = [dt for dt in data_types if dt in GAME_LEVEL_DATA_TYPES]
    season_data_types = [dt for dt in data_types if dt not in GAME_LEVEL_DATA_TYPES]
    base_pause = float(job.get("base_pause", 6.0))

    print(f"Running import stage for {len(seasons)} season(s): {seasons[0]}–{seasons[-1]}")
    print(f"Season-level types: {season_data_types}")
    print(f"Game-level types:   {game_data_types}")
    print(f"Output format: {output_format}")
    print(f"Overwrite: {overwrite}\n")

    missing_log = output_dir.parent / "import_missing.csv"
    max_failures = int(job.get("max_failures", 5))
    # cumulative_abort=False: roster fetching is slow and throttle-prone; rely on
    # consecutive-failure limit (max_failures) rather than total ratio abort.
    season_shared = _SharedRateState(max_failures=max_failures, base_pause=base_pause, cumulative_abort=False)

    for season in seasons:
        season_year = int(season[:4])

        # --- Season-level ---
        if "rosters" in season_data_types:
            filepath = output_dir / f"{season}_rosters.{output_format}"
            if not _valid_file(filepath) or overwrite:
                df = fetch_roster_data(season, output_dir, base_pause, shared=season_shared)
                if df is not None:
                    save_data(df, output_dir, f"{season}_rosters", output_format)
                else:
                    _log_missing(missing_log, season, "all", "rosters")
            else:
                print(f"  Skipping {filepath.name} (already exists)")

        for season_type in season_types:
            min_year = SEASON_TYPE_MIN_YEAR.get(season_type)
            if min_year is not None and season_year < min_year:
                continue

            for data_type in season_data_types:
                if data_type == "rosters":
                    continue

                min_data_year = SEASON_DATA_TYPE_MIN_YEAR.get(data_type)
                if min_data_year is not None and season_year < min_data_year:
                    continue

                filepath = output_dir / f"{season}_{season_type}_{data_type}.{output_format}"
                if _valid_file(filepath) and not overwrite:
                    print(f"  Skipping {filepath.name} (already exists)")
                    continue

                label = f"{season} {season_type} {data_type}"
                if data_type in ["players", "teams"]:
                    pt = PLAYER_OR_TEAM_MAP[data_type]
                    df = _fetch_with_retry(lambda pt=pt: fetch_league_game_log(season, season_type, pt), label)
                elif data_type == "player_bios":
                    df = _fetch_with_retry(lambda: fetch_player_bio_data(season, season_type), label)
                elif data_type == "player_season_stats":
                    df = _fetch_with_retry(lambda: fetch_player_season_stats(season, season_type), label)
                elif data_type == "team_season_stats":
                    df = _fetch_with_retry(lambda: fetch_team_season_stats(season, season_type), label)
                else:
                    print(f"Unknown data type: {data_type}")
                    continue

                if df is not None:
                    save_data(df, output_dir, f"{season}_{season_type}_{data_type}", output_format)
                else:
                    _log_missing(missing_log, season, season_type, data_type)

    # --- Game-level (parallel by season) ---
    if not game_data_types:
        return

    season_tasks = []
    for season in seasons:
        season_year = int(season[:4])
        for data_type in game_data_types:
            dt_min_year = GAME_LEVEL_DATA_TYPES[data_type][1]
            if dt_min_year is not None and season_year < dt_min_year:
                continue
            excluded_types = GAME_LEVEL_EXCLUDED_SEASON_TYPES.get(data_type, set())
            for season_type in season_types:
                if season_type in excluded_types:
                    continue
                st_min_year = SEASON_TYPE_MIN_YEAR.get(season_type)
                if st_min_year is not None and season_year < st_min_year:
                    continue
                season_tasks.append((season, season_type, data_type))

    if not season_tasks:
        return

    max_workers = int(job.get("max_workers", 4))
    max_failures = int(job.get("max_failures", 5))
    min_timeout = float(job.get("min_timeout", 3.0))
    slow_fetch_threshold = float(job.get("slow_fetch_threshold", 5.0))
    vpn_switch_threshold = int(job.get("vpn_switch_threshold", 3))
    max_vpn_switches = int(job.get("max_vpn_switches", 5))
    vpn_cooldown = int(job.get("vpn_cooldown", 0))
    pause_failure_cap = float(job.get("pause_failure_cap", 0.0))
    use_vpn = bool(job.get("use_vpn", False))
    vpn_switcher = _VpnSwitcher(max_switches=max_vpn_switches) if use_vpn else None
    shared = _SharedRateState(
        max_failures=max_failures,
        vpn_switch_threshold=vpn_switch_threshold,
        vpn_switcher=vpn_switcher,
        base_pause=base_pause,
        vpn_cooldown=vpn_cooldown,
        pause_failure_cap=pause_failure_cap,
    )
    ping_log = _PingLog(output_dir.parent / "ping_log.csv")
    print(f"\nGame-level import: {len(season_tasks)} batches across {max_workers} workers\n")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(
                _run_season_game_level,
                season, season_type, data_type,
                output_dir, output_format, overwrite, shared, ping_log, base_pause, min_timeout, slow_fetch_threshold,
            ): (season, season_type, data_type)
            for season, season_type, data_type in season_tasks
        }
        for future in as_completed(futures):
            s, st, dt = futures[future]
            try:
                future.result()
            except Exception as exc:
                print(f"  Worker failed for {s} {st} [{dt}]: {exc}")
            if shared._aborted:
                for f in futures:
                    f.cancel()
                break

    ping_log.flush()
    print(f"Ping log saved to {ping_log._path}")
    if shared._aborted:
        raise RuntimeError("Import stage aborted due to too many failures — pipeline stopped")


def _open_rosters_in_excel(job: Dict[str, Any]) -> None:
    """Aggregate all *_rosters.csv files and open the combined file in Excel."""
    import glob, os
    output_dir = get_output_directory(job)
    output_format = get_output_format(job)
    roster_files = sorted(glob.glob(str(output_dir / f"*_rosters.{output_format}")))
    if not roster_files:
        print("  open_in_excel: no roster files found to aggregate")
        return
    frames = []
    for f in roster_files:
        season = Path(f).stem.replace("_rosters", "")
        try:
            df = pd.read_csv(f) if f.endswith(".csv") else pd.read_parquet(f)
            df.insert(0, "season", season)
            frames.append(df)
        except Exception as e:
            print(f"  open_in_excel: skipping {Path(f).name}: {e}")
    if not frames:
        return
    combined = pd.concat(frames, ignore_index=True)
    out_path = output_dir / "rosters_combined.csv"
    combined.to_csv(out_path, index=False)
    print(f"  open_in_excel: {len(combined):,} rows across {len(frames)} seasons → {out_path}")
    os.startfile(str(out_path))


def _iter_seasons(start: str, end: str) -> list[str]:
    """Return all YYYY-YY seasons from start to end inclusive."""
    def _yr(s: str) -> int:
        return int(s.split("-")[0])
    return [f"{y}-{str(y + 1)[-2:]}" for y in range(_yr(start), _yr(end) + 1)]


def run_job(job: Dict[str, Any]) -> None:
    """Execute the enabled pipeline stages."""
    enabled_stages = get_enabled_stages(job)
    overwrite = bool(job.get("overwrite", False))
    print(f"Enabled pipeline stages: {enabled_stages}\n")

    if "import" in enabled_stages:
        run_import_stage(job, overwrite=overwrite)

    if "patch" in enabled_stages:
        from patch import run_patch_stage
        run_patch_stage(job, overwrite=overwrite)

    if "import_validate" in enabled_stages:
        from validate import run_validation
        run_validation(job)

    if "clean" in enabled_stages:
        run_clean_stage(job)

    if "impute" in enabled_stages:
        from impute import run_impute_stage
        run_impute_stage(job)

    season_run_start = job.get("season_run_start")
    season_run_end   = job.get("season_run_end")
    run_features = "features" in enabled_stages
    run_gpm      = "gpm" in enabled_stages

    if season_run_start and season_run_end and (run_features or run_gpm):
        from features import run_features_stage
        from gpm import run_gpm_stage
        seasons = _iter_seasons(season_run_start, season_run_end)
        base_run_name = job.get("run_name", "run") or "run"
        print(f"\nSeason iteration: {len(seasons)} run(s) ({season_run_start} → {season_run_end})")
        for season in seasons:
            print(f"\n{'='*60}\nSeason run: {season}\n{'='*60}")
            iter_job = {**job, "training_season_end": None, "season_weight_target": season, "run_name": f"{base_run_name}_{season}"}
            if run_features:
                run_features_stage(iter_job)
            if run_gpm:
                run_gpm_stage(iter_job)

        if run_gpm:
            import pandas as pd
            results_dir = Path(__file__).resolve().parent.parent / "results"
            output_dir = get_output_directory(job)

            # --- stack per-season results ---
            stacked = []
            for season in seasons:
                p = results_dir / f"gpm_results_{base_run_name}_{season}.csv"
                if p.exists():
                    stacked.append(pd.read_csv(p))
            if not stacked:
                print("  No per-season result files found to stack.")
            else:
                combined = pd.concat(stacked, ignore_index=True)
                stacked_path = results_dir / f"gpm_results_{base_run_name}_stacked.csv"
                combined.to_csv(stacked_path, index=False)
                print(f"\nStacked results ({len(combined):,} rows × {len(seasons)} seasons) → {stacked_path}")

                # --- compute per-player per-season minutes from player data ---
                from config import load_dataframe
                player_df = None
                for stem in ("imputed_player_data", "cleaned_player_data"):
                    player_df = load_dataframe(output_dir / stem, columns=["PLAYER_ID", "season", "MIN", "MIN_filled"])
                    if player_df is not None:
                        break

                if player_df is None:
                    print("  Cannot compute minute weights — no player data found. Skipping weighted average.")
                else:
                    from features import _parse_min
                    min_col = "MIN_filled" if "MIN_filled" in player_df.columns else "MIN"
                    player_df["_min_float"] = player_df[min_col].apply(_parse_min)
                    season_min = (
                        player_df[player_df["season"].isin(seasons)]
                        .groupby(["PLAYER_ID", "season"])["_min_float"]
                        .sum()
                        .reset_index()
                        .rename(columns={"PLAYER_ID": "player_id", "_min_float": "season_min"})
                    )
                    season_min["player_id"] = season_min["player_id"].astype(str)
                    combined["player_id"] = combined["player_id"].astype(str)

                    combined = combined.merge(season_min, on=["player_id", "season"], how="left")
                    combined["season_min"] = combined["season_min"].fillna(0)

                    # Weighted average of rating columns by season_min
                    rating_cols = [c for c in ["combined_rating", "offensive_rating", "defensive_rating",
                                               "combined_se", "offensive_se", "defensive_se"]
                                   if c in combined.columns]

                    def _wavg(g):
                        w = g["season_min"]
                        total = w.sum()
                        row = {"player_id": g["player_id"].iloc[0], "total_min": total, "seasons": len(g)}
                        if "player_name" in g.columns:
                            row["player_name"] = g["player_name"].iloc[0]
                        for col in rating_cols:
                            row[col] = (g[col] * w).sum() / total if total > 0 else float("nan")
                        return pd.Series(row)

                    name_col = ["player_name"] if "player_name" in combined.columns else []
                    final = (
                        combined.groupby("player_id", group_keys=False)
                        .apply(_wavg)
                        .reset_index(drop=True)
                        .sort_values("combined_rating", ascending=False)
                    )
                    # Put name first
                    id_cols = name_col + ["player_id", "seasons", "total_min"]
                    other = [c for c in final.columns if c not in id_cols]
                    final = final[id_cols + other]

                    final_path = results_dir / f"gpm_results_{base_run_name}.csv"
                    final.to_csv(final_path, index=False)
                    print(f"Weighted-average results ({len(final):,} players) → {final_path}")
    else:
        if run_features:
            from features import run_features_stage
            run_features_stage(job)
        if run_gpm:
            from gpm import run_gpm_stage
            run_gpm_stage(job)

    print("\nPipeline completed successfully.")

    if job.get("open_in_excel") and "rosters" in list(job.get("data_types", [])):
        _open_rosters_in_excel(job)


def main(job: Dict[str, Any] | None = None) -> None:
    """Main entry point for the data pipeline."""
    if job is None:
        job = load_job_request()
    run_job(job)
