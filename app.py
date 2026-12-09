
import math
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Football Prediction Bot 5.0",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Prediction Bot 5.0")
st.caption(
    "Verified upcoming fixtures • Elo + recent form • "
    "Goal markets • Chronological testing"
)

BASE = "https://api.football-data.org/v4"

try:
    TOKEN = st.secrets["FOOTBALL_DATA_API_KEY"]
except KeyError:
    st.error("Add FOOTBALL_DATA_API_KEY in Streamlit app Secrets.")
    st.stop()


@st.cache_data(ttl=1800, show_spinner=False)
def api(path, params=None):
    response = requests.get(
        BASE + path,
        headers={"X-Auth-Token": TOKEN},
        params=params,
        timeout=30
    )
    response.raise_for_status()
    return response.json()


def valid(m):
    score = (m.get("score") or {}).get("fullTime") or {}
    return (
        m.get("status") == "FINISHED"
        and m.get("homeTeam", {}).get("id") is not None
        and m.get("awayTeam", {}).get("id") is not None
        and score.get("home") is not None
        and score.get("away") is not None
    )


def outcome(m):
    s = m["score"]["fullTime"]
    if s["home"] > s["away"]:
        return "Home"
    if s["home"] < s["away"]:
        return "Away"
    return "Draw"


def weighted(values, default, prior=5):
    if not values:
        return default

    weights = [
        0.88 ** (len(values) - i - 1)
        for i in range(len(values))
    ]

    return (
        sum(x * w for x, w in zip(values, weights))
        + prior * default
    ) / (sum(weights) + prior)


def elo(history):
    ratings = {}

    for m in history:
        h = m["homeTeam"]["id"]
        a = m["awayTeam"]["id"]

        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)

        expected = 1 / (
            1 + 10 ** (-(rh + 60 - ra) / 400)
        )

        actual = (
            1.0 if outcome(m) == "Home"
            else 0.5 if outcome(m) == "Draw"
            else 0.0
        )

        delta = 20 * (actual - expected)

        ratings[h] = rh + delta
        ratings[a] = ra - delta

    return ratings


def estimate(history, home_id, away_id):
    history = sorted(
        [m for m in history if valid(m)],
        key=lambda m: m["utcDate"]
    )

    if len(history) < 30:
        return None

    league_home = max(
        0.2,
        sum(
            m["score"]["fullTime"]["home"]
            for m in history
        ) / len(history)
    )

    league_away = max(
        0.2,
        sum(
            m["score"]["fullTime"]["away"]
            for m in history
        ) / len(history)
    )

    home_games = [
        m for m in history
        if m["homeTeam"]["id"] == home_id
    ][-12:]

    away_games = [
        m for m in history
        if m["awayTeam"]["id"] == away_id
    ][-12:]

    if min(len(home_games), len(away_games)) < 3:
        return None

    hf = weighted(
        [
            m["score"]["fullTime"]["home"]
            for m in home_games
        ],
        league_home
    )

    hc = weighted(
        [
            m["score"]["fullTime"]["away"]
            for m in home_games
        ],
        league_away
    )

    af = weighted(
        [
            m["score"]["fullTime"]["away"]
            for m in away_games
        ],
        league_away
    )

    ac = weighted(
        [
            m["score"]["fullTime"]["home"]
            for m in away_games
        ],
        league_home
    )

    ratings = elo(history)

    diff = (
        ratings.get(home_id, 1500)
        - ratings.get(away_id, 1500)
    )

    factor = math.exp(
        max(-0.5, min(0.5, diff / 1200))
    )

    hx = max(
        0.15,
        min(4.5, hf * ac / league_home * factor)
    )

    ax = max(
        0.15,
        min(4.5, af * hc / league_away / factor)
    )

    return hx, ax, len(home_games), len(away_games)


def probabilities(hx, ax):
    markets = {
        "Home": 0.0,
        "Draw": 0.0,
        "Away": 0.0,
        "Over 1.5": 0.0,
        "Over 2.5": 0.0,
        "Over 3.5": 0.0,
        "BTTS": 0.0
    }

    scores = []

    for h in range(18):
        ph = (
            math.exp(-hx)
            * hx ** h
            / math.factorial(h)
        )

        for a in range(18):
            pa = (
                math.exp(-ax)
                * ax ** a
                / math.factorial(a)
            )

            p = ph * pa
            scores.append((p, h, a))

            if h > a:
                markets["Home"] += p
            elif a > h:
                markets["Away"] += p
            else:
                markets["Draw"] += p

            for threshold in (1.5, 2.5, 3.5):
                if h + a > threshold:
                    markets[f"Over {threshold}"] += p

            if h and a:
                markets["BTTS"] += p

    total = sum(p for p, _, _ in scores)

    return (
        {
            k: v / total
            for k, v in markets.items()
        },
        [
            (p / total, h, a)
            for p, h, a in sorted(
                scores, reverse=True
            )[:3]
        ]
    )


def brier(p, actual):
    return sum(
        (p[k] - int(k == actual)) ** 2
        for k in ("Home", "Draw", "Away")
    )


def backtest(matches):
    ordered = sorted(
        [m for m in matches if valid(m)],
        key=lambda m: m["utcDate"]
    )

    if len(ordered) < 60:
        return pd.DataFrame()

    unique_dates = sorted({
        m["utcDate"][:10]
        for m in ordered
    })

    cutoff = unique_dates[
        int(len(unique_dates) * 0.75)
    ]

    rows = []

    for m in ordered:
        if m["utcDate"][:10] < cutoff:
            continue

        prior = [
            x for x in ordered
            if x["utcDate"] < m["utcDate"]
        ]

        est = estimate(
            prior,
            m["homeTeam"]["id"],
            m["awayTeam"]["id"]
        )

        if est is None:
            continue

        p, _ = probabilities(est[0], est[1])

        counts = {
            "Home": 1,
            "Draw": 1,
            "Away": 1
        }

        for old in prior:
            counts[outcome(old)] += 1

        baseline = {
            k: v / sum(counts.values())
            for k, v in counts.items()
        }

        actual = outcome(m)

        pick = max(
            ("Home", "Draw", "Away"),
            key=lambda k: p[k]
        )

        base_pick = max(
            ("Home", "Draw", "Away"),
            key=lambda k: baseline[k]
        )

        rows.append({
            "Date": m["utcDate"][:10],
            "Fixture": (
                f'{m["homeTeam"]["name"]} vs '
                f'{m["awayTeam"]["name"]}'
            ),
            "Actual": actual,
            "Model Pick": pick,
            "Baseline Pick": base_pick,
            "Model Correct": int(pick == actual),
            "Baseline Correct": int(
                base_pick == actual
            ),
            "Model Brier": brier(p, actual),
            "Baseline Brier": brier(
                baseline, actual
            )
        })

    return pd.DataFrame(rows)


try:
    competitions = api(
        "/competitions"
    ).get("competitions", [])

    options = {
        f'{c["name"]} ({c["code"]})': c["code"]
        for c in competitions
        if c.get("code")
    }

    if not options:
        st.warning(
            "No competitions accessible with this API key."
        )
        st.stop()

    labels = list(options)

    default = next(
        (
            i for i, name in enumerate(labels)
            if options[name] == "PL"
        ),
        0
    )

    selected = st.selectbox(
        "Select Football League",
        labels,
        index=default
    )

    code = options[selected]

    tab1, tab2 = st.tabs([
        "⚽ Daily Predictions",
        "📊 Accuracy Testing"
    ])

    with tab1:
        days = st.slider(
            "Upcoming days", 1, 30, 14
        )

        limit = st.slider(
            "Matches to analyze", 1, 10, 3
        )

        now = datetime.now(timezone.utc)

        fixtures = api(
            f"/competitions/{code}/matches",
            {
                "dateFrom": now.date().isoformat(),
                "dateTo": (
                    now.date() + timedelta(days=days)
                ).isoformat()
            }
        ).get("matches", [])

        upcoming = sorted(
            [
                m for m in fixtures
                if m.get("status") in (
                    "SCHEDULED", "TIMED"
                )
                and m.get(
                    "homeTeam", {}
                ).get("id") is not None
                and m.get(
                    "awayTeam", {}
                ).get("id") is not None
                and datetime.fromisoformat(
                    m["utcDate"].replace(
                        "Z", "+00:00"
                    )
                ) > now
            ],
            key=lambda m: m["utcDate"]
        )

        st.write(
            f"**{len(upcoming)} upcoming fixtures found**"
        )

        if not upcoming:
            st.info(
                "No verified upcoming fixtures "
                "in the selected date range."
            )

        if st.button(
            "Generate Predictions",
            type="primary",
            disabled=not upcoming
        ):
            history = [
                m for m in api(
                    f"/competitions/{code}/matches",
                    {"status": "FINISHED"}
                ).get("matches", [])
                if valid(m)
            ]

            for m in upcoming[:limit]:
                st.subheader(
                    f'{m["homeTeam"]["name"]} vs '
                    f'{m["awayTeam"]["name"]}'
                )

                kickoff = datetime.fromisoformat(
                    m["utcDate"].replace(
                        "Z", "+00:00"
                    )
                )

                st.caption(
                    f'Kickoff: '
                    f'{kickoff.strftime("%d %b %Y, %H:%M UTC")}'
                    f' • {m.get("competition", {}).get("name", selected)}'
                )

                prior = [
                    x for x in history
                    if x["utcDate"] < m["utcDate"]
                ]

                est = estimate(
                    prior,
                    m["homeTeam"]["id"],
                    m["awayTeam"]["id"]
                )

                if est is None:
                    st.warning(
                        "Insufficient historical data; "
                        "no prediction generated."
                    )
                    continue

                p, scores = probabilities(
                    est[0], est[1]
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Home Win",
                    f'{p["Home"]:.1%}'
                )

                c2.metric(
                    "Draw",
                    f'{p["Draw"]:.1%}'
                )

                c3.metric(
                    "Away Win",
                    f'{p["Away"]:.1%}'
                )

                pick = max(
                    ("Home", "Draw", "Away"),
                    key=lambda k: p[k]
                )

                st.write(
                    f'**Most likely 1X2 outcome:** '
                    f'{pick} ({p[pick]:.1%})'
                )

                if p[pick] < 0.5:
                    st.warning(
                        "Low separation between outcomes. "
                        "This is not a high-confidence pick."
                    )

                st.write("**Double Chance**")

                st.write(
                    f'1X: {p["Home"] + p["Draw"]:.1%}'
                    f' | X2: {p["Away"] + p["Draw"]:.1%}'
                    f' | 12: {p["Home"] + p["Away"]:.1%}'
                )

                st.write("**Goals Markets**")

                for threshold in (1.5, 2.5, 3.5):
                    over = p[f"Over {threshold}"]

                    st.write(
                        f'Over {threshold}: {over:.1%}'
                        f' | Under {threshold}: {1-over:.1%}'
                    )

                st.write(
                    f'BTTS Yes: {p["BTTS"]:.1%}'
                    f' | BTTS No: {1-p["BTTS"]:.1%}'
                )

                st.write(
                    "**Three most likely scores**"
                )

                for prob, h, a in scores:
                    st.write(
                        f'{h}-{a}: {prob:.1%}'
                    )

                st.caption(
                    f'Expected goals: '
                    f'{est[0]:.2f} – {est[1]:.2f}'
                    f' | Samples: {est[2]} home, '
                    f'{est[3]} away'
                )

                if min(est[2], est[3]) < 6:
                    st.warning(
                        "Limited team sample; "
                        "interpret probabilities cautiously."
                    )

                st.divider()

    with tab2:
        st.subheader(
            "Chronological Holdout Evaluation"
        )

        st.write(
            "Tests later 25% of match dates "
            "using only results available "
            "before each kickoff."
        )

        if st.button("Run Accuracy Test"):
            matches = api(
                f"/competitions/{code}/matches",
                {"status": "FINISHED"}
            ).get("matches", [])

            df = backtest(matches)

            if df.empty:
                st.warning(
                    "Insufficient historical data "
                    "for evaluation."
                )
            else:
                st.metric(
                    "Matches Tested",
                    len(df)
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Model Accuracy",
                    f'{df["Model Correct"].mean():.1%}'
                )

                c2.metric(
                    "Baseline Accuracy",
                    f'{df["Baseline Correct"].mean():.1%}'
                )

                c3, c4 = st.columns(2)

                c3.metric(
                    "Model Brier",
                    f'{df["Model Brier"].mean():.3f}'
                )

                c4.metric(
                    "Baseline Brier",
                    f'{df["Baseline Brier"].mean():.3f}'
                )

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.download_button(
                    "Download Test Results",
                    df.to_csv(index=False),
                    file_name="version50_results.csv",
                    mime="text/csv"
                )

                st.info(
                    "Exploratory test. Limited free-tier "
                    "history may restrict sample size. "
                    "No accuracy guarantee."
                )

except requests.HTTPError as e:
    status = (
        e.response.status_code
        if e.response is not None
        else "unknown"
    )

    st.error(
        f"Football API HTTP {status}. "
        "Check subscription coverage or rate limits."
    )

except requests.RequestException as e:
    st.error(f"Connection error: {e}")

st.caption(
    "Version 5.0 | Experimental model. "
    "Probabilities are estimates, not guarantees."
)
