
import math
from datetime import date, timedelta

import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="Football Prediction Bot 4.1",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Prediction Bot 4.1")
st.caption(
    "Team ratings • Recent form • "
    "Daily predictions • Holdout testing"
)

BASE = "https://api.football-data.org/v4"

try:
    TOKEN = st.secrets["FOOTBALL_DATA_API_KEY"]
except KeyError:
    st.error("Configure your API token in Secrets.")
    st.stop()


@st.cache_data(ttl=1800)
def api(path, params=None):
    r = requests.get(
        BASE + path,
        headers={"X-Auth-Token": TOKEN},
        params=params,
        timeout=30
    )
    r.raise_for_status()
    return r.json()


def valid(m):
    s = m.get("score", {}).get("fullTime") or {}
    return (
        m.get("status") == "FINISHED"
        and m.get("homeTeam", {}).get("id") is not None
        and m.get("awayTeam", {}).get("id") is not None
        and s.get("home") is not None
        and s.get("away") is not None
    )


def result(m):
    s = m["score"]["fullTime"]
    if s["home"] > s["away"]:
        return "Home"
    if s["home"] < s["away"]:
        return "Away"
    return "Draw"


def poisson(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


def probabilities(hx, ax):
    p = {
        "Home": 0.0,
        "Draw": 0.0,
        "Away": 0.0,
        "Over 2.5": 0.0,
        "BTTS": 0.0
    }
    scores = []

    for h in range(16):
        for a in range(16):
            prob = poisson(h, hx) * poisson(a, ax)
            scores.append((prob, h, a))

            if h > a:
                p["Home"] += prob
            elif h < a:
                p["Away"] += prob
            else:
                p["Draw"] += prob

            if h + a >= 3:
                p["Over 2.5"] += prob
            if h > 0 and a > 0:
                p["BTTS"] += prob

    total = sum(x[0] for x in scores)
    return (
        {k: v / total for k, v in p.items()},
        sorted(scores, reverse=True)[:3]
    )


def elo_ratings(history):
    ratings = {}

    for m in sorted(history, key=lambda x: x["utcDate"]):
        h = m["homeTeam"]["id"]
        a = m["awayTeam"]["id"]

        rh = ratings.get(h, 1500.0)
        ra = ratings.get(a, 1500.0)

        expected = 1 / (
            1 + 10 ** (-(rh + 60 - ra) / 400)
        )

        actual = (
            1.0 if result(m) == "Home"
            else 0.5 if result(m) == "Draw"
            else 0.0
        )

        change = 20 * (actual - expected)

        ratings[h] = rh + change
        ratings[a] = ra - change

    return ratings


def weighted_average(values, default):
    if not values:
        return default

    weights = [
        0.88 ** (len(values) - i - 1)
        for i in range(len(values))
    ]

    return (
        sum(v * w for v, w in zip(values, weights))
        + 5 * default
    ) / (sum(weights) + 5)


def estimate(history, home_id, away_id):
    if len(history) < 30:
        return None

    hg = [
        m["score"]["fullTime"]["home"]
        for m in history
    ]
    ag = [
        m["score"]["fullTime"]["away"]
        for m in history
    ]

    league_home = max(0.2, sum(hg) / len(hg))
    league_away = max(0.2, sum(ag) / len(ag))

    home_games = [
        m for m in history
        if m["homeTeam"]["id"] == home_id
    ][-12:]

    away_games = [
        m for m in history
        if m["awayTeam"]["id"] == away_id
    ][-12:]

    nh = len(home_games)
    na = len(away_games)

    if min(nh, na) < 3:
        return None

    hf = weighted_average(
        [m["score"]["fullTime"]["home"]
         for m in home_games],
        league_home
    )

    hc = weighted_average(
        [m["score"]["fullTime"]["away"]
         for m in home_games],
        league_away
    )

    af = weighted_average(
        [m["score"]["fullTime"]["away"]
         for m in away_games],
        league_away
    )

    ac = weighted_average(
        [m["score"]["fullTime"]["home"]
         for m in away_games],
        league_home
    )

    hx = hf * ac / league_home
    ax = af * hc / league_away

    ratings = elo_ratings(history)

    difference = (
        ratings.get(home_id, 1500)
        - ratings.get(away_id, 1500)
    )

    # Moderate opponent-strength adjustment.
    factor = math.exp(
        max(-0.5, min(0.5, difference / 1200))
    )

    hx *= factor
    ax /= factor

    return (
        max(0.15, min(4.5, hx)),
        max(0.15, min(4.5, ax)),
        nh,
        na
    )


def brier(p, actual):
    return sum(
        (p[k] - int(k == actual)) ** 2
        for k in ("Home", "Draw", "Away")
    )


def historical_test(matches):
    ordered = sorted(
        [m for m in matches if valid(m)],
        key=lambda x: x["utcDate"]
    )

    # Last 25% of dates are reserved for evaluation.
    if len(ordered) < 60:
        return pd.DataFrame()

    dates = sorted(set(m["utcDate"] for m in ordered))
    cutoff = dates[int(len(dates) * 0.75)]

    rows = []

    for m in ordered:
        if m["utcDate"] < cutoff:
            continue

        history = [
            x for x in ordered
            if x["utcDate"] < m["utcDate"]
        ]

        h = m["homeTeam"]["id"]
        a = m["awayTeam"]["id"]

        est = estimate(history, h, a)

        if est is None:
            continue

        p, _ = probabilities(est[0], est[1])

        counts = {
            "Home": 1,
            "Draw": 1,
            "Away": 1
        }

        for old in history:
            counts[result(old)] += 1

        total = sum(counts.values())
        baseline = {
            k: v / total
            for k, v in counts.items()
        }

        actual = result(m)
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
                m["homeTeam"]["name"]
                + " vs "
                + m["awayTeam"]["name"]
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
        f"{c['name']} ({c['code']})": c["code"]
        for c in competitions
        if c.get("code")
    }

    if not options:
        st.warning("No accessible competitions.")
        st.stop()

    labels = list(options)
    default = next(
        (
            i for i, x in enumerate(labels)
            if options[x] == "PL"
        ),
        0
    )

    league = st.selectbox(
        "Select Football League",
        labels,
        index=default
    )

    code = options[league]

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

        today = date.today()

        fixtures = api(
            f"/competitions/{code}/matches",
            {
                "dateFrom": today.isoformat(),
                "dateTo": (
                    today + timedelta(days=days)
                ).isoformat()
            }
        ).get("matches", [])

        upcoming = sorted(
            [
                m for m in fixtures
                if m.get("status") in (
                    "SCHEDULED", "TIMED"
                )
                and m.get("homeTeam", {}).get("id")
                and m.get("awayTeam", {}).get("id")
            ],
            key=lambda x: x["utcDate"]
        )

        st.write(
            f"**{len(upcoming)} upcoming fixtures found**"
        )

        if st.button(
            "Generate Predictions",
            type="primary"
        ):
            history = api(
                f"/competitions/{code}/matches",
                {"status": "FINISHED"}
            ).get("matches", [])

            history = [
                m for m in history if valid(m)
            ]

            for m in upcoming[:limit]:
                st.subheader(
                    m["homeTeam"]["name"]
                    + " vs "
                    + m["awayTeam"]["name"]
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
                        "Insufficient historical data."
                    )
                    continue

                p, scores = probabilities(
                    est[0], est[1]
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Home Win", f"{p['Home']:.1%}"
                )
                c2.metric(
                    "Draw", f"{p['Draw']:.1%}"
                )
                c3.metric(
                    "Away Win", f"{p['Away']:.1%}"
                )

                st.write("**Double Chance**")
                st.write(
                    f"1X: {p['Home']+p['Draw']:.1%}"
                )
                st.write(
                    f"X2: {p['Away']+p['Draw']:.1%}"
                )
                st.write(
                    f"12: {p['Home']+p['Away']:.1%}"
                )

                st.write("**Goals Markets**")
                st.write(
                    f"Over 2.5: {p['Over 2.5']:.1%}"
                )
                st.write(
                    f"Under 2.5: "
                    f"{1-p['Over 2.5']:.1%}"
                )
                st.write(
                    f"BTTS: {p['BTTS']:.1%}"
                )

                st.write("**Likely Scores**")

                for prob, h, a in scores:
                    st.write(
                        f"{h}-{a}: {prob:.1%}"
                    )

                st.caption(
                    f"Estimated goals: "
                    f"{est[0]:.2f} - {est[1]:.2f}"
                )

                st.caption(
                    f"Historical samples: "
                    f"{est[2]} home, {est[3]} away"
                )

                if min(est[2], est[3]) < 6:
                    st.warning(
                        "Limited historical sample."
                    )

                st.divider()

    with tab2:
        st.subheader(
            "Chronological Holdout Evaluation"
        )

        st.write(
            "Evaluates predictions on the later "
            "25% of available match dates, using "
            "only earlier results for each prediction."
        )

        if st.button("Run Accuracy Test"):
            matches = api(
                f"/competitions/{code}/matches",
                {"status": "FINISHED"}
            ).get("matches", [])

            df = historical_test(matches)

            if df.empty:
                st.warning(
                    "Insufficient historical data "
                    "for this evaluation."
                )
            else:
                st.metric(
                    "Matches Tested", len(df)
                )

                c1, c2 = st.columns(2)

                c1.metric(
                    "Model Accuracy",
                    f"{df['Model Correct'].mean():.1%}"
                )

                c2.metric(
                    "Baseline Accuracy",
                    f"{df['Baseline Correct'].mean():.1%}"
                )

                c3, c4 = st.columns(2)

                c3.metric(
                    "Model Brier",
                    f"{df['Model Brier'].mean():.3f}"
                )

                c4.metric(
                    "Baseline Brier",
                    f"{df['Baseline Brier'].mean():.3f}"
                )

                st.dataframe(
                    df,
                    use_container_width=True
                )

                st.download_button(
                    "Download Test Results",
                    df.to_csv(index=False),
                    file_name="version41_results.csv",
                    mime="text/csv"
                )

                st.info(
                    "Exploratory chronological test. "
                    "Parameters are fixed, not trained "
                    "on a separate training set. "
                    "Future-season validation is needed."
                )

except requests.HTTPError as e:
    st.error(
        f"Football API error: "
        f"HTTP {e.response.status_code}"
    )

except requests.RequestException as e:
    st.error(f"Connection error: {e}")

st.caption(
    "Version 4.1 | Experimental statistical model. "
    "Predictions are uncertain and not guaranteed."
)
