
import math
from datetime import date, timedelta
import requests
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Football AI Bot 3.0",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Prediction Bot 3.0")
st.caption(
    "Fixtures • Team strength • Predictions • Backtesting"
)

BASE = "https://api.football-data.org/v4"

try:
    TOKEN = st.secrets["FOOTBALL_DATA_API_KEY"]
except KeyError:
    st.error("Configure FOOTBALL_DATA_API_KEY in Secrets.")
    st.stop()


@st.cache_data(ttl=1800)
def api(path, params=None):
    response = requests.get(
        BASE + path,
        headers={"X-Auth-Token": TOKEN},
        params=params,
        timeout=25
    )
    response.raise_for_status()
    return response.json()


def finished_match(m):
    score = m.get("score", {}).get("fullTime", {})
    return (
        m.get("status") == "FINISHED"
        and m.get("homeTeam", {}).get("id") is not None
        and m.get("awayTeam", {}).get("id") is not None
        and score.get("home") is not None
        and score.get("away") is not None
    )


def team_stats(history, team_id, venue, n=10):
    games = []

    for m in reversed(history):
        if not finished_match(m):
            continue

        h = m["homeTeam"]["id"]
        a = m["awayTeam"]["id"]
        score = m["score"]["fullTime"]

        if venue == "home" and h == team_id:
            games.append((score["home"], score["away"]))

        elif venue == "away" and a == team_id:
            games.append((score["away"], score["home"]))

        if len(games) >= n:
            break

    return games


def estimate(history, home_id, away_id):
    home_games = team_stats(history, home_id, "home")
    away_games = team_stats(history, away_id, "away")

    nh = len(home_games)
    na = len(away_games)

    # Conservative starting values, not learned ratings.
    prior_home = 1.45
    prior_away = 1.15
    weight = 5

    def average(values, prior, count):
        return (
            sum(values) + weight * prior
        ) / (count + weight)

    hs = average(
        [x[0] for x in home_games], prior_home, nh
    )
    hc = average(
        [x[1] for x in home_games], prior_away, nh
    )

    as_ = average(
        [x[0] for x in away_games], prior_away, na
    )
    ac = average(
        [x[1] for x in away_games], prior_home, na
    )

    home_xg = (hs + ac) / 2
    away_xg = (as_ + hc) / 2

    return (
        max(0.1, min(home_xg, 5.0)),
        max(0.1, min(away_xg, 5.0)),
        nh,
        na
    )


def poisson(k, lam):
    return math.exp(-lam) * lam**k / math.factorial(k)


def predict(hx, ax):
    result = {
        "Home": 0.0,
        "Draw": 0.0,
        "Away": 0.0,
        "Over 2.5": 0.0,
        "BTTS": 0.0
    }

    scores = []

    for h in range(16):
        for a in range(16):
            p = poisson(h, hx) * poisson(a, ax)
            scores.append((p, h, a))

            if h > a:
                result["Home"] += p
            elif h == a:
                result["Draw"] += p
            else:
                result["Away"] += p

            if h + a >= 3:
                result["Over 2.5"] += p

            if h > 0 and a > 0:
                result["BTTS"] += p

    total = sum(p for p, _, _ in scores)
    result = {k: v / total for k, v in result.items()}

    return result, sorted(scores, reverse=True)[:3]


def quality(nh, na):
    n = min(nh, na)

    if n >= 8:
        return "Adequate sample (not validated confidence)"
    if n >= 4:
        return "Limited historical sample"
    return "Very limited historical sample"


def backtest(matches):
    history = []
    records = []

    ordered = sorted(
        [m for m in matches if finished_match(m)],
        key=lambda m: m["utcDate"]
    )

    for m in ordered:
        home_id = m["homeTeam"]["id"]
        away_id = m["awayTeam"]["id"]

        hx, ax, nh, na = estimate(
            history, home_id, away_id
        )

        # Exclude games without enough prior data.
        if nh >= 3 and na >= 3:
            probs, _ = predict(hx, ax)
            score = m["score"]["fullTime"]

            actual = (
                "Home" if score["home"] > score["away"]
                else "Away" if score["home"] < score["away"]
                else "Draw"
            )

            predicted = max(
                ["Home", "Draw", "Away"],
                key=lambda k: probs[k]
            )

            brier = sum(
                (probs[k] - int(actual == k))**2
                for k in ["Home", "Draw", "Away"]
            )

            records.append({
                "Date": m["utcDate"][:10],
                "Home Team": m["homeTeam"]["name"],
                "Away Team": m["awayTeam"]["name"],
                "Actual": actual,
                "Predicted": predicted,
                "Correct": int(actual == predicted),
                "Brier": brier
            })

        # Add this result only after predicting it.
        history.append(m)

    return pd.DataFrame(records)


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
        (i for i, x in enumerate(labels)
         if options[x] == "PL"),
        0
    )

    league = st.selectbox(
        "Select League",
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
            "Upcoming days",
            1, 30, 14
        )

        limit = st.slider(
            "Number of fixtures",
            1, 10, 3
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

        upcoming = [
            m for m in fixtures
            if m.get("status") in ("SCHEDULED", "TIMED")
            and m.get("homeTeam", {}).get("id")
            and m.get("awayTeam", {}).get("id")
        ]

        upcoming.sort(key=lambda m: m["utcDate"])

        st.write(
            f"**{len(upcoming)} upcoming fixtures found**"
        )

        if st.button(
            "Generate Daily Predictions",
            type="primary"
        ):
            try:
                history = api(
                    f"/competitions/{code}/matches",
                    {"status": "FINISHED"}
                ).get("matches", [])

                history = sorted(
                    [m for m in history if finished_match(m)],
                    key=lambda m: m["utcDate"]
                )

                # Prevent using games after fixture kickoff.
                for m in upcoming[:limit]:
                    home = m["homeTeam"]
                    away = m["awayTeam"]

                    st.subheader(
                        f"{home['name']} vs {away['name']}"
                    )
                    st.caption(
                        f"Kickoff: {m['utcDate'][:16]} UTC"
                    )

                    prior = [
                        x for x in history
                        if x["utcDate"] < m["utcDate"]
                    ]

                    hx, ax, nh, na = estimate(
                        prior, home["id"], away["id"]
                    )

                    p, scores = predict(hx, ax)

                    if min(nh, na) < 3:
                        st.warning(
                            "Insufficient venue-specific history. "
                            "Prediction skipped."
                        )
                        continue

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Home", f"{p['Home']:.1%}")
                    c2.metric("Draw", f"{p['Draw']:.1%}")
                    c3.metric("Away", f"{p['Away']:.1%}")

                    st.write("**Double Chance**")
                    st.write(
                        f"1X: {p['Home'] + p['Draw']:.1%} | "
                        f"X2: {p['Draw'] + p['Away']:.1%} | "
                        f"12: {p['Home'] + p['Away']:.1%}"
                    )

                    st.write("**Goals Markets**")
                    st.write(
                        f"Over 2.5: {p['Over 2.5']:.1%}"
                    )
                    st.write(
                        f"Under 2.5: {1-p['Over 2.5']:.1%}"
                    )
                    st.write(f"BTTS: {p['BTTS']:.1%}")

                    st.write("**Likely Scores**")
                    for prob, h, a in scores:
                        st.write(
                            f"{h}-{a}: {prob:.1%}"
                        )

                    st.caption(
                        f"Estimated goals: {hx:.2f} - {ax:.2f}"
                    )

                    st.caption(
                        f"Samples: {nh} home, {na} away"
                    )

                    st.info(quality(nh, na))
                    st.divider()

            except requests.RequestException as e:
                st.error(f"Data request failed: {e}")

    with tab2:
        st.subheader("Historical Backtesting")

        st.write(
            "Tests predictions against completed matches "
            "using only earlier results in the selected "
            "competition's available season."
        )

        if st.button("Run Historical Backtest"):
            try:
                data = api(
                    f"/competitions/{code}/matches",
                    {"status": "FINISHED"}
                )

                df = backtest(data.get("matches", []))

                if df.empty:
                    st.warning(
                        "Not enough historical matches "
                        "to evaluate this model."
                    )
                else:
                    accuracy = df["Correct"].mean()
                    brier = df["Brier"].mean()

                    c1, c2, c3 = st.columns(3)

                    c1.metric(
                        "Matches Tested", len(df)
                    )
                    c2.metric(
                        "Outcome Accuracy",
                        f"{accuracy:.1%}"
                    )
                    c3.metric(
                        "Brier Score",
                        f"{brier:.3f}"
                    )

                    st.caption(
                        "Lower Brier scores are better. "
                        "This score ranges from 0 to 2 "
                        "for three possible outcomes."
                    )

                    st.dataframe(
                        df.drop(columns=["Brier"]),
                        use_container_width=True
                    )

                    st.download_button(
                        "Download Backtest CSV",
                        df.to_csv(index=False),
                        file_name="backtest_results.csv",
                        mime="text/csv"
                    )

                    st.warning(
                        "Exploratory backtest only. "
                        "The model is not independently "
                        "validated or calibrated."
                    )

            except requests.RequestException as e:
                st.error(f"Backtest request failed: {e}")

except requests.HTTPError as e:
    st.error(
        f"Football API error: "
        f"HTTP {e.response.status_code}"
    )

except requests.RequestException as e:
    st.error(f"Connection error: {e}")

st.divider()
st.caption(
    "Version 3.0 | Statistical prediction prototype. "
    "Not a trained machine-learning model. "
    "No outcome or accuracy is guaranteed."
)
