
import math
import requests
import streamlit as st
from datetime import date, timedelta

st.set_page_config(
    page_title="Football AI Prediction Bot",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football AI Prediction Bot")
st.caption("Real football data and statistical predictions")

API_URL = "https://api.football-data.org/v4"

try:
    API_KEY = st.secrets["FOOTBALL_DATA_API_KEY"]
except KeyError:
    st.error("Configure your API key in Streamlit Secrets.")
    st.stop()

@st.cache_data(ttl=1800)
def get_data(endpoint, params=None):
    response = requests.get(
        API_URL + endpoint,
        headers={"X-Auth-Token": API_KEY},
        params=params,
        timeout=20
    )
    response.raise_for_status()
    return response.json()

def poisson(k, expected):
    return math.exp(-expected) * expected**k / math.factorial(k)

def predict(home_xg, away_xg):
    results = {
        "Home Win": 0,
        "Draw": 0,
        "Away Win": 0,
        "Over 2.5 Goals": 0,
        "Both Teams Score": 0
    }

    scores = []

    for h in range(16):
        for a in range(16):
            p = poisson(h, home_xg) * poisson(a, away_xg)
            scores.append((p, h, a))

            if h > a:
                results["Home Win"] += p
            elif h == a:
                results["Draw"] += p
            else:
                results["Away Win"] += p

            if h + a >= 3:
                results["Over 2.5 Goals"] += p

            if h > 0 and a > 0:
                results["Both Teams Score"] += p

    total = sum(p for p, _, _ in scores)
    results = {k: v / total for k, v in results.items()}

    top_scores = sorted(scores, reverse=True)[:3]
    return results, top_scores

def estimate_goals(matches, team_id, venue):
    scored = []
    conceded = []

    for match in matches:
        if match["status"] != "FINISHED":
            continue

        home = match["homeTeam"]["id"]
        away = match["awayTeam"]["id"]
        score = match["score"]["fullTime"]

        if score["home"] is None or score["away"] is None:
            continue

        if venue == "home" and home == team_id:
            scored.append(score["home"])
            conceded.append(score["away"])

        elif venue == "away" and away == team_id:
            scored.append(score["away"])
            conceded.append(score["home"])

    if not scored:
        return None

    return (
        sum(scored) / len(scored),
        sum(conceded) / len(conceded),
        len(scored)
    )

try:
    competitions = get_data("/competitions")["competitions"]

    competition_options = {
        f"{c['name']} ({c['code']})": c["code"]
        for c in competitions
        if c.get("code")
    }

    selected = st.selectbox(
        "Select Football League",
        list(competition_options.keys())
    )

    league_code = competition_options[selected]

    today = date.today()
    fixtures = get_data(
        f"/competitions/{league_code}/matches",
        {
            "dateFrom": today.isoformat(),
            "dateTo": (today + timedelta(days=14)).isoformat()
        }
    )["matches"]

    upcoming = [
        m for m in fixtures
        if m["status"] in ("SCHEDULED", "TIMED")
    ]

    if not upcoming:
        st.info("No upcoming fixtures in the next 14 days.")
        st.stop()

    match_options = {
        f"{m['homeTeam']['name']} vs {m['awayTeam']['name']} "
        f"— {m['utcDate'][:10]}": m
        for m in upcoming
    }

    match_label = st.selectbox(
        "Select Match",
        list(match_options.keys())
    )

    match = match_options[match_label]
    home_team = match["homeTeam"]
    away_team = match["awayTeam"]

    st.subheader(
        f"{home_team['name']} vs {away_team['name']}"
    )

    if st.button("Analyze Match"):
        with st.spinner("Analyzing team performance..."):

            home_history = get_data(
                f"/teams/{home_team['id']}/matches",
                {"status": "FINISHED", "limit": 30}
            )["matches"]

            away_history = get_data(
                f"/teams/{away_team['id']}/matches",
                {"status": "FINISHED", "limit": 30}
            )["matches"]

            home_stats = estimate_goals(
                home_history, home_team["id"], "home"
            )

            away_stats = estimate_goals(
                away_history, away_team["id"], "away"
            )

            if home_stats is None or away_stats is None:
                st.warning(
                    "Insufficient completed matches for "
                    "this fixture."
                )
                st.stop()

            home_xg = (
                home_stats[0] + away_stats[1]
            ) / 2

            away_xg = (
                away_stats[0] + home_stats[1]
            ) / 2

            probabilities, scores = predict(
                home_xg, away_xg
            )

            st.subheader("Match Predictions")

            for label, probability in probabilities.items():
                st.metric(label, f"{probability:.1%}")

            st.subheader("Most Likely Scores")

            for probability, h, a in scores:
                st.write(
                    f"{home_team['name']} {h} - {a} "
                    f"{away_team['name']} "
                    f"({probability:.1%})"
                )

            st.caption(
                f"Estimated goals: {home_xg:.2f} - "
                f"{away_xg:.2f}"
            )

            st.info(
                "Predictions use recent completed matches "
                "and a Poisson statistical model. "
                "These are not guaranteed outcomes. "
                "Coverage depends on the API subscription."
            )

except requests.HTTPError as error:
    st.error(
        "Football API request failed. Check your API "
        "subscription, competition access and rate limits."
    )
    st.caption(str(error))

except requests.RequestException as error:
    st.error("Unable to connect to the football API.")
    st.caption(str(error))
