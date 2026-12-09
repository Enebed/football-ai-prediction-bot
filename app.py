
import math
from datetime import date, timedelta
import requests
import streamlit as st

st.set_page_config(
    page_title="Football Prediction Bot 2.0",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football Prediction Bot 2.0")
st.caption(
    "Daily fixture analysis • Statistical estimates, "
    "not guaranteed results"
)

BASE = "https://api.football-data.org/v4"

try:
    TOKEN = st.secrets["FOOTBALL_DATA_API_KEY"]
except KeyError:
    st.error(
        "Add FOOTBALL_DATA_API_KEY to Streamlit Secrets."
    )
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


def rates(matches, team_id, venue):
    scored = []
    conceded = []

    for match in matches:
        if match.get("status") != "FINISHED":
            continue

        home = match["homeTeam"]["id"]
        away = match["awayTeam"]["id"]

        score = match.get("score", {}).get("fullTime", {})
        hg = score.get("home")
        ag = score.get("away")

        if hg is None or ag is None:
            continue

        if venue == "home" and home == team_id:
            scored.append(hg)
            conceded.append(ag)

        elif venue == "away" and away == team_id:
            scored.append(ag)
            conceded.append(hg)

    if not scored:
        return None

    return (
        sum(scored) / len(scored),
        sum(conceded) / len(conceded),
        len(scored)
    )


def probabilities(home_xg, away_xg):
    home_probs = [
        math.exp(-home_xg)
        * home_xg**k
        / math.factorial(k)
        for k in range(16)
    ]

    away_probs = [
        math.exp(-away_xg)
        * away_xg**k
        / math.factorial(k)
        for k in range(16)
    ]

    results = {
        "home": 0.0,
        "draw": 0.0,
        "away": 0.0,
        "over": 0.0,
        "btts": 0.0
    }

    scores = []

    for h in range(16):
        for a in range(16):
            p = home_probs[h] * away_probs[a]
            scores.append((p, h, a))

            if h > a:
                results["home"] += p
            elif h == a:
                results["draw"] += p
            else:
                results["away"] += p

            if h + a >= 3:
                results["over"] += p

            if h > 0 and a > 0:
                results["btts"] += p

    total = sum(p for p, _, _ in scores)

    results = {
        key: value / total
        for key, value in results.items()
    }

    return results, sorted(
        scores, reverse=True
    )[:3]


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
        st.warning(
            "No competitions returned by your API plan."
        )
        st.stop()

    default_index = next(
        (
            i for i, key in enumerate(options)
            if options[key] == "PL"
        ),
        0
    )

    selected = st.selectbox(
        "Select Football League",
        list(options),
        index=default_index
    )

    days = st.slider(
        "Look ahead (days)",
        min_value=1,
        max_value=30,
        value=14
    )

    max_games = st.slider(
        "Maximum fixtures to analyze",
        min_value=1,
        max_value=10,
        value=5
    )

    today = date.today()

    matches = api(
        f"/competitions/{options[selected]}/matches",
        {
            "dateFrom": today.isoformat(),
            "dateTo": (
                today + timedelta(days=days)
            ).isoformat()
        }
    ).get("matches", [])

    fixtures = [
        m for m in matches
        if m.get("status") in ("SCHEDULED", "TIMED")
        and m.get("homeTeam", {}).get("id")
        and m.get("awayTeam", {}).get("id")
    ]

    st.write(
        f"{len(fixtures)} upcoming fixtures found "
        "in the selected date range."
    )

    if not fixtures:
        st.info(
            "No upcoming fixtures found. "
            "Try another league or a longer date range."
        )
        st.stop()

    if st.button(
        "Analyze Upcoming Fixtures",
        type="primary"
    ):

        for match in fixtures[:max_games]:
            home = match["homeTeam"]
            away = match["awayTeam"]

            st.subheader(
                f"{home['name']} vs {away['name']}"
            )

            st.caption(
                match["utcDate"].replace("T", " ")[:16]
                + " UTC"
            )

            try:
                home_matches = api(
                    f"/teams/{home['id']}/matches",
                    {
                        "status": "FINISHED",
                        "limit": 30
                    }
                ).get("matches", [])

                away_matches = api(
                    f"/teams/{away['id']}/matches",
                    {
                        "status": "FINISHED",
                        "limit": 30
                    }
                ).get("matches", [])

                home_stats = rates(
                    home_matches,
                    home["id"],
                    "home"
                )

                away_stats = rates(
                    away_matches,
                    away["id"],
                    "away"
                )

                if home_stats is None or away_stats is None:
                    st.warning(
                        "Insufficient historical results. "
                        "Prediction skipped."
                    )
                    continue

                home_xg = max(
                    0.05,
                    min(
                        5.0,
                        (
                            home_stats[0] + away_stats[1]
                        ) / 2
                    )
                )

                away_xg = max(
                    0.05,
                    min(
                        5.0,
                        (
                            away_stats[0] + home_stats[1]
                        ) / 2
                    )
                )

                prediction, top_scores = probabilities(
                    home_xg,
                    away_xg
                )

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Home Win",
                    f"{prediction['home']:.1%}"
                )

                col2.metric(
                    "Draw",
                    f"{prediction['draw']:.1%}"
                )

                col3.metric(
                    "Away Win",
                    f"{prediction['away']:.1%}"
                )

                st.write("### Double Chance")

                st.write(
                    f"**1X:** "
                    f"{prediction['home'] + prediction['draw']:.1%}"
                )

                st.write(
                    f"**X2:** "
                    f"{prediction['draw'] + prediction['away']:.1%}"
                )

                st.write(
                    f"**12:** "
                    f"{prediction['home'] + prediction['away']:.1%}"
                )

                st.write("### Goals Predictions")

                st.write(
                    f"**Over 2.5 Goals:** "
                    f"{prediction['over']:.1%}"
                )

                st.write(
                    f"**Under 2.5 Goals:** "
                    f"{1 - prediction['over']:.1%}"
                )

                st.write(
                    f"**Both Teams to Score:** "
                    f"{prediction['btts']:.1%}"
                )

                st.write("### Most Likely Scores")

                for probability, h, a in top_scores:
                    st.write(
                        f"{home['name']} {h} - {a} "
                        f"{away['name']} "
                        f"({probability:.1%})"
                    )

                st.caption(
                    f"Estimated goals: "
                    f"{home_xg:.2f} - {away_xg:.2f}"
                )

                st.caption(
                    f"Historical samples: "
                    f"{home_stats[2]} home matches, "
                    f"{away_stats[2]} away matches."
                )

                if min(
                    home_stats[2],
                    away_stats[2]
                ) < 5:
                    st.warning(
                        "Small historical sample. "
                        "Treat this estimate with caution."
                    )

                st.divider()

            except requests.HTTPError as error:
                st.warning(
                    "Could not analyze this match. "
                    "Your API plan may restrict historical data. "
                    f"HTTP {error.response.status_code}"
                )

            except (KeyError, TypeError, ValueError) as error:
                st.warning(
                    f"Incomplete match data: {error}"
                )

    st.caption(
        "Statistical prototype using a Poisson model "
        "and recent home/away goals. "
        "Predictions have not yet been backtested "
        "or calibrated. Accuracy is not guaranteed."
    )

except requests.HTTPError as error:
    st.error(
        f"Football API error: "
        f"HTTP {error.response.status_code}. "
        "Check competition access and rate limits."
    )

except requests.RequestException:
    st.error(
        "Network error connecting to Football-Data.org."
    )

