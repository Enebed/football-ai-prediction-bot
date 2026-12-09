
import streamlit as st
import math

st.set_page_config(
    page_title="Football AI Prediction Bot",
    page_icon="⚽",
    layout="wide"
)

st.title("⚽ Football AI Prediction Bot")
st.caption("Match probability analysis")

st.subheader("Select Your Match")

home = st.text_input("Home Team", "Arsenal")
away = st.text_input("Away Team", "Chelsea")

st.subheader("Expected Goals")

home_xg = st.number_input(
    "Home Team Expected Goals",
    min_value=0.0,
    max_value=10.0,
    value=1.5,
    step=0.1
)

away_xg = st.number_input(
    "Away Team Expected Goals",
    min_value=0.0,
    max_value=10.0,
    value=1.1,
    step=0.1
)

def poisson(k, expected):
    return (
        math.exp(-expected)
        * expected ** k
        / math.factorial(k)
    )

if st.button("Predict Match"):
    home_win = 0
    draw = 0
    away_win = 0
    over_25 = 0
    btts = 0

    for h in range(21):
        for a in range(21):
            p = poisson(h, home_xg) * poisson(a, away_xg)

            if h > a:
                home_win += p
            elif h == a:
                draw += p
            else:
                away_win += p

            if h + a > 2:
                over_25 += p

            if h > 0 and a > 0:
                btts += p

    total = home_win + draw + away_win

    st.subheader(f"{home} vs {away}")

    col1, col2, col3 = st.columns(3)

    col1.metric("Home Win", f"{home_win / total:.1%}")
    col2.metric("Draw", f"{draw / total:.1%}")
    col3.metric("Away Win", f"{away_win / total:.1%}")

    st.metric("Over 2.5 Goals", f"{over_25 / total:.1%}")
    st.metric("Both Teams to Score", f"{btts / total:.1%}")

    st.info(
        "These are statistical estimates based on "
        "manually entered expected goals, not "
        "guaranteed predictions or live AI forecasts."
    )
