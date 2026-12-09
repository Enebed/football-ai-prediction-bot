import math
from datetime import date, timedelta
import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title='Football Prediction Bot 4.0', page_icon='⚽', layout='wide')
st.title('⚽ Football Prediction Bot 4.0')
st.caption('League-adjusted Poisson model • Chronological backtesting • Baseline comparison')
BASE = 'https://api.football-data.org/v4'
try:
    TOKEN = st.secrets['FOOTBALL_DATA_API_KEY']
except KeyError:
    st.error('Add FOOTBALL_DATA_API_KEY to Streamlit Secrets.')
    st.stop()

@st.cache_data(ttl=1800)
def api(path, params=None):
    response = requests.get(BASE + path, headers={'X-Auth-Token': TOKEN}, params=params, timeout=25)
    response.raise_for_status()
    return response.json()

def valid(m):
    s = m.get('score', {}).get('fullTime') or {}
    return (m.get('status') == 'FINISHED' and m.get('homeTeam', {}).get('id') is not None
            and m.get('awayTeam', {}).get('id') is not None
            and s.get('home') is not None and s.get('away') is not None)

def league_matches(code):
    return sorted([m for m in api(f'/competitions/{code}/matches', {'status':'FINISHED'}).get('matches', []) if valid(m)], key=lambda m:m['utcDate'])

def estimate(history, home_id, away_id, lookback=12, shrink=6):
    if len(history) < 20:
        return None
    home_avg = sum(m['score']['fullTime']['home'] for m in history) / len(history)
    away_avg = sum(m['score']['fullTime']['away'] for m in history) / len(history)
    home_avg = max(0.2, home_avg)
    away_avg = max(0.2, away_avg)
    home_games = [m for m in history if m['homeTeam']['id'] == home_id][-lookback:]
    away_games = [m for m in history if m['awayTeam']['id'] == away_id][-lookback:]
    if min(len(home_games), len(away_games)) < 3:
        return None
    def smooth(values, baseline):
        return (sum(values) + shrink * baseline) / (len(values) + shrink)
    home_for = smooth([m['score']['fullTime']['home'] for m in home_games], home_avg)
    home_against = smooth([m['score']['fullTime']['away'] for m in home_games], away_avg)
    away_for = smooth([m['score']['fullTime']['away'] for m in away_games], away_avg)
    away_against = smooth([m['score']['fullTime']['home'] for m in away_games], home_avg)
    hx = home_avg * (home_for / home_avg) * (away_against / home_avg)
    ax = away_avg * (away_for / away_avg) * (home_against / away_avg)
    return max(0.15, min(4.5, hx)), max(0.15, min(4.5, ax)), len(home_games), len(away_games)

def predict(hx, ax):
    result = {'Home':0., 'Draw':0., 'Away':0., 'Over 2.5':0., 'BTTS':0.}
    scores = []
    hp = [math.exp(-hx)*hx**i/math.factorial(i) for i in range(16)]
    ap = [math.exp(-ax)*ax**i/math.factorial(i) for i in range(16)]
    for h in range(16):
        for a in range(16):
            p = hp[h]*ap[a]
            scores.append((p,h,a))
            result['Home' if h>a else 'Away' if a>h else 'Draw'] += p
            if h+a >= 3: result['Over 2.5'] += p
            if h>0 and a>0: result['BTTS'] += p
    total = sum(x[0] for x in scores)
    return {k:v/total for k,v in result.items()}, sorted(scores, reverse=True)[:3]

def outcome(m):
    s = m['score']['fullTime']
    return 'Home' if s['home']>s['away'] else 'Away' if s['away']>s['home'] else 'Draw'

def brier(p, actual):
    return sum((p[k] - float(actual==k))**2 for k in ('Home','Draw','Away'))

def backtest(matches):
    rows = []
    for m in matches:
        earlier = [x for x in matches if x['utcDate'] < m['utcDate']]
        est = estimate(earlier, m['homeTeam']['id'], m['awayTeam']['id'])
        if est is None: continue
        p,_ = predict(est[0], est[1])
        counts = {k:0 for k in ('Home','Draw','Away')}
        for x in earlier: counts[outcome(x)] += 1
        total = len(earlier)
        base = {k:(counts[k]+1)/(total+3) for k in counts}
        actual = outcome(m)
        rows.append({'Date':m['utcDate'][:10], 'Fixture':m['homeTeam']['name']+' vs '+m['awayTeam']['name'],
                     'Actual':actual, 'Model pick':max(('Home','Draw','Away'),key=lambda k:p[k]),
                     'Baseline pick':max(('Home','Draw','Away'),key=lambda k:base[k]),
                     'Model correct':int(max(('Home','Draw','Away'),key=lambda k:p[k])==actual),
                     'Baseline correct':int(max(('Home','Draw','Away'),key=lambda k:base[k])==actual),
                     'Model Brier':brier(p,actual), 'Baseline Brier':brier(base,actual)})
    return pd.DataFrame(rows)

try:
    comps = api('/competitions').get('competitions', [])
    options = {f"{c['name']} ({c['code']})":c['code'] for c in comps if c.get('code')}
    if not options:
        st.warning('No accessible competitions were returned.')
        st.stop()
    labels = list(options)
    selected = st.selectbox('Select league', labels, index=next((i for i,k in enumerate(labels) if options[k]=='PL'),0))
    code = options[selected]
    tab1,tab2 = st.tabs(['⚽ Daily Predictions','📊 Model Comparison'])
    with tab1:
        days = st.slider('Upcoming days',1,30,14)
        limit = st.slider('Fixtures to analyze',1,10,3)
        today = date.today()
        upcoming = api(f'/competitions/{code}/matches',{'dateFrom':today.isoformat(),'dateTo':(today+timedelta(days=days)).isoformat()}).get('matches',[])
        upcoming = sorted([m for m in upcoming if m.get('status') in ('SCHEDULED','TIMED') and m.get('homeTeam',{}).get('id') and m.get('awayTeam',{}).get('id')],key=lambda m:m['utcDate'])
        st.write(f'**{len(upcoming)} upcoming fixtures found**')
        if st.button('Generate predictions',type='primary'):
            history = league_matches(code)
            if not upcoming: st.info('Try a different league or date range.')
            for m in upcoming[:limit]:
                st.subheader(m['homeTeam']['name']+' vs '+m['awayTeam']['name'])
                st.caption('Kickoff: '+m['utcDate'][:16]+' UTC')
                prior = [x for x in history if x['utcDate'] < m['utcDate']]
                est = estimate(prior,m['homeTeam']['id'],m['awayTeam']['id'])
                if est is None:
                    st.warning('Insufficient same-league historical data for a supported estimate.')
                    continue
                p,scores = predict(est[0],est[1])
                c1,c2,c3 = st.columns(3)
                c1.metric('Home',f"{p['Home']:.1%}")
                c2.metric('Draw',f"{p['Draw']:.1%}")
                c3.metric('Away',f"{p['Away']:.1%}")
                st.write(f"**Double chance:** 1X {p['Home']+p['Draw']:.1%} · X2 {p['Away']+p['Draw']:.1%} · 12 {p['Home']+p['Away']:.1%}")
                st.write(f"**Goals:** Over 2.5 {p['Over 2.5']:.1%} · Under 2.5 {1-p['Over 2.5']:.1%} · BTTS {p['BTTS']:.1%}")
                st.write('**Likely scores:** '+', '.join(f'{h}-{a} ({prob:.1%})' for prob,h,a in scores))
                st.caption(f'Estimated goals: {est[0]:.2f} – {est[1]:.2f} | Samples: {est[2]} home, {est[3]} away')
                if min(est[2],est[3]) < 6: st.warning('Limited historical sample; probabilities may be unstable.')
                st.divider()
    with tab2:
        st.subheader('Chronological historical backtest')
        st.write('Compares the model against historical league-outcome frequencies using only matches played before each tested fixture.')
        if st.button('Run model comparison'):
            df = backtest(league_matches(code))
            if df.empty:
                st.warning('Not enough historical data for backtesting in this competition.')
            else:
                st.metric('Matches tested',len(df))
                c1,c2 = st.columns(2)
                c1.metric('Model accuracy',f"{df['Model correct'].mean():.1%}")
                c2.metric('Baseline accuracy',f"{df['Baseline correct'].mean():.1%}")
                c3,c4 = st.columns(2)
                c3.metric('Model Brier',f"{df['Model Brier'].mean():.3f}")
                c4.metric('Baseline Brier',f"{df['Baseline Brier'].mean():.3f}")
                st.dataframe(df,use_container_width=True)
                st.download_button('Download backtest CSV',df.to_csv(index=False),'v4_backtest.csv','text/csv')
                st.info('Exploratory same-season evaluation only. A later independent season is needed to validate performance. Lower Brier is better.')
except requests.HTTPError as e:
    st.error(f'Football API HTTP error: {e.response.status_code}. Check subscription access or rate limits.')
except requests.RequestException as e:
    st.error(f'Network/API error: {e}')

st.caption('Version 4.0: statistical model, not trained machine learning. Predictions are uncertain and not guaranteed.')
