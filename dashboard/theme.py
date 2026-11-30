"""Visual components for the academic dashboard."""
from pathlib import Path
from html import escape
import base64
import streamlit as st

HERE = Path(__file__).resolve().parent
COLORS = {'Negative':'#C64B48','Neutral':'#AE8DF5','Positive':'#0F9284'}
VERSIONS = {'v1':'#AE8DF5','v2':'#4A7FF7'}
PAGES = ['Overview','NLP Pipeline','Topic Explorer','NLP Experiments','Model Performance','Metadata Analysis','Feature Fusion','AI Analyst']

def apply_theme():
    st.markdown(f'<style>{(HERE / "style.css").read_text(encoding="utf-8")}</style>', unsafe_allow_html=True)

def render_navigation():
    path = HERE / 'assets' / 'logo_ul.png'
    logo = '<div class="university">UNIVERSITÉ<br>DE LORRAINE</div>'
    if path.exists():
        data = base64.b64encode(path.read_bytes()).decode('ascii')
        logo = f'<img class="ul-logo" alt="Université de Lorraine" src="data:image/png;base64,{data}">'
    st.html(f'<div class="brand"><div class="brand-left">{logo}<div class="mark">TS.</div><div><div class="wordmark">TweetScope.</div><div class="small">Sentiment intelligence</div></div></div><div class="small">Academic NLP project</div></div>')
    return st.segmented_control('Navigation', PAGES, default='Overview', key='main_navigation', label_visibility='collapsed') or 'Overview'

def hero(title, accent, description, section):
    shapes = ''.join(f'<circle cx="{x}" cy="{y-52}" r="30" fill="{color}"/><rect x="{x-30}" y="{y}" width="60" height="{320-y}" rx="30" fill="{color}"/>' for x,y,color in [(65,125,'#60A5FA'),(180,175,'#14B8A6'),(295,125,'#AE8DF5')])
    st.html(f'<div class="hero"><div class="hero-copy"><div class="eyebrow">{escape(section)}</div><h1>{escape(title)}<br><span>{escape(accent)}</span></h1><p>{escape(description)}</p></div><div class="hero-art"><svg viewBox="0 0 360 340" aria-hidden="true">{shapes}</svg></div></div>')

def section_title(title):
    st.html(f'<div class="section">{escape(title)}</div>')

def show_chart(fig, key):
    fig.update_layout(template='plotly_white', font=dict(family='Arial',color='#373636',size=13), paper_bgcolor='white', plot_bgcolor='white', title=dict(x=.02), margin=dict(l=20,r=20,t=65,b=25), legend_title_text='', colorway=['#AE8DF5','#4A7FF7','#14B8A6','#60A5FA','#2563EB'])
    fig.update_xaxes(gridcolor='#EEEEEE')
    fig.update_yaxes(gridcolor='#EEEEEE')
    st.plotly_chart(fig, theme=None, use_container_width=True, key=key, config={'displaylogo':False,'responsive':True})

def footer():
    names = ["Kerrian Gresnel", "Chaima Kacem", "Merouane Meddad", "Hugo Morlet", "Rayan Slimani"]
    team = '<span class="team-separator" aria-hidden="true">·</span>'.join(
        f'<span class="team-member">{escape(name)}</span>' for name in names
    )
    st.html(
        '<footer class="footer"><strong>TweetScope.</strong>'
        '<p>Sentiment Analysis · Natural Language Processing<br>'
        'Université de Lorraine · Academic project</p>'
        '<div class="footer-team"><b>PROJECT TEAM / RÉALISÉ PAR</b>'
        f'<div class="team-names">{team}</div></div></footer>'
    )


def pipeline_navigation():
    """Show actual analytical branches and navigate to their reports."""
    st.html('''<div class="pipeline-board"><div class="pipeline-node source"><small>01 / INPUT</small><strong>Raw tweets</strong><span>Train &amp; test datasets</span></div><div class="flow-arrow">↓</div><div class="pipeline-node source"><small>02 / PREPARATION</small><strong>Data cleaning &amp; deduplication</strong><span>Text normalization · corpus preparation</span></div><div class="branch-label">↓ &nbsp; PARALLEL ANALYTICAL BRANCHES &nbsp; ↓</div><div class="pipeline-branches"><div class="pipeline-node"><small>03A / UNSUPERVISED</small><strong>Topic modeling</strong><span>CountVectorizer → LDA V1 / V2 → topic sentiment</span></div><div class="pipeline-node"><small>03B / SUPERVISED</small><strong>Classification</strong><span>Train / validation / test → features → models → metrics</span></div><div class="pipeline-node"><small>03C / EXPLORATORY</small><strong>Metadata analysis</strong><span>Emojis · hashtags · linguistic markers</span></div></div><div class="branch-label">↓ &nbsp; TOPIC + CLASSIFICATION FEATURES (IMPLEMENTED) &nbsp; ↓</div><div class="pipeline-node fusion-complete"><small>04 / COMPLETED EXPERIMENT</small><strong>Topic-aware feature fusion</strong><span>TF-IDF / Delta TF-IDF + weighted LDA → SVM → controlled evaluation</span></div></div>''')
    cols = st.columns(4)
    for col, label, destination in zip(cols, ['Explore topics', 'Compare models', 'Explore metadata', 'Explore fusion'], ['Topic Explorer', 'Model Performance', 'Metadata Analysis', 'Feature Fusion']):
        col.button(label, key=f'pipeline_{destination}', use_container_width=True, on_click=_navigate, args=(destination,))


def _navigate(destination):
    st.session_state['main_navigation'] = destination
