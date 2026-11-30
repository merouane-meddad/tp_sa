"""Interactive sentiment analytics. Reads existing experiment artifacts only."""

from pathlib import Path
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[1] / ".env", override=True)

import pandas as pd
import plotly.express as px
import streamlit as st
from theme import apply_theme, render_navigation, hero, section_title, show_chart, footer, COLORS, VERSIONS, pipeline_navigation

from analytics import model_page, metadata_page
from fusion import fusion_page
from analyst import analyst_page

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / 'reports' / 'tables'
PROCESSED = ROOT / 'data' / 'processed'
FIGURES = ROOT / 'reports' / 'figures'
POLARITY = {-1:'Negative',0:'Neutral',1:'Positive'}
st.set_page_config(page_title='TweetScope | Sentiment Intelligence',page_icon='📊',layout='wide',initial_sidebar_state='collapsed')
apply_theme()

@st.cache_data
def read_csv(path, mtime):
    return pd.read_csv(path)

def load(name, directory=TABLES, required=True):
    path = directory / name
    if not path.is_file():
        if required: st.warning(f'Missing report: {name}. Run the corresponding experiment first.')
        return None
    try:
        return read_csv(str(path), path.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.warning(f'Cannot read {name}: {exc}')
        return None

def metric_value(frame, column, fmt):
    if frame is None or frame.empty or column not in frame: return '—'
    return format(frame.iloc[0][column],fmt)

def sentiment_chart(stats, key):
    s = stats.copy()
    s['Topic'] = 'Topic ' + s.topic_id.astype(str)
    long = s.melt(id_vars=['Topic','tweet_count'],value_vars=['negative','neutral','positive'],var_name='Sentiment',value_name='Share (%)')
    long['Sentiment'] = long.Sentiment.str.capitalize()
    fig = px.bar(long,x='Share (%)',y='Topic',color='Sentiment',orientation='h',color_discrete_map=COLORS,category_orders={'Sentiment':list(COLORS),'Topic':s.Topic.tolist()},hover_data=['tweet_count'],title='Sentiment distribution by topic')
    fig.update_layout(barmode='stack',xaxis_range=[0,100],height=max(340, 90+35*len(s)))
    fig.update_yaxes(autorange='reversed')
    show_chart(fig,key)

def overview():
    hero('Beyond words.','Understand opinions.','Explore the corpus, discover latent topics and compare sentiment classification models.','01 / Dataset overview')
    classes = load('task1_class_distribution.csv')
    comparison = load('task1_topics_comparison.csv')
    models = load('task2_all_models.csv')
    v2 = comparison[comparison.version=='v2'] if comparison is not None else None
    pipeline_navigation()
    section_title('Research at a glance')
    c = st.columns(4)
    c[0].metric('Deduplicated training tweets',metric_value(v2,'tweet_count',',.0f'))
    c[1].metric('Discovered topics',metric_value(v2,'n_topics','.0f'))
    c[2].metric('LDA V2 topic diversity',metric_value(v2,'topic_diversity','.0%'))
    fusion = load('task2_topic_models_comparison.csv', required=False)
    scores = [d.test_macro_f1.max() for d in (models, fusion) if d is not None and not d.empty and 'test_macro_f1' in d]
    c[3].metric('Best reported test Macro-F1', f'{max(scores):.2%}' if scores else '—')
    left,right=st.columns([1.2,1])
    with left:
        if classes is not None:
            classes=classes.rename(columns={classes.columns[0]:'Polarity'})
            long=classes.melt(id_vars='Polarity',value_vars=['train_pct','test_pct'],var_name='Dataset',value_name='Share (%)')
            long['Dataset']=long.Dataset.map({'train_pct':'Train','test_pct':'Test'})
            show_chart(px.bar(long,x='Polarity',y='Share (%)',color='Dataset',barmode='group',title='Train vs test sentiment',color_discrete_map={'Train':'#AE8DF5','Test':'#4A7FF7'}),'overview_classes')
            st.caption(f"Raw train: {classes.train_tweets.sum():,} · Test: {classes.test_tweets.sum():,}")
    with right:
        if comparison is not None:
            d=comparison.assign(Diversity=100*comparison.topic_diversity)
            fig=px.bar(d,x='version',y='Diversity',color='version',color_discrete_map=VERSIONS,title='Topic diversity (%)',text_auto='.1f')
            fig.update_layout(showlegend=False,yaxis_range=[0,100])
            show_chart(fig,'overview_diversity')
    stats=load('task1_topics_v2_sentiments.csv',required=False)
    if stats is not None: sentiment_chart(stats,'overview_topics')

def topics():
    hero('Discover the conversation.','Explore hidden topics.','Filter topics, inspect keywords and explore representative tweets.','02 / Topic intelligence')
    version=st.radio('Experiment',['v1','v2'],index=1,horizontal=True,format_func=str.upper)
    prefix=f'task1_topics_{version}'
    stats=load(f'{prefix}_sentiments.csv')
    metrics=load(f'{prefix}_metrics.csv')
    if stats is None or stats.empty:return
    c=st.columns(4)
    for col,label,name,fmt in zip(c,['Analyzed tweets','Topics','Coverage','Topic diversity'],['tweet_count','n_topics','coverage','topic_diversity'],[',.0f','.0f','.3%','.0%']):col.metric(label,metric_value(metrics,name,fmt))
    ids=sorted(stats.topic_id.unique())
    selected=st.multiselect('Filter topics',ids,default=ids,format_func=lambda x:f'Topic {x}',key=f'topics_{version}')
    if not selected:st.info('Select at least one topic.');return
    subset=stats[stats.topic_id.isin(selected)]
    a,b=st.columns([1.4,1])
    with a:sentiment_chart(subset,'topic_sentiment')
    with b:
        fig=px.bar(subset.assign(Topic='Topic '+subset.topic_id.astype(str)),x='Topic',y='tweet_count',title='Topic volume',color_discrete_sequence=['#AE8DF5'])
        show_chart(fig,'topic_volume')
    section_title('Inspect a topic')
    tid=st.selectbox('Topic',selected,format_func=lambda x:f'Topic {x}',key=f'inspect_{version}')
    row=stats.loc[stats.topic_id==tid].iloc[0]
    keywords=row.get('keywords')
    if pd.isna(keywords):
        kw=load(f'{prefix}_keywords.csv',required=False)
        keywords=', '.join(kw.loc[kw.topic_id==tid,'keywords'].astype(str)) if kw is not None else 'Unavailable'
    st.write('**Representative keywords:**',keywords)
    c=st.columns(3)
    for col,p in zip(c,['negative','neutral','positive']):col.metric(p.capitalize(),f'{row[p]:.2f}%')
    section_title('Tweet explorer')
    tweets=load(f'tweets_with_topics_{version}.csv',PROCESSED,required=False)
    if tweets is None:
        tweets=load(f'{prefix}_examples.csv')
        st.caption('Representative examples only — full enriched corpus not available.')
    else:st.caption('Full enriched training corpus.')
    if tweets is None:return
    tweets=tweets[tweets.topic_id==tid].copy()
    tweets['Sentiment']=pd.to_numeric(tweets.polarity,errors='coerce').map(POLARITY)
    a,b=st.columns(2)
    with a: labels=st.multiselect('Sentiment',list(COLORS),default=list(COLORS))
    with b: query=st.text_input('Search tweets',placeholder='Search a word or phrase')
    tweets=tweets[tweets.Sentiment.isin(labels)]
    if query:tweets=tweets[tweets.text.astype(str).str.contains(query,case=False,regex=False,na=False)]
    tweets=tweets.sort_values('topic_score',ascending=False)
    st.write(f'{len(tweets):,} matching tweets · showing up to 200')
    st.dataframe(tweets[['text','Sentiment','topic_score']].head(200),hide_index=True,use_container_width=True)
    st.download_button('Download filtered tweets',tweets.to_csv(index=False),f'{version}_topic_{tid}.csv','text/csv')

def experiments():
    hero('Experiment. Improve.','Discover what works.','Compare standard and Twitter-specific topic preprocessing.','03 / Research experiments')
    st.html('<div class="experiment-flow"><b>01 · Deduplicated corpus</b><span>→</span><b>02 · V1 / V2 preprocessing</b><span>→</span><b>03 · Count vectors</b><span>→</span><b>04 · LDA</b><span>→</span><b>05 · Diagnostics</b></div>')
    d=load('task1_topics_comparison.csv')
    if d is None or d.empty:return
    v1=d[d.version=='v1'];v2=d[d.version=='v2']
    c=st.columns(3)
    names=['topic_diversity','coverage','mean_topic_score']
    for col,name,label in zip(c,names,['Topic diversity','Coverage','Dominant topic weight']):
        delta=f'{100*(v2.iloc[0][name]-v1.iloc[0][name]):+.3f} pts' if not v1.empty and not v2.empty else None
        col.metric(label,metric_value(v2,name,'.2%'),delta)
    long=d.melt(id_vars='version',value_vars=names,var_name='Metric',value_name='Value');long['Value']*=100
    show_chart(px.bar(long,x='Metric',y='Value',color='version',color_discrete_map=VERSIONS,barmode='group',text_auto='.2f',title='LDA descriptive diagnostics (%)'),'experiment_compare')
    st.dataframe(d,hide_index=True,use_container_width=True)
    st.info('Topic diversity is not semantic coherence; dominant topic weight is not classification accuracy. Topic IDs are not aligned across independently fitted LDA versions.')

def models():
    model_page(load, FIGURES)

def metadata():
    metadata_page(load)

def pipeline():
    hero('From tweets to insights.','The NLP pipeline.','Follow the project methodology, from data preparation to evaluation.','Research methodology')
    section_title('End-to-end workflow')
    pipeline_navigation()
    st.caption('The arrows represent the analytical workflow, not an execution scheduler. Topic modeling and metadata analysis are parallel explorations; the implemented fusion branch combines lexical and topic features.')
    section_title('Experimental design')
    st.markdown('**Topic modeling:** compare V1 and V2 on the same deduplicated corpus. **Classification:** train on the training partition, evaluate on validation and test. **Implemented fusion:** fit TF-IDF and LDA on training only, then combine features and evaluate against an identical baseline.')

page=render_navigation()
st.caption("TweetScope · Pipeline Edition / UI 5.0 · Presentation Edition")
{'Overview':overview,'NLP Pipeline':pipeline,'Topic Explorer':topics,'NLP Experiments':experiments,'Model Performance':models,'Metadata Analysis':metadata,'Feature Fusion':lambda: fusion_page(load, FIGURES), 'AI Analyst':lambda: analyst_page(load)}[page]()
footer()
