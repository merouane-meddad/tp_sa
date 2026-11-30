"""Interactive local and Groq-assisted sentiment analysis."""
from pathlib import Path
import joblib
import os
from tweet_sentiment.groq_agent import run_agent
import streamlit as st
import pandas as pd
import plotly.express as px
from theme import hero, section_title, show_chart
from tweet_sentiment.ai_analyst import LABELS, route_request, predict, explain, topic_distribution

ROOT = Path(__file__).resolve().parents[1]
BASE = 'SVM (Delta TF-IDF)'
FUSION = 'SVM (Delta TF-IDF + LDA V2)'

@st.cache_resource
def read_bundle(path, modified):
    return joblib.load(path)


def bundle(name):
    safe = ''.join(c.lower() if c.isalnum() else '_' for c in name).strip('_')
    path = ROOT / 'models' / f'task2_topic_{safe}.joblib'
    if not path.exists():
        raise FileNotFoundError(f'Missing local model: {path.name}. Restore the trusted saved model from your previous experiment.')
    return read_bundle(str(path), path.stat().st_mtime_ns)


def analyst_page(load):
    hero('Ask. Predict. Explain.', 'AI Analyst with Groq.', 'Explore real model decisions and scientific evidence with a lightweight tool-based assistant.', 'INTELLIGENCE LAB')
    st.caption('Local SVM and LDA inference · Groq tool calling or offline rules')
    mode = st.selectbox('Analysis', ['Groq AI agent', 'Automatic routing', 'Predict and explain', 'Topic context', 'Compare models', 'Scientific evidence'])
    question = st.text_input('Ask a question', 'Explain the sentiment and topic of this tweet')
    tweet = st.text_area('Tweet (English)', 'I love the camera but the battery is terrible.', max_chars=5000)
    if mode == 'Groq AI agent':
        st.caption('Your question, tweet and selected tool results will be sent to Groq. Do not enter private data.')
        consent = st.checkbox('Allow sending this input and tool results to Groq')
    if not st.button('Run analysis', type='primary'):
        return
    if mode == 'Groq AI agent':
        if not consent:
            st.warning('Enable consent or choose a local mode.')
            return
        if not os.getenv('GROQ_API_KEY'):
            st.warning('Set GROQ_API_KEY in your terminal, or select Automatic routing.')
            return
        groq_analysis(load, question, tweet)
        return
    tools = route_request(question) if mode == 'Automatic routing' else {'Predict and explain':['predict','explain'], 'Topic context':['topics'], 'Compare models':['compare'], 'Scientific evidence':['evidence']}[mode]
    if not tools:
        st.info('No supported intent detected. Select an analysis explicitly.')
        return
    st.caption('Selected tools: ' + ' → '.join(tools))
    if any(t in tools for t in ('predict','explain','topics','compare')) and not tweet.strip():
        st.warning('Enter a tweet to run model inference. Scientific evidence is available separately.')
    elif tweet.strip():
        try:
            if 'predict' in tools or 'explain' in tools:
                base = bundle(BASE)
                _, label, scores = predict(base, tweet)
                section_title('Sentiment prediction')
                st.metric('Delta TF-IDF + SVM', LABELS[label])
                st.caption('Decision scores are not calibrated probabilities.')
                st.dataframe(pd.DataFrame({'sentiment':[LABELS[k] for k in scores], 'decision_score':list(scores.values())}), hide_index=True)
                if 'explain' in tools:
                    e = explain(base, tweet)
                    section_title('Why this prediction?')
                    st.write(f"Evidence for {LABELS[e['label']]} versus {LABELS[e['rival']]}. Positive contributions support the winning class relative to the runner-up.")
                    if not e['features'].empty:
                        fig = px.bar(e['features'].sort_values('contribution'), x='contribution', y='feature', orientation='h', color='contribution', color_continuous_scale=['#DC6262','#F1F5F9','#14B8A6'], color_continuous_midpoint=0)
                        show_chart(fig, 'analyst_xai')
                    else:
                        st.info('No active lexical features. The decision depends on model intercepts.')
                    st.caption(f"All feature contributions: {e['feature_sum']:.6f} + intercept: {e['intercept']:.6f} = score margin: {e['margin']:.6f}. Chart shows top features only.")
            if 'topics' in tools:
                section_title('Topic context')
                topics = topic_distribution(bundle(FUSION), tweet)
                if topics.weight.sum() == 0:
                    st.info('No recognized topic vocabulary.')
                else:
                    st.metric('Dominant topic', int(topics.iloc[0].topic))
                    st.dataframe(topics, hide_index=True)
                    show_chart(px.bar(topics, x='topic', y='weight', hover_data=['keywords']), 'analyst_topics')
            if 'compare' in tools:
                section_title('Model comparison')
                rows = [{'model': name, 'prediction': LABELS[predict(bundle(name), tweet)[1]]} for name in (BASE, FUSION)]
                st.dataframe(pd.DataFrame(rows), hide_index=True)
        except Exception as exc:
            st.warning(f'Local inference unavailable: {exc}')
    if 'evidence' in tools:
        section_title('Scientific evidence')
        data = load('task2_fusion_statistical_analysis.csv', required=False)
        if data is None or data.empty:
            st.info('Run scripts/analyze_topic_models.py to generate the statistical report.')
        else:
            st.dataframe(data[['fusion','gain_macro_f1_pp','ci_low_pp','ci_high_pp','mcnemar_p','fit_ratio']], hide_index=True)
            if ((data.ci_low_pp <= 0) & (data.ci_high_pp >= 0)).all():
                st.write('All reported bootstrap intervals include zero: a Macro-F1 improvement is not demonstrated.')
            st.caption('McNemar tests correctness, not Macro-F1. Source: task2_fusion_statistical_analysis.csv.')


def groq_analysis(load, question, tweet):
    def prediction(name):
        if not tweet.strip():
            raise ValueError('Tweet required')
        _, label, scores = predict(bundle(name), tweet)
        return {'model': name, 'sentiment': LABELS[label], 'decision_scores': {LABELS[k]: v for k, v in scores.items()}}

    def explanation():
        if not tweet.strip():
            raise ValueError('Tweet required')
        e = explain(bundle(BASE), tweet)
        return {**e, 'label': LABELS[e['label']], 'rival': LABELS[e['rival']], 'features': e['features'].to_dict('records')}

    def topics():
        if not tweet.strip():
            raise ValueError('Tweet required')
        return topic_distribution(bundle(FUSION), tweet).to_dict('records')

    def evidence():
        data = load('task2_fusion_statistical_analysis.csv', required=False)
        if data is None or data.empty:
            raise FileNotFoundError('Statistical report missing')
        return {'source': 'task2_fusion_statistical_analysis.csv', 'rows': data.to_dict('records')}

    handlers = {'predict': lambda: prediction(BASE), 'explain': explanation,
                'topics': topics, 'compare': lambda: [prediction(BASE), prediction(FUSION)], 'evidence': evidence}
    try:
        with st.spinner('Groq is selecting and running analytical tools...'):
            answer, results = run_agent(question, tweet, handlers)
    except Exception as exc:
        status = getattr(exc, 'status_code', None)
        body = getattr(exc, 'body', None)
        error = body.get('error', body) if isinstance(body, dict) else {}
        error = error if isinstance(error, dict) else {}
        code = error.get('code') or getattr(exc, 'code', None)
        st.error(f'Groq analysis unavailable ({type(exc).__name__}).')
        with st.expander('Technical error details', expanded=True):
            st.write({'status': status, 'code': code, 'model': os.getenv('GROQ_MODEL', 'openai/gpt-oss-120b')})
            st.caption('Only diagnostic fields are shown. Use local mode if the API is unavailable.')
        return
    section_title('AI Analyst response')
    st.markdown(answer)
    st.caption('LLM synthesis — verify against the exact tool outputs below.')
    for name, result in results.items():
        with st.expander(f'Tool evidence: {name}', expanded=True):
            st.json(result)
            if name == 'explain' and isinstance(result, dict) and result.get('features'):
                frame = pd.DataFrame(result['features'])
                show_chart(px.bar(frame.sort_values('contribution'), x='contribution', y='feature', orientation='h'), 'groq_xai')
