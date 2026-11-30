"""Visual model and metadata analytics for TweetScope."""
import pandas as pd
import plotly.express as px
import streamlit as st
from theme import hero, section_title, show_chart, COLORS

BLUE = '#2563EB'
DARK = '#64748B'
SENTIMENTS = ['Negative', 'Neutral', 'Positive']
METRICS = {'macro_f1':'Macro-F1', 'macro_recall':'Macro-recall', 'accuracy':'Accuracy', 'f1_pn':'F1 (+/−)'}
FEATURES = dict(zip('n_urls n_emo_pos n_emo_neg n_emoji n_emoji_pos n_emoji_neg n_exclam n_question n_ellipsis multi_exclam multi_question interrobang n_caps_words n_elongated irony_marker n_scare_quotes n_censored n_swear n_hashtags n_mentions'.split(), ['URLs','Positive emoticons','Negative emoticons','Emojis','Positive emojis','Negative emojis','Exclamation marks','Question marks','Ellipses','Repeated exclamations','Repeated questions','Interrobang','Uppercase words','Elongated words','Irony markers','Scare quotes','Censored words','Swear words','Hashtags','Mentions']))


def heatmap(data, title, key, upper=100, suffix='%'):
    fig = px.imshow(data, text_auto='.2f', aspect='auto', zmin=0, zmax=upper,
                    color_continuous_scale=[[0,'#F8FAFC'],[0.5,'#DBEAFE'],[1,BLUE]],
                    title=title, labels={'color':suffix})
    fig.update_layout(height=max(330, 100+36*len(data)))
    fig.update_traces(hovertemplate='%{y}<br>%{x}: %{z:.2f}'+suffix+'<extra></extra>')
    show_chart(fig, key)


def display(frame, percent=(), numeric=(), bars=()):
    config = {c:st.column_config.NumberColumn(c,format='%.2f %%') for c in percent}
    config.update({c:st.column_config.NumberColumn(c,format='%.3f') for c in numeric})
    config.update({c:st.column_config.ProgressColumn(c,min_value=0,max_value=100,format='%.2f %%') for c in bars})
    st.dataframe(frame, column_config=config, hide_index=True, use_container_width=True)


def model_page(load, figures):
    hero('Model intelligence.','Performance meets efficiency.','Explore rankings, class-level errors and training cost.','04 / Machine learning')
    d=load('task2_all_models.csv')
    if d is None or d.empty: return
    a,b=st.columns(2)
    with a: split=st.radio('Evaluation split',['val','test'],format_func=lambda v:{'val':'Validation','test':'Test'}[v],horizontal=True,key='model_split')
    with b: metric=st.selectbox('Ranking metric',list(METRICS),format_func=METRICS.get)
    score=f'{split}_{metric}'
    d=d.dropna(subset=[score]).sort_values(score,ascending=False).copy()
    if d.empty: st.info('No results for this metric.'); return
    best=d.iloc[0]; times=d.dropna(subset=['fit_seconds']); fast=times.loc[times.fit_seconds.idxmin()] if not times.empty else None
    c=st.columns(4)
    c[0].metric('Best '+METRICS[metric],f'{best[score]:.2%}',help=str(best.model))
    c[1].metric('Fastest training',f'{fast.fit_seconds:.2f} s' if fast is not None else '—',help=str(fast.model) if fast is not None else None)
    c[2].metric('Models evaluated',len(d))
    c[3].metric('Lead over runner-up',f'{100*(best[score]-d.iloc[1][score]):.2f} pts' if len(d)>1 else '—')
    st.markdown(f'**Leading model:** {best.model}  ·  **Fastest:** {fast.model if fast is not None else "Unavailable"}')
    if split=='test': st.caption('Test results are reported for comparison, not for selecting or tuning models.')
    tabs=st.tabs(['Leaderboard','Performance matrix','Efficiency','Confusion matrices','Raw results'])
    with tabs[0]:
        section_title('Top performers')
        for i,(col,(_,r)) in enumerate(zip(st.columns(3),d.head(3).iterrows()),1):
            with col:
                with st.container(border=True):
                    st.caption(f'RANK {i:02d}'); st.metric(METRICS[metric],f'{r[score]:.2%}'); st.write(r.model)
        rank=d.assign(Score=100*d[score],Highlight=['Leader']+['Other']*(len(d)-1))
        fig=px.bar(rank,x='Score',y='model',orientation='h',color='Highlight',color_discrete_map={'Leader':BLUE,'Other':DARK},text_auto='.2f',title=METRICS[metric]+' ranking (%)')
        fig.update_layout(height=max(390,85+42*len(rank)),showlegend=False,xaxis_range=[0,105]); fig.update_yaxes(autorange='reversed',title=''); fig.update_traces(textposition='outside'); show_chart(fig,'final_rank')
    with tabs[1]:
        cols=[f'{split}_{k}' for k in METRICS]; matrix=d.set_index('model')[cols].mul(100).rename(columns=dict(zip(cols,METRICS.values())))
        heatmap(matrix,'Global performance (%)','global_matrix')
        class_metric=st.radio('Class metric',['f1','precision','recall'],horizontal=True,key='class_metric')
        cols=[f'{split}_{class_metric}_{s}' for s in ['neg','neu','pos']]
        if all(c in d for c in cols):
            matrix=d.set_index('model')[cols].mul(100); matrix.columns=SENTIMENTS
            heatmap(matrix,'Class-level '+class_metric.upper()+' (%)','class_matrix')
    with tabs[2]:
        eff=d[d.fit_seconds.gt(0)].assign(Score=lambda x:100*x[score])
        if not eff.empty:
            fig=px.scatter(eff,x='fit_seconds',y='Score',hover_name='model',log_x=True,title='Training time vs '+METRICS[metric],labels={'fit_seconds':'Training time (s, log scale)','Score':'Score (%)'})
            fig.update_traces(marker=dict(size=14,color=BLUE,line=dict(color=DARK,width=1))); show_chart(fig,'efficiency')
            st.caption('Upper left is desirable. Recorded fit times depend on hardware and experiment settings; they do not measure inference latency.')
        compact=d[['model','fit_seconds',score]].rename(columns={'model':'Model','fit_seconds':'Training (s)',score:'Score (%)'}); compact['Score (%)']*=100
        display(compact,numeric=['Training (s)'],bars=['Score (%)'])
    with tabs[3]:
        st.caption('Saved experiment figures; their evaluation split is the one used when they were generated.')
        for name in ['task2_classical_confusions.png','task2_neural_confusions.png']:
            if (figures/name).exists(): st.image(str(figures/name),use_container_width=True)
    with tabs[4]:
        cols=[f'{split}_{k}' for k in METRICS]; summary=d[['model','fit_seconds']+cols].copy(); summary[cols]*=100
        summary=summary.rename(columns={'model':'Model','fit_seconds':'Training (s)',**dict(zip(cols,METRICS.values()))})
        display(summary,percent=list(METRICS.values()),numeric=['Training (s)'])
        with st.expander('All original metrics'): st.dataframe(d,hide_index=True,use_container_width=True)
        st.download_button('Download model results',d.to_csv(index=False),'model_results.csv','text/csv')


def metadata_page(load):
    hero('Beyond the words.','Every signal matters.','Explore linguistic signals, statistical associations and classifier ablation.','05 / Linguistic intelligence')
    split=st.radio('Dataset',['Train','Test'],horizontal=True,key='metadata_split')
    d=load('task3_metadata_by_polarity'+('_test' if split=='Test' else '')+'.csv')
    if d is None or d.empty: return
    d=d.copy(); d['Signal']=d.feature.map(FEATURES).fillna(d.feature)
    presence=['pct_present_-1','pct_present_0','pct_present_1']; means=['mean_-1','mean_0','mean_1']
    d['Spread']=d[presence].max(axis=1)-d[presence].min(axis=1)
    observed=d[presence].fillna(0).gt(0).any(axis=1)
    valid=d.dropna(subset=['cramers_v']).sort_values('cramers_v',ascending=False)
    k=st.columns(4)
    k[0].metric('Signals analyzed',len(d)); k[1].metric('Detected signals',int(observed.sum())); k[2].metric('No detected occurrences',int((~observed).sum()))
    k[3].metric('Largest Cramér’s V',f'{valid.iloc[0].cramers_v:.3f}' if not valid.empty else '—',help=str(valid.iloc[0].Signal) if not valid.empty else None)
    tabs=st.tabs(['Signal explorer','Statistical associations','Classifier ablation','Raw results'])
    with tabs[0]:
        hide=st.checkbox('Hide signals with no detected occurrences',value=True)
        choices=d.loc[observed if hide else pd.Series(True,index=d.index),'Signal'].tolist()
        selected=st.multiselect('Linguistic signals',choices,default=choices,key=f'metadata_features_{split}_{hide}')
        s=d[d.Signal.isin(selected)].copy()
        if not s.empty:
            matrix=s.set_index('Signal')[presence]; matrix.columns=SENTIMENTS
            heatmap(matrix,'Feature presence by sentiment (%)','metadata_heat',upper=max(1,float(matrix.max().max())))
            long=matrix.reset_index().melt(id_vars='Signal',var_name='Sentiment',value_name='Presence (%)')
            fig=px.bar(long,x='Presence (%)',y='Signal',orientation='h',color='Sentiment',barmode='group',color_discrete_map=COLORS,title='Compare sentiment profiles'); fig.update_layout(height=max(400,85+65*len(s))); fig.update_yaxes(autorange='reversed'); show_chart(fig,'metadata_grouped')
            name=st.selectbox('Inspect one signal',s.Signal.tolist()); r=s[s.Signal.eq(name)].iloc[0]
            for col,label,p,m in zip(st.columns(3),SENTIMENTS,presence,means):
                col.metric(label,f'{r[p]:.2f}%'); col.caption(f'Mean count per tweet: {r[m]:.3f}')
            st.caption('Presence is the share of tweets within a sentiment class containing the signal. Mean count is a different quantity.')
        else: st.info('Select at least one signal.')
        st.caption('Zero detected emoji occurrences may reflect the dataset or extraction process; investigate before concluding that emojis are absent.')
    with tabs[1]:
        stat=st.radio('Association measure',['cramers_v','chi2'],format_func=lambda x:{'cramers_v':'Cramér’s V (effect size)','chi2':'Chi-square statistic'}[x],horizontal=True)
        ranked=d.dropna(subset=[stat]).sort_values(stat,ascending=False)
        if not ranked.empty:
            fig=px.bar(ranked,x=stat,y='Signal',orientation='h',text_auto='.3g',color_discrete_sequence=[BLUE],title='Statistical association ranking'); fig.update_yaxes(autorange='reversed'); fig.update_layout(height=max(380,90+38*len(ranked))); show_chart(fig,'association_rank')
        st.caption('Cramér’s V measures association strength (0–1). Chi-square depends on sample size. Neither establishes causality or predictive improvement. P-values are unadjusted; missing tests are not zero.')
        stats=d[['Signal','cramers_v','chi2','chi2_p','kruskal_p']].copy().rename(columns={'cramers_v':'Cramér’s V','chi2':'χ²','chi2_p':'Chi-square p','kruskal_p':'Kruskal p'})
        for c in ['Chi-square p','Kruskal p']: stats[c]=stats[c].map(lambda v: 'N/A' if pd.isna(v) else ('Below float precision' if v==0 else f'{v:.2e}'))
        display(stats,numeric=['Cramér’s V','χ²'])
    with tabs[2]:
        ab=load('task3_classifier_contribution.csv')
        if ab is not None and not ab.empty:
            mode=st.radio('Evaluation split',['val','test'],format_func=lambda x:'Validation' if x=='val' else 'Test',horizontal=True,key='ablation_split')
            score=f'{mode}_macro_f1'; delta=f'{mode}_delta_vs_text'; view=ab[['model',score,delta]].copy(); view['Macro-F1 (%)']=100*view[score]; view['Delta (pts)']=100*view[delta]
            base=view[view.model.eq('text only (TF-IDF)')]; full=view[view.model.eq('text + all metadata')]
            if not base.empty and not full.empty:
                c=st.columns(3); c[0].metric('Text only',f'{base.iloc[0][score]:.2%}'); c[1].metric('Text + metadata',f'{full.iloc[0][score]:.2%}'); c[2].metric('Change vs text',f'{full.iloc[0]["Delta (pts)"]:+.2f} pts')
            view['Direction']=view['Delta (pts)'].map(lambda x:'Gain' if x>0 else ('Loss' if x<0 else 'Baseline'))
            fig=px.bar(view.sort_values('Delta (pts)',ascending=False),x='Delta (pts)',y='model',orientation='h',color='Direction',color_discrete_map={'Gain':'#0F9284','Loss':'#C64B48','Baseline':DARK},text_auto='.2f',title='Macro-F1 change vs text-only baseline'); fig.update_yaxes(autorange='reversed'); fig.update_layout(height=max(400,90+40*len(view))); show_chart(fig,'ablation_delta')
            st.caption('Differences are descriptive percentage-point changes, not significance tests. Use validation for model selection.')
            display(view[['model','Macro-F1 (%)','Delta (pts)']].rename(columns={'model':'Configuration'}),percent=['Macro-F1 (%)'],numeric=['Delta (pts)'])
    with tabs[3]:
        st.dataframe(d.drop(columns=['Signal','Spread']),hide_index=True,use_container_width=True)
        st.download_button('Download metadata results',d.drop(columns=['Signal','Spread']).to_csv(index=False),f'metadata_{split.lower()}.csv','text/csv')
