"""Read-only analytics for the topic-aware classification experiments."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from theme import hero, section_title, show_chart

PALETTE = {'baseline': '#2563EB', 'topic_only': '#AE8DF5', 'fusion': '#14B8A6'}
PAIRS = {
    'TF-IDF + LDA V1': ('SVM (TF-IDF)', 'SVM (TF-IDF + LDA V1)'),
    'TF-IDF + LDA V2': ('SVM (TF-IDF)', 'SVM (TF-IDF + LDA V2)'),
    'Delta TF-IDF + LDA V2': ('SVM (Delta TF-IDF)', 'SVM (Delta TF-IDF + LDA V2)'),
}

def short(name):
    return name.removeprefix('SVM (').removesuffix(')')


def require(frame, columns, name):
    if frame is None or frame.empty:
        st.info(f'{name} is not available yet.')
        return False
    missing = set(columns) - set(frame.columns)
    if missing:
        st.warning(f'{name}: missing columns {", ".join(sorted(missing))}')
        return False
    return True


def fusion_page(load, figures):
    hero('Beyond lexical features.', 'Topic-aware classification.',
         'A controlled study of weighted LDA features, model performance and prediction errors.',
         '06 / Feature Fusion Analytics')
    st.html('<div class="fusion-flow"><b>Input tweet</b><span>→</span><div><b>TF-IDF / Delta TF-IDF</b><b class="topic-block">10 LDA weights × α</b></div><span>→</span><b>Concatenate</b><span>→</span><b>SVM</b><span>→</span><b>Sentiment</b></div>')
    results = load('task2_topic_models_comparison.csv')
    if not require(results, ['model','group','val_macro_f1','test_macro_f1','test_accuracy','topic_weight'], 'Model comparison'):
        return
    results = results.copy()
    results['name'] = results.model.map(short)
    best_val = results.loc[results.val_macro_f1.idxmax()]
    best_test = results.loc[results.test_macro_f1.idxmax()]
    pairs = {k:v for k,v in PAIRS.items() if set(v).issubset(set(results.model))}
    if not pairs:
        st.warning('No matching baseline/fusion pair found.')
        return
    c = st.columns(4)
    c[0].metric('Best validation Macro-F1', f'{best_val.val_macro_f1:.2%}')
    c[0].caption(best_val['name'])
    c[1].metric('Best observed test Macro-F1', f'{best_test.test_macro_f1:.2%}')
    c[1].caption(best_test['name'])
    pair = pairs.get('Delta TF-IDF + LDA V2', next(iter(pairs.values())))
    indexed = results.set_index('model')
    base, fused = (indexed.loc[n] for n in pair)
    gain = 100*(fused.test_macro_f1-base.test_macro_f1)
    gain = fused.get('test_delta_macro_f1_pp', gain)
    c[2].metric('Delta fusion test gain' if pair[0]=='SVM (Delta TF-IDF)' else 'Fusion test gain', f'{gain:+.4f} pp')
    c[3].metric('Selected topic weight', f'{fused.topic_weight:g}')
    st.info('Model selection is based on validation only. The best observed test score is descriptive; a small gain does not establish statistical significance or robustness.')
    tabs = st.tabs(['Performance', 'Weight search', 'Errors by topic', 'Prediction changes', 'Computational cost', 'Protocol & reproducibility', 'Statistical evaluation'])
    with tabs[0]:
        section_title('Model leaderboard')
        metric = st.radio('Ranking metric', ['test_macro_f1','val_macro_f1','test_accuracy'], format_func=lambda x: {'test_macro_f1':'Test Macro-F1','val_macro_f1':'Validation Macro-F1','test_accuracy':'Test accuracy'}[x], horizontal=True, key='fusion_metric')
        d = results.sort_values(metric).assign(score=lambda x:100*x[metric])
        fig = px.bar(d, x='score', y='name', color='group', orientation='h', color_discrete_map=PALETTE, text_auto='.2f', labels={'score':'Score (%)','name':'Model','group':'Feature family'}, title='Seven model configurations')
        fig.update_layout(height=390, xaxis_range=[0,105]); show_chart(fig,'fusion_rank')
        cols = ['name','topic_weight','val_macro_f1','test_macro_f1','test_accuracy']
        st.dataframe(results[cols].sort_values('val_macro_f1',ascending=False), hide_index=True, use_container_width=True, column_config={k:st.column_config.NumberColumn(label,format='percent') for k,label in [('val_macro_f1','Validation F1'),('test_macro_f1','Test F1'),('test_accuracy','Test accuracy')]})
        gains=[]
        for label,(b,f) in pairs.items():
            b,f=indexed.loc[b],indexed.loc[f]
            gains.extend([{'Pair':label,'Split':'Validation','Gain (pp)':100*(f.val_macro_f1-b.val_macro_f1)}, {'Pair':label,'Split':'Test','Gain (pp)':f.get('test_delta_macro_f1_pp',100*(f.test_macro_f1-b.test_macro_f1))}])
        fig=px.bar(pd.DataFrame(gains),x='Pair',y='Gain (pp)',color='Split',barmode='group',color_discrete_map={'Validation':'#AE8DF5','Test':'#14B8A6'},text_auto='+.3f',title='Gain against the corresponding lexical baseline')
        fig.add_hline(y=0,line_color='#64748B'); show_chart(fig,'fusion_gains')
        st.caption('Positive values favor fusion. Topic-only experiments are ablations, not lexical baselines.')
        path=figures/'task2_topic_models_confusions.png'
        if path.exists():
            with st.expander('Confusion matrices'): st.image(str(path),use_container_width=True)
    with tabs[1]:
        section_title('Sensitivity to topic weighting')
        search=load('task2_topic_weight_search.csv',required=False)
        if require(search,['model','group','topic_weight','val_macro_f1'],'Weight search'):
            d=search[search.group=='fusion'].sort_values('topic_weight').copy()
            if not d.empty:
                d['Model']=d.model.map(short); d['Validation Macro-F1 (%)']=100*d.val_macro_f1
                fig=px.line(d,x='topic_weight',y='Validation Macro-F1 (%)',color='Model',markers=True,log_x=True,title='Validation search — no test-based tuning',labels={'topic_weight':'Topic weight α'})
                for name in sorted({p[0] for p in pairs.values()}):
                    fig.add_hline(y=100*indexed.loc[name].val_macro_f1,line_dash='dash',annotation_text=short(name),annotation_position='top left')
                show_chart(fig,'fusion_weights')
                st.dataframe(d[['Model','topic_weight','Validation Macro-F1 (%)']],hide_index=True,use_container_width=True)
            else: st.info('No fusion candidates found.')
    with tabs[2]:
        section_title('Where does fusion help?')
        errors=load('task2_errors_by_topic.csv',required=False)
        if require(errors,['split','model','topic_id','tweet_count','error_rate'],'Topic errors'):
            label=st.selectbox('Model pair',list(pairs),index=len(pairs)-1,key='fusion_error_pair')
            b,f=pairs[label]
            split=st.radio('Partition',['val','test'],format_func=lambda x:'Validation' if x=='val' else 'Test',horizontal=True,key='fusion_error_split')
            subset=errors[errors.split.eq(split) & errors.model.isin([b,f])].copy()
            if subset.model.nunique()<2: st.info('Topic reports are unavailable for this pair. Choose a V2 pair.')
            else:
                unassigned=st.checkbox('Include unassigned tweets',key='fusion_unassigned')
                if not unassigned: subset=subset[subset.topic_id!=-1]
                a=subset[subset.model==b]; z=subset[subset.model==f]
                d=a.merge(z,on='topic_id',suffixes=('_base','_fusion'),validate='one_to_one')
                if d.empty: st.info('No common topic groups.')
                else:
                    d=d[d.tweet_count_base==d.tweet_count_fusion].copy()
                    d['Topic']=d.topic_id.map(lambda n:'Unassigned' if n==-1 else f'Topic {n}')
                    d['Error reduction (pp)']=100*(d.error_rate_base-d.error_rate_fusion)
                    d['Direction']=d['Error reduction (pp)'].map(lambda x:'Improved' if x>0 else ('Degraded' if x<0 else 'Unchanged'))
                    fig=px.bar(d,x='Topic',y='Error reduction (pp)',color='Direction',color_discrete_map={'Improved':'#14B8A6','Degraded':'#C64B48','Unchanged':'#94A3B8'},hover_data=['tweet_count_base'],title='Error-rate reduction by shared LDA V2 topic')
                    fig.add_hline(y=0,line_color='#64748B');show_chart(fig,'fusion_topic_errors')
                    kw=load('task2_lda_v2_keywords.csv',required=False)
                    if kw is not None and {'topic_id','keywords'}.issubset(kw.columns): d=d.merge(kw[['topic_id','keywords']],on='topic_id',how='left')
                    fields=['Topic','tweet_count_base','error_rate_base','error_rate_fusion','Error reduction (pp)']+[x for x in ['keywords','small_group_base','support_neg_base','support_neu_base','support_pos_base'] if x in d]
                    st.dataframe(d[fields],hide_index=True,use_container_width=True)
                    st.caption('Positive reduction is better. Small groups (<30 tweets) are exploratory. Missing class metrics are undefined, not zero. Task 2 topic IDs differ from Task 1.')
    with tabs[3]:
        section_title('Paired prediction outcomes')
        pred=load('task2_topic_test_predictions.csv',required=False)
        label=st.selectbox('Compare test predictions',list(pairs),index=len(pairs)-1,key='fusion_pred_pair')
        b,f=pairs[label]
        if require(pred,['polarity',b,f],'Test predictions'):
            p=pred[['polarity',b,f]].dropna(); a=p[b].eq(p.polarity); z=p[f].eq(p.polarity)
            counts=[int((a&z).sum()),int((~a&z).sum()),int((a&~z).sum()),int((~a&~z).sum())]
            labels=['Both correct','Corrected by fusion','New errors','Both incorrect']
            for col,l,v in zip(st.columns(4),labels,counts): col.metric(l,f'{v:,}')
            fig=go.Figure(go.Bar(x=labels,y=counts,marker_color=['#2563EB','#14B8A6','#C64B48','#94A3B8'],text=counts,textposition='auto'));fig.update_layout(title='Outcomes on the same test tweets',yaxis_title='Tweets');show_chart(fig,'fusion_paired')
            st.caption(f'{len(p):,} paired rows; {len(pred)-len(p):,} incomplete rows excluded. These counts compare correctness, not Macro-F1 significance.')
    with tabs[4]:
        section_title('Performance versus computational cost')
        if require(results,['fit_seconds'],'Training timings'):
            fig=px.scatter(results,x='fit_seconds',y=results.test_macro_f1*100,color='group',color_discrete_map=PALETTE,hover_name='name',labels={'fit_seconds':'Reported fit time (s)','y':'Test Macro-F1 (%)'},title='Cost–performance trade-off');show_chart(fig,'fusion_cost')
            fields=['name','fit_seconds']+[x for x in ['feature_fit_seconds','classifier_fit_seconds','n_features'] if x in results]
            st.dataframe(results[fields],hide_index=True,use_container_width=True)
            st.caption('Reported fit time includes feature fitting/training transformation and selected classifier fitting; excludes the full search, validation/test transformations and report generation. Shared features are counted per configuration.')
    with tabs[5]:
        section_title('Controlled evaluation protocol')
        st.markdown('**Train → validation → test.** Fit all vectorizers, LDA and SVM on training only. Select α on validation; keep the test for final evaluation. Topic features are the full ten-dimensional LDA distribution; empty topic representations are zero vectors.')
        st.markdown('**Reproducibility record.** Two full runs reported by the group reproduced the seven selected model scores and all 22 validation candidate scores to four decimal places, using 10 topics, 20 iterations and one LDA worker. The second terminal log showed no warnings. This is a documented run comparison, not a live automated reproducibility test.')
        st.markdown('**Limits.** Same-split repetition does not establish generalization. The Statistical evaluation tab reads the paired bootstrap and McNemar reports. The test set has already been observed.')
    with tabs[6]:
        section_title('Statistical evidence — beyond the leaderboard')
        stats = load('task2_fusion_statistical_analysis.csv', required=False)
        cols = ['fusion','gain_macro_f1_pp','ci_low_pp','ci_high_pp','mcnemar_p','corrected','new_errors','net_correct','fit_ratio']
        if require(stats, cols, 'Paired statistical results'):
            d = stats.copy()
            d['Model'] = d.fusion.map(short)
            delta = d.loc[d['fusion'].eq('SVM (Delta TF-IDF + LDA V2)')]
            if len(delta) == 1:
                row = delta.iloc[0]
                c = st.columns(4)
                c[0].metric('Delta fusion gain', f"{row.gain_macro_f1_pp:+.4f} pp")
                c[1].metric('McNemar p-value', f"{row.mcnemar_p:.4f}")
                c[2].metric('Net correct', f"{row.net_correct:+g}")
                c[3].metric('Fit cost ratio', f"{row.fit_ratio:.2f}×")
            else:
                st.warning('Delta fusion summary unavailable: expected exactly one matching report row.')
            if ((d.ci_low_pp <= 0) & (d.ci_high_pp >= 0)).all() and (d.mcnemar_p >= .05).all():
                st.info('No statistically demonstrated improvement: all 95% confidence intervals include zero and all McNemar p-values are at least 0.05.')
            fig = go.Figure(go.Scatter(x=d.gain_macro_f1_pp,y=d.Model,mode='markers',marker=dict(color='#14B8A6',size=12),error_x=dict(type='data',symmetric=False,array=d.ci_high_pp-d.gain_macro_f1_pp,arrayminus=d.gain_macro_f1_pp-d.ci_low_pp,color='#AE8DF5',thickness=3)))
            fig.add_vline(x=0,line_dash='dash',line_color='#64748B')
            fig.update_layout(title='Paired bootstrap — 95% confidence intervals',xaxis_title='Test Macro-F1 gain (percentage points)',height=300)
            show_chart(fig,'fusion_stat_ci')
            st.dataframe(d[['Model']+cols[1:]],hide_index=True,use_container_width=True)
            st.caption('Percentile paired bootstrap; intervals reflect test-sample uncertainty, not variation across training runs. Exact McNemar tests correctness, not Macro-F1.')
            section_title('Corrected versus introduced errors')
            fig=px.bar(d,x='Model',y=['corrected','new_errors'],barmode='group',color_discrete_sequence=['#14B8A6','#DC6262'],labels={'value':'Tweets','variable':'Outcome'})
            show_chart(fig,'fusion_stat_changes')
            changes=load('task2_fusion_topic_changes.csv',required=False)
            if require(changes,['fusion','topic_id','net_correct','tweet_count','corrected','new_errors'],'Paired topic changes'):
                choice=st.selectbox('Statistical comparison',d.fusion.tolist(),format_func=short,key='stat_topic_pair')
                q=changes[changes.fusion.eq(choice)].copy()
                q['Topic']=q.topic_id.map(lambda x:'Unassigned' if x==-1 else f'Topic {x}')
                q['Direction']=q.net_correct.map(lambda x:'Improved' if x>0 else ('Degraded' if x<0 else 'Unchanged'))
                fig=px.bar(q,x='Topic',y='net_correct',color='Direction',color_discrete_map={'Improved':'#14B8A6','Degraded':'#DC6262','Unchanged':'#94A3B8'},hover_data=['tweet_count','corrected','new_errors'],title='Net correct predictions by shared LDA V2 topic')
                show_chart(fig,'fusion_stat_topics')
                st.dataframe(q[['Topic','tweet_count','corrected','new_errors','net_correct']+(['keywords'] if 'keywords' in q else [])],hide_index=True,use_container_width=True)
            st.caption('Topic results are exploratory. Fit ratios exclude full search and inference. Keep validation-based model selection; do not tune on test.')
            st.download_button('Download statistical results',stats.to_csv(index=False),'task2_fusion_statistical_analysis.csv','text/csv',key='fusion_stats_download')
        else:
            st.code('python scripts/analyze_topic_models.py',language='bash')
    st.download_button('Download model comparison CSV',results.drop(columns='name').to_csv(index=False),'task2_topic_models_comparison.csv','text/csv',key='fusion_download')
