import streamlit as st
import pandas as pd
from engine import load,Model,evaluate
st.set_page_config(page_title='CineMatch',page_icon='🎬',layout='wide')
st.title('CINEMATCH / Beyond the familiar')
st.caption('A discovery laboratory for curious movie lovers')
@st.cache_resource
def setup():
    m,r=load(); return m,r,Model(m,r)
try: m,r,model=setup()
except Exception as e: st.error(f'{e}. Place movielens.zip beside app.py.'); st.stop()
for col,label,value in zip(st.columns(3),['Films','Ratings','Viewers'],[len(m),len(r),r.userId.nunique()]): col.metric(label,f'{value:,}')
mode=st.sidebar.radio('Your profile',['My own ratings','MovieLens viewer']); alpha=st.sidebar.slider('Discovery level',0.,.75,.25,.05); method=st.sidebar.selectbox('Algorithm',['hybrid','collaborative','popularity'])
if mode=='My own ratings':
    st.sidebar.caption('Choose films you know and rate them. Ratings stay in this session.')
    titles=dict(zip(m.movieId,m.title)); chosen=st.sidebar.multiselect('Films you have watched',list(titles),format_func=titles.get)
    ratings={mid:st.sidebar.slider(titles[mid],.5,5.,4.,.5,key=f'r{mid}') for mid in chosen}; user=None
    hist=m[m.movieId.isin(chosen)].copy(); hist['rating']=hist.movieId.map(ratings)
else:
    user=st.sidebar.selectbox('Viewer',model.users); ratings=None; hist=r[r.userId==user].merge(m,on='movieId')
t1,t2,t3,t4=st.tabs(['Discover','Taste fingerprint','Experiment lab','Data explorer'])
with t1:
    if ratings is not None and len(ratings)<3: st.info('Rate at least three films for a more meaningful personal profile. Until then recommendations use a strong catalog prior.')
    rec=model.rank(user,alpha,method,ratings=ratings); familiar=model.rank(user,0,method,ratings=ratings)
    a,b,c=st.columns(3); a.metric('Genre diversity',f'{model.diversity(rec.movieId):.1%}'); b.metric('Average novelty',f'{rec.novelty.mean():.2f}'); c.metric('New picks vs familiar',len(set(rec.movieId)-set(familiar.movieId)))
    for start in range(0,len(rec),2):
        for col,(_,row) in zip(st.columns(2),rec.iloc[start:start+2].iterrows()):
            with col.container(border=True):
                st.subheader(row.title); st.caption(row.genres.replace('|',' · ')); st.write(f'Estimated rating **{row.predicted_rating:.2f}/5** · {row.rating_count} ratings')
                st.write('Discovery signal: '+('less familiar genres' if row.genre_affinity<.35 else 'overlap with liked genres')+('; relatively rare in the catalog' if row.novelty>.6 else ''))
                st.progress(float(row.novelty),text='Novelty')
    st.caption('Explanations describe scoring signals, not causal guarantees. Predicted rating is a collaborative estimate, not a probability.')
    st.download_button('Export recommendations',rec.to_csv(index=False),'recommendations.csv')
with t2:
    if hist.empty: st.info('Add ratings to reveal your taste.')
    else:
        g=hist.assign(genre=hist.genres.str.split('|')).explode('genre').groupby('genre').rating.agg(['mean','count']); g=g.drop('(no genres listed)',errors='ignore'); g['adjusted rating']=(g['mean']*g['count']+5*hist.rating.mean())/(g['count']+5)
        a,b=st.columns(2); a.subheader('Comfort zone'); a.bar_chart(g['count']); b.subheader('Rating preferences'); b.bar_chart(g['adjusted rating']); hidden=g[(g['count']<=g['count'].median())&(g['count']>=2)].sort_values('adjusted rating',ascending=False); st.subheader('Overlooked tastes'); st.dataframe(hidden); st.caption('Adjusted ratings shrink small samples toward your overall mean; overlooked genres have at least two ratings and below-median or median frequency.'); st.dataframe(hist[['title','rating']])
with t3:
    st.write('Chronological per-viewer holdout: five latest ratings, training-only model. Ranking relevance means held-out rating ≥4. Unrated items are unknown, not verified dislikes.')
    if st.button('Run full experiment'):
        with st.spinner('Evaluating all viewers…'): st.session_state.results=evaluate(m,r)
    if 'results' in st.session_state:
        acc,res=st.session_state.results; st.subheader('Rating prediction'); st.dataframe(acc); st.bar_chart(acc.set_index('model')); st.download_button('Export rating metrics',acc.to_csv(index=False),'rating_metrics.csv'); st.subheader('Discovery trade-off'); st.dataframe(res); st.line_chart(res[res.method=='hybrid'].set_index('discovery')[['precision@10','recall@10','novelty','diversity','coverage']]); st.download_button('Export ranking metrics',res.to_csv(index=False),'ranking_metrics.csv')
with t4:
    st.subheader('Rating distribution'); st.bar_chart(r.rating.value_counts().sort_index()); st.subheader('Most rated films'); st.dataframe(r.groupby('movieId').rating.agg(['count','mean']).reset_index().merge(m,on='movieId').sort_values('count',ascending=False).head(20)); st.caption('Source: GroupLens MovieLens latest-small. Historical ratings, not current streaming availability.')
