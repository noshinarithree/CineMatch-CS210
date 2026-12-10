import sqlite3, pathlib, zipfile, urllib.request, io
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
ROOT=pathlib.Path(__file__).parent
URL='https://files.grouplens.org/datasets/movielens/ml-latest-small.zip'
def load():
    db=ROOT/'movies.db'
    if not db.exists():
        archive=ROOT/'movielens.zip'
        if not archive.exists(): urllib.request.urlretrieve(URL,archive)
        with zipfile.ZipFile(archive) as z:
            m=pd.read_csv(z.open('ml-latest-small/movies.csv')); r=pd.read_csv(z.open('ml-latest-small/ratings.csv'))
        m=m.drop_duplicates('movieId'); r=r.dropna().drop_duplicates(['userId','movieId'],keep='last'); r=r[r.rating.between(.5,5)&r.movieId.isin(m.movieId)]
        with sqlite3.connect(db) as c:
            c.executescript('CREATE TABLE movies(movieId INTEGER PRIMARY KEY,title TEXT NOT NULL,genres TEXT NOT NULL); CREATE TABLE users(userId INTEGER PRIMARY KEY); CREATE TABLE ratings(userId INTEGER REFERENCES users(userId),movieId INTEGER REFERENCES movies(movieId),rating REAL CHECK(rating BETWEEN .5 AND 5),timestamp INTEGER,PRIMARY KEY(userId,movieId)); CREATE INDEX rating_movie ON ratings(movieId);')
            c.execute('PRAGMA foreign_keys=ON'); m.to_sql('movies',c,if_exists='append',index=False); r[['userId']].drop_duplicates().to_sql('users',c,if_exists='append',index=False); r.to_sql('ratings',c,if_exists='append',index=False)
    with sqlite3.connect(db) as c: return pd.read_sql('SELECT * FROM movies ORDER BY movieId',c),pd.read_sql('SELECT * FROM ratings',c)
class Model:
    def __init__(self,m,r):
        self.m=m.reset_index(drop=True); self.r=r; self.ids=self.m.movieId; self.users=np.sort(r.userId.unique()); self.g=self.m.genres.str.get_dummies(sep='|').drop(columns=['(no genres listed)'],errors='ignore'); self.G=self.g.to_numpy(float)
        a=r.pivot(index='userId',columns='movieId',values='rating').reindex(index=self.users,columns=self.ids).to_numpy(); self.seen=~np.isnan(a); self.mean=np.nanmean(a,axis=1); centered=np.where(self.seen,a-self.mean[:,None],0); svd=TruncatedSVD(n_components=min(30,len(self.users)-1,len(self.ids)-1),random_state=42); self.svd=svd; self.pred=np.clip(svd.fit_transform(centered)@svd.components_+self.mean[:,None],.5,5); self.count=self.seen.sum(0); self.pop=(np.nansum(a,axis=0)+10*r.rating.mean())/(self.count+10); self.a=a
    def profile(self, ratings):
        a=np.full(len(self.ids),np.nan)
        for mid,value in ratings.items():
            a[self.ids.to_numpy()==mid]=value
        seen=~np.isnan(a); mean=np.nanmean(a) if seen.any() else self.r.rating.mean()
        centered=np.where(seen,a-mean,0)
        pred=np.clip(self.svd.transform(centered[None,:])@self.svd.components_+mean,.5,5)[0]
        # Sparse new profiles shrink toward the catalog prior.
        weight=seen.sum()/(seen.sum()+5)
        return a,weight*pred+(1-weight)*self.pop
    def rank(self,u=None,alpha=0,method='hybrid',k=10,ratings=None):
        if ratings is None:
            i=np.searchsorted(self.users,u); a=self.a[i]; pred=self.pred[i]
        else: a,pred=self.profile(ratings)
        seen=~np.isnan(a); liked=np.where(seen,np.maximum(np.nan_to_num(a)-3,0),0)
        taste=liked@self.G; taste=taste/max(taste.max(),1)
        affinity=(self.G@taste)/np.maximum(self.G.sum(1),1)
        novelty=1-np.log1p(self.count)/max(np.log1p(self.count).max(),1)
        relevance={'popularity':(self.pop-.5)/4.5,'collaborative':(pred-.5)/4.5,'hybrid':.8*(pred-.5)/4.5+.2*affinity}[method]
        base=(1-alpha)*relevance+alpha*(.6*(1-affinity)+.4*novelty)
        base[seen|(self.count==0)]=-np.inf; selected=[]; maxsim=np.zeros(len(base)); sizes=self.G.sum(1)
        for _ in range(k):
            score=base-alpha*.25*maxsim; score[selected]=-np.inf
            j=int(np.argmax(score))
            if not np.isfinite(score[j]): break
            selected.append(j)
            inter=(self.G*self.G[j]).sum(1); maxsim=np.maximum(maxsim,inter/np.maximum(sizes+sizes[j]-inter,1))
        out=self.m.iloc[selected].copy(); out['predicted_rating']=pred[selected]; out['novelty']=novelty[selected]; out['genre_affinity']=affinity[selected]; out['rating_count']=self.count[selected]; return out
    def diversity(self,ids):
        g=self.G[self.ids.isin(ids)]; n=len(g)
        if n<2:return 0.
        inter=g@g.T; union=g.sum(1)[:,None]+g.sum(1)-inter; return float((1-inter/np.maximum(union,1))[np.triu_indices(n,1)].mean())
def evaluate(m,r,limit=None):
    ordered=r.sort_values(['timestamp','movieId']); test=ordered.groupby('userId').tail(5); train=r.drop(test.index); model=Model(m,train); rows=[]
    groups=list(test.groupby('userId')); groups=groups if limit is None else groups[:limit]
    errors=[]
    lookup={mid:i for i,mid in enumerate(model.ids)}
    for u,t in groups:
        i=np.searchsorted(model.users,u); j=[lookup[x] for x in t.movieId]; actual=t.rating.to_numpy(); errors.extend(zip(actual-model.pop[j],actual-model.pred[i,j]))
    e=np.asarray(errors)
    accuracy=pd.DataFrame({'model':['movie mean (shrunk)','collaborative SVD'],'MAE':np.abs(e).mean(0),'RMSE':np.sqrt((e**2).mean(0))})
    for method,alpha in [('popularity',0),('collaborative',0),('hybrid',0),('hybrid',.25),('hybrid',.5),('hybrid',.75)]:
        metrics=[]; catalog=set()
        for u,t in groups:
            relevant=set(t.loc[t.rating>=4,'movieId']); rec=model.rank(u,alpha,method); ids=set(rec.movieId); catalog.update(ids); hits=len(ids&relevant); metrics.append([hits/10,hits/len(relevant) if relevant else np.nan,rec.novelty.mean(),model.diversity(ids)])
        vals=np.nanmean(metrics,axis=0); rows.append([method,alpha,*vals,len(catalog)/len(m)])
    return accuracy,pd.DataFrame(rows,columns=['method','discovery','precision@10','recall@10','novelty','diversity','coverage'])
