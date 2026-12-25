from sklearn import metrics
from src.ui import *

def overview():
    m = report().Test
    st.html(f"""<div class="strip"><div><small>{tr('FİNAL TESTİ  /  AY 7','FINAL TEST  /  MONTH 7')}</small>
    <strong>Rank Averaging</strong>CatBoost &nbsp; + &nbsp; XGBoost &nbsp; + &nbsp; LightGBM</div>
    <div><small>{tr('İnceleme kapasitesi','Review capacity')}</small><strong>Top-K · {pct(m['Review Capacity'],0)}</strong></div>
    <div><small>{tr('Beklenen net tasarruf','Expected net savings')}</small><strong><b>{money(m['Expected Net Savings'])}</b></strong></div></div>""")
    cards([(tr('Başvuru','Applications'),num(m['Total Applications'])),(tr('Dolandırıcılık vakası','Fraud cases'),num(m['Total Fraud'])),(tr('Yakalama oranı','Detection rate'),pct(m.Recall)),('Lift',num(m.Lift,2)+'×')])
    a,b = st.columns(2)
    with a:
        fig = go.Figure(go.Pie(values=[m['Detected Fraud'],m['Missed Fraud']],labels=tr(['Yakalanan','Kaçırılan'],['Detected','Missed']),hole=.72,sort=False,marker_colors=[TEAL,'#dbe7f4'],textinfo='value',textposition='outside'))
        fig.add_annotation(text='<b>'+pct(m.Recall)+'</b>',x=.5,y=.5,showarrow=False,font_size=24)
        chart(fig,tr('Vaka sonuçları','Fraud outcomes'))
    with b:
        bars(tr(['Başlangıç','Modelle'],['Baseline','With model']),[m['Baseline Cost'],m['Expected Total Cost']],tr('Beklenen maliyet · TRY','Expected cost · TRY'))
    cards([('ROC-AUC',num(m['ROC-AUC'],4)),('Average Precision',num(m['Average Precision'],4)),('Precision',pct(m.Precision)),(tr('Maliyet düşüşü','Cost reduction'),pct(m['Expected Cost Reduction']))])
    simulation()

@st.cache_data(show_spinner=False)
def curves():
    y = np.asarray(joblib.load(PRED/'y_val.pkl'))
    s = np.load(PRED/'validation_ensemble_scores.npy')
    f,t,_ = metrics.roc_curve(y,s)
    p,r,_ = metrics.precision_recall_curve(y,s)
    gains = y[np.argsort(-s,kind='stable')].cumsum()/y.sum()
    x = np.arange(1,len(s)+1)/len(s)
    return [(f,t),(r,p),(x,gains),(x,gains/x)]

def performance():
    m = report()
    a,b,c = st.tabs(tr(['Sonuçlar','Doğrulama eğrileri','13 model'],['Results','Validation curves','13 models']))
    with a:
        left,right = st.columns(2)
        labels = tr('Başvuru|Vaka|Vaka oranı|ROC-AUC|Average Precision|PR-AUC|KS|Kapasite|İncelenen|Accuracy|Balanced Accuracy|Precision|Recall|F1|F2|Specificity|FPR|FNR|Lift|TN|TP|FN|FP|Başlangıç maliyeti|İnceleme maliyeti|Yanlış alarm maliyeti|Kalan kayıp|Beklenen maliyet|Net tasarruf|Maliyet düşüşü|Başvuru başına maliyet'.split('|'),list(m.index))
        frame = m.copy()
        for col in frame:
            frame[col] = [num(v,0 if i in [0,1,8,19,20,21,22,23,24,25,26,27,28] else 6) for i,v in enumerate(m[col])]
        frame.index = labels
        frame.columns = tr(['Doğrulama','Test','Fark'],['Validation','Test','Difference'])
        left.dataframe(frame,height=480)
        with right:
            v = m.Test
            z = [[v['True Negatives'],v['False Alarms']],[v['Missed Fraud'],v['Detected Fraud']]]
            fig = go.Figure(go.Heatmap(z=z,x=tr(['Standart','İnceleme'],['Standard','Review']),y=tr(['Normal','Vaka'],['Legitimate','Fraud']),text=[[num(n) for n in row] for row in z],texttemplate='%{text}',colorscale='Blues',showscale=False))
            fig.update_yaxes(autorange='reversed')
            chart(fig,tr('Test · Karışıklık matrisi','Test · Confusion matrix'))
            simulation()
    with b:
        st.caption(tr('Gerçek test etiketleri bulunmadığından eğriler 6. aya aittir.','Test labels are unavailable. Curves use validation month 6.'))
        for i,((x,y),title) in enumerate(zip(curves(),['ROC','Precision–Recall','Cumulative Gains','Lift'])):
            step = max(1,len(x)//4000)
            with (cols:=st.columns(2))[0] if i%2==0 else cols[1]:
                fig = go.Figure(go.Scatter(x=x[::step],y=y[::step],mode='lines',fill='tozeroy'))
                fig.update_xaxes(title=['FPR','Recall',tr('Başvuru payı','Application share'),tr('Başvuru payı','Application share')][i])
                fig.update_yaxes(title=['TPR','Precision','Recall','Lift'][i])
                chart(fig,title)
    with c:
        st.info(tr('Doğrulama grubunda Rank Averaging, %15 kapasitede en yüksek net tasarrufu sağladı.','Rank Averaging delivered the highest validation net savings at 15% review capacity.'))
        group = st.radio(tr('Karşılaştırma','Comparison'),['technical','operational','financial'],horizontal=True,format_func=tr(dict(technical='Teknik',operational='Operasyonel',financial='Finansal'),dict(technical='Technical',operational='Operational',financial='Financial')).__getitem__)
        data = report('final_'+group+'_comparison')
        if group=='financial':
            simulation()
        translations = dict(Applications='İncelenen',Detected_Fraud='Yakalanan',Missed_Fraud='Kaçırılan',False_Alarms='Yanlış alarm',Total_Cost='Toplam maliyet',Net_Savings='Net tasarruf',Cost_Reduction='Maliyet düşüşü',Winning_Scenarios='Kazanılan senaryo',Win_Rate='Kazanma oranı',Average_Regret='Ortalama kayıp farkı',Worst_Regret='En büyük kayıp farkı',Average_Relative_Regret='Ortalama göreli fark')
        data.columns = [tr(translations.get(k,k),k.replace('_',' ')) for k in data]
        key = st.selectbox(tr('Metrik','Metric'),data.columns)
        s = data[key].sort_values()
        chart(go.Figure(go.Bar(y=s.index,x=s,orientation='h',marker_color=[TEAL if k=='Rank Averaging' else BLUE for k in s.index])),key,500)
        st.dataframe(data.map(lambda v:num(v,5 if abs(v)<10 else 2)))

def finance():
    simulation()
    cfg = config('economic_assumptions')
    vals = {}
    labels = tr(['Vaka kaybı','İnceleme','Yanlış alarm','Önleme oranı'],['Loss per case','Review','False alarm','Prevention rate'])
    for col,(k,v),options,label in zip(st.columns(4),cfg['base_scenario'].items(),cfg['sensitivity_scenarios'].values(),labels):
        vals[k] = col.selectbox(label,options,key=persistent('sim_'+k,v),format_func={z:(pct(z) if k=='prevention_rate' else money(z)) for z in options}.__getitem__)
    m = report().Test
    base,parts,saved = costs(m,**vals)
    cards([(tr('Toplam maliyet','Total cost'),money(sum(parts))),(tr('Net tasarruf','Net savings'),money(saved)),(tr('Maliyet düşüşü','Cost reduction'),pct(saved/base))])
    fig = go.Figure(go.Waterfall(x=[tr('Başlangıç','Baseline'),*labels[1:3],tr('Kalan kayıp','Residual loss'),tr('Tasarruf','Savings')],y=[base,*[-v for v in parts],0],measure=['absolute','relative','relative','relative','total'],text=[num(v) for v in [base,*parts,saved]],totals_marker_color=TEAL))
    chart(fig,tr('Test grubunda maliyetler · TRY','Test cohort costs · TRY'))
    losses = cfg['sensitivity_scenarios']['fraud_losses']
    chart(go.Figure(go.Scatter(x=losses,y=[costs(m,**dict(vals,fraud_loss=v))[2] for v in losses])),tr('Vaka kaybına göre net tasarruf · TRY','Net savings by loss per case · TRY'))

def shap_page():
    df = pd.read_csv(ROOT/'reports/shap/comparative_shap_importance.csv',index_col=0).sort_values('Mean Importance')
    n = st.slider(tr('Değişken sayısı','Features'),5,len(df),10)
    top = df.tail(n)
    chart(go.Figure([go.Bar(name=k,y=top.index,x=top[k],orientation='h') for k in NAMES]),tr('Ortalama öneme göre ilk değişkenler','Leading features by mean importance'),150+n*38)
    st.caption(tr('Uzun çubuklar daha yüksek genel etkiyi gösterir. Bu analiz tek bir başvuruyu açıklamaz.','Longer bars indicate greater global importance. This analysis does not explain individual decisions.'))
    with st.expander(tr('Orijinal SHAP grafikleri · İngilizce','Original SHAP plots · English')):
        for f in sorted((ROOT/'reports/shap').glob('*.png')):
            st.image(str(f))

def about():
    st.markdown(tr('**Bank Account Fraud · Base.csv** — Amaç, sınırlı inceleme kapasitesini en riskli hesap açılış başvurularına ayırmaktır. Düşük vaka oranında Recall, Precision ve Lift birlikte değerlendirilir.',
                   '**Bank Account Fraud · Base.csv** — Prioritise high-risk account applications under limited review capacity. With rare fraud events, evaluate recall, precision and lift together.'))
    cards(list(zip(tr(['Eğitim · ay','Doğrulama · ay','Test · ay'],['Training · months','Validation · month','Test · month']),['0–5','6','7'])))
    st.subheader(tr('Tahmin süreci','Scoring process'))
    st.write(tr('29 girdiye 6 eksik değer göstergesi eklenir. CatBoost için konut ve cihaz grupları, gelir ve limit etkileşimi ve telefon birleşimi hazırlanır. XGBoost ile LightGBM kayıtlı ön işleme adımlarını kullanır.',
                'Six missingness indicators augment 29 inputs. CatBoost uses grouped housing and device categories, an income–limit interaction and combined phone flags. XGBoost and LightGBM use fitted preprocessing pipelines.'))
    st.code('CatBoost  +  XGBoost  +  LightGBM   →   Rank Averaging   →   Top-K',language=None)
    st.write(tr('Üç optimize modelin skorları kendi 108.168 gözlemli doğrulama dağılımlarına göre sıralanır. Eşit skorlara ortalama sıra verilir. Üç sıra skorunun ortalaması inceleme önceliğini belirler.',
                'Each optimised model uses its own fixed 108,168-record validation reference. Ties receive average ranks. The mean of three rank scores determines review priority.'))
    note()
    simulation()


